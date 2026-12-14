#!/usr/bin/env bash
# Runs a discovery sweep: ./run_eval.sh [--tag NAME] [--neurons N] [flutterfly-eval sweep flags...]
# --tag NAME picks the archive folder; --tags a,b (a sweep flag) tags every world the sweep adds.
# Presets: --fast, and one of --256k --512k --1m --1m-big --2m --2m-big
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source ./launch_args.sh

WORLD=""
PRESET_ARGS=()
SWEEP_ARGS=()
EXPLICIT_GRID=""
EXPLICIT_TARGET=""
EXPLICIT_MIN=""
EXPLICIT_MAX=""
for arg in "${ARGS[@]}"; do
  case "$arg" in
    --fast)
      PRESET_ARGS=(--ticks 800 --eval-interval 100 --macro-interval 200)
      continue ;;
    --256k|--512k|--1m|--1m-big|--2m|--2m-big)
      if [[ -n "$WORLD" && "$WORLD" != "$arg" ]]; then
        echo "Choose one world preset (got $WORLD and $arg)." >&2
        exit 2
      fi
      WORLD="$arg"
      continue ;;
    --grid-size|--grid-size=*|grid_size=*|--set=grid_size=*) EXPLICIT_GRID=1 ;;
    --target-pop|--target-pop=*|target_pop=*|--set=target_pop=*) EXPLICIT_TARGET=1 ;;
    --min-target-pop|--min-target-pop=*) EXPLICIT_MIN=1 ;;
    --max-target-pop|--max-target-pop=*) EXPLICIT_MAX=1 ;;
  esac
  SWEEP_ARGS+=("$arg")
done

# Match the yannik sweep presets. Explicit sweep flags follow the defaults.
case "$WORLD" in
  --256k)   GRID=640;  TARGET=256000;  FOUNDERS=38000 ;;
  --512k)   GRID=896;  TARGET=512000;  FOUNDERS=77000 ;;
  --1m)     GRID=1280; TARGET=1000000; FOUNDERS=150000 ;;
  --1m-big) GRID=1536; TARGET=1000000; FOUNDERS=150000 ;;
  --2m)     GRID=1792; TARGET=2000000; FOUNDERS=300000 ;;
  --2m-big) GRID=2176; TARGET=2000000; FOUNDERS=300000 ;;
esac
if [[ -n "$WORLD" ]]; then
  PRESET_ARGS+=(--clonal-founders "$FOUNDERS")
  if [[ -z "$EXPLICIT_GRID" ]]; then PRESET_ARGS+=(--grid-size "$GRID"); fi
  if [[ -z "$EXPLICIT_TARGET" ]]; then
    if [[ -z "$EXPLICIT_MIN" ]]; then PRESET_ARGS+=(--min-target-pop "$TARGET"); fi
    if [[ -z "$EXPLICIT_MAX" ]]; then PRESET_ARGS+=(--max-target-pop "$TARGET"); fi
  fi
fi
ARGS=("${PRESET_ARGS[@]}" "${SWEEP_ARGS[@]}")

if [[ -n "$NEURONS" ]]; then
  ARGS+=(--set "rnn_hidden=$NEURONS")
fi

# sim-server sets FLUTTERFLY_SKIP_BUILD for sweeps it starts itself and passes --sim-server.
if [[ -z "${FLUTTERFLY_SKIP_BUILD:-}" ]]; then
  echo "Building sim-server..."
  cargo build --release -p sim-server
fi

# The locked torch wheel is CUDA-only and embeds on the CPU on an AMD card, so such a machine gets
# the ROCm build instead. FLUTTERFLY_TORCH=rocm|locked overrides the detection.
ROCM_INDEX="${FLUTTERFLY_ROCM_INDEX:-https://download.pytorch.org/whl/rocm7.14}"
TORCH_BUILD="${FLUTTERFLY_TORCH:-auto}"
if [[ "$TORCH_BUILD" == auto ]]; then
  if ! nvidia-smi -L >/dev/null 2>&1 && [[ -e /dev/kfd ]]; then TORCH_BUILD=rocm; else TORCH_BUILD=locked; fi
fi
# A sweep started by sim-server or a service may not have the user's PATH.
UV="${FLUTTERFLY_UV:-$(command -v uv || true)}"
if [[ -z "$UV" ]]; then
  for candidate in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" "${XDG_BIN_HOME:-$HOME/.local/bin}/uv" \
    /usr/local/bin/uv /opt/homebrew/bin/uv /usr/bin/uv /snap/bin/uv; do
    if [[ -x "$candidate" ]]; then UV="$candidate"; break; fi
  done
fi
if [[ -z "$UV" || ! -x "$UV" ]]; then
  echo "uv was not found on PATH or in ~/.local/bin, ~/.cargo/bin, /usr/local/bin, /opt/homebrew/bin." >&2
  echo "Install it (https://docs.astral.sh/uv/) or set FLUTTERFLY_UV to its path." >&2
  exit 127
fi
UV_RUN=("$UV" run --project evaluator)
if [[ "$TORCH_BUILD" == rocm ]]; then
  PY=evaluator/.venv/bin/python
  if ! { [[ -x "$PY" ]] && "$PY" -c 'import sys, torch; sys.exit(not torch.version.hip)' 2>/dev/null; }; then
    echo "Installing the ROCm build of torch from ${ROCM_INDEX} (large, once)..."
    "$UV" sync --project evaluator
    # The locked CUDA wheel already satisfies torch==2.15.0, so the two have to be reinstalled.
    "$UV" pip install --python "$PY" --index-url "$ROCM_INDEX" \
      --reinstall-package torch --reinstall-package torchvision "torch==2.15.0" torchvision
  fi
  # A sync would put the locked CUDA wheel back.
  UV_RUN+=(--no-sync)
fi

# Small matrix operations and the archive SVD otherwise start a machine-wide BLAS team.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
echo "Starting sweep (archive=${ARCHIVE_DIR}, checkpoints=${CHECKPOINTS_DIR})..."
# Trials are numbered per archive, so sweeps running side by side need separate work folders too.
exec "${UV_RUN[@]}" flutterfly-eval sweep \
  --archive-dir "$ARCHIVE_DIR" \
  --checkpoints-dir "$CHECKPOINTS_DIR" \
  --work-dir "${FLUTTERFLY_WORK_DIR:-/dev/shm/flutterfly_work$SUFFIX}" \
  ${ARGS[@]+"${ARGS[@]}"}
