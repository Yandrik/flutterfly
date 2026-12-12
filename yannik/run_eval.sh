#!/usr/bin/env bash
# Runs a discovery sweep: ./run_eval.sh [--tag NAME] [--neurons N] [flutterfly-eval sweep flags...]
# Presets: --fast, and one of --256k --512k --1m --1m-big --2m --2m-big
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source ./launch_args.sh
if [[ -n "$NEURONS" ]]; then
  ARGS+=(--set "rnn_hidden=$NEURONS")
fi
# A sweep scores one genome per world. Worlds with several are for viewing its winners together.
if [[ -n "$GENOMES" && "$GENOMES" != 1 ]]; then
  echo "--genomes is for ./start_flutterfly.sh: a sweep runs one genome per world (got '${GENOMES}')." >&2
  echo "Start the server with --genomes ${GENOMES} and import the winners' genome.json files there." >&2
  exit 2
fi

echo "Building sim-server..."
cargo build --release -p sim-server

# The locked torch wheel is CUDA-only and embeds on the CPU on an AMD card, so such a machine gets
# the ROCm build instead. FLUTTERFLY_TORCH=rocm|locked overrides the detection.
ROCM_INDEX="${FLUTTERFLY_ROCM_INDEX:-https://download.pytorch.org/whl/rocm7.14}"
TORCH_BUILD="${FLUTTERFLY_TORCH:-auto}"
if [[ "$TORCH_BUILD" == auto ]]; then
  if ! nvidia-smi -L >/dev/null 2>&1 && [[ -e /dev/kfd ]]; then TORCH_BUILD=rocm; else TORCH_BUILD=locked; fi
fi
UV_RUN=(uv run --project evaluator)
if [[ "$TORCH_BUILD" == rocm ]]; then
  PY=evaluator/.venv/bin/python
  if ! { [[ -x "$PY" ]] && "$PY" -c 'import sys, torch; sys.exit(not torch.version.hip)' 2>/dev/null; }; then
    echo "Installing the ROCm build of torch from ${ROCM_INDEX} (large, once)..."
    uv sync --project evaluator
    # The locked CUDA wheel already satisfies torch==2.15.0, so the two have to be reinstalled.
    uv pip install --python "$PY" --index-url "$ROCM_INDEX" \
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
  --work-dir "/dev/shm/flutterfly_work$SUFFIX" \
  ${ARGS[@]+"${ARGS[@]}"}
