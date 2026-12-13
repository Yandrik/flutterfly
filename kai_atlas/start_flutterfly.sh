#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source ./launch_args.sh
if [[ -n "$NEURONS" ]]; then
  ARGS+=(--rnn-hidden "$NEURONS")
fi
if [[ -n "$GENOMES" ]]; then
  ARGS+=(--genomes "$GENOMES")
fi

GPUS="${FLUTTERFLY_GPUS:-0}"
BIND="${FLUTTERFLY_BIND:-0.0.0.0:8080}"
# --bind ADDR:PORT overrides FLUTTERFLY_BIND; take it out of ARGS so sim-server sees it once.
REST=()
set -- ${ARGS[@]+"${ARGS[@]}"}
while (($#)); do
  case "$1" in
    --bind) BIND="${2:?--bind needs an address, e.g. --bind 127.0.0.1:8080}"; shift 2 ;;
    --bind=*) BIND="${1#*=}"; shift ;;
    *) REST+=("$1"); shift ;;
  esac
done
ARGS=(${REST[@]+"${REST[@]}"})
PRESET="${FLUTTERFLY_PRESET:-clonal}"

echo "Building dashboard..."
(
  cd "$SCRIPT_DIR/dashboard"
  pnpm install
  pnpm build
)

echo "Starting sim-server on http://${BIND} (GPU ${GPUS}, preset=${PRESET}, archive=${ARCHIVE_DIR}${GENOMES:+, genomes=${GENOMES}})..."
exec cargo run --release -p sim-server -- serve \
  --gpus "$GPUS" \
  --bind "$BIND" \
  --preset "$PRESET" \
  --archive-dir "$ARCHIVE_DIR" \
  --checkpoints-dir "$CHECKPOINTS_DIR" \
  --dashboard-dir ./dashboard/dist \
  ${ARGS[@]+"${ARGS[@]}"}
