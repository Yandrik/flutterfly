#!/usr/bin/env bash
# Runs a discovery sweep: ./run_eval.sh [--tag NAME] [--neurons N] [flutterfly-eval sweep flags...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source ./launch_args.sh
if [[ -n "$NEURONS" ]]; then
  ARGS+=(--set "rnn_hidden=$NEURONS")
fi

echo "Building sim-server..."
cargo build --release -p sim-server

echo "Starting sweep (archive=${ARCHIVE_DIR}, checkpoints=${CHECKPOINTS_DIR})..."
# Trials are numbered per archive, so sweeps running side by side need separate work folders too.
exec uv run --project evaluator flutterfly-eval sweep \
  --archive-dir "$ARCHIVE_DIR" \
  --checkpoints-dir "$CHECKPOINTS_DIR" \
  --work-dir "/dev/shm/flutterfly_work$SUFFIX" \
  ${ARGS[@]+"${ARGS[@]}"}
