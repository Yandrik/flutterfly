# Sourced by start_flutterfly.sh and run_eval.sh. Takes --tag NAME and --neurons N out of the
# arguments, leaves the rest in ARGS and picks the matching folders:
# archive[-TAG][-nN[-dense]] and checkpoints[-TAG][-nN[-dense]].
TAG=""
NEURONS=""
DENSE=""
ARGS=()
while (($#)); do
  case "$1" in
    --tag | --neurons) name="$1"; value="${2:-}"; shift "$(($# > 1 ? 2 : 1))" ;;
    --tag=* | --neurons=*) name="${1%%=*}"; value="${1#*=}"; shift ;;
    --dense) DENSE=1; ARGS+=("$1"); shift; continue ;;
    *) ARGS+=("$1"); shift; continue ;;
  esac
  if [[ "$name" == --neurons ]]; then
    NEURONS="$value"
    if ! [[ "$NEURONS" =~ ^[1-9][0-9]*$ ]] || ((NEURONS % 8)); then
      echo "--neurons needs a multiple of 8, e.g. --neurons 32 (got '${NEURONS}')" >&2
      exit 2
    fi
  else
    TAG="$value"
    # A tag ending in n32 would share its folder with --neurons 32.
    if ! [[ "$TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]*$ ]] || [[ "$TAG" =~ (^|-)n[0-9]+(-dense)?$ ]]; then
      echo "--tag needs a name of letters, digits, '.', '_' or '-' that does not end like '-n32' or '-n32-dense' (got '${TAG}')" >&2
      exit 2
    fi
  fi
done
SUFFIX="${TAG:+-$TAG}${NEURONS:+-n$NEURONS${DENSE:+-dense}}"
ARCHIVE_DIR="${FLUTTERFLY_ARCHIVE_DIR:-./archive$SUFFIX}"
CHECKPOINTS_DIR="${FLUTTERFLY_CHECKPOINTS_DIR:-./checkpoints$SUFFIX}"
