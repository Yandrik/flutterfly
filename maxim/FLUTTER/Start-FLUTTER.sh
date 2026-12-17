#!/usr/bin/env sh
# Native Linux/macOS bootstrap. Only missing prerequisites; no vendor SDKs or GPU drivers.
set -eu
cd "$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
provision=1
for arg in "$@"; do
    case "$arg" in --no-provision|--validate|--help|-h) provision=0;; esac
done
# Never elevate the launcher itself. Only package manager commands may request sudo.
install_packages() {
    case "$(uname -s)" in
        Darwin)
            if ! command -v brew >/dev/null 2>&1; then
                echo 'Homebrew not found; cannot provision optional packages automatically.' >&2
                return 1
            fi
            brew install "$@";;
        Linux)
            if [ "$(id -u)" = 0 ]; then elevate=''; elif command -v sudo >/dev/null 2>&1; then elevate=sudo; else return 1; fi
            if command -v apt-get >/dev/null 2>&1; then $elevate apt-get install -y "$@"
            elif command -v dnf >/dev/null 2>&1; then $elevate dnf install -y "$@"
            elif command -v pacman >/dev/null 2>&1; then $elevate pacman -S --needed --noconfirm "$@"
            else echo 'No supported package manager detected.' >&2; return 1; fi;;
        *) echo 'Unsupported POSIX platform.' >&2; return 1;;
    esac
}
if [ "$(uname -s)" = Darwin ]; then
    # Homebrew paths are not always inherited by GUI-launched shells.
    export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
fi
if ! python3 -c 'import sys; assert sys.version_info >= (3,9)' >/dev/null 2>&1; then
    if [ "$provision" = 1 ]; then
        if [ "$(uname -s)" = Darwin ] || command -v pacman >/dev/null 2>&1; then install_packages python; else install_packages python3; fi
    fi
    python3 -c 'import sys; assert sys.version_info >= (3,9)' || { echo 'Python 3.9+ required.' >&2; exit 1; }
fi
if [ "$provision" = 1 ]; then
    if [ "$(uname -s)" = Darwin ]; then
        if ! xcode-select -p >/dev/null 2>&1; then
            xcode-select --install || true
            echo 'Complete the system Command Line Tools installation, then rerun.' >&2; exit 1
        fi
    elif ! command -v cc >/dev/null 2>&1; then
        if command -v apt-get >/dev/null 2>&1; then install_packages build-essential
        elif command -v dnf >/dev/null 2>&1; then install_packages gcc
        elif command -v pacman >/dev/null 2>&1; then install_packages base-devel
        else echo 'Native C linker required.' >&2; exit 1; fi
    fi
    if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
        if ! command -v curl >/dev/null 2>&1; then install_packages curl; fi
        # Official rustup installer, HTTPS only, user-local, no vendor SDK.
        installer=$(mktemp)
        trap 'rm -f "$installer"' EXIT HUP INT TERM
        curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs -o "$installer"
        sh "$installer" -y --profile minimal --default-toolchain stable --no-modify-path
        rm -f "$installer"
        trap - EXIT HUP INT TERM
    fi
    if ! python3 tools/ffmpeg_runtime.py | grep -q . && [ -z "${FLUTTER_FFMPEG:-}" ]; then
        install_packages ffmpeg || echo 'FFmpeg provisioning failed; JPEG fallback remains available.' >&2
    fi
fi
exec python3 tools/start.py "$@"
