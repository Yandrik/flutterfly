#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TARGET="x86_64-pc-windows-msvc"

if ! command -v cargo-xwin >/dev/null 2>&1; then
  echo "error: cargo-xwin not found. Install it with: cargo binstall -y cargo-xwin" >&2
  exit 1
fi

if ! rustup target list --installed | grep -qx "$TARGET"; then
  echo "Installing Rust target $TARGET..."
  rustup target add "$TARGET"
fi

SHIM_DIR="$(mktemp -d)"
trap 'rm -rf "$SHIM_DIR"' EXIT

EXTRA_PATH="$SHIM_DIR"

# Locate lld-link (rustup bundles rust-lld)
if ! command -v lld-link >/dev/null 2>&1; then
  SYSROOT="$(rustc --print sysroot)"
  HOST="$(rustc -vV | awk '/^host:/ {print $2}')"
  RUST_LLD="$SYSROOT/lib/rustlib/$HOST/bin/rust-lld"
  if [[ -x "$RUST_LLD" ]]; then
    cat >"$SHIM_DIR/lld-link" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "-flavor" ]]; then
  exec "$RUST_LLD" "\$@"
else
  exec "$RUST_LLD" -flavor link "\$@"
fi
EOF
    chmod +x "$SHIM_DIR/lld-link"
  else
    echo "error: lld-link not found in PATH and rust-lld not found at $RUST_LLD" >&2
    exit 1
  fi
fi

# Locate llvm-lib
if ! command -v llvm-lib >/dev/null 2>&1; then
  LLVM_BIN="$(ls -d /usr/lib/llvm-*/bin 2>/dev/null | sort -V | tail -n 1 || true)"
  if [[ -n "$LLVM_BIN" && -x "$LLVM_BIN/llvm-lib" ]]; then
    EXTRA_PATH="$EXTRA_PATH:$LLVM_BIN"
  else
    echo "error: llvm-lib not found in PATH or /usr/lib/llvm-*/bin" >&2
    exit 1
  fi
fi

# Provide clang-cl shim backed by clang --driver-mode=cl if clang-cl isn't installed directly
if ! command -v clang-cl >/dev/null 2>&1; then
  CLANG_BIN="$(command -v clang || true)"
  if [[ -z "$CLANG_BIN" ]]; then
    echo "error: neither clang-cl nor clang found in PATH" >&2
    exit 1
  fi
  cat >"$SHIM_DIR/clang-cl" <<EOF
#!/usr/bin/env bash
exec "$CLANG_BIN" --driver-mode=cl "\$@"
EOF
  chmod +x "$SHIM_DIR/clang-cl"
fi

export PATH="$EXTRA_PATH:$PATH"
# Statically link the MSVC C runtime so sim-viewer.exe needs no VC++ Redistributable DLLs,
# and strip debug info / PDB references for a clean standalone binary.
export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-feature=+crt-static -C link-arg=/DEBUG:NONE"

echo "Building standalone Windows executable ($TARGET)..."
cargo xwin build --release --target "$TARGET" -p sim-viewer "$@"

OUT="$SCRIPT_DIR/target/$TARGET/release/sim-viewer.exe"
ls -lh "$OUT"
echo "Done: $OUT"
