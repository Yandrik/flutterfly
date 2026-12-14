#!/bin/sh
# Builds the simulation for the browser (crates/sim-web) into src/sim-web/, where the local
# dashboard (local.html) imports it. Needs the wasm32-unknown-unknown target and a wasm-bindgen
# CLI of the same version as the crate:
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version 0.2.100 --locked
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$here/.." && pwd)
target_dir=${CARGO_TARGET_DIR:-$root/target}
cargo build --manifest-path "$root/Cargo.toml" -p sim-web --lib --release --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir "$here/src/sim-web" \
  "$target_dir/wasm32-unknown-unknown/release/sim_web.wasm"
