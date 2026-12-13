# Architecture

FLUTTER v0.40 is one Rust/wgpu simulation engine, a Python standard-library manager, and a browser observatory. The package is a local research application, not the Flutter UI toolkit. There is no alternate user-facing simulator.

## Runtime flow

1. `Start-FLUTTER.cmd` invokes `tools/bootstrap.ps1`. The launcher selects the stable native MSVC Rust toolchain, x86_64 Windows target, release profile, and repository `target` cache. It verifies installed Python/Rust prerequisites and requests the locked release build from Cargo.
2. Cargo compiles only stale build inputs. The locked `flutter-wgpu` binary is placed in `target/x86_64-pc-windows-msvc/release/`.
3. `tools/launch.py` starts the local manager with that explicit executable. Its static root resolves to this checkout's `web/` directory. The manager exposes configuration, run controls, live telemetry, checkpoint handling, exports and runtime metadata over loopback HTTP.
4. `web/index.html`, `web/app.js` and `web/style.css` render the observatory. The application version is returned by `/api/meta` from `Cargo.toml` package metadata and rendered by the browser.

## Simulation and observation

`src/main.rs` owns argument parsing, adapter/device creation, ordered simulation, checkpoint I/O and output. It includes the WGSL shader files from `src/`; changes to included shaders are Rust build inputs. `src/ecology.wgsl`, `src/feeding.wgsl`, `src/live.wgsl` and the other shader modules implement existing field, cell, telemetry, feeding and evaluation work. Host helpers are split into Rust modules alongside the main entry point.

The engine maintains canonical simulation state and applies its established ecological rules at tick boundaries. Feeding and predation are experimental opt-in mechanisms and default off. Observation and browser rendering are separate from physical state updates. Live telemetry is lightweight; persistent snapshots are opt-in. Video export is an explicit user action handled by the manager and browser renderer.

Checkpoint parsing and provenance rules live in `src/checkpoint.rs` and associated state code. The synchronization changes do not alter Rust/WGSL simulation sources, checkpoint validation, state layout, or dependency versions. The existing strict validation remains authoritative; the internal Rust package version is not used as a substitute for checkpoint provenance.

## Main paths

| Path | Responsibility |
|---|---|
| `Cargo.toml`, `Cargo.lock`, `.cargo/config.toml`, `rust-toolchain.toml` | Package metadata, locked dependencies, shared target/cache and toolchain selection |
| `src/` | Rust host engine, state/checkpoint modules and embedded WGSL shaders |
| `tools/config.py`, `tools/environments.py` | Configuration schema, defaults, category profiles and presets |
| `tools/launch.py`, `tools/analysis_wire.py`, `tools/videos.py` | Local manager, analysis protocol and opt-in video orchestration |
| `tools/benchmark.py`, `tools/study.py`, `tools/discover.py`, `tools/kernel_lab.py` | Explicit benchmark, research and isolated candidate workflows |
| `web/` | Observability UI, rendering, field overlays, diagnostics and video composition |
| `reference/`, `tests/` | Portable reference model and active regression/acceptance tests |
| `docs/evidence/` | Curated reproducibility inputs, scientific findings and historical test evidence |

For field defaults see [Configuration](CONFIGURATION.md); for runtime setup and cache behavior see [Development](DEVELOPMENT.md); for limitations see [Known issues](KNOWN_ISSUES.md).
