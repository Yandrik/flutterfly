# Architecture

The working Cargo manifest identifies app **0.67** and Rust package `flutter-wgpu` **0.22.0**. [Cargo.toml](../Cargo.toml) declares `flutter_core` in [src/engine.rs](../src/engine.rs). [src/main.rs](../src/main.rs) is a thin CLI entry point calling `flutter_core::run_cli`. Earlier walkthroughs that point to a large `main.rs` describe a previous layout.

| Layer | Source and responsibility |
| --- | --- |
| Engine | [engine.rs](../src/engine.rs) owns device selection, tick scheduling, world buffers, readback and output. [sim.wgsl](../src/sim.wgsl), [ecology.wgsl](../src/ecology.wgsl) and [feeding.wgsl](../src/feeding.wgsl) implement compute passes. |
| Scientific state | [checkpoint.rs](../src/checkpoint.rs) reads and validates checkpoint data. [telemetry.rs](../src/telemetry.rs) and [analysis_wire.rs](../src/analysis_wire.rs) serve observations separately from state updates. |
| Local control | [launch.py](../tools/launch.py) owns local configuration, run lifecycle and the Python manager endpoints. [config.py](../tools/config.py) and [environments.py](../tools/environments.py) define schema, presets and environment profiles. |
| HTTP edge | [observatory-server](../crates/observatory-server/src/main.rs) is an Axum workspace member that serves the web assets and proxies requests to the Python backend. Launch selection is documented in [Startup and tooling](OPERATIONS.md). |
| Browser | [index.html](../web/index.html) and [app.js](../web/app.js) provide setup, observation, checkpoint and discovery controls. The [native runtime](../web/native-runtime.js) and [presenter](../web/native-presenter.js) handle live frames. |
| Native renderer | [native/mod.rs](../src/native/mod.rs) records wgpu render passes and manages readback. [native_transport.rs](../src/native_transport.rs) and [live_video.py](../tools/live_video.py) are stream boundaries. |

The engine is the canonical source of simulation state. Keep camera, optical settings, presentation cadence and encode policy downstream of that boundary. Compare canonical hashes in deterministic experiments and present render/transport measurements separately.

Earlier refactoring guidance in the v0.28 architecture map called for preserving tick-pass order and canonical arithmetic across shader specialization, GPU storage and scheduler changes. Separate pure transformations from changes in state ownership. Record generated shader inputs and build identity, verify exact replay across candidates, and time candidates sequentially on a shared GPU. Historical roadmap module names are proposals.
