# Startup and tooling

Use [Start-FLUTTER.cmd](../Start-FLUTTER.cmd) on Windows or [Start-FLUTTER.sh](../Start-FLUTTER.sh) on a supported shell. [bootstrap.ps1](../tools/bootstrap.ps1) and [start.py](../tools/start.py) handle launcher and build setup. Setup-only, validation and rebuild are explicit modes. Study, discovery and benchmark are separate tasks. Cargo uses the checked-in lockfile and toolchain configuration. Rust and embedded WGSL affect the native build. Browser assets and Python edits have their own runtime entry points.

Prefer **per-run startup options** for overrides. In [launch.py](../tools/launch.py), the HTTP backend switch is `--server auto|python|axum`. The native and legacy observation switches, native dimensions, FPS and format are also explicit CLI options. Consult the launcher help for the wrapper switches available on each platform. Existing environment hooks still appear in diagnostics and historical ablation tooling. Owner preference is recorded in AgentBrain observation/constraint `50f6737d-8879-42d2-a6a6-c8de2b80b1ff`.

Use [config.py](../tools/config.py) for live schema and defaults. [launch.py](../tools/launch.py) assembles the initial configuration and overlays explicit options. For reproducibility record the resolved preset and seed, adapter/backend, build, genome or checkpoint identity, intervention configuration and sample ticks. Browser startup and bare engine defaults can differ.

The historical v0.44 Development startup preset used a 128² grid, 2,813 initial cells, capacity 6,250, H16, a shared frozen genome, and continuous single-world execution. The template seed and the manager’s startup seed are separate. Global randomization protects genome, geometry and architecture choices, and changes pending setup. Named setup import/export also carries rendering settings. Check the current schema and UI for version-specific defaults and compatibility transforms.

For browser acceptance, check the displayed version against manager metadata, start the Development preset, and exercise seed reroll, category/global randomization, and config import/export. Confirm pause, camera controls, picking and fullscreen. If contours disappear, compare CPU contours and capture the field probe and console errors. Record whether food/predation is enabled and whether export has a usable FFmpeg runtime. The [v0.40 validation record](VALIDATION.md) and [performance notes](PERFORMANCE.md) describe earlier builds.

Historical packaging matters when reproducing an old result. The v0.65 candidate migrated to wgpu/Naga 24 and separated the engine library from the CLI, with an optional Axum forwarding edge and one-time lock resolution. Its v0.64 rollback bundle restored overwritten files and listed v0.65 additions separately. V0.66 added vendor-aware probing, automatic NV12 after qualification and recovery by failure class. The baseline chat reports the v0.67 overlay depended on a complete v0.66 installation. Those packages used historical options, and the current entry points above define supported startup behavior.

## Diagnostics and retained paths

- [Diagnose-FLUTTER.cmd](../Diagnose-FLUTTER.cmd) and [diagnose_native_rendering.py](../tools/diagnose_native_rendering.py) capture display and camera evidence. [benchmark_live_video.py](../tools/benchmark_live_video.py) probes encoder/quality behavior. [benchmark_native.py](../tools/benchmark_native.py) covers native observation cost.
- `target/` is ignored and includes generated Cargo artifacts, diagnostic reports, and local benchmark output.
- `runs/` is ignored local experiment output. A retained codec benchmark snapshot was moved to `target/diagnostics/archive/live-video-benchmark-20261215.json`; new automated reports are written under `target/diagnostics/native-rendering/`.
- Archived research evidence and selected fixtures remain under `docs/`; [SOURCE-MAP.csv](SOURCE-MAP.csv) records provenance and disposition. Old experiment commands may describe retired workflows.
