# FLUTTER 0.67

GPU neural-particle artificial life, deterministic counterfactual experiments and evolutionary discovery. A Rust/wgpu engine library and CLI, Python lifecycle/media manager and browser observatory. An optional Axum/Tokio HTTP edge stages the server migration. This is not the Flutter UI toolkit.

The authoritative application version is `application-version` in `Cargo.toml` under `[package.metadata.flutter]`. The manager reads that value for `/api/meta`; the browser renders it from the manager response. The Rust package version (`0.22.0`) is an independent internal package identity and is not the application release.

**v0.67** adds explicit HTTP selection, timed video streaming, diagnostics export, presentation scheduling during tick waits, camera overscan and experimental ordered GPU draws. Ordered draws remain off by default; visual and native performance acceptance is still open.

For an explicit Axum run use `Start-FLUTTER.cmd -Server Axum` or `sh Start-FLUTTER.sh --server axum`. The default is Python HTTP. Only Auto permits fallback on edge startup failure.

**v0.66:** Hardware-aware qualification, automatic NV12 staging, classified streaming recovery, deterministic public ports and browser fallback diagnostics. The v0.65 Rust/wgpu foundation has run on the Windows RTX 4070 SUPER; later native changes still require runtime validation.

**v0.64:** Native-host launch and provisioning, shared executable discovery, platform-specific FFmpeg capability qualification, and retirement of the manual video SDK probe.

**v0.63 (historical):** Dedicated browser decoder worker, WebGPU external-texture presentation with fallback, isolated experimental DX12/NVENC direct-surface probe. Live server remains staged.

**v0.62:** Experimental GPU NV12 staging, bounded image-buffer reuse and stale video-chain recovery.

**v0.61:** Rolling per-stage timing ranges, event-driven decoder admission, direct raw-frame retirement and immediate post-drain native publication.

**v0.60:** Persistent framed HTTP video transport with bounded GOP recovery and long-poll fallback, raw benchmark capture while hardware video is active, AV1 level-31 parsing, H.264-first automatic negotiation, high-resolution latency measurements.

**v0.59:** Detail-oriented hardware rate control, full-chroma JPEG reference mode, and baseline-versus-fidelity live codec benchmark.

**v0.58:** Realistic 720p60 encoder qualification, accurate failure categorization and initial render-adapter vendor preference.

**v0.57:** FFmpeg bootstrap and shared discovery, actual encoder qualification and fallback diagnostics, Renderer hardware details, and adapter-limit-based configuration warnings.

**v0.56:** Automatic live AV1/H.264 hardware-encoder negotiation with WebCodecs, bounded keyframe-aware transport, separate native-image transfer worker, and JPEG fallback. CPU readback/upload remain; codec quality and GPU acceleration must be qualified locally.

**v0.55:** Direct authoritative-cell GPU projection, presentation service during simulation rate-limit idle time, separate engine TPS and image FPS, transparent world bounds, and contextual analysis controls. No change to physics or stream codec.

**v0.54:** Identity / lineage contact / 60 FPS defaults, stable select synchronization, camera-only redraw path, cached reprojection, four-vertex GPU strips, row-batched periodic draws, dead-slot projection bypass, persistent frame uniform/output view, and presentation gap p95. No codec or simulation change.

**v0.53:** Exact per-frame camera metadata (FLN3), display-refresh camera reprojection, bounded nonblocking camera control, and refresh-aligned presentation. JPEG/RGBA remain diagnostic transport options pending hardware codec validation.

**v0.52:** Scale-capped inset cores and conforming halos, thinner adaptive optical detail, GPU render timestamps and overlapped bounded JPEG receive/decode. See `docs/NATIVE_OBSERVATION.md`.

**v0.51:** Voronoi-inset energy-scaled cores with rounded contact deformation and a screen-space padding rule, plus reusable JPEG input scratch storage. See `docs/NATIVE_OBSERVATION.md` and `docs/RENDER_STREAM_REVIEW_v051.md`.

**v0.50:** Screen-space optical LOD (contacts → exterior envelopes → points), bounded rim/fade width and compact per-world rendering diagnostics beneath telemetry. See `docs/NATIVE_OBSERVATION.md`.

**v0.49:** Fixed optical scale per run, capped native envelope radius, balanced environment randomization with opt-in broad exploration, and a configuration-based survivability/energy-support indicator. See `docs/NATIVE_OBSERVATION.md` for semantics and validation.

**v0.48:** Subpixel analytic mutual-contact rims, smoothly resolved coarse halos, and a full-width aspect-aware native viewport between anchored display controls and telemetry. See `docs/NATIVE_OBSERVATION.md` for scope and validation.

**v0.47:** GPU screen-space optical distance field with merged exterior rims, signed recurrent-state neural contrast, smooth two-part edge falloff and ID-only boundary rasterization. See `docs/NATIVE_OBSERVATION.md` for scope and verification.

**v0.46:** Continuous translucent edge fades, exposed lineage envelopes, independent full-height viewport and fullscreen, renderer settings tab, and bounded frame-production scheduling. See `docs/NATIVE_OBSERVATION.md` for the validation boundary.

**v0.45:** Native observation restores the FLUTTER glass-and-core visual language; peer soft microscopy is a separate live optical style. Native canvases initialize before analytical snapshots, and the renderer backend is selected for the next run. See `docs/NATIVE_OBSERVATION.md` for controls and the v0.45 patch validation boundary.

**v0.44:** cell clicks select the Voronoi region under the pointer, and the redundant Focus cell button is gone. The edge shading is antialiased with a restrained directional rim; selectable Soft glass, Lineage contact, Neural contrast and Color affinity rules tune neighboring-cell boundaries.

**v0.43:** display settings now use one titled sidebar group with aligned checkboxes and compact sliders. Cell-edge fade and opacity are adjustable, and help tooltips open on hover or stay pinned on click. Redundant zoom, group-focus and freeze-view controls were removed.

**v0.42:** restored full Voronoi cell regions at every zoom. Each edge carries a blend of its touching cell colors that fades to transparency halfway toward the vitality-sized core. Display settings moved beside the canvas. The v0.41 buffer reuse and startup fixes remain; v0.40 ecology and setup changes are documented in `docs/OBSERVATION_v040.md`.

## Start

Start the application using the native launcher. Normal startup provisions missing build prerequisites where supported and builds the locked release engine; subsequent starts reuse Cargo artifacts. No vendor video SDK, CUDA toolkit or GPU-driver installation is required or performed by FLUTTER.

Windows (x64, native MSVC build):

```powershell
.\Start-FLUTTER.cmd
.\Start-FLUTTER.cmd -SetupOnly
.\Start-FLUTTER.cmd -Validate
.\Start-FLUTTER.cmd -Rebuild
```

Linux/macOS (native host, including Apple Silicon):

```sh
sh Start-FLUTTER.sh
sh Start-FLUTTER.sh --setup-only
sh Start-FLUTTER.sh --validate
sh Start-FLUTTER.sh --rebuild
```

Linux provisioning uses supported system package managers (apt, dnf, pacman) and user-local rustup. macOS provisioning uses existing Homebrew when available and Apple's system Command Line Tools. The latter may require completing Apple's installer and restarting the launcher; FLUTTER does not install Homebrew or GPU drivers. Package manager failures for optional FFmpeg fall back to JPEG. Build prerequisites are mandatory for a source distribution. No binaries are included. Windows installs missing build prerequisites with WinGet, including standard MSVC Build Tools (not a video SDK).

Use `-NoProvision` (Windows) or `--no-provision` (POSIX) to prohibit prerequisite installation. Validation does not provision prerequisites. `-SetupOnly` / `--setup-only` builds without starting the manager. `-Rebuild` / `--rebuild` cleans only the application release package, preserving dependency artifacts. POSIX launcher also supports `--task study|discover|benchmark` followed by the task's CLI arguments. Keep the terminal open while running the manager.

The Cargo manifest and lockfile use the native host by default; launchers pass the native target explicitly. Windows x64 keeps its existing target output path. Research tools discover the host release executable or the direct Cargo output; set `FLUTTER_ENGINE` or pass `--engine` for custom paths. v0.65 targets wgpu 24.0.5, Naga 24.0.0 and Rust 2024. On the first launch Cargo resolves the archived Yannik lock seed for this workspace; subsequent builds are locked. The v0.65 baseline has passed initial Windows runtime validation; other hosts and v0.66 native changes remain unverified. `FLUTTER_FFMPEG` explicitly overrides FFmpeg discovery.

Live encoding automatically qualifies platform-appropriate NVENC, AMF, QSV, VAAPI and VideoToolbox encoders using an actual startup keyframe. JPEG remains available without FFmpeg. GPU render backend and encoder device are separate choices; no same-device or zero-copy guarantee. New platform backends need runtime validation.

### Automated native-rendering diagnosis

On Windows, run `Diagnose-FLUTTER.cmd` from the FLUTTER directory. It builds if needed, starts a fixed-seed local run, opens the system default browser in a temporary profile, and automatically captures pan, frame-gap, decode/presentation, GPU, browser-error and screenshot data across the default, overscan, decoder, presenter, JPEG and low-load RGBA paths. Firefox uses WebDriver BiDi; Chromium browsers use DevTools Protocol. It then pauses the simulation and saves same-tick automatic-video/RGBA canvas captures at matched settings. No manual URL switching is needed. The complete report and a ZIP are written under the ignored `target/diagnostics/native-rendering/` directory; share `native-render-diagnostic.zip`.

## Explore

- Development: one frozen shared genome, regulated turnover and coupled chemical ecology. Reroll seeds to explore phenotypic development. No imposed organism shapes.
- Energy selection: fixed genome with starvation and energy-funded division.
- Evolution: private genomes, nonzero mutation and energy-dependent survival.
- Food and predation (experimental): four frozen founding cohorts and energy selection. Enable food and predation independently under Metabolism & resources before Start. These two options require restart; they are not live field switches. Conservative quorum conversion (100%) is required.
- Sim changes live physical fields at tick boundaries for eligible single-world runs; View changes display only. View / Fields / Food displays mean pellet energy. Signals have independent overlays; if contours are missing, use View / Fields / Diagnostics / Use CPU contours or Export field probe. The previous hardware-specific failure has not been conclusively resolved.
- Focus canvas: 1/2/3 select 30/60/120 TPS; 4 maximum; Space pause/resume. Click a discovery result to pause and focus. Hover highlights.
- Population, energy reservoirs, feeding events and lifecycle history use lightweight telemetry. Detailed analysis is on demand by default. No continuous persistent recording unless requested. Runtime control files are temporary, not a fully disk-free implementation.
- Video export renders exact ticks using a separate engine, ordered bounded stream, browser renderer, 2x supersampling and BT.709 H.264. Keep the rendering tab open. GPU contention can slow the live run. Edited live-physics runs and certain analytical overlays are not supported.

Category Randomize samples ordinary settings within the selected category, including inheritance and mutation in Population & inheritance. Global Randomize preserves genomes, inheritance, seeds, geometry and architecture while drawing all eligible non-genome fields, including the lifecycle regime. Stored settings can vary even when their mechanism is inactive; advanced and incompatible settings are excluded. Undo restores the previous configuration.

## Validate and measure

```powershell
.\Start-FLUTTER.cmd -Validate
```

Validation uses the native host target and runs native GPU tests one at a time. Older research commands and benchmark results are historical; see the linked evidence and methodology in `docs/PERFORMANCE.md` and `docs/BASELINE_BENCHMARKS.md`.

Export a benchmark configuration in Performance. Stop other runs before native benchmarking. Example:

```powershell
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -Ticks 2000 -Every 200 -Repeat 3
python tools/kernel_campaign.py --config benchmark-setup.json --variants stripe-fast,genome-tile32,propose-wg32 --ticks 2000 --every 200 --repeat 3
```

Kernel candidates are isolated, not automatically selected. Feeding is rejected in generated candidate executables until their layouts and schedule have been qualified. Historical stripe-fast speedups are not new measurements.

## Architecture

| Path | Role |
|---|---|
| `src/engine.rs`, `sim.wgsl`, `ecology.wgsl` | Canonical ordered GPU simulation and existing ecological rules |
| `src/feeding.rs`, `feeding.wgsl` | Optional local trophic system, no allocation when both flags are off |
| `src/checkpoint.rs` | Strict state and provenance validation |
| `src/telemetry.*`, `analysis_wire.rs`, `field_view.*`, `video_feed.rs` | Independent observation and recording |
| `tools/config.py`, `environments.py`, `launch.py` | Schema, curated presets, lifecycle/media manager |
| `crates/observatory-server` | Optional Axum/Tokio HTTP edge; static delivery and streaming API forwarding |
| `tools/benchmark.py`, `kernel_*`, `study.py`, `discover.py` | Experiments and measurements |
| `web/` | Canvas, field overlays, settings, diagnostics and video renderer |

## Repository maintenance

`.gitignore` scopes generated Rust output, simulation runs, benchmark campaigns, profiles, videos, exports, Python caches, browser dependencies and machine-specific settings. It does not ignore source, lockfiles, curated configs or deterministic fixtures. Build output and automated diagnostic reports stay under ignored `target/`.

## Current documentation

Start with the [FLUTTER docs map](docs/README.md) for architecture, startup and configuration, rendering and stream diagnosis, simulation, project history, and the source disposition map.

### Streaming and server diagnostics

NV12 staging is selected automatically when the selected hardware encoder passes its NV12 startup probe. The engine retains its RGBA fallback if conversion is unsupported. The automated native-rendering diagnosis captures the JPEG, video, and low-load RGBA paths at matched settings without manual URL changes.

The default public port is 8000; a conflict is now reported rather than silently choosing another port. Use `Start-FLUTTER.cmd -Port 0` or `sh Start-FLUTTER.sh --port 0` for an intentionally ephemeral port. Select the experimental Axum edge with `Start-FLUTTER.cmd -Server Axum` or `sh Start-FLUTTER.sh --server axum`; Python still owns lifecycle and encoding. Renderer capability checks report stage-specific streaming, decoder-worker and WebGPU failure reasons. No SDK installation is required.
