# FLUTTER 0.40

GPU neural-particle artificial life, deterministic counterfactual experiments and evolutionary discovery. One Rust/wgpu simulator, Python manager and browser observatory. This is not the Flutter UI toolkit.

The authoritative application version is `application-version` in `Cargo.toml` under `[package.metadata.flutter]`. The manager reads that value for `/api/meta`; the browser renders it from the manager response. The Rust package version (`0.22.0`) is an independent internal package identity and is not the application release.

**v0.40:** consistent global environment randomization with genome protection, aligned help controls, and independent FLUTTER intensity with brighter defaults. Global draws may switch between regulated turnover and energy-dependent survival, with compatible feedback settings. New named setups preserve the intensity; older named setups use legacy intensity 1. See `docs/OBSERVATION_v040.md`.

## Start

On Windows, run `Start-FLUTTER.cmd` from the FLUTTER directory. Normal startup checks installed prerequisites, asks Cargo to build the locked release target (Cargo reuses fresh outputs), then starts the local manager. It does not run regression tests or install/update tools. Keep its terminal open. Rust, a supported hardware adapter and Python are required. No compiled binaries are included. FFmpeg with libx264 is optional for video export.

```powershell
.\Start-FLUTTER.cmd -SetupOnly
.\Start-FLUTTER.cmd
.\Start-FLUTTER.cmd -Validate
.\Start-FLUTTER.cmd -Rebuild
```

`-SetupOnly` installs only missing prerequisites and builds the release engine. `-Validate` runs the portable reference suite, ordinary Rust tests and serialized native GPU tests. `-Rebuild` explicitly rebuilds the FLUTTER package while preserving dependency artifacts. No mode updates Rust or Cargo dependencies automatically. The configured Rust target is `x86_64-pc-windows-msvc`; `.cargo/config.toml` also gives direct Cargo commands the same target and `target` cache directory. Use an explicit `cargo clean` only when intentionally clearing build caches.

The launcher selects an installed Python 3.9+ interpreter. The examples below use `python` from your active environment.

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
python tests/repo_cleanup_checks.py
```

The validation command uses the configured MSVC target and runs native tests one at a time on the selected GPU. Older research commands and benchmark results are historical; see the linked evidence and methodology in `docs/PERFORMANCE.md` and `docs/BASELINE_BENCHMARKS.md`.

Export a benchmark configuration in Performance. Stop other runs before native benchmarking. Example:

```powershell
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -Ticks 2000 -Every 200 -Repeat 3
python tools/kernel_campaign.py --config benchmark-setup.json --variants stripe-fast,genome-tile32,propose-wg32 --ticks 2000 --every 200 --repeat 3
```

Kernel candidates are isolated, not automatically selected. Feeding is rejected in generated candidate executables until their layouts and schedule have been qualified. Historical stripe-fast speedups are not new measurements.

## Architecture

| Path | Role |
|---|---|
| `src/main.rs`, `sim.wgsl`, `ecology.wgsl` | Canonical ordered GPU simulation and existing ecological rules |
| `src/feeding.rs`, `feeding.wgsl` | Optional local trophic system, no allocation when both flags are off |
| `src/checkpoint.rs` | Strict state and provenance validation |
| `src/telemetry.*`, `analysis_wire.rs`, `field_view.*`, `video_feed.rs` | Independent observation and recording |
| `tools/config.py`, `environments.py`, `launch.py` | Schema, curated presets, HTTP manager |
| `tools/benchmark.py`, `kernel_*`, `study.py`, `discover.py` | Experiments and measurements |
| `web/` | Canvas, field overlays, settings, diagnostics and video renderer |
| `reference/`, `tools/peer_probe/` | Offline reference validation, not alternate user-facing runtimes |

## Repository maintenance

`.gitignore` scopes generated Rust output, simulation runs, benchmark campaigns, profiles, videos, exports, Python caches, browser dependencies and machine-specific settings. It does not ignore source, lockfiles, curated configs or deterministic fixtures. `tools/repo_cleanup.py` is a dry-run-first, manifest-driven helper; its manifest is now an empty v0.40 baseline. Review the dry run before using a newly prepared manifest. It does not clean build caches. Never apply an old cleanup manifest blindly.

## Current documentation

- `docs/ENGINE.md`: current architecture and simulation data flow.
- `docs/CONFIGURATION.md`: schema, defaults, presets and import/export behavior.
- `docs/PERFORMANCE.md`: performance paths and measurement caveats.
- `docs/DEVELOPMENT.md`: launch modes, build caching and development workflow.
- `docs/VALIDATION.md`: this checkout’s validation results and exact commands.
- `docs/KNOWN_ISSUES.md`: current limitations and manual UI smoke checklist.
- `docs/OBSERVATION_v040.md`: v0.40 feature behavior and release evidence.
- `docs/evidence/`: preserved research, reproducibility inputs and historical measurements. Research and peer-comparison documents remain available; old operational handoffs are archived outside the active source tree.
