# FLUTTER 0.40

GPU neural-particle artificial life, deterministic counterfactual experiments and evolutionary discovery. One Rust/wgpu simulator, Python manager and browser observatory. This is not the Flutter UI toolkit.

**Native test harness correction.** On the user’s v0.39 checkout the release build, 29 ordinary Rust tests and two targeted native feeding tests passed. Two native observation tests failed with an invalid queue. v0.39.1 isolates device requests by test case; the correction still requires a native rerun. Production code is unchanged. Existing Development remains the default; optional feeding is off. See `docs/NATIVE_TEST_HOTFIX_v0391.md`.

**v0.40:** consistent global environment randomization with genome protection, aligned help controls, and independent FLUTTER intensity with brighter defaults. Global draws may switch between regulated turnover and energy-dependent survival, with compatible feedback settings. New named setups preserve the intensity; older named setups use legacy intensity 1. See `docs/OBSERVATION_v040.md`.

## Start

On Windows, run `Start-FLUTTER.cmd` from the FLUTTER directory. The launcher checks prerequisites, builds the locked Rust project and runs setup tests. `-SetupOnly` checks setup without opening the observatory. Keep its terminal open. Rust, a supported hardware adapter and Python are required. No compiled binaries are included. FFmpeg with libx264 is optional for video export.

```powershell
.\Start-FLUTTER.cmd -SetupOnly
.\Start-FLUTTER.cmd
```

The local agent reported that `python` works on the current Windows checkout, while `py -3` fails because the Python launcher registry has no entries. Use `python` for the commands below, or the interpreter selected by the bootstrap.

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
cargo test --locked --release
cargo test --locked --release native_feeding -- --ignored --nocapture
cargo test --locked --release native_telemetry_matches_snapshot -- --ignored --nocapture
cargo test --locked --release native_food_projection_matches_state -- --ignored --nocapture
python tests/run_reference.py
python tests/repo_cleanup_checks.py
python tests/native_feeding.py --engine target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --adapter 0
python tools/study.py --feeding038 --seeds 42,43,101 --ticks 5000 --every 200
```

Native acceptance tests use the chosen GPU. Add `--baseline <previous-executable>` to the native feeding test to compare the disabled state against v0.37.1 using canonical checkpoint payloads. Old checkpoint headers are not interchangeable. Preserve their creating builds. See `docs/CONSOLIDATION_HANDOFF.md` for rule details and test scope.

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

## Git cleanup

The supplied peer ZIP does not contain the local FLUTTER checkout or Git index. The v0.38 consolidation used v0.37.1 as its baseline. This corrective release builds on v0.38. Preserve and merge any unique local edits before replacing files. Forty historical files have been archived separately, with hashes in `docs/cleanup_manifest.json`. Quantitative evidence, tests and reproducibility inputs remain. New ignore rules cover video, campaigns and build outputs. Do not ignore source or curated fixtures.

Run from the updated FLUTTER directory inside your existing repository:

```powershell
python tools/repo_cleanup.py
python tools/repo_cleanup.py --apply --backup "C:\Backups\flutter-cleanup-038.zip"
git diff --cached --name-status
```

Choose a new backup path outside the repository. Dry run is read-only. Apply archives only exact baseline matches, stages their deletions, and untracks eligible ignored files while leaving their local copies. Changed/staged files are skipped. The helper does not commit, push, switch branches, rebase or rewrite history. Review the index before a normal commit/push. A normal push removes the files from the current remote tree, not historical Git objects.

## Reference documentation

- `docs/CORRECTIVE_v039.md`: current corrective review and validation.
- `docs/CONSOLIDATION_HANDOFF.md`: v0.38 consolidation, peer comparison and implementation context.
- `docs/ARCHITECTURE_MAP_v028.md`: historical architecture map and provenance rationale.
- `docs/FIELD_VISIBILITY_v0371.md`, `docs/VIEWPORT_VIDEO_v037.md`: field diagnostics and exact-tick recording.
- `docs/METABOLISM_RESEARCH_v034.md`: compound metabolism feasibility lab; not live chemistry.
- `docs/evidence/`: preserved reproducibility configurations, source fixtures and measurements. Earlier release notes are historical, not statements about current behavior. Removed historical notes are in the separate historical archive.
