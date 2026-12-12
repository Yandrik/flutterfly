# FLUTTER 0.16 — Diverse Discovery

Strange Attractors · experimental artificial life / Butterfly Effect

## Start

Extract the whole ZIP into a new folder. Double-click **Start-FLUTTER.cmd** (or run `./Start-FLUTTER.cmd` in PowerShell). The launcher reuses installed dependencies, installs missing ones with WinGet and installer prompts, runs portable reference tests and native Rust/Naga tests, builds the engine and opens the local observatory. Keep the terminal open. Ctrl+C shuts down the manager and its active jobs. Vendor GPU drivers are not installed automatically.

The only public Windows entry point is `Start-FLUTTER.cmd`. The other CMD files in older releases were convenience wrappers, not services or dependencies. They have been removed; the tools remain available through `-Task` or the Python CLI. Do not copy older files over this release.

## First experiment

1. Choose **Quick validation** and Start. Confirm A/C and the final genome check match.
2. Choose **Morphology lab** and Start. The default runs continuously until Stop (a finite integer safety horizon still applies). Pause stops actual simulation execution; Freeze view only freezes the display.
3. Use Biological points, Raw points or Biological points + seams. Open Appearance for halo, optical radius, seam tint and redraw cap. Use World bounds to expose the periodic wrap seam. Scroll or use the logarithmic slider (0.5–4096×). Click a cell then Focus cell to enter a three-field-unit microscope view; Follow cell centers it at analysis snapshots. Appearance includes a finite optical radius, independently adjustable core and halo, and optional retained-neighbor links.
4. Compare **Structural fields (v0.13)** using the same seed. Use World & run settings to resize to 128² or 192² with matched initial density, automatically area-scaled hotspot count (when enabled) and approximately area-scaled immigration. Keep eight neurons for the first larger run; check adapter storage limits. Scaling is still not exact ecological equivalence.
5. Open Universe to discover candidates from the current settings. Wide exploration starts from the template and explores different ecological regimes before refining candidates. Use varied simulation seeds for discovery or a fixed seed for comparison. Select a candidate to load its configuration and start a new seeded run. This does not restore a checkpoint.

The main options are Morphology lab, its v0.13 comparison and Quick validation; clonal founders are also available as an experiment. Historical configurations are under Archived presets. Save config exports editable settings; the diagnostics tab downloads the active run report. UI settings apply to a new run, except live display/speed controls.

## World setup and Universe

World-size, capacity-density, founding fraction, duration, analysis cadence and seed dropdowns supplement the editable exact fields. Capacity = world area × selected slot density, limited to 32,768 slots and actual adapter binding limits. At 256², 0.5 gives 32,768 slots; a 50% founding fraction gives 16,384 initial cells. Higher requested densities are visibly clamped; the displayed effective density is authoritative. The Seed randomizer affects only the next run. Founder coloring is the default across worlds and candidate previews.

Universe defaults to wide exploration with varied simulation seeds. Its independent search seed controls configuration proposals. Fixed simulation seed is available for comparisons; identical outcomes remain possible. The archive compares 12 normalized outcome features and rejects/replaces similar outcomes (RMS distance below 0.055, an experimental threshold). Recent attempts exposes rejected and failed trials. All attempts appear in results.csv/json and atlas.html; those aggregate files are authoritative for final dispositions (individual result.json may predate retirement). The archive does not reward cell fitness. The preview is a final founder-colored sample, not a motion embedding. Use 24–48 trials for an initial search and longer runs or multi-seed repeats for validation.

## One launcher, four tasks

Run batch tasks from the extracted root **after stopping/closing any active observatory on the same GPU(s)**.

```powershell
.\Start-FLUTTER.cmd
.\Start-FLUTTER.cmd -Task Study -Seeds '42,43,101' -Ticks 30000 -Every 200
.\Start-FLUTTER.cmd -Task Discover -Trials 24 -Ticks 30000 -Every 250
.\Start-FLUTTER.cmd -Task Benchmark -HiddenSize 16 -Ticks 4000 -Repeat 2
```

Study defaults to `-Study Structural`: six matched arms: main, legacy transport, no direct alignment, Cartesian motor, non-decaying energy, and clonal founders. Historical studies: `-Study Polar`, `Peer`, `Cohesion`, `Extended`, `Basic`. All study/discovery/benchmark runs require positive finite `-Ticks`. Batch tasks also accept explicit `-Grid`, `-Initial`, `-Capacity`; discover/benchmark accept `-Seed`, study accepts `-Seeds`. For a larger trial, add `-Grid 128 -Initial 6144 -Capacity 12288`. For multi-GPU study/discovery use `-Adapters '0,1,2'` after checking adapter enumeration. Adapter indices can alias physical GPUs on some systems; verify the hardware selection. Benchmark uses the first specified adapter. Observatory accepts three indices; automatic selection uses one hardware adapter for A/B/C.

Use `-SetupOnly` to install/build without launching. `-NoBrowser` leaves the manager running without opening the page. `-AutoStart` starts the initial configuration. Existing launch overrides are retained (e.g. `-Grid 32 -Initial 128 -Capacity 512 -Ticks 200`). Discovery also accepts `-SearchSeed 701 -SeedPolicy vary -Exploration wide` (or `fixed`, `focused`). Additional research flags are documented by `python tools/study.py --help`, `python tools/discover.py --help`, and `python tools/benchmark.py --help` after setup.

## Recording and live transport

Interactive runs use bounded in-memory live and analysis frames by default; recurring frame-file writes are disabled. Enable **Record analytical snapshots** in World & run settings before starting a run, or launch with `-RecordSnapshots`. This saves the latest analytical frame and sampled statistics, not a video, full history of frame files, or a restorable checkpoint. Configuration and small diagnostic/lifecycle files remain on disk. Download the active report before restarting or closing the manager when recording is off. Study/discovery jobs retain sampled summaries and the final analytical frame. Benchmarks use exact tick cadence and compare memory/file transport, submission strategies and grouped versus individual live readbacks.

Use **Motion coherence** or **Tracked groups** under Cell color to highlight local velocity agreement or observed spatial components, respectively. Both use the latest analysis sample. Neither affects simulation behavior or indicates physical adhesion. Soft overview reduces the visual sharpness of small cores; disable it in Appearance for the prior point style.

## Where results go

- `runs/`: observatory configs, logs, optional latest analytical snapshots, and Universe searches under `runs/universe/`.
- `studies/`: matched studies and `study-report.zip`.
- `discovery/`: standalone search archives (`atlas.html`).
- `benchmarks/`: throughput comparisons (`results.csv`, `summary.json`).

These directories are created when needed and are ignored by Git. Older runs are preserved. Recording-enabled continuous runs overwrite the latest analytical frame, but logs grow; stop and archive long experiments periodically. No durable GPU-state checkpoint/resume yet. The viewer is served by the loopback manager; opening index.html directly is not supported.

## Source layout

```text
Start-FLUTTER.cmd       one public Windows launcher
Cargo.toml             Rust/wgpu dependencies
src/                   native engine and WGSL kernels
web/                   HTML, CSS, app, optics, morphology modules
tools/                 bootstrap, configuration, manager and research CLIs
tests/                 reference checks, native tests (in Rust), optional browser checks
docs/                  current engine contract, validation, roadmap and historical research
```

## Manual setup / other OS

Use a supported native Rust toolchain, Python 3.9+ and hardware Vulkan/DX12/Metal where supported by the current wgpu version. Run `python tests/run_reference.py`, `cargo test --release`, `cargo build --release`, then `python tools/launch.py --engine target/release/flutter-wgpu` (use `.exe` on Windows and the actual target directory). This is a manual path, not a tested Linux deployment. On Windows, use the launcher for MSVC/Windows SDK and Rust setup. If an installation needs a restart, complete it then rerun. If validation fails, keep the console output; the script will not silently skip a failed check.

See [engine contract](docs/ENGINE.md), [validation status](docs/VALIDATION.md), and [roadmap](docs/ROADMAP.md). No physical membrane generation or functional multicellularity is claimed. Voronoi seams are visual only.

For the shared Flutterfly repository audit, see [local agent handoff](docs/LOCAL_AGENT_HANDOFF.md).
