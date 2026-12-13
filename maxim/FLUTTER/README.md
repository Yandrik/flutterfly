# FLUTTER 0.32 — Live Observatory

Strange Attractors / Flutterfly: GPU neural particle-field artificial life, genome discovery and deterministic counterfactual experiments. This is the existing FLUTTER Rust/wgpu simulator, not the Flutter UI toolkit.

**Status: source integration candidate, not a native-GPU-validated release.** The previous 0.21 dual-runtime implementation is retired from the application. There is one manager, one executable, one settings schema, one simulation kernel and one checkpoint/search workflow. The peer implementation is not launched. Historical GPU measurements apply to previous builds only.

## New in 0.32 — Live Observatory

Ordinary live runs now send a small, independent totals packet about once per second; population, cumulative births/deaths/arrivals and energy pools update even when detailed snapshots are on demand. No additional persistent logging by default. **Overview** has energy-pool and individual reservoir graphs, and explicit CSV export. **Discover** on each canvas lists observed energy-rich/persistent holders, fast movers and dense groups; it does not invent predators or organisms. Category randomization samples each eligible active field, with protected/inactive/experimental reasons visible. Global randomization still excludes genome settings and seeds. Fresh launches use an entropy-selected world seed; **Reroll & start** changes the seed(s) and starts with all other settings unchanged. The established shared-genome Development configuration remains the baseline; **Allow evolution** now ensures nonzero mutation. See [implementation, peer feeding audit and native acceptance gates](docs/OBSERVATORY_v032.md).

Native Rust/GPU validation pending. Simulation WGSL and configuration presets unchanged. Preserve older builds for their checkpoint fingerprints.

## New in 0.31 — Ecological & Architectural Consolidation (historical)

**Native compilation and hardware validation pending.** Development retains its previous intended rules; the new **Coupled ecology · experimental** preset activates five independently ablatable mechanisms: quorum nutrient conversion, corpse chemistry, bilateral sensing, adaptive nutrient supply and PI population regulation. No additional recurrent neurons or forced cohesion. The peer equations are adapted to the FLUTTER integer field model, not an exact peer port. 140% peak conversion intentionally permits energy amplification; 100% is the conservative control. Corpse chemistry replaces the otherwise unused donation plane and is separately accounted from energy.

Fine/medium/coarse periodic lookup now avoids negative signed remainder, and disabled resource sources bypass Gaussian and patch calculations. **Lineages & clusters → Arena seam diagnostic** measures occupancy and external energy contrasts on the last committed sample; it does not prove a seam defect. New ignored native tests exercise translated diffusion and cubic sensing (`cargo test --locked --release native_periodic_seam -- --ignored --nocapture`) and the opt-in GPU map (`cargo test --locked --release native_evaluation_map -- --ignored --nocapture`). Explicit native CLI `--evaluation-map FILE` saves a read-only 256² `FLE1` map of world A at the final tick, with no default allocation or output. The isolated `clone-pool` candidate deduplicates immutable private founding cohorts only under strict guards; general copy-on-write and native rendering remain future work. All new GPU speed claims require native measurements. See [consolidation details, exact ablations, and acceptance commands](docs/CONSOLIDATION_v031.md).

## New in 0.30 — Pure Exploration & Iteration (historical)

Built on the local agent's native-tested performance handoff. Default single-world exploration now streams live visuals but requests detailed analysis only at initial/pause/final or when **Sample details** is pressed. No persistent run logs, diagnostics, snapshots, bank export or checkpoint unless explicitly requested. The temporary control workspace and startup validation still use files; it is not literally disk-free. Choose Auto or another interval in Performance before Start to restore periodic detail. Matched experiments and explicit scientific workloads keep their existing sample contracts. Enable **Save diagnostics** or **GPU profiling** before starting if you want a native performance report. Recording and checkpoint saving remain separate opt-ins. The current snapshot is still exportable on demand while the run is held in memory.

Optimized CPU interpolation and stable-ID mapping, bounded latest-only live fetch, and new isolated `stripe-copy4/8/16/32` GPU experiments based on `stripe-fast`. Prior native `stripe-fast` gain: +24.61% headless / +30.63% packed, on the agent's matched G256 workload. New candidate gains and the Rust host changes require native validation. No default GPU kernel promotion. Keep older builds for their exact checkpoints. See [policy, CPU measurements, native commands and evidence](docs/PURE_EXPLORATION_v030.md).

## New in 0.29 — Binary Observation (historical)

The normal detailed observation stream uses **FLA1**, a little-endian binary protocol with a small JSON metadata header, 220-byte cell records and sixteen contiguous 32-bit field planes. The manager forwards bytes directly; the browser reads field and neural arrays as typed views. Configuration files, explicit JSON report exports, offline snapshots and the FLV3 live stream retain their previous formats. No simulation WGSL or configuration defaults changed. Per-world canvas fullscreen uses the full viewport with an aspect-preserving crop, and the Performance tab has more compact labels, collapsible estimates and benchmark commands. Native compilation and actual GPU speed remain pending. See [protocol, measurements and validation](docs/BINARY_OBSERVATION_v029.md).

## New in 0.28 — Performance Laboratory (historical)

Production Rust/WGSL/Cargo source is byte-identical to 0.27. New isolated FP32 tiled private-genome (32/64 lanes), proposal workgroup (32/128), and identity-unroll experiments; shared sequential Cargo cache and automatic exact smoke screen + matched benchmark campaign. Native compile/equivalence/performance pending. See [audit and instructions](docs/ITERATION_v028.md) and [architecture map](docs/ARCHITECTURE_MAP_v028.md).

```powershell
.\Start-FLUTTER.cmd -SetupOnly
py -3 tools/kernel_campaign.py --config "benchmark-setup.json" --variants genome-tile32,stencil,propose-wg32 --ticks 2000 --every 200 --repeat 3
```

Export the exact benchmark setup from Performance first. Stop other runs. Results in `campaigns/`; no candidates auto-promoted. Source-only package, no new measured native speedup.

## New in 0.27 — Responsive Observation (historical)

Targeted by a real RTX 4050 Laptop report: 166.47 ticks/s, 357 ms median legacy live retirement latency, 5.72 published samples/s, and 537 MB of detailed JSON in 44.79 s. Interactive queue drains now default to four ticks (headless remains 32), completed live frames retire promptly, mapped readback is packed directly, and busy ordinary live samples may be skipped without skipping simulation ticks. Detailed analysis defaults to a 2 s minimum for single-world nonrecording runs and 0.75 s for matched runs; the Performance tab has a cadence selector and explicit detail refresh. Recording keeps its exact tick cadence. Browser CPU diagnostics and configurable native 32-tick profile windows can be exported. The HDR instance partition has a verified CPU-only no-ring fast path. Two additional GPU kernel candidates (`state-cache`, `neural-hot`) are isolated and **not activated**. See [0.27 evidence and native acceptance gates](docs/RESPONSIVE_OBSERVATION_v027.md).

**Native compilation and exact replay are pending.** Simulation WGSL, initialization, numerical physics, config schema and presets are unchanged. Rust observation host changes alter the strict checkpoint fingerprint: retain 0.26 for its checkpoints and search archives. No native speedup is claimed.

## New in 0.26 — Architecture & Performance (historical)

The production Rust and WGSL sources, Cargo files, ecology and presets are byte-identical to 0.25. This release adds a Performance tab (allocation estimate, native final-run report, optional per-pass GPU timestamps, benchmark configuration export and summary import), an exact SoA/CSR observational neighborhood index, a corrected native benchmark runner, and five isolated GPU kernel-lab candidates. Candidate kernels are not used automatically. See [performance engineering and validation](docs/PERFORMANCE_v026.md).

**Quick native benchmark** (stop all active GPU runs first):

```powershell
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -Ticks 2000 -Every 200 -Repeat 3
```

This runs the Development configuration at one world with headless, packed-stream, full-layout and separate GPU-profile arms; it records raw measurements, sampled state/lifecycle equality, and final genome equality. Use `-BenchmarkConfig "benchmark-setup.json"` for an exported setup and `-BenchmarkCheckpointCheck` to additionally test raw canonical checkpoint payloads and continuation. Import `benchmarks/<run>/summary.json` in Performance. GPU results are generated on your hardware, not included as purported new measurements.

## New in 0.25 — Exploration

Fresh random environmental profiles and bounded active values; no shuffle-seed UI. Global randomization preserves the genome category, custom cohort ratios, inheritance, controller architecture, simulation seeds, and world size. Separate world/genome randomization remains explicit. Undo and named export/import preserve actual resolved settings. Identity diagnostics use all 16 canonical lanes in Lineages & clusters and the cell inspector. The fluorescence identity color path uses allocation-free scalar RGB arithmetic with exact output equality. The native engine is unchanged from the working 0.24.1 hotfix. See [source comparison, tests and remaining gaps](docs/EXPLORATION_v025.md).

## Startup hotfix (0.24.1)

Corrects the stale compact-cell shader assertion that aborted Windows startup in 0.24. The Rust test now also covers developmental compact layouts. No production simulation, renderer, configuration or launcher logic was changed. Portable tests passed; the native Cargo suite must still be rerun. The checkpoint fingerprint includes the full Rust source, so checkpoints from a differently fingerprinted build may be rejected even though production logic is identical.

## Start on Windows

Extract the entire `FLUTTER` folder. Run `Start-FLUTTER.cmd` (or `./Start-FLUTTER.cmd` in PowerShell). The launcher builds the locked Rust project and runs setup checks. Keep its terminal open. To run setup separately:

```powershell
.\Start-FLUTTER.cmd -SetupOnly
.\Start-FLUTTER.cmd
```

A supported hardware Vulkan/DX12 adapter and Rust toolchain are required. No compiled executable is supplied. Stop other GPU runs before benchmarking. No prior checkpoint should be overwritten. Production v0.30 changes the Rust host fingerprint; candidate binaries also have distinct shader fingerprints and cannot load each other’s checkpoints. Retain the original builds for replay. Universe search continuation additionally checks the manager source hash.

## New in 0.24 — Development

- Default Development: one frozen shared genome, H16, 128², 2,813 founders, 6,250 slots, target 3,750. This scales the current peer `search_default()` populations by area, not the old clonal preset. No adhesion, explicit shape templates, passive attraction or external fitness.
- Persistent 16-component identity, private recurrent state, genome-conditioned gain/bias, per-neuron leak and independent secretion/contour motors in the existing simulator.
- Optional developmental lifecycle: nutrient-limited demand, contact inhibition, regulated zero-energy division, bounded vacant-slot probing, partial lysis, crowding threshold. Not identical to the peer solver.
- Observe one world by default; A/B/C only when preparing counterfactuals. Save a mature checkpoint and fork it, or schedule a perturbation for tick 5,000.
- Fluorescence / Cellular identity default for the new controller; founder and recurrent-state coloring remain available. Named setup imports retain appearance.
- Compact extended cell state and reusable browser interpolation; FLV3 adds signed normalized identity data. This changes checkpoints/bank formats. Historical builds must be retained for their checkpoints.

Read [Development source audit and validation](docs/DEVELOPMENT_v024.md). Native GPU and Rust/WGSL compilation are not verified here.

## Seed controls

Edit **World seed** directly in the main command bar; Randomize changes only that seed. The effective founding genome and placement seeds are shown beside it. Blank overrides inherit the world seed. Randomize environment draws fresh browser entropy for profile choices and bounded active numeric values. It preserves genome allocation, inheritance, controller architecture, world geometry and simulation seeds. Randomize world and the genome category are explicit separate actions. Export the resolved named setup to reproduce it. Choose a template first, then edit seeds, then start a fresh run. The new engine uses these independent streams. See [seed semantics and developmental diagnosis](docs/SEED_AND_DEVELOPMENT_DIAGNOSIS.md).

## One ecology, six starting templates

| Template | What changes |
|---|---|
| Development | Default; one frozen bank and regulated development |
| Four cohorts | Four frozen banks, same ecology |
| Evolution | Independent heritable genomes, energy-limited reproduction |
| Resource islands | Shared developmental ecology with moving patches |
| Delayed intervention | Matched worlds; perturb at tick 5,000 |
| Quick validation | Small finite matched no-op control |

All populate the same FLUTTER schema. Templates are editable initial configurations, not engine selectors. Earlier experimental settings are available behind the archive toggle. Turnover is a declared feedback intervention, not spontaneous population regulation. No organism templates, adhesion, shape targets or external morphology reward are added.

Use the existing run controls, A/B/C forks, checkpoint tools, Universe search, genome bank interventions and morphology inspection. Renderer selection is independent of physics. Identity coloring and Fluorescence are selected for the new default; founder and neural activity are independently selectable. Change gain, smoothing, exposure, bloom, seams and optical size independently. Native peer shader parity is not claimed.

## Validate before interpreting biology

```powershell
python tests/run_reference.py
cargo test --locked --release
.\Start-FLUTTER.cmd -Task Study -Study Development -Seeds 42,43,101,202 -Ticks 30000 -Every 200 -Grid 128 -Initial 2813 -Capacity 6250
```

The study produces six matched configurations per seed and records raw metrics. It is an experiment protocol, not a completed result. See [Consolidation and source comparison](docs/UNIFIED_CONSOLIDATION.md) for what was ported, differences, acceptance gates, and limitations; [evidence](docs/evidence/v022/) for the actual test logs and planned run inputs. Old docs and archive results are historical, not evidence for the 0.24 source candidate.
