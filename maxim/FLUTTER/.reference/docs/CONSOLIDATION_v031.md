# FLUTTER v0.31 — Ecological & Architectural Consolidation

Source baseline: the supplied v0.30 Pure Exploration ZIP, with its local-agent evidence. Peer reference: supplied `flutterfly(2).zip`, both `yannik/` and `yannik_singlecell/`. Neither peer tree is modified or launched. No original `sources/` tree was available. No claim of peer or Fraser runtime equivalence.

## Changes and scientific separation

Development keeps the v0.30 configuration and intended biology. All five new switches are off by default. The shared periodic-index correction and source bypass apply to every configuration; the compiled shader has changed, so baseline native replay must be tested rather than asserted. The new Coupled ecology preset enables all five, retains H16 and the same cell/field ABI and target density, and explicitly uses eta=140%. All five switches can be ablated individually. No adhesion, direct neighbor force, target shape, prescribed cooperation or hidden fitness objective has been added. Pure exploration observation and persistence policies are unchanged.

| Mechanism | Implementation | Peer basis / deviation |
|---|---|---|
| Periodic coordinates | `periodic_coord` in sim.wgsl uses unsigned magnitude/remainder; fine and native levels share it. | Existing MEDIUM_FLOW.md records a historical driver issue at width 12. This is preventive, not proof of the screenshot's cause. |
| Quorum conversion | `ecology.wgsl` samples channels 2,3,4; vector normalization with Km .30; fixed equal affinity in regulated turnover, bounded evolved affinity otherwise; tanh gain 2.8, bias .08, corpse toxicity .30. Applied to actually granted integer nutrients. | `yannik/crates/sim-core/shaders/cell_sense_rnn.wgsl:737–760`; peer defaults in config.rs. Native FLUTTER sampling, clipping and integer truncation differ. 100% caps conversion at consumption; 140% allows model-level energy amplification. Toxic loss is bounded by stored energy. |
| Corpse memory | Each of three death paths deposits 1843 units via the existing integer partition; v[15] diffusion divisor 16, ceil decay /33, cap 8192. | Peer lysis .45, corpse toxicity .30. FLUTTER reuses reserve lane and accumulator, requires donation=0. No extra VRAM plane. Corpse mass is not nutrient energy; `reserve_kind` and `corpse_units` are explicit metadata. The FLA1 plane retains its historical `reserve` name. |
| Bilateral | Gradient magnitude and axial projection replace axial/perpendicular input pair; speed magnitude and axial projection replace signed velocity inputs. | Peer bilateral encoding. FLUTTER retains its original neural width, contour steering, movement, grid and RNG. No exact global reflection/rotation invariance promised. |
| Thermostat | Post-lifecycle exact live count; EMA .06; scale pow(goal/ema,1.8) clamped .02..10. Applied to combined integer ambient/source injection, rounded. | `field_resolve.wgsl:263–271`; peer scales floating-point source rates separately. |
| PI homeostasis | Post-lifecycle count, Kp .40, Ki .05, inverse turnover, bounded integral, anti-windup and mu limits, used next tick. | `lifecycle_scan.wgsl:205–221`. Reuses FLUTTER's existing birth/death score, not peer slot allocation. |
| Disabled sources | Skip both static patch hash and Gaussian source loop if supply=0; skip static patch calculation in moving source mode. | Exact intended output for finite valid configs; no native speed or replay result yet. |

Adaptive controller state is stored as Q16 in first medium texel lanes 0 (EMA ratio), 4 (integral), 5 (bias), 15 (supply scale), otherwise unused at medium resolution. The medium accumulator reserve_used counts post-lifecycle living slots. Thermostat pow is evaluated once per tick, not once per texel. The controller state is included in the existing committed field/checkpoint bytes, with no changed Params uniform, cell record or field stride. New checkpoint fingerprints intentionally differ; retain v0.30 for older saves. Controller saturation and initial Q16 rounding are experimental model decisions, not peer-equivalent arithmetic. Added Naga validation tests for H8/16/32 and two genome shard layouts.

## Boundary investigation

The supplied screenshot repeated at roughly 532–533 px along both axes in the previous direct image analysis. It is not sufficient to diagnose cell aggregation. The viewer diagnostic computes edge-band occupancy / uniform expectation, plus mean absolute energy difference across seam vs interior adjacent pairs, separately per axis. The result uses the last committed sample and shows its tick. A single high ratio can occur by chance. Compare multiple seeds and same-size translated structures; static resource forcing can produce real gradients.

The ignored `native_periodic_seam` Rust test uses actual native diffusion at G24, G96 and G128; translated fine/medium/long field arrays are compared at exact corresponding texels. It also compares the first cell's canonical neural proposal bytes excluding translated x/y. It uses no source or feedback and exact quarter-texel coordinates, not arbitrary trajectory invariance. Run on the relevant Vulkan adapter (set `FLUTTER_TEST_ADAPTER` to index from --list-adapters). Test not run here. In an observed run, pause/sample, open Lineages & clusters → Arena seam diagnostic, enable World bounds and compare raw density, external energy and raw points. Keep the report tick, seed, setup and screenshot.

## Performance foundations

`clone-pool` is a new isolated candidate, not auto-selected. It applies only to controller_mode=0 grouped private cohorts with effective neural mutation=0, trait mutation=0, no immigration, no weight intervention, no legacy founder initialization. Otherwise it falls back to the original physical layout. It uses inherited founder IDs as references, retains a zero row for never-used slots, validates every canonical historical row and reconstructs partial logical byte ranges for checkpoint/hash reads. It rejects nonfinite weights, zero/out-of-range trait values and inconsistent rows instead of approximating. This is immutable deduplication, not general COW. Reconstructed host storage, initial full host allocation, and canonical checkpoint size remain large. At H16 with 4 groups, 25,000 private slots, theoretical device weight allocation falls 291,000,000 → 58,200 bytes. Native compile/equivalence/restore/performance not tested. No change to ordinary `stripe-fast` selection or prior negative results. All 24 candidate transformations are covered by portable generation checks.

GPU-native evaluation map is a read-only final-state extraction (`src/evaluation_map.{rs,wgsl}`); no default pipeline allocation, dispatch or output. Explicit native `--evaluation-map PATH` emits FLE1, world A only. Fixed 256x256 24-byte records (1,572,888 bytes incl 24-byte header). Header magic FLE1, width, height, tick, world grid, record stride (little-endian u32). Each bin is `<IiiIII`: count, signed vx/vy sums in units of 1/1024, speed sum 1/1024, energy sum quarter-unit quantized, representative founder. Representative means highest quantized energy cell, ties higher stable slot; not most common founder. Empty bins have zero lanes. All sums bounded for cap<=1,000,000. Coordinates and velocities read from stable canonical cell prefix; GPU only reads cell storage and writes its separate reduction buffer. `tools/evaluation_map.py MAP` validates and summarizes the file. The native ignored test verifies a known two-cell bin and unchanged cell bytes; not run here. Unlike peer FLM1, no RGB plane, no live stream integration and no replacement of FLA1. GPU-resident rendering remains outstanding.

Observed split candidates are derived from existing group memberships: at least two distinct current components each contain >=6 surviving cells, >=20% of previous group's members and >=25% of current component membership. This is only a split between two samples, not verified organism fission. No selection or harvesting. Need more frequent observations and persistent lineage/spatial evaluation for functional organism tracking.

## Native acceptance (Windows PowerShell, fresh extracted folder)

```powershell
.\Start-FLUTTER.cmd -SetupOnly
cargo test --locked --release
cargo test --locked --release native_periodic_seam -- --ignored --nocapture
cargo test --locked --release native_evaluation_map -- --ignored --nocapture
py -3 tools/benchmark.py --config docs/evidence/v031/ablations/full140.json --grid 24 --initial 99 --capacity 220 --worlds 3 --ticks 96 --every 12 --repeat 1 --warmup 0 --modes headless --checkpoint-check --output benchmarks/coupled-gate
```

Run the ordinary launcher first, use Development and compare same setup/seed with v0.30. A deliberate seam correction may change state; record first differing tick instead of treating it as acceptable perf-only drift. Next choose Coupled ecology experimental, G128, same seed; after a few thousand ticks sample details. Test full100 vs full140, and single-feature / remove-one ablations in `docs/evidence/v031/ablations/`. No claims about extinction, population stability, morphology, runtime speed or actual seam resolution until measured. Scale to G256/512 only after small-world gates. Use `--config` with the benchmark runner and `--checkpoint-check` for same-build resume and A/C. `native_periodic_seam` and `native_evaluation_map` are ignored by normal tests but must pass explicitly before trusting them.

For zero mutation private experiments use the supplied `private-clone-test.json` and candidate:

```powershell
py -3 tools/kernel_lab.py --variant clone-pool --build
py -3 tools/benchmark.py --config docs/evidence/v031/ablations/private-clone-test.json --candidate kernel-candidates/clone-pool/target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --ticks 1600 --every 200 --repeat 3 --modes headless,packed-stream --checkpoint-check --compact-verified --output benchmarks/clone-pool
```

Repeat with positive mutation (must fall back), several seeds, position intervention, sharded fallback, and small/mature workloads; compare raw cells, fields, private genomes and checkpoint continuation. The candidate's generated source includes the same v0.31 ecology changes, so compare against v0.31, not v0.30. The original peer source uses packed reduced-precision state; no such precision change is introduced in FLUTTER. Keep all candidates isolated until native acceptance.

Example explicit native map export after building (default Rust CLI small legacy config; use the actual desired setup arguments for a real experiment):

```powershell
.\target\release\flutter-wgpu.exe --adapters 0 --experiment-mode 1 --perturb none --grid 24 --initial 64 --capacity 128 --hidden-size 8 --ticks 100 --every 100 --out out-map --evaluation-map evaluation.fle1
py -3 tools/evaluation_map.py evaluation.fle1
```

If launcher places binary in a target-specific release folder, use that executable path instead. The map is a one-off export, and the timing report includes its final extraction overhead if a report is enabled.

## Remaining work / blockers

Native Rust/Cargo and hardware GPU unavailable in this environment. No newly compiled native artifact, GPU timings, exact v0.30 replay or peer runtime equivalence. Prior local-agent stripe-fast measurements remain historical only. No live GPU-resident renderer, general mutable COW, verified lifeform fission, genome harvesting or rewind. A large host/pipeline change would be risky without native tests; this iteration establishes the GPU reduction and restricted immutable layout rather than claiming the full architecture migration. See `docs/evidence/v031/` for source provenance, test logs and configurations. User-visible source release, not native-validated release.
