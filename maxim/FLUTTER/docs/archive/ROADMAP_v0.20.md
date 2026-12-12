> **v0.19 update:** balanced founding-genome cohorts and frozen-cohort controls are implemented, with reproducible shuffle sequences and optional numeric variations. See [GENOME_COHORTS.md](../GENOME_COHORTS.md). The native GPU validation and subsequent Peer Ecology milestones remain separate.

# FLUTTER roadmap — 12 December 2026 integration baseline

The integration baseline is the current locally validated FLUTTER worktree, whose inputs and measurements are preserved in [BASELINE_BENCHMARKS.md](../BASELINE_BENCHMARKS.md) and `docs/evidence/`. The comparison to Yannik's engine is in [PEER_COMPARISON.md](../PEER_COMPARISON.md). No Yannik implementation files were changed for this milestone.

## Completed in this integration

- **Baseline and toroidal indexing:** preserved the prior source and reference hashes; Rust and WGSL signed wrapping now have regression coverage over every supported field width, 8 through 1024. Native-level checks cover all supported multiples of 8. See `tests/toroidal_checks.py`.
- **Per-pass GPU profiling:** `--gpu-profile` collects timestamp queries across 16 warmup and 32 sampled ticks without waiting after each pass. Reports include pass means and p50/p95/p99, host-observed readback latency, GPU buffer allocation and staging bytes. Timestamp support is adapter-specific.
- **Bounded asynchronous readback:** analytical, live and other copies use six-slot rings keyed by size and class. Copies are submitted and mapped early; results are consumed in FIFO order. The existing synchronous wait at retirement remains part of end-to-end latency and is reported as such.
- **Lossless cell layouts:** H8 uses a compact 168-byte device record by default; H16 can opt in with `--compact-cell-layout` and uses 200 bytes. H32/H64 retain 392 bytes. Snapshots and FLCP01 checkpoints reconstruct the canonical 392-byte Cell record, keeping hidden lanes, identities, random addressing and FLV1 live packets unchanged.
- **Measured layout trade-off:** on the RTX 4050, G128, three-world, 800-tick matched runs reproduced exact H8 and H16 state and genome hashes across layouts. The latest compact H8 median improved throughput 18.05% and lowered engine GPU-buffer allocation 6.62%; compact H16 lowered median throughput 8.00% and lowered allocation 3.00%. H16 compact therefore remains opt-in. The previous matched run gave +15.71% and −9.17%, so retain raw repetitions and treat the percentage as run-specific. See [architecture benchmark evidence](../evidence/architecture-compact.json).
- **Genome sharding and larger worlds:** H8 genomes split across two storage bindings when a single binding is too small. Each non-genome buffer is checked against the adapter limit. The software cap is 1,000,000 slots, subject to device memory and binding limits. An H8 G64 one-world GPU run at capacity 840,000 exercised two-shard shader reads, writes, final genome hashing and analytical readback on the RTX 4050. It used 2,170,560,000 canonical genome bytes per world; the engine allocated 2,359,798,468 GPU-buffer bytes and 147,750,912 staging bytes. See [sharded-capacity evidence](../evidence/sharded-capacity.json).
- **Checkpoint and discovery controls in the browser:** the local UI can save on stop/completion, list local checkpoints, restore exact state, continue without an intervention, or create a later intervention fork. The Universe panel can continue a build-compatible search, retain exact per-trial checkpoints, and fork a saved candidate. Search manifests now tie continuation to the engine, manager, discovery source and configuration. Mock HTTP lifecycle tests pass; browser automation remains limited by the missing Playwright package in this environment.
- **Existing invariants:** the successful checkpoint continuation, deterministic fork, A/C no-op equality, observation isolation, discovery replay and legacy hash coverage remain intact in current-build GPU tests.

The sharded proof is a one-tick capacity test, not a throughput claim. A separate G128 4,000-tick memory sample reproduced the preserved state/genome hashes at 2102.67 ticks/s, 290,795,520-byte peak process working set and 2071 MiB maximum sampled board use. This one run is not a before/after speed comparison. See [memory evidence](../evidence/memory-final.json).

## Next scientific model: one optional Peer Ecology profile

The default model remains FLUTTER's existing field-only ecology. The measured medium-density/momentum option remains optional; its four-seed, one-source-cycle screen found no consistent neighbor-retention gain. Do not promote individual mechanism experiments as a substitute for an integrated peer-compatible treatment.

The next model change should add one clearly named optional **Peer Ecology** profile and compare it with the existing model and ablations. It should combine, under one explicit configuration:

1. Cubic B-spline field values and analytic gradients.
2. Dedicated neural steering channels, independent of chemical secretion.
3. Density contrast with inherited preferred-density restoring forces and measured momentum relaxation.
4. Per-chemical lifetime parameters.
5. Matched source counts, coverage, widths, resource flux and cycles.
6. Corpse material, lysis and recycling only where each transfer and sink closes in the energy ledger.
7. An optional population thermostat as a separate control, never silently applied to the uncontrolled field-only model.

Some ingredients already have partial FLUTTER analogues (bilinear gradients, heritable density preference, momentum damping, chemistry and finite-lived resource deposits). They do not yet form a coherent peer-compatible profile. The model must retain the exact current profile as its control and must not add physical adhesion or programmed membranes.

Before selecting Butterfly Effect candidates, compare several predeclared seeds over multiple source cycles at matched actual population, occupancy, resource coverage and source sizes. Record actual live populations, expected mutation counts per birth, elapsed source cycles and time per neural evaluation; matching grid dimensions alone is insufficient. Measure sustained neighbor pairs, structure lifetime, movement relative to moving sources, lineage differentiation, energy transport, births/deaths, spatial coverage and recovery after a localized disturbance. Include source relocation and randomized spatial nulls to catch resource aggregation, random holes, density artifacts and transient clusters. A candidate is eligible only after morphology persists and a functional displacement or recovery assay succeeds.

## Lifecycle and neural compression

- Deterministic GPU prefix-scan allocation and active-cell compaction are not implemented. A scan changes which births succeed and is therefore an ecological treatment. First compare slot-rank birth acceptance, saturation, mutation histograms, identities and exact A/C behavior; do not report it as an exact speedup.
- Packed or quantized neural weights are not implemented. First finish lossless state layout and shard validation. Evaluate any quantization separately against FP32, using exact initialization, matched expected mutations and long-term lineage and morphology outcomes.
- Tick batching remains optional. Existing evidence does not establish a meaningful speed improvement, so batch 1 remains the default.
- GPU reductions and persistent uniform upload rings remain investigations. Use timestamp and CPU-stage evidence to select a measured bottleneck before changing either path.

## Discovery, archive and acceptance

Universe search stores exact configurations, seeds, temporal samples and morphology summaries, with optional exact checkpoints and static plus founder-coloured motion previews. Continue to report heuristic scores as screening signals rather than evidence of multicellularity. Archive every attempt, including rejected and failed candidates. A selected experiment should retain source/build fingerprints, adapter identity, config, search seed and policy, checkpoint digest, temporal measurements, metric definitions, and its motion preview. Preserve founder coloration, current renderer and controls, continuous runs and opt-in recording.

Acceptance gates for behavior-preserving engine changes:

- Reconstructed canonical cell/field bytes and full genome bytes match the existing layout.
- Checkpoint continuation is byte-identical across different analysis and submission boundaries.
- A/C no-op equality, deterministic fork trace and legacy FLV1 frame bytes match.
- Warmups are excluded, repeats alternate order, runs are isolated, and regressions are reported with improvements.

Acceptance gates for ecological changes:

- Existing, Peer Ecology and ablation arms use matched seeds, actual occupancy, source flux and multiple resource cycles.
- Energy gains, losses, recycling, corpse flux, mutation and population regulation are separately accounted.
- Holdout seeds and long-term disturbance recovery succeed before any configuration is promoted.

## EPYC and three-GPU deployment plan

No benchmark has run on this server. AMD lists the Radeon AI PRO R9700 with 32 GB GDDR6, 640 GB/s peak memory bandwidth and a 300 W board power; AMD lists EPYC 7F32 as 8 cores/16 threads, 180 W, with the EPYC 7002 platform's eight DDR4-3200 memory channels. These are planning facts, not FLUTTER performance estimates. See [AMD R9700 specifications](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html), [AMD Radeon AI PRO range](https://www.amd.com/en/products/graphics/workstations.html) and [AMD EPYC 7F32 information](https://ir.amd.com/news-events/press-releases/detail/940/new-2nd-gen-amd-epyc-processors-redefine-performance-for-database-commercial-hpc-and-hyperconverged-workloads).

1. On the installed OS and drivers, enumerate Vulkan and DX12 adapters and record each physical GPU once, PCIe identity, free VRAM, storage-binding size, timestamp support and shader limits. Do not count backend aliases as separate devices.
2. Build the locked release; run Rust, Python and browser checks. On each R9700 separately, run a three-world no-op replay and checkpoint/fork round-trip. Exactness is required within one adapter/build; do not assume bitwise equality across vendors.
3. Sweep one world per physical GPU at H8 across 32k, 64k, 100k, 250k, 500k and then 1M slots as limits allow. Record GPU timestamps, board memory, allocated/staging bytes, host RSS, readback percentiles and cell-steps/s. Keep spare VRAM and system RAM for the browser and archive workers.
4. Compare capacity/density and source coverage rather than only grid size. At H8, one million slots have about 2.58 GB of canonical FP32 genome data per world before cells, fields and staging. On a 64 GB host, budget conservatively and avoid retaining all candidate frames or concurrent genome copies.
5. Benchmark CPU parsing, morphology and checkpoint throughput on the EPYC with one worker per GPU. Use generation barriers for concurrent Universe workers; stop the batch when any GPU diverges or thermal/power conditions change materially.
6. Run the multi-seed Peer Ecology study with each GPU as a separate experimental block. Preserve each device's driver/build/clock/memory metadata and report vendor-specific variance.

The objective remains rare, persistent, functional multicellular structures emerging from general neural particle-field physics, followed by reproducible microscopic interventions into their evolutionary futures.
