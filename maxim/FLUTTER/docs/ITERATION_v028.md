# v0.28 — Performance laboratory and architecture audit

## Scope

Production `src/`, Cargo files and simulation configuration are byte-identical to the user-tested v0.27. No new physics, numerical precision changes or default candidate promotion. The new implementation consists of host-side benchmarking tooling, isolated source transforms and portable checks. Original `sources/` remains absent. Peer sources are the last supplied `flutterfly(1).zip`, not a newly fetched Git revision. No native hardware or Cargo available in this environment.

## Evidence from the two RTX 4050 reports

Original reports and machine-readable normalized comparison are in `evidence/v028/`. v0.26: 7457 ticks / 44.794 s, 166.473 TPS; v0.27: 58345 ticks / 354.882 s, 164.407 TPS. Same reported adapter, capacity 25000, cohort sizes 2813/2813/2812/2812, mutable genome mode, and one world. Full exact setup, initial seed, driver power/thermal conditions and trajectory equality are not established by reports. These are observational runs of different durations, not matched repeats. Both GPU profiles sample ticks 16–47, not mature conditions.

- Live rate 5.715 -> 14.481 samples/s; v0.27 publish age p50 24.336 ms, p95 25.676 ms. v0.26 356.953 ms includes delayed retirement; the v2 callback latency definition differs. No ratio of GPU copy speed can be inferred.
- JSON throughput 11.991 -> 5.744 MB/s; average detail 13.773 -> 13.868 MB. Total published throughput 21.764 -> 30.681 MB/s; live stream v0.27 24.936 MB/s. 10.888 GB cumulative, not resident memory. GPU live readback 25k*96 bytes*14.481/s ~=34.75 MB/s (full slots, excluding detailed reads).
- GPU sum of mean passes 4.145 -> 4.331 ms (+4.49%); proposal 2.969 -> 3.049 ms (70.39% of current sum). Spawn .480 ms, settle .426 ms. No evidence that this small regression is due to changed scheduling rather than noise. GPU timestamps and whole-run wall clocks cover different windows. Queue wait is overlapping CPU time, not measured hardware utilization.
- 291 MB genome allocation (91.44% of 318.25 MB persistent buffers); four *mutable founding cohorts*, not shared frozen banks. There are 2910 FP32 words per H16 genome including traits. At each full neural evaluation the logical weight traffic for 15k active cells is about 174.6 MB if every word is accessed once; actual traffic depends on access count, cache, live population and compiler; the 15k count is the nominal target at 60% occupancy, not measured from this report. Distinguish capacity, bandwidth, actual occupancy and thermal limits. There is no measured DRAM throughput or GPU occupancy here.

## Source comparison (latest supplied peer snapshot)

| Mechanism | FLUTTER v0.27 | Yannik developmental | Yannik singlecell |
|---|---|---|---|
| Weight layout | `src/main.rs:529,536,1562` injects AoS scalar accessors and uploads per-genome contiguous data; `sim.wgsl:426–506` loops per cell | `crates/sim-core/src/rnn.rs:329–331` vec4 genome bank fetches; generated looped/unrolled networks at 366/490 | `rnn.rs:195–215` explicit word-major layout `weights[word * shard.count + local]` and four INT8 weights per word |
| Neural architecture | 51 inputs, H16, 18 base outputs + 24 extensions, 16 persistent identity lanes; dense scalar sums | 56 inputs, H16 dense default, 40 outputs; supports different recurrent fan-in; identity modulation | 24 inputs, 16 outputs, packed sparse-capable recurrence |
| State | `src/main.rs:100,566` canonical 392 B, compact H16 developmental 296 B | `layout.rs` 64 B core, packed hidden/identity and separate extensions | 64 B core, packed hidden and separate extensions |
| Dispatch | `main.rs:1638–1678` single 64-thread workgroup constant, separate compute pass per phase | `engine.rs:43–44,1213–1263` per-pass sizing, several pipeline dispatches inside a pass, scan + indirect lifecycle apply | `engine.rs:40–41,1020–1069` similar scan/indirect lifecycle |
| Accumulators | `sim.wgsl:32–36` generic 20 words per texel | `layout.rs:36–61` 13/4/4 planes | `layout.rs` 9/4/4 planes |
| Observation | `main.rs:1735–1832` canonical full-state reads + JSON point arrays and 13 full signal planes; `live.wgsl` packs every allocated slot; `finish_live_frame` removes dead slots on CPU | `renderer.rs:448,822` direct render resources and native HDR/LOD; offscreen RGBA export also incurs image readback | analogous GPU renderer |
| Dependencies | pinned wgpu 0.19.4 | wgpu 24.0 | wgpu 24.0 |

Peer speed comparisons cannot isolate layout from different equations, smaller private network, quantization, scheduling or observation. The private peer generator even documents a faster scale-after-sum implementation that changes the last bit for larger networks. Do not copy that operation reordering into exact mode. Port layout, specialization and work-list concepts independently. No upstream dependency upgrade is attempted.

## Implemented candidate transforms

`tools/kernel_transforms.py` contains pure anchor-checked functions, separate from `kernel_lab.py` I/O/build logic. Existing wrap, stencil, unroll, accumulator SoA, combined, state-cache and neural-hot candidates remain. Five new candidates:

- `propose-wg32`/`propose-wg128`: change only propose workgroup size plus corresponding host dispatch, all other passes remain 64. No change to logical slot, RNG or arithmetic. Occupancy/spills and native exact equality need measurement.
- `identity-unroll`: explicit 16-lane gain and bias accumulation in the original order; no dot reassociation. Can raise code size/register pressure.
- `genome-tile32`/`genome-tile64`: no padding, no quantization, same total genome bytes. For a private logical index (slot, parameter), map it to tile start*stride + parameter*tile_lanes + slot-within-tile. Final partial tile uses its actual lane count. Frozen banks and their override scratch use the old layout. Host initialization packs the same words, generated WGSL accessors map both reads and writes before shard routing, host reads reconstruct canonical ordering for checkpoint/hash/inspection, explicit edits map logical offsets. Stable RNG, mutation keys and slot identities unchanged. Host reconstruction may increase hash/checkpoint overhead and staging allocation sizes; measure separately. Native candidate unit test checks arbitrary FP32 bit patterns, including nonfinite test bits purely for permutation. Portable tests validate full map and partial ranges. Candidate build fingerprint differs by design; no cross-build restore. Same-build replay and canonical payload equality gate remains mandatory. This is a bandwidth-layout candidate, not memory compression or COW.

At H16, adjacent threads reading the same private parameter are 11,640 bytes apart in canonical layout; in a full tile they are 4 bytes apart. On a 32-lane group this makes the address span roughly 361 kB versus 128 B. This is an address calculation, not a measured DRAM transaction or guaranteed speedup. Spawn copies become strided within one genome but coalesced across neighboring slots when applicable, so profile spawn as well as propose.

## Faster iteration workflow

1. Extract fresh and run `Start-FLUTTER.cmd -SetupOnly`. Keep the old binary and named setup. Export a benchmark config from the Performance tab.
2. Start with a small campaign on the actual mutable 256 world (stop other simulation processes):

```powershell
py -3 tools/kernel_campaign.py --config "benchmark-setup.json" --variants genome-tile32,stencil,propose-wg32 --ticks 2000 --every 200 --repeat 3
```

If cargo is not on PATH, append `--cargo "$env:USERPROFILE\.cargo\bin\cargo.exe"`. `--engine` accepts an explicit baseline executable. Without `--variants`, eight proposal-related candidates run. Each candidate is generated in a new campaign directory, shares a sequential Cargo target cache, runs locked release Cargo tests/build, copies the executable to its own directory, runs a short headless exact/continuation screen, and only successful candidates enter the matched headless/profile campaign. Failed builds and screens are retained; they do not stop subsequent variants. Final summary records candidate order, executable SHA-256, config, results and checkpoint outcomes. No speed threshold or automatic promotion. `matched_passed` means this workload passed the equivalence checks, not that it is faster or generally equivalent. Profile support is separately reported. Disk use can be considerable for private genomes (several 291 MB checkpoints per binary per screen); use a smaller setup for screening if needed; keep final matched testing on the real config. Run one campaign at a time.
3. For mature profiling use `--ticks 6000 --profile-start 5000` in campaign, or `py -3 tools/benchmark.py --engine <exe> --config <setup> --modes headless,profile --ticks 6000 --every 200 --repeat 3 --profile-start 5000`. Profile mode is diagnostic; judge throughput from headless mode. Compare same setup, seed, adapter, power policy. Test frozen separately. Repeat with non-power-of-two grid, multiple seeds, H8/H16 and A/B/C. For weights, also test explicit individual intervention (not covered by no-op harness), fresh and mutation modes, sharded allocation, partial last tile. Candidate canonical checkpoint checks currently compare no-op state, not actual interventions or every unsampled tick.
4. Return `campaign.json`, `matched/summary.json`, selected raw performance reports and failures; raw checkpoint binaries are not necessary for first diagnosis. `tools/report_compare.py` normalizes native reports independently of run length.

## Engineering organization and next gates

See `ARCHITECTURE_MAP_v028.md`. Do not change wgpu version, model, observation ABI and layout simultaneously. Next implementation targets based on actual counters:

- Profile on NVIDIA using Nsight Graphics GPU Trace + Shader Profiler: inspect register spills, active warps, stall reason, memory counters. On AMD use RGP pipeline occupancy and RGA offline SPIR-V resource usage. Availability depends on driver/device/tools. Timestamp-only reports cannot prove compute or bandwidth saturation.
- Try kernel fission with 51 FP32 observations/cell scratch (5.1 MB at 25k slots); split sensing -> neural proposal while preserving phase ordering and exact values. Measure register pressure, intermediate traffic and occupancy; extra dispatch may lose. Existing binding budget and checkpoint scratch contracts must be audited first.
- Separate physical state, recurrent state, identity and lifecycle metadata in hot/cold AoSoA only after weight-layout results. Preserve canonical bytes, scratch behavior, IDs and F32 arithmetic. Test actual GPU active list later, not change birth allocation under the label of optimization.
- Observation: replace full analytical JSON by typed binary arrays with exact existing integer/float projection (do not confuse quantized display with canonical simulation); keep lightweight population/energy/birth summaries and on-demand details, morphology and fields. Use transferable ArrayBuffer + worker for decode/analysis if browser diagnostics confirm main-thread bottleneck. Move rendering onto native wgpu resources later; preserve UI/inspection/remote workflows, no second engine. Browser WebGPU alone does not share native wgpu device buffers. Do not automatically switch inheritance to gain speed.
- Hardware-specific variants stay in the lab until equivalence and repeated speedup are demonstrated. Separate private and frozen workload autotuning. Native HIP/CUDA or cooperative matrix operations may be explored only as opt-in research, not a dependency for cross-vendor exact mode. FP16/SNORM/INT8, sparse wiring, lowered brain cadence and new lifecycle algorithms change the model.

## External research (accessed for this audit)

- NVIDIA Nsight Graphics Shader Profiler: https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html — stalls, occupancy, spills; use GPU Trace first.
- NVIDIA CUDA Best Practices: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html — coalescing, locality, register pressure; apply principles to WGSL, not CUDA-only deployment.
- AMD RDNA performance guide: https://gpuopen.com/learn/rdna-performance-guide/ ; https://gpuopen.com/learn/occupancy-explained/ — wave32/wave64, workgroup and VGPR tradeoffs; measure actual hardware.
- AMD Radeon GPU Profiler and Analyzer: https://gpuopen.com/rgp/ ; https://gpuopen.com/rga/ — native counters and shader resource inspection.
- NVlabs tiny-cuda-nn: https://github.com/NVlabs/tiny-cuda-nn — fused small networks and shared weight reuse; reference technique, not drop-in exact RNN implementation (CUDA-specific and different arithmetic).
- MDN transferable objects: https://developer.mozilla.org/en-US/docs/Web/API/Web_Workers_API/Transferable_objects — transferable ArrayBuffers, detached original ownership. Worker use does not itself reduce wire bytes.

## Validation

Portable tests including new mapping, candidate generation, report comparison and mocked campaign failure isolation pass. Manager test run: first test passed; second stalled until tool timeout; remaining tests not executed. This is recorded as incomplete, not evidence of a regression or success. No native Cargo, Naga validation of new candidates, hardware throughput or checkpoint replay performed. Production engine identity recorded in evidence. Native candidate compilation and all performance claims pending. Old search archives may pin manager source; UI version bump changes manager fingerprint. Production engine checkpoint fingerprint unchanged; actual replay not retested.
