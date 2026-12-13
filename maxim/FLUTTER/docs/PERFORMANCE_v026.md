# FLUTTER 0.26 — Architecture & Performance

## Scope and invariant

The user-confirmed working v0.25 is the reference. No new biological mechanisms, preset changes, precision reduction, source-density changes, randomization changes, shape constraints, second user-facing engine, or checkpoint migration. The `src/` directory, `Cargo.toml`, `Cargo.lock`, `tools/config.py` and environment profiles are byte-identical to the supplied v0.25 ZIP. Native engine source identity is not a new native execution test. The browser observation optimizer does not write simulation state. Renderer and live protocol remain unchanged. The manager adds a diagnostic flag and a read-only report endpoint, so saved Universe manifests that pin the manager SHA-256 need their original manager to continue; existing checkpoint physics metadata is unchanged in the production build.

## Source audit and optimization decisions

| Hot path | Existing implementation | Change in this release | Remaining tradeoff |
|---|---|---|---|
| `web/morphology.js::nearPairs` | Map of object arrays; recompute cell identity strings, bins, deduplication for each point and neighbor | Stable SoA positions and cached identities, CSR spatial bins, cached occupied neighboring bins; same exact sampling order, distance arithmetic and sorting | Extra temporary typed arrays; sparse map fallback for very sparse/large bins; not a reduction in GPU VRAM |
| `src/sim.wgsl::wrap_index`, `level_index` | Signed modulo twice per coordinate | `wrap` candidate: power-of-two mask, arbitrary-size fallback | Runtime branch; compiler may already optimize parts |
| `src/sim.wgsl::propose`, `cubic_sample` | Recompute stencil for every channel | `stencil` candidate: share cubic weights, derivatives and toroidal coordinates across a resolution group; preserve 16-term accumulation order | More live registers, potential occupancy regression; only gradient sensor path |
| `src/sim.wgsl::propose` neural inner loops | Dynamic scalar loops | `unroll` candidate: 4 ordered scalar multiply/add steps, remainder loop, no `dot()` or reassociation | Shader size and register pressure, compiler contraction may differ |
| `src/sim.wgsl::Accum` | 20 interleaved atomic words per texel | `acc-soa` candidate: 20 contiguous planes, signed signal operations use bitcasts, exact 32-bit modular addition | Same allocated bytes; coalescing versus atomic contention needs measurement |
| Multiple passes | Existing grouped submission and optional profiling | `combined` candidate combines all four above, never auto-promoted | Interactions can regress; measure separately first |
| Cell state | Canonical 392 B; compact H16 development 296 B | Benchmark existing full/compact layout as a control | Full hot/cold GPU SoA or AoSoA not yet implemented; separate checkpoints/canonical reconstruction and live projection need careful work |
| Fields | 16 lanes at every scale; 208 B per texel including scratch/accum | Allocation breakdown now displayed | Specialized active channel storage and scratch lifetime aliasing remain future candidates; no claimed field memory savings |
| Live observation | 96 B/slot for developmental controller, including dead slots read back | Measure source payload, staging, latency and stream overhead | Native live compaction and GPU-resident renderer remain unimplemented |

GPU candidate generation only modifies a separate copy of `sim.wgsl`; the normal launcher never uses a candidate. The `kernel_lab.py` transformations are anchored to exact source strings and fail on an unexpected inventory. The original source is not overwritten. The accumulator rewrite accounts for all 34 original atomic accesses; unsigned lanes stay unsigned and signal lanes preserve two's-complement bits. Combined source generation is not proof of shader validity or native equivalence. No automatic autotuning or promotion is enabled.

## Real measurements from this environment

`tests/spatial_bench.js` compares frozen v0.25 neighbor logic (`tests/near_pairs_reference.js`) against the new implementation. It checks full map entries including order and all edge values for empty worlds, torus seams, radius thresholds, dense clusters, sparse fallback, and widths 4,8,24,128,512,1024. Five alternating paired Node measurements per fixture after warmup. Raw values: `docs/evidence/v026/spatial-bench.json`.

| Fixture | Old median | New median | Reduction |
|---|---:|---:|---:|
| 10,000, G128, uniform | 62.75 ms | 42.26 ms | 32.7% |
| 60,000, G512, uniform | 367.82 ms | 157.81 ms | 57.1% |
| 15,000, G128, clustered | 599.48 ms | 359.71 ms | 40.0% |

This is CPU neighbor-overlay analysis, not GPU throughput, actual browser FPS, or peak memory. CSR stores `Float64Array` coordinates and bin indices, `Uint32Array` indices and prefix counts; it preserves the original 32-per-bin subsampling and four-neighbor rule. Dense indexing uses a bounded allocation threshold; sparse indexing avoids huge empty grids. No quadtree was introduced into the physics. A flat spatial index is appropriate for this bounded observational query; field diffusion remains dense and exact.

## Performance UI

New **Performance** tab:
- Per-world or combined persistent allocation estimate broken down into cell, field, genome, birth claim and live buffers; full-slot source readback at 20 Hz. Excludes uniforms, tiny placeholder shard, staging and driver memory. Uses last/active run configuration when available, otherwise pending setup.
- Optional **GPU pass profiling on next Start**: forwards `--gpu-profile` separately from the configuration schema. The existing native engine collects timestamps during ticks 16–47 if supported. Short or restored runs may have no samples; check report status. Profiling adds overhead and is not included in the benchmark's headless speed arm.
- Refresh and export the final native `performance.json` after a finite run or graceful stop. Displays actual allocated buffers, staging allocations, p50/p95 readback, queue backpressure and per-pass mean/p50/p95. A killed process may have no final report. GPU timestamps and CPU wall times are distinguished.
- Export a pending benchmark config as `benchmark-setup.json`; import `summary.json` from an external benchmark. No benchmark is launched behind the user's back and no active simulation is interrupted by the UI. Stop all competing GPU jobs manually before benchmarking.

## Native benchmark protocol

The old benchmark used legacy `TEMPLATE`, outdated parameter counts, an obsolete live CPU timing key, and a three-world default. The new runner uses current Development settings or a named/raw configuration. It scales population by area when `--grid` is supplied unless explicit counts override. It forces a no-op run, no intervention, finite tick count, and one selected hardware GPU; default one world, optional A/B/C on the same adapter. Genome and placement overrides are retained. The bootstrap now forwards config, modes, candidate executable, warmup, repeat and world count. `--hidden-size` only overrides a saved setup when explicitly supplied.

```powershell
# Quick one-world benchmark, 3 repeats, 4 distinct arms
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -Ticks 2000 -Every 200 -Repeat 3

# Larger real developmental benchmark
.\Start-FLUTTER.cmd -Task Benchmark -Grid 512 -Ticks 4000 -Every 200 -Repeat 3

# Use exact saved ecology and seeds; add raw checkpoint comparison (untimed)
.\Start-FLUTTER.cmd -Task Benchmark -BenchmarkConfig "benchmark-setup.json" -Ticks 2000 -Every 200 -Repeat 3 -BenchmarkCheckpointCheck

# Same-device matched no-op control
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -BenchmarkWorlds 3 -BenchmarkModes "headless,full-layout" -Ticks 512 -Every 128 -Repeat 2 -BenchmarkCheckpointCheck
```

Default arms:
- `headless`: no live publication; matched analytical readbacks and log samples, final JSON only.
- `packed-stream`: loopback FLV3/FLV2 binary live publication with bounded manager receiver; analytical log samples and final JSON retained for equivalence checking. No browser decode/render in this benchmark.
- `full-layout`: headless 392-byte canonical state representation instead of compact layout (only an interesting control where layout differs).
- `profile`: separate headless GPU timestamp run; native profile reports unsupported hardware or no sample. Do not rank using profile-mode timings alone.

Other modes are `live` (file publication), `legacy-live`, `ungrouped-live`, `legacy-submit`. Keep `headless` in every benchmark for the reference signature. `--warmup` is an untimed separate process per binary, not a way to remove the early ticks from the measured process; arm ordering rotates/reverses to mitigate thermal drift. Wall timing includes analytical readback, JSON/log generation, queue waits and final genome hash; `process_wall_seconds` includes process startup. This is not a pure GPU compute benchmark. Native timestamps measure named compute passes on a limited early-tick window. For mature worlds, a separate future steady-state timestamp facility would be useful.

The runner retains each exact command, config, adapter enumeration, binary SHA-256, native raw report, sample trace, simulation log, results CSV/JSON and summary. It fails on nonzero process exit, missing ticks/frames, no-op A/B/C divergence, missing genome hash, unmatched sampled state or lifecycle counts. A partial summary cannot be labeled complete. With `--checkpoint-check`, an untimed direct, split and restored run checks byte-identical same-build final checkpoints and compares cross-binary canonical payload SHA-256 for 392-byte cells, committed native fields and weights (separate from build-specific header and footer). A resumed middle checkpoint is validated by the native loader. Raw payload comparison is not a substitute for checking every unsampled tick. Retain raw failed results.

## Isolated GPU kernel lab

Build the reference first via `Start-FLUTTER.cmd -SetupOnly`. Python and Cargo must be available on PATH (the normal launcher can install them; use a fresh terminal if necessary). Run one candidate at a time:

```powershell
py -3 tools/kernel_lab.py --variant stencil --build
.\Start-FLUTTER.cmd -Task Benchmark -BenchmarkCandidate "kernel-candidates\stencil\target\x86_64-pc-windows-msvc\release\flutter-wgpu.exe" -BenchmarkModes "headless,profile" -Ticks 2000 -Every 200 -Repeat 3 -BenchmarkCheckpointCheck
```

Other variants: `wrap`, `unroll`, `acc-soa`, `combined`. `--build` runs locked release Rust tests (including Naga shader validation) before building the isolated executable; logs and SHA-256 manifest are stored under the candidate folder. Use a fresh `--output` folder for a retry, preserving failures. On non-Windows the generator defaults to the host Cargo target; pass the actual executable to `tools/benchmark.py --engine ... --candidate ...`. No candidate is automatically selected for ordinary simulation.

Recommended acceptance matrix before promoting a GPU candidate: grids 24, 128, 512 (non-power-of-two and power-of-two), seeds 42/43/101/202, H8/H16/H32, one/four shared genomes, legacy/private controllers, cubic on/off, medium-flow modes, gradient and legacy sensors, at least one A/B/C no-op and checkpoint continuation; multiple devices separately. Reject any exact divergence, native test failure, performance regression on representative workloads, or unsupported adapter limits. Compare candidate vs baseline in the same mode; report raw timing and device identity. A fast candidate on one driver is not a general release guarantee.

## Validation and blockers

Portable regression suite now includes the five performance harness/generator checks. Seven real HTTP manager tests use a mock engine, including the profile flag and report route. Chromium mock-manager tests exercise diagnostics, configuration export, report download, summary import, seed, setup, randomization and development workflows. Native source byte identity is recorded in `docs/evidence/v026/source-identity.json`. Candidate generation and host-side index/modular arithmetic tests passed; the candidate WGSL has NOT been parsed by Naga or executed on a native GPU here. Rust/Cargo and a hardware GPU are absent. The native startup gate is not bypassed. Native GPU timings, true memory reduction, exact checkpoint compatibility on device, and candidate speedups remain unmeasured. The missing original Fraser sources still prevent reference-parity claims.

## Next performance milestone

Use measured pass timings first, then work on true cell hot/cold SoA/AoSoA layouts, specialized field planes, stable active-cell dispatch lists, spatial work lists (Morton/radix only if cheaper than bins), shared-bank workgroup loads, GPU observation compaction and native renderer. Preserve arithmetic order and stable slot IDs. Avoid lossy quantization or lifecycle allocation changes under the label of exact optimization. Any future model change requires separate scientific ablations.
