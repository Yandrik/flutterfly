# FLUTTER performance engineering handoff

13 December 2026 · v0.29 Binary Observation · Windows Vulkan · branch **codex/flutter-perf29**

## 1. Executive outcome

**The strongest tested build is `stripe-fast`.** In three matched G256 runs its median increased from **167.09 to 208.21 ticks/s headless (+24.61%)** and **157.96 to 206.34 ticks/s over the packed loopback stream (+30.63%)**. At tick 1,600 the full committed cells, native fields and private genome bytes matched across builds and each build resumed exactly. The mature 5,100-tick screen reached 238.34 vs 171.64 TPS, one pair only. Browser redraws remained around 4/s in headless Chromium despite much faster simulation.

**Production changes** include the allocation reduction in FLV3 decoding, bounded redraw and analytical decode diagnostics, locked Windows startup, native browser and wire checks, generated kernels behind the lab interface, resumable campaigns, checkpoint evidence and cross-run indexing. Canonical Rust and simulation WGSL remain byte-identical. No precision, biology, RNG, cadence, UI preset, checkpoint or lifecycle changes. **No default GPU switch.** The faster private layout is an isolated build suitable for further testing on this laptop. Short workloads lost performance, the browser did not redraw faster and an automatic device/workload selector with reliable restore routing is unverified. A lab pass is not approval for general deployment.

The shared main checkout at `b9e7182aabff72d1bc5bdf19f82db1d4db54050c` contained extensive modified and untracked FLUTTER work. I copied that input into a Git-linked checkout, excluded runs, targets and caches, and committed it as `86df1af7be4321bb09645dff8ccf2e4e30c83fec`. No branch or index changes in main, no merge, no peer edits. Final source commit **4504ceed289ac188c824b290ecb77b6962f54864**. Tracked implementation clean before handoff. Documentation and archive packaging follow the source commit. The user data snapshot is distinct from my changes. See `changes.txt` and `implementation.patch` relative to the snapshot. No push.

## 2. Reproduction environment and source provenance

| Item | Tested environment |
|---|---|
| Host | Windows 11 Pro build 26200 x64, Ryzen 7 7435HS, 16,989,720,576 bytes physical RAM |
| Adapter | 0, NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB, driver 591.59, Vulkan, WDDM. No AMD run. Other enumerated backends are not pooled. |
| Limits | Vulkan max storage range 4,294,967,295 B, 1,024 workgroup invocations. Native G256 uses one 291 MB genome binding. See `outperf/hardware.txt` and trial `adapter.txt`. |
| Tools | Rust 1.100.1, Cargo 1.100.1, MSVC x64, LLVM 23.1.5, Python 3.14.7, Node 24.19.0, Playwright 1.66.0, Chromium headless shell 160.0.8195.19 |
| Build | wgpu 0.19.4, locked release, thin LTO, one codegen unit. Native baseline uses implicit host target, lab and launcher specify x86_64-pc-windows-msvc. Cargo package version 0.22.0 is older than the UI release label. |
| Cargo.lock SHA-256 | `4887845f00cf6b5e8fb61be6da205740534cf90b8ee6fc1736b3a9b01d686d7b` |
| Canonical native input digest, baseline and final | `ecc75a64a3ef8cd07d1caaa076dc12ce251784edd816d0430623b027f4a36f78` over the serialized canonical file digest map. Per-file bytes including analysis, bank, checkpoint and live modules in `outperf/fingerprints.json`. |
| Baseline / candidate executable SHA-256 | `0b1d25ee9ad3ca1480425504472fbfc5e6d5be463c2a40746f080ef48cf625ea` / `2120170c0351bbe6271f22c89d4f24d5e512cd770aa2515f1ef41ccf2960b5fb` |
| Base / generated sim.wgsl SHA-256 | `bd91f65dbc4346645e75d80f8aa37e01ec4dc918a3aa8da9cbfc5c97d35b6df6` / `c02ca723c454dc480f0f9feafcf2e350d20226fa83fe08955d5bed2cefbfe588`. These are source templates before runtime constants and sharding, not driver machine code. |
| Peer revision | `git fetch origin --no-tags` advanced origin/main to `7c4c459862652399b70c63e8a44525d88c6c42c5`. No intervening sim-core or FLUTTER changes. Single-cell server/evaluator gained sweep steering at `42eac9f2b8ae36a007967d5c81f65473d26fe38d`. Also checked origin/flutterfly-atlas `e798e49`. |
| Yannik development | origin/main tree `cf06385cee392ae3feda70f1218ec508c48f90bc`, last core change `20af9878475412be8038978599b5a1f0a78fbb60` |
| Yannik private | Tree `e93b46693a54c5bfcb71095d8384d9ef7a1c8ab7` at first fetch, latest `ff2d0185040ba532a8478f1c6bdd8163cbbd42cb`, last core change `8c97f2c461b870d7e54957214b44fae9005583ba`. No separate genome.rs in this tree. |
| Original material | No original `sources/` tree found. No claim of Fraser fidelity, peer runtime parity, remote GPU results or cross-driver determinism. |

**Final peer refresh.** During validation origin/main advanced again through `0d9bfa6` (uv discovery) to `37cdc83c6db66c5a767c0c48c80a7133d7833ec9`. The latter changes single-cell sweep scoring, snapshot tracking, genome bank harvesting and selection in `evaluator/src/flutterfly_eval/{sweep,sim,lifeform}.py`. The only Rust delta is a lifeform objective and its range check in `crates/sim-server/src/sweep.rs:59,121`. Neither sim-core nor FLUTTER changed. No remeasurement was needed.

**Exact historical input.** `outperf/setup.json` is the named redkiller-blob v0.27 export, SHA-256 `b4c22c51d4b482d6bebd55b336ab39f915af119eefaec8c8c08057aafdfa25a7`. Config agrees with run 20261213-004204-064050 except runtime resolved adapters. Its performance export SHA-256 matches `history/latest-run.json`. G256, 11,250 founders, capacity 25,000, four private founding groups 2,813/2,813/2,812/2,812, developmental H16, one world, seed 1039649632 inherited for genome and placement. **Private inheritance is enabled but the effective mutation rate is zero.** The saved budget 0 overrides rate 0.0006 at `src/main.rs:365` and trait mutation is zero. I retained this for matching and explicitly tested a second setup with budget 0.6 and trait mutation 0.06. Frozen and private controls are derived inputs. Benchmark mode replaces duration, sample interval, adapters and no-op experiment settings. All resolved inputs and SHA-256 are in the trial index.

Historical v0.26, v0.27 and latest observations were 166.47, 164.41 and 164.43 TPS. The latest covered 47,365 ticks over 288.049 s, 14.56 live Hz, 24.285 ms median publish age and JSON analytical transport. v0.26 retired reads later. Different latency definitions and wall-paced observation make these context only. This study measures v0.29 on both sides.

## 3. Source comparison and changes

| Mechanism | FLUTTER | Peer evidence and decision |
|---|---|---|
| Weight reads | `src/main.rs:492,1553,1874` and `src/sim.wgsl:233,451` | `yannik_singlecell/crates/sim-core/src/rnn.rs:203–288` indexes word × shard count + slot and loads packed int8. Adopted a blocked FP32 transpose only. |
| Neural work | `src/sim.wgsl:403–490`, 51 observations, full recurrence, action and identity outputs | Development `yannik/crates/sim-core/src/{config.rs:307,rnn.rs:72–99,329–356,555,genome.rs:32}` defaults H16, K1 shared vec4 FP32 weights. Private defaults H8 at `config.rs:228`. Both automatic fan-ins cap at 32, dense for these defaults. Packed hidden lanes and dot reductions are not interchangeable with FLUTTER FP32 order. |
| Fields and births | `src/main.rs:1629` pass boundaries, `src/sim.wgsl:696–750` stable atomic minimum | Both peers use field planes, demand atomics, scans and indirect daughter dispatch. See `shaders/{field_step,cell_uptake_demand,lifecycle_scan,lifecycle_apply}.wgsl` and `engine.rs:1186–1263` / private `:1069`. Field 8², demand 128, sensing 64, batched 1–16 by budget. Copy scheduling is portable, changing winner assignment is not. |
| State | Canonical 392 B per slot, H16 GPU 296 B. `src/bank.rs:13` handles initialization. | Peer `layout.rs:81` / private `:56` use 64-byte dynamic slots with separate storage. Kept canonical layout, tested accumulator planes separately. |
| Observation | `src/live.wgsl:9`, `src/main.rs:2415,2798`, `src/analysis_wire.rs:10`, `tools/launch.py:131`, `web/analysis-wire.js` | Both `renderer.rs:448,822` render from GPU data, server `protocol.rs:14` / private `:12` wraps JPEG. That cannot replace numerical inspection. FLV3 projects all slots, drops dead rows on host, FLA1 keeps 220 B points and sixteen planes. |
| Search | `tools/discover.py` and Universe retained | Peer `evaluator/src/flutterfly_eval/sweep.py` schedules per GPU. Latest private `crates/sim-server/src/sweep.rs` manages steering. No dependency or wgpu 24 migration. |

**Implementation boundaries.** `tools/proposal_variants.py` registers a pure shader and host transform pair per experiment. `tools/kernel_lab.py` copies source into a fresh root, generates before building and records source hashes. Existing anchors fail on ambiguity. For another variant add one entry, test shader and host together in `tests/performance_checks.py` and check dispatch tails. Reuse sequential Cargo targets only. Inspect the emitted code and compare raw payloads before interpreting speed. Do not mix the 64-lane cooperative bank loader with a 32/128 proposal dispatch.

- `stripe32` uses first = floor(slot/32) × 32, width = min(32, capacity − first), physical = first × stride + gene × width + slot − first. No padding. A full tile changes adjacent same-gene spacing from 11,640 to 4 bytes. That is address arithmetic, not measured bandwidth. Only proposal and identity loads derive the lane from j. Bank and override paths retain logical addressing. Shard selection follows the permutation.
- `stripe32-unroll` adds four ordered scalar terms and a scalar tail. `stripe-spawn` also dispatches 16 y lanes for private reproduction. Each lane handles indices lane + 16n with original keyed RNG. Only lane zero updates counters, energy, child and traits. All winners were alive and every destination dead, winners never overwrite parent birth times. Banked spawn stays single-lane. `stripe-fast` additionally moves repeated host division out of canonical readback inner loops. Its measurements include that CPU change. `stripe-shard-test` forces a 160,000,004-byte boundary inside a tile for testing.
- `tools/benchmark.py` now reverses complete trial order on odd repetitions, separates subprocess and harness times, decodes final streamed FLA1, reports first differing sample, includes checkpoint failure in eligibility and can compact fresh verified files. `tools/kernel_campaign.py` isolates matching by candidate, journals command, exit, duration and attempts, retries failures with fresh paths and verifies binary, source, configuration and compiler identities. Mixed failure now exits 2. Results are screening only. `tools/perf_index.py` preserves mode, variant, dispersion, timings and occupancy.
- `web/app.js` reuses one 16-number scratch array per synchronous FLV3 packet. Each identity projection owns its result pair. Browser reports retain the last 512 main-thread redraw intervals, and break out FLA1 decode within the existing inclusive fetch metric. No change to render cadence, visual controls or analysis policy. `tests/consolidation_browser.py` now targets the current unified manager instead of the retired dual engine and FLF controls. See `changes.txt` for commits and test inventory.

## 4. Native performance results

### Matched G256 finalist

`outperf/final/` uses the named input, 1,600 ticks, sample 0 then every 200 through 1,600, three repetitions in forward/reverse/forward order with separate 96-tick process warmups per binary. Single benchmark queue after the user stopped another run. Windows display and background activity remained. CPU compilation overlapped screening and the start of finalist testing. No fixed clocks or power lock. For this section readings in `outperf/sensors.csv` span 68–77 °C, 780–2655 MHz, 11.47–69.93 W including idle intervals. Each polling line gives local time, °C, SM MHz, W, GPU % and used MiB, grouped by command. No Nsight Graphics CLI or nsys on PATH. No register, spill, cache, DRAM, stall, warp occupancy or atomic contention counters measured.

| Arm | Baseline TPS | stripe-fast TPS | Median change | Median absolute deviation, base / candidate |
|---|---|---|---:|---:|
| Headless | 167.09, 169.11, 167.01 | 207.31, 216.85, 208.21 | +24.61% | 0.08 / 0.91 TPS |
| Packed stream | 146.55, 157.96, 159.16 | 201.46, 206.34, 209.63 | +30.63% | 1.20 / 3.29 TPS |

Every candidate trial exceeded its corresponding baseline. Small n, one laptop, no confidence interval or p95 inference from three trials. Native wall time includes queue waits, analysis, final hashing and output. It excludes process start and pipeline setup. `process_wall_seconds` after the harness fix includes native startup and teardown, `arm_wall_seconds` includes verification. Before the fix the process column included harness work. First-launch shader compilation can dominate a short process. Headless still analyzes at requested ticks. The stream arm uses a real loopback consumer, 20 Hz target, full analytical cadence and final file output. It does not time the browser.

Persistent allocation 318.253 decimal MB both. Staging rose 18.496 → 23.976 MB headless and 20.896 → 26.376 MB streamed. Tile-rounded readback expands staging. This is allocated buffer capacity, not driver peak, transferred bytes or total host RAM. Actual population moved from 45.0% to 17,965 / 25,000 (71.86%) at 1,600, with 165,509 births, 158,794 deaths and no immigration. At 5,100 population was 17,930 (71.72%), 529,969 births and 523,289 deaths.

### GPU timestamps

32 samples per active pass. Windows 16–47 in `spawn` compare the precursor stripe-spawn with canonical. Window 5,000–5,031 in `fastprofile` compares the final stripe-fast with canonical. Mean / p95 milliseconds, sums of means only. All active passes shown. Never sum percentile timings as total latency.

| Trial | Pass | Canonical ms | Candidate ms |
|---|---|---|---|
| spawn | claim_birth | 0.010 / 0.012 | 0.013 / 0.008 |
| spawn | clear | 0.122 / 0.131 | 0.127 / 0.131 |
| spawn | deposit | 0.024 / 0.033 | 0.045 / 0.046 |
| spawn | diffuse | 0.120 / 0.272 | 0.136 / 0.380 |
| spawn | finalize | 0.101 / 0.126 | 0.116 / 0.119 |
| spawn | propose | 3.446 / 4.139 | 2.034 / 2.285 |
| spawn | settle | 0.454 / 0.856 | 0.414 / 0.423 |
| spawn | spawn | 0.529 / 0.866 | 0.520 / 0.723 |
| spawn | Sum of means | 4.806 | 3.404 |
| fastprofile | claim_birth | 0.008 / 0.011 | 0.007 / 0.008 |
| fastprofile | clear | 0.159 / 0.646 | 0.117 / 0.119 |
| fastprofile | deposit | 0.028 / 0.048 | 0.060 / 0.204 |
| fastprofile | diffuse | 0.112 / 0.128 | 0.108 / 0.103 |
| fastprofile | finalize | 0.091 / 0.109 | 0.115 / 0.120 |
| fastprofile | propose | 4.303 / 4.892 | 2.306 / 2.601 |
| fastprofile | settle | 0.529 / 0.843 | 0.527 / 0.756 |
| fastprofile | spawn | 0.498 / 0.935 | 0.576 / 0.773 |
| fastprofile | Sum of means | 5.728 | 3.815 |

In the first 400-tick baseline, proposal was 3.049 / 4.298 summed ms (71%). The isolated tile32 screen cut proposal 3.233 → 2.082 ms, yet spawn rose to 1.036 ms and throughput moved only 145.31 → 149.30. The parallel spawn change attacks that loss. In the mature comparison proposal fell 46.4%, with residual spawn cost and extra staging. Headless 5,100-tick TPS 171.64 → 238.34 (+38.86%) and diagnostic profile runs 173.56 → 240.53 TPS. The tiny differences within each binary do not establish free profiling. Early and mature states have different population. Queue backpressure was 7.37 → 5.28 s headless and 8.32 → 5.76 s packed at 1,600 (medians). Host stages overlap GPU work.

### Interaction

| Median over three packed trials | Canonical | stripe-fast |
|---|---:|---:|
| Wall TPS / live publications per second | 157.96 / 14.12 | 206.34 / 13.80 |
| Map callback p50 / p95 / p99 ms | 22.09 / 24.46 / 24.66 | 15.36 / 16.05 / 16.63 |
| Publish age p50 / p95 / p99 ms | 23.21 / 25.60 / 84.32 | 16.43 / 17.39 / 18.99 |
| Live / analysis stream MB/s | 23.60 / 7.04 | 23.03 / 9.20 |
| Busy drops | 0 | 0 |

Latency entries are medians of per-run percentiles. Map includes queue and polling delay. Publish includes retirement, pack and transport. FLA1 analytical binary payload ≈71.34 MB for nine samples, separate from ≈14.05 MB final JSON. Stream counters include framing. Faster ticks increase analytical bytes per second at fixed scientific tick cadence. Live Hz dipped slightly even as latency improved.

`outperf/browserBase.json` and `browserFast.json` are real 1,200-tick manager sessions, one each, identical updated UI, WebGL2 HDR fluorescence, headless 1366×768, analysis interval 100 ticks with automatic wall pacing. Native windows differ from browser timing, which spans initialization through final receipt. Both decoded the final typed FLA1 frame and matched an independent JSON control on all point lanes and planes. Earlier `ui.json` is a separate 800-tick pre-change smoke.

| Chromium metric | Canonical | stripe-fast |
|---|---|---|
| Native TPS / live Hz | 167.33 / 14.78 | 220.66 / 16.92 |
| Redraw count / Hz | 44 / 3.91 | 40 / 3.90 |
| Intervals p50 / p95 / p99 ms | 210.7 / 246.2 / 272.7 | 205.8 / 247.7 / 274.9 |
| Live / detail packets | 10 / 4 | 9 / 4 |
| Live / detail received MB | 16.67 / 31.03 | 14.82 / 31.07 |
| Live fetch / decode + ingest ms | 500.87 / 21.36 | 479.57 / 23.36 |
| Detail fetch inclusive / decode / analysis + UI ms | 967.87 / 3.47 / 33.65 | 954.10 / 3.85 / 31.33 |
| CPU redraw ms | 8.01 | 8.31 |
| Max sampled JS heap MB / long tasks / max task ms | 19.3 / 44 / 243 | 19.3 / 41 / 241 |

These are actual JS redraw completions and sampled Chrome heap, not display scanout, process peak or hardware shader time. No GC trace. Fetch includes HTTP, loopback and JS scheduling, with decode included for analysis. The browser accepted few live packets and had frequent long tasks. The faster simulation did not translate to visibly smoother rendering in this environment. UI timings are one-pair diagnostics. Synthetic Node CPU only, 18,000 FLV3 rows, 30 alternating observations after six warmups, exact compared fixture outputs, median 6.059 → 3.422 ms (−43.5%), `outperf/livebench-final.json`. Test used exposed GC before each timed decode. No estimated saving is added to native TPS.

### Screens and coverage

| Trial | Variant | G / H | Ticks / every | End N, A | Headless TPS | Change | Buffer / staging MB | Samples / raw match |
|---|---|---|---|---|---|---|---|---|
| tile32 | genome-tile32 | 256 / 16 | 400 / 100 | 17689 | 145.31 → 149.30 | +2.8% | 318.25 / 23.98 | match / yes |
| early | stencil | 256 / 16 | 320 / 80 | 17493 | 133.11 → 135.82 | +2.0% | 318.25 / 18.50 | FAIL / FAIL |
| screen2 | genome-tile64 | 256 / 16 | 400 / 100 | 17689 | 144.11 → 140.59 | -2.4% | 318.25 / 24.35 | match / — |
| screen2 | propose-wg32 | 256 / 16 | 400 / 100 | 17689 | 144.11 → 139.17 | -3.4% | 318.25 / 18.50 | match / — |
| screen2 | stripe32-unroll | 256 / 16 | 400 / 100 | 17689 | 144.11 → 140.77 | -2.3% | 318.25 / 23.98 | match / — |
| spawn | stripe-spawn | 256 / 16 | 512 / 128 | 17820 | 144.52 → 167.12 | +15.6% | 318.25 / 23.98 | match / — |
| spawn | spawn16 | 256 / 16 | 512 / 128 | 17820 | 144.52 → 149.10 | +3.2% | 318.25 / 18.50 | match / — |
| spawn | stripe32 | 256 / 16 | 512 / 128 | 17820 | 144.52 → 152.18 | +5.3% | 318.25 / 23.98 | match / — |
| spawn | propose-wg128 | 256 / 16 | 512 / 128 | 17820 | 144.52 → 137.22 | -5.1% | 318.25 / 18.50 | match / — |
| mature | stripe32-unroll | 256 / 16 | 5100 / 300 | 17930 | 171.61 → 212.65 | +23.9% | 318.25 / 23.98 | match / — |
| bank1 | bank-cache | 256 / 16 | 320 / 80 | 15255 | 386.82 → 334.70 | -13.5% | 27.26 / 12.72 | match / yes |
| bank1 | stripe-spawn | 256 / 16 | 320 / 80 | 15255 | 386.82 → 379.13 | -2.0% | 27.26 / 12.72 | match / yes |
| bank4 | stripe-spawn | 128 / 16 | 96 / 24 | 3670 | 330.83 → 340.44 | +2.9% | 20.58 / 9.58 | match / yes |
| g96 | stripe-spawn | 96 / 8 | 64 / 1 | 2043 | 105.06 → 92.54 | -11.9% | 29.46 / 11.02 | match / yes |
| g512 | stripe-spawn | 512 / 32 | 64 / 32 | 13723 | 34.21 → 23.98 | -29.9% | 626.81 / 46.04 | match / yes |
| fastgate | stripe-fast | 256 / 16 | 128 / 32 | 15608 | 90.32 → 87.90 | -2.7% | 318.25 / 23.98 | match / yes |
| final | stripe-fast | 256 / 16 | 1600 / 200 | 17965 | 167.09 → 208.21 | +24.6% | 318.25 / 23.98 | match / yes |
| fastprofile | stripe-fast | 256 / 16 | 5100 / 300 | 17930 | 171.64 → 238.34 | +38.9% | 318.25 / 23.98 | match / — |
| abc | stripe-fast | 96 / 8 | 96 / 24 | 2115 | 259.26 → 265.56 | +2.4% | 88.37 / 14.36 | match / yes |
| k4 | stripe-fast | 128 / 16 | 96 / 24 | 3670 | 380.24 → 381.77 | +0.4% | 20.58 / 9.58 | match / yes |
| k1 | stripe-fast | 128 / 16 | 96 / 24 | 3431 | 947.89 → 928.89 | -2.0% | 6.82 / 3.19 | match / yes |
| wide | stripe-fast | 192 / 32 | 96 / 24 | 8579 | 97.69 → 91.29 | -6.6% | 323.46 / 14.39 | match / yes |
| shard | stripe-shard-test | 256 / 16 | 96 / 24 | 14545 | 88.00 → 87.53 | -0.5% | 318.25 / 28.82 | match / yes |
| extra | identity-unroll | 256 / 16 | 192 / 64 | 16113 | 124.63 → 108.19 | -13.2% | 318.25 / 18.50 | FAIL / — |
| extra | state-cache | 256 / 16 | 192 / 64 | 16149 | 124.63 → 100.47 | -19.4% | 318.25 / 18.50 | match / — |
| extra | acc-soa | 256 / 16 | 192 / 64 | 16149 | 124.63 → 114.49 | -8.1% | 318.25 / 18.50 | match / — |
| extra | wrap | 256 / 16 | 192 / 64 | 16149 | 124.63 → 110.92 | -11.0% | 318.25 / 18.50 | match / — |
| extra | unroll | 256 / 16 | 192 / 64 | 16149 | 124.63 → 111.77 | -10.3% | 318.25 / 18.50 | match / — |
| extra | neural-hot | 256 / 16 | 192 / 64 | 16141 | 124.63 → 94.28 | -24.4% | 318.25 / 18.50 | FAIL / — |
| mutation | stripe-fast | 256 / 16 | 512 / 64 | 17801 | 143.65 → 175.57 | +22.2% | 318.25 / 23.98 | match / yes |
| mutABC | stripe-fast | 24 / 16 | 48 / 1 | 139 | 359.65 → 339.67 | -5.6% | 9.74 / 3.69 | match / yes |

Read each row against its own controls. Except `final` these are single runs. Trial directories under `outperf/` hold the exact inputs, ticks, occupancy, adapter, per-process flags and raw outputs. `summary.json` includes every resolved config SHA-256, arm, raw TPS and final counts. Profile arms are excluded from this table. Very short runs test correctness and fixed costs more than sustained throughput.

## 5. Correctness and regressions

| Gate | Result and scope | Evidence under outperf/ |
|---|---|---|
| Locked release, Rust/Naga, Windows | Build and 21 canonical tests passed, including specialized shaders. Generated tiled builds also test round trips. Windows CMD setup passed before and after locking. Actual manager + browser exercised through Playwright, not an unattended interactive desktop session. | build.log, test.log, setup.log, setup-final.log, ../kernel-candidates/*/{test,build}.log |
| Portable, manager and UI | Portable suite, 8 manager tests, ten browser fixtures including real fullscreen enter/exit with square geometry and binary decoding, archive UI, identity, morphology and randomization passed on final runs. Linux-only EGL test not run on Windows. | ui-final.txt, *-final.log, check-ui2.log, random.log, shuffle-retry.log |
| Native controls | Three-world G24 no-op, first and last grouped live packet equality with legacy projection, GPU identity lanes checked at capacity ≤1,024. Full bank import/export, continuation, custom cohorts, override and scoped weights. | smoke/, bank.log, src/main.rs:2798 in source tree |
| Matched private | Final 1,600 samples agree in all 12 processes including streamed observations. Short G256 ticks 0–16 sampled every tick. 5,100 every 300. Canonical tick 1,600 state b00fd551d01a0735 and genome 5d2666bb0fc0c630. | final/*/canonical_trace.json, short/, fastprofile/ |
| Save/restore | Whole vs split at 800 and continuation to 1,600, exact full-file comparison within build plus canonical world A SHA-256 across builds. Additional coverage below. | final/checkpoint-*/verified.json, final/summary.json |
| Alternate configurations | G96 H8 A/B/C, frozen K1 and nonuniform K4, unique private G192 H32 and G512 H32 precursor. See row-specific raw checkpoint flags. | abc/, k1/, k4/, wide/, g512/ |
| Shards and interventions | Two actual shards with forced split passed. Five A/B/C weight edits (private 31/32, frozen cell, cohort and bank) matched through tick 4. Positive-budget mutation passed at G256 and every tick in G24 A/B/C. | shard/, interventions.json, mutation/, mutABC/ |
| Browser isolation | Both 1,200-tick final worlds c14b1d9e266d56d5. Exact coordinates after FP32 round trip, polarity, integer point fields, IDs, hidden/actions, density/resources/reserve and 13 signal planes. | browserBase.json, browserFast.json, tests/consolidation_browser.py |

`FLCP01` canonical world A payload SHA-256 at 1,600

- Cells `0ead0885a8fc1ed880c809038c4e04a052e957eb0bd99791d141dcaa1091a6c8`
- Committed fields `7f01118f5bb715cc0ac05e133993e04ec452772c92c5981888fb82009ab76156`
- Genomes `915b5233510d0e9038580f3b456e19903cb70df9dcb3fc9d6fddf47355a94f4b`

Trace comparisons use native state hashes, population and lifecycle counts, plus the final genome hash. They cannot prove raw equality at unsampled ticks or rule out hash collisions. Exact checkpoint checks digest all canonical bytes independently of build headers. Only A is serialized. Native A/C checks additionally compare reconstructed cells and field bytes. No claim of arbitrary cross-build restoration. `src/checkpoint.rs:6–20,68–88` binds main.rs, specialized shader, geometry, parameter bits, device and layout. The lab fingerprints additional modules externally without relaxing that contract. Retain the creating executable and configuration, adapter, exact source line endings and checkpoint. Resume with that same executable, same physics and `--resume`, a later end tick and a new checkpoint path. There is no migration or bypass. Normal production restore stays on canonical.

Failures were retained. Stencil first disagrees at tick 1, baseline 9f087d71e7118b82 vs 5bdf33517f425060. At tick 320 all three payload digests differ. Equal early populations do not imply equal cells. The precise floating-point or indexing cause was not isolated. Additional rejections from extra, localized by the every-tick diverge run, were identity-unroll at tick 2, neural-hot at tick 1. Two attempted screen launches before binaries existed exited 1 (tiles.log and screen.log), retried after builds as tile32, early and screen2. Old fixtures assumed a removed model selector, stale settings, hidden canvas, manager-only flags or transparent HDR background. A standalone shuffle invocation lacked stdin and its legacy seeded API had been retired. Updated tests use current controls, supported entropy injection and the required catalog. Earlier logs and status history remain included.

## 6. Promotion decisions

| Change | Disposition | Evidence and risk |
|---|---|---|
| FLV3 scratch reuse and browser diagnostics | Integrated | Exact synthetic output, repeated CPU benefit, native browser/JSON pass. No screen FPS claim. |
| Windows locking, trial tooling and regression checks | Integrated | Cleaner separation of candidate generation, comparisons, resume and evidence. Failure prevents campaign success. |
| stripe-fast | Leading isolated candidate | Large measured private G256 benefit, including packed delivery. The 128-tick gate was slower, and wider or short runs do not support general selection. Staging grew 5.48 MB. No production dispatch change. |
| Tiled precursors, spawn16, stripe32, workgroups, other exact screens | Engineering only | Unrepeated, mixed or weaker. See screen table. Tile64 and 128-wide groups did not improve this screen. |
| bank-cache | Reject for this workload | 386.82 → 334.70 TPS, K1 proposal 0.773 → 1.157 ms. Loading up to 12 KiB into each workgroup and synchronizing did not pay. |
| Any divergent screen | Rejected | Never use timing to override an exactness failure. |

Use the explicit lab engine path for isolated comparisons only. `Start-FLUTTER.cmd` always selects canonical. No automatic hardware rule. A separate default would require a reliable scope gate, matched runtime and restore checks and broader evidence on short, wide, other-seed and frozen workloads. Existing checkpoints stay with their original builds.

## 7. Reproduction commands

PowerShell from `maxim/FLUTTER` on the performance branch, or the ZIP's `source` directory with exact test inputs copied from sibling `outperf`. Use a fresh directory for reproduction. Existing output directories are exclusive. The evidence ZIP includes the source needed to run these commands without Git. Windows x64, MSVC C++ tools and SDK, stable Rust, Python 3.14 and Node are expected. Forward slashes in Python paths are intentional. The machine had a working `python` even though sandboxed `py` enumeration was unreliable. Close other GPU jobs.

~~~powershell
# Only for the unpacked source folder, from inside source/
New-Item -ItemType Directory outperf
Copy-Item ../outperf/*.json outperf/
Copy-Item ../outperf/before.js outperf/
# On a Git checkout instead, put the same files in outperf from the evidence ZIP.
cargo build --locked --release
cargo test --locked --release
python tests/run_reference.py
python tests/manager_checks.py
python tests/bank_gpu.py
.\Start-FLUTTER.cmd -SetupOnly
python -m pip install --target outdeps playwright==1.66.0
$env:PYTHONPATH="$pwd/outdeps"
python -m playwright install chromium --only-shell
$env:FLUTTER_CHROMIUM=(Get-ChildItem "$env:LOCALAPPDATA/ms-playwright" -Recurse -Filter '*shell.exe' | Select-Object -First 1).FullName
foreach($t in Get-ChildItem tests/*browser*.py -Exclude browser_fixture.py,consolidation_browser.py){python $t.FullName}
python tests/ui_checkpoint_checks.py
python tests/randomization_checks.py
node --expose-gc tests/live_identity_bench.js outperf/before.js
node tests/live_decode_bench.js outperf/before.js
$base='target/release/flutter-wgpu.exe'
$fast='kernel-candidates/stripe-fast/target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe'
python tools/kernel_lab.py --build --target-dir outspec --variant stripe-fast
python tests/consolidation_browser.py --engine $base --config outperf/setup.json --ticks 1200
python tests/consolidation_browser.py --engine $fast --config outperf/setup.json --ticks 1200
python tests/native_interventions.py --engine $base --candidate $fast
$common=@('--engine',$base,'--adapter','0','--config','outperf/setup.json')
python tools/benchmark.py @common --grid 24 --initial 64 --capacity 128 --worlds 3 --ticks 96 --every 24 --repeat 1 --warmup 0 --modes headless,packed-stream --checkpoint-check --output benchmarks/smoke
python tools/benchmark.py @common --ticks 400 --every 100 --repeat 1 --modes headless,packed-stream,profile --checkpoint-check --output benchmarks/baseline
python tools/benchmark.py @common --candidate $fast --ticks 1600 --every 200 --repeat 3 --modes headless,packed-stream --checkpoint-check --compact-verified --output benchmarks/final
python tools/benchmark.py @common --candidate $fast --ticks 5100 --every 300 --repeat 1 --modes headless,profile --profile-start 5000 --output benchmarks/fastprofile
python tools/perf_index.py benchmarks --output outperf/new-index.json
$opts=@('tools/kernel_campaign.py','--engine',$base,'--adapter','0','--config','outperf/tiny.json','--variants','stripe-fast','--ticks','96','--smoke-ticks','16','--every','24','--repeat','1','--output','outperf/nativeCampaign','--compact-verified','--cargo-cache','outspec')
python @opts
python @opts --resume
# Normal interactive startup after trials
.\Start-FLUTTER.cmd
~~~

For every other trial see `outperf/campaign.json` with full argument vectors, exit codes, raw log and report locations. The lab variant is the segment after `kernel-candidates/` in each candidate argument. Build each once using the same kernel_lab command, changing only `--variant` and using the original cache group if desired. Original targets were `outcache` for built-in screens, `outspec` for stripe32 variants, bank-cache, stripe-fast and forced shards, `outspec2` for spawn16 and stripe-spawn. Sequential builds only per cache. The first builds used Windows default text decoding for generated host source before explicitly selecting UTF-8. Reproduce earlier exact generated bytes using the included `kernel-candidates/<name>/src` with the canonical Cargo files. Do not copy candidate sources over production. Rust embeds main.rs bytes, so Git newline conversion alone can change fingerprints. SHA-256 values identify the measured executables, not a guarantee of byte-identical local relinking.

For the final Windows CMD integration run I used `./Start-FLUTTER.cmd -Task Benchmark -BenchmarkConfig outperf/tiny.json -BenchmarkModes headless -BenchmarkWarmup 0 -Ticks 48 -Every 24 -Repeat 1 -Adapters 0`. Its report lives in `benchmarks/` in the archive and `outperf/launcher-benchmark.log` captures the launcher. The extracted source portable rerun is in `outperf/extracted-portable.log`.

The native benchmark subprocesses use ephemeral authenticated ports. Re-run the harness instead of replaying the recorded port without its paired receiver. To compare raw checkpoints omit `--compact-verified`. This switch removes only newly created direct, middle and restored files after same-build validation and digest logging. Failed cross-build checks can still require a diagnostic rerun retaining those bytes. The historical commands ran before some reporting fixes. Old outputs remain unchanged. `outperf/status.txt` contains numerical exits, including unsuccessful attempts. Build and UI exits are in `builds.txt`, `special.txt`, `spawn.txt`, `fast.txt`, `browser.txt` and `ui-final.txt`. Baseline build/test, launcher setup and manager returned zero. The small native campaign and unchanged resume both exited 0. See nativeCampaign/campaign.json for the command journal and verification status.

## 8. Next iteration, ranked

1. **Qualify the private fast path.** Repeat paired tests across additional seeds, short jobs, G512 H32, mutation-enabled and multi-world cases. Isolate time spent reconstructing private genomes, pipeline startup and end-of-run reads. Compare median and spread, checkpoint hashes and same-build continuation before introducing an explicit adapter/configuration guard.
2. **Profile proposal and spawn.** At maturity proposal still consumes about 60% of measured kernel time. Capture Nsight Graphics Vulkan Shader Profiler data if available. Compare occupancy, registers, spills and transactions before trying ordered sensing fission. A 51-float scratch row would cost 5.1 MB at 25,000 slots. Benchmark the extra dispatch. Keep the same sampling epoch and deposition order. Localize rejected shaders with a first-tick scalar trace before any reuse.
3. **Isolate interactive latency.** Compare hardware-backed desktop Chrome against headless with GPU timing queries and transport traces. Current callback ages are much shorter than browser fetch times. Test typed views or a transferable decoding worker for FLV3, including worker scheduling. Stable live compaction would save at most about 0.68 MB of source transfer per frame at 17,965 living slots before count and scan costs. Preserve stable IDs, visual controls and every requested analytical sample.
4. **Investigate layout and work lists only with measurements.** At roughly 72% occupied, a work list must pay for compaction. Compare compact state with hot/cold identity storage and fixed bins before considering a new traversal. Preserve births, RNG, signed integer accumulation and periodic diffusion. No physical slot reorder.
5. **Scale by independent worlds.** For the planned EPYC 7F32 and three Radeon AI PRO R9700s, schedule one independent queue per adapter, profile separately with RGP, validate same-device A/C and exactness, then tune concurrency. No AMD measurements here. Keep a wgpu upgrade in a separate experiment.

## 9. Return files and evidence index

Send **FLUTTER_PERFORMANCE_HANDOFF.md** and **FLUTTER_PERFORMANCE_EVIDENCE.zip** together. All paths below are ZIP-relative.

- `summary.json` has machine-readable results by trial, raw values, occupancy and setup digests. `outperf/campaign.json` lists launches. `outperf/nativeCampaign/` contains the separate restartable campaign. `outperf/fingerprints.json` records source and executable provenance.
- `outperf/<trial>/` holds config, adapter, manifest, summaries, CSV/JSON, trace, commands, native performance reports, logs and verified checkpoint summaries where requested. Monitor readings are in `outperf/sensors.csv` and earlier `thermal.txt`. Profiler evidence is native timestamp JSON, not an external capture.
- `outperf/retained.json` lists local retained checkpoint paths, byte counts and SHA-256. These files remain under the linked checkout. Compacted files are identified in `verified.json`. No previous runs or checkpoints were removed. The 18 retained checkpoints total 4,596,425,031 bytes. `outperf/large-logs.json` inventories 205 local simulation logs over 100 kB (1,321,603,334 bytes in all). The ZIP retains the raw performance reports and compact canonical traces instead of duplicating those large density signatures. Huge payloads, latest graphical frames, credentials, binaries, build targets, Python packages and dependency caches are excluded. Local path prefixes in logs and commands were normalized.
- `source/` includes the runnable FLUTTER project, `kernel-candidates/` contains generated source and logs, `history/` the three historical reports. `changes.txt` and `implementation.patch` separate this implementation from the pre-existing working snapshot.
- `SHA256SUMS.txt` covers all other members including this handoff. ZIP CRC and per-member hashes were checked after writing. A self-contained ZIP hash would change when inserted. See the delivery message for that value.

