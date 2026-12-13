# FLUTTER v0.27 — Responsive Observation

## Scope and release gate

This package targets the supplied v0.26 RTX 4050 Laptop GPU report rather than changing the biological model. It retains one FLUTTER engine, the same physics, exact controller/identity equations, resource and lifecycle rules, genome semantics, field resolution, UI presets and configuration schema. Production `sim.wgsl`, `live.wgsl`, `bank.rs`, `checkpoint.rs`, Cargo files and config/environment modules are byte-identical to the supplied v0.26 ZIP. `main.rs` has observation/diagnostic changes, including the host scheduling of identical tick submissions. The native engine has **not** been compiled or run in the current environment. The Windows launcher must pass its normal Cargo tests, and native replay and benchmark comparisons are mandatory before describing the changes as exact or faster on hardware. No candidate shader is activated by default.

## Evidence from the user's run

Raw report: `evidence/v027/user-rtx4050-v026.json`. Derived values: `baseline-derived.json`.

- 7,457 ticks / 44.794 s = 166.473 ticks/s; 25,000 slots, 11,250 founders, H16, one simulated world, four founding cohorts with **mutable private genomes** (`frozen_bank=false`), 291 MB genome buffers of 318.25 MB persistent device allocation. Do not silently turn on frozen banks as a performance optimization; that would alter inheritance.
- Early GPU timestamp window (32 steps from 16): sum 4.145306 ms, propose 2.968522 ms (71.61%), spawn 0.445921 ms, settle 0.390764 ms. Not a measurement of mature-world GPU utilization or bandwidth saturation.
- 256 published live samples = 5.715/s. Legacy reported live latency p50 356.953 ms, p95 428.618 ms. Inspection of `PendingReadback::finish()` shows the old metric also included retirement delay and CPU copying; it was not a pure GPU map latency measurement.
- 39 detailed snapshots and 537.14 MB JSON = 13.77 MB per snapshot on average. 974.88 MB total stream payload = 21.76 MB/s. Snapshot recording was off. Queue-backpressure time was 36.50 s (overlaps GPU work; not an additive GPU time).

## Implemented host and UI improvements

1. `src/main.rs`: keep the map callback result and host callback timestamp. Poll pending frames nonblocking, publish ready frames FIFO rather than requiring two subsequent scheduled samples. Cap pending ordinary live frames at two; if both slots are busy, skip only the new **observation**, not a tick or a scientific sample. Pause/terminal live frames retire rather than drop. Drain the queue every four ticks during live observation (`--interactive-queue-ticks` allows 1–32; values are clamped); headless keeps the old 32-tick drain and batching conditions. Changing view mode has a transient polling interval. More frequent drains may reduce maximum TPS; measure tradeoffs rather than promising a speedup.
2. Direct mapped-memory live packing via `finish_with`, no intermediate full readback vector. Single-world live packets are assembled into the final buffer instead of copied from a second section vector. All FLV2/FLV3 record bytes, original cell IDs, ordering and per-world counts remain the same by design. Multi-world sections remain ordered; the old native packed-vs-legacy validation is retained. GPU-to-host transfer still includes allocated dead slots; no GPU compaction has been implemented. Native exact wire comparison remains pending.
3. `tools/launch.py` + Performance tab: separate observation policy (`auto`: 2,000 ms minimum for single-world runs, 750 ms for matched; `detailed` 750, `balanced` 2,000, `sparse` 5,000). This is a minimum wall-time interval **in addition to** the existing every-N-tick eligibility, not a guaranteed sample rate. Recording retains fixed tick cadence, and start/end/pause/intervention samples remain forced. Explicit alternate policies change the density of observation/trace/morphology samples, not the physics. Detail refresh creates a coalesced local request while running; next host control poll consumes it. A paused run already has a committed detailed snapshot; refresh is disabled there. Inspector/fields/morphology remain full-resolution at the most recent analytical sample. This is not yet a binary analytical protocol or on-demand per-cell RPC. Ordinary live frames provide positions/visual state; full analytical telemetry has not been replaced by GPU reductions.
4. Conditional ETag requests for analytical frames. Use returned ETag, not the status poll's possibly stale version. Older clients without `after` work unchanged. Browser metrics accumulate fetch/JSON, decode/ingest, analysis/UI and JS redraw durations, sample counts and payload sizes (HTTP content length; status size fallback). Export independently of native final report. Browser rates are lifetime averages for the observed run, including idle/paused/hidden periods, not GPU completion timings. Existing per-second redraw/live HUD remains.
5. Configurable 32-step native GPU profiling window, default 16–47. `--profile-start-tick` or Performance > Profile start tick; e.g. 5,000 captures steps 5,000–5,031 provided the run reaches them. Requested window and sample counts are included in the report. Compare mature-world measurements with early measurements separately.
6. `web/optics.js`: HDR fluorescence instance partition detects the overwhelmingly common no-overlay-ring case and borrows the original input array. Mixed rings preserve exact order and contents. Synthetic paired Node.js benchmark (`tests/fluorescence_partition_bench.js`): 15k ringless instances 1.994→0.031 ms; 100k ringless 13.484→0.234 ms; 100k with one ring per 1,000 instances 13.220→13.231 ms; all rings 12.881→12.846 ms. Exact array equality, including mixed rings, tested. This is one CPU subroutine, not whole redraw time or measured HDR GPU FPS. Raw nine alternating paired samples in `evidence/v027/fluorescence-partition.json`.

## Native report v2

`live_readback_latency_ms_p50_p95_p99` now ends at the host map callback; this includes queue wait and polling cadence, but excludes delayed retirement. **Do not compare this field directly to v1 latency as a speedup.** `live_publish_age_ms_p50_p95_p99` covers scheduling to publication (including packing/local write); it does not measure browser display latency. Added actual live/analysis samples per second, separate stream byte counts including packet framing, skipped-busy live requests, maximum pending live frames and manual detail requests. Benchmark CSV and summary report include publication p95 (v2 only), sample rate and volume; version is explicit. Total stream bytes include both packet types. Headless/packed-stream benchmark arms still intentionally retain exact sampled tick cadence to check hashes; a live UI run has different observation scheduling and is complementary evidence.

## GPU kernel laboratory

`state-cache` keeps the existing recurrent/identity state in a local array for repeated matrix rows and identity modulation. `neural-hot` combines `stencil`, `unroll` and `state-cache`. They preserve the intended order of scalar sums and do not quantize state. Actual register promotion, spill pressure and numerical identity are unknown until native WGSL compilation and GPU execution. Existing `wrap`, `stencil`, `unroll`, `acc-soa` and `combined` remain available. No change to production kernels, no private-genome COW or cell-state SoA yet. Profile `propose` first and only promote a candidate with exact state checks and repeated measured improvement; register caching can regress due to spill pressure. No automatic promotion.

## Native testing on your RTX 4050

1. Extract to a **new folder**, retain the old version and runs. `./Start-FLUTTER.cmd -SetupOnly` runs portable tests, Cargo tests and builds the engine. A native failure is a blocker; do not bypass the test.
2. Start the new version, import the exact named setup used for the supplied report, keep the same world, seeds, genome inheritance, renderer, GPU, and speed. Enable GPU profiling at 16 for comparison, or 5,000 for a second mature profile. Run approximately 45 seconds, then Stop normally. Export native performance JSON and browser diagnostics. Record actual observed smoothness, renderer status and live samples/s. Repeat with `Detailed` policy to isolate queue/packing changes from sampling cadence, then compare `Auto` and `Sparse`. The native v1 latency is closest to the new publication-age metric but definitions still differ. Run both versions with the same settings, same thermal/power conditions, no concurrent GPU workloads; report losses in headless/interactive throughput as well as improvements in responsiveness.
3. Exact benchmark cross-build (current executable is baseline; v0.26 is candidate for harness naming only):

```powershell
.\Start-FLUTTER.cmd -Task Benchmark `
  -BenchmarkConfig "benchmark-setup.json" `
  -BenchmarkCandidate "C:\path\to\v026\FLUTTER\target\x86_64-pc-windows-msvc\release\flutter-wgpu.exe" `
  -BenchmarkModes "headless,packed-stream,profile" `
  -Ticks 2000 -Every 200 -Repeat 3 -BenchmarkCheckpointCheck
```

Run from v0.27 with the real v0.26 executable path and exported setup file. The harness keeps config, seeds, adapter, hashes and final canonical checkpoint payload comparison; candidate checkpoint checks restore within each build, not across fingerprints. Also run a small A/B/C no-op with `-BenchmarkWorlds 3`. The standard benchmark includes fixed analytical samples; compare actual UI reports separately.

4. After the baseline host comparison passes, test GPU kernels individually:

```powershell
py -3 tools/kernel_lab.py --variant state-cache --build
.\Start-FLUTTER.cmd -Task Benchmark `
  -BenchmarkConfig "benchmark-setup.json" `
  -BenchmarkCandidate "kernel-candidates\state-cache\target\x86_64-pc-windows-msvc\release\flutter-wgpu.exe" `
  -BenchmarkModes "headless,profile" `
  -Ticks 2000 -Every 200 -Repeat 3 -BenchmarkCheckpointCheck
```

The `kernel_lab.py` candidate directory must not already exist. Test frozen and evolving configs separately, several seeds and power-of-two and non-power-of-two grids, H8/H16 and where used H32. A single sampled hash match is insufficient to prove general equivalence.

## Validation and outstanding blockers

Portable suite passed. Eight actual HTTP manager tests with mock engine passed, including policies, manual request, profile tick validation, conditional frame responses, pause/resume, recording and run lifecycle. Chromium mock Performance workflow passed (diagnostics display/download, manual refresh, profile tick, policy, setup export, summary import), as did Development and named setup workflows. The old general `browser_mock_checks.py` fixture is missing current environment metadata and fails before config mount; the same missing `environments` property and `meta.environments.categories` dependency are present in v0.26 source. Its failure is retained, not counted as passed. Node partition microbench passed exact equality. No Rust/Cargo or hardware GPU in this environment. No claim of actual native improvement, numerical replay or checkpoint compatibility between builds. The strict checkpoint fingerprint hashes the whole main.rs: old checkpoints require old executable. Universe continuation pins manager source too; retain old release for old archives. Original reference sources absent. GPU cell SoA/AoSoA, COW genomes, GPU active-list compaction, native renderer, and binary detailed data remain future work; do not assume memory/bandwidth gains from these yet.
