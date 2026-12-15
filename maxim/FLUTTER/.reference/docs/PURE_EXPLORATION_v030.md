# FLUTTER v0.30 — Pure Exploration & Iteration

## Baseline and evidence

Use the source directory in the uploaded `FLUTTER_PERFORMANCE_EVIDENCE.zip` as the authoritative latest local-agent implementation (source commit 4504ceed289ac188c824b290ecb77b6962f54864 as reported), overlaid on the complete supplied `FLUTTER(2).zip` project. Five overlapping files differ between the uploads: benchmark.py, bootstrap.ps1, kernel_campaign.py, kernel_lab.py and web/app.js. The evidence source wins for all five. No peer source changed. The original missing `sources/` gap remains. The local agent handoff and selected exact reports are in `docs/evidence/v030/native-agent/`; the user's original evidence ZIP is the full historical record.

Historical native RTX 4050 Laptop, G256 H16 private four-founder setup, capacity 25,000, effective mutation budget zero: `stripe-fast` median 208.21 vs 167.09 TPS headless (+24.61%), 206.34 vs 157.96 TPS packed (+30.63%), n=3 matched runs, final canonical payload equality and exact same-build continuation. Single mature pair 238.34 vs 171.64 TPS, proposal 2.306 vs 4.303 ms. Headless Chromium redraw remained ~3.9 Hz; not a desktop FPS measurement. Short, wider and frozen tests mixed; no automatic fast-path selection. `stencil` diverged at tick 1, `identity-unroll` tick 2, `neural-hot` tick 1. Cooperative bank caching regressed. Do not retry them without a specific new hypothesis. No hardware counters measured; a timing difference alone does not establish DRAM saturation or register spilling.

## Production observation policy

Default single-world GUI exploration uses on-demand detail (`--analysis-on-demand`); ordinary FLV3 live observation stays enabled, and FLA1 details are emitted at the initial, pause, final, and explicitly requested committed ticks. `Sample details` is accessible next to view controls. Snapshot-based charts, field overlays, morphology and inspector reflect the last detail tick, not the live display tick. The display reports its own tick and visible population. To restore periodic details select Auto (2 s single/0.75 s matched), 0.75, 2 or 5 seconds in Performance before Start. Matched A/B/C never uses on-demand-only sampling; it retains scheduled intervention and control samples. Recorded snapshots retain exact tick cadence; benchmark/headless and Universe jobs retain their existing explicit scientific output contracts.

- Default manager runs use a temporary working directory, deleted on restart or manager shutdown; no persistent run archive, simulation log, bank export, snapshot, checkpoint or performance report. Startup GPU validation still uses temporary headless output; successful scratch validation directories are deleted if not recording/diagnosing. Runtime pause/stop/view/analysis control files are transient, not telemetry; OS/browser caches and build products are outside this policy. A crash can leave temporary files. This is not a literal disk-free mode.
- Save diagnostics (or GPU profiling) explicitly archives native performance and logs. Record analytical snapshots explicitly archives sampled output and sample logs; it does not implicitly opt into the final performance report. Save checkpoint archives run metadata and exact world A state. Frozen bank JSON is archived with explicit diagnostics, recording, or checkpoint options. All three are independently selectable.
- Normal error output is retained as a bounded 16 KiB in-memory tail; the status exposes the final 6 KiB on failure. `Download run ZIP` can reconstruct config/recovery and the last committed FLA1 snapshot on demand, even in a transient run. This does not save the live state or an exact checkpoint. Press Sample details first if you need a more recent analytical sample. Temporary run data cannot be recovered after restart.
- `--no-report-file` skips final performance report construction and writing and suppresses terminal streamed summary JSON; explicit headless scientific traces are not suppressed. Timing sample vectors remain bounded (first 4096 for live and analysis); existing in-memory metrics still run. No physics equations or seeds changed.
- `FrameStream.newer` uses a condition variable and bounded 250 ms latest-only wait; viewer permits one fetch in flight, requests the next sample with `wait=1`, polls eligibility every 25 ms. No unbounded frames queue. Legacy clients continue ordinary polling. Fetch latency now can include intentional long-poll waiting, so it is not directly comparable with previous fetch metrics.

## CPU renderer and ingestion changes

A frame pairing already walks the previous frame in stable identity order. Its aligned previous row references are now reused directly during each interpolated redraw, rather than rebuilding the identity key and searching a Map for each particle. Map semantics remain available for other overlays, selection and legacy frame paths. Coordinates use the same torus arithmetic and multiplication order, directly in scalars. Ingest builds the stable-ID Map and smooths neural chroma in one pass, reusing the fresh projection pair. No shader/color model change, no state quantization. The prior observation source is included solely for a reproducible CPU microbenchmark.

`node tests/live_pair_bench.js` — 12 alternating measurements after five warmups at each population, paired synthetic cells including stable identity, death/rebirth and wrap. Exact reference positions, chroma and decoded object equality. Median at 18k: redraw interpolation/coordinates 6.386 -> 2.798 ms; ingest 11.516 -> 10.312 ms. At 60k: redraw 28.719 -> 9.383 ms; ingest 51.220 -> 51.082 ms. The latter ingest change is negligible. Synthetic Node CPU stage only; no full rendering, transport, FPS or GPU TPS claim. Raw samples are included. Browser native rendering remains a major next target; use actual desktop Chromium diagnostics, GPU timings and long-task/transport traces to find the next bottleneck.

## New isolated GPU experiments

`stripe-copy4`, `stripe-copy8`, `stripe-copy16`, `stripe-copy32` extend stripe-fast with a branch outside the offspring weight loop for exactly zero effective mutation (or copy-only private mode). Copy FP32 weights directly when mutation is impossible. The mutating/reinitializing path retains the original RNG and arithmetic; traits still follow the original loop even when trait mutation is zero. Only lane 0 updates child and traits. Each lane handles k=lane+n*lanes; host dispatch matches the lane count; banked reproduction retains one lane and returns before private weight writes. The aim is to cut unnecessary hashing and tune the work/parallelism tradeoff. Generation and integer coverage passed; native compiler validation, exactness and performance remain pending. Do not switch production based on this alone.

The local agent's original stripe-fast remains available in the lab. For an explicit test (new v0.30 generated host, not the prior measured binary):

```powershell
.\Start-FLUTTER.cmd -SetupOnly
py -3 tools/kernel_lab.py --variant stripe-fast --build
py -3 tools/launch.py --engine kernel-candidates/stripe-fast/target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe
```

Generate once per fresh project/candidate output directory. Stop other GPU runs. This launches the same application and schema using the candidate; normal Start-FLUTTER.cmd selects canonical. No automatic hardware rule; retain creating executable for checkpoint restoration. Native campaign against the exact historical setup:

```powershell
py -3 tools/kernel_campaign.py --config docs/evidence/v030/native-agent/setup.json --variants stripe-fast,stripe-copy8,stripe-copy16,stripe-copy32 --ticks 1600 --every 200 --repeat 3 --compact-verified
```

Test mutation-enabled and frozen controls separately, across seeds and geometry. No automatic promotion. `stripe-copy4` is also available for smaller lane count screening. Use matched samples, final genome hash, raw canonical checkpoint digests, and same-build continuation. Compare candidate results against the current canonical and stripe-fast, not merely historical TPS. Preserve failing results. For a meaningful performance comparison, use repeat count >=3 and mature profile windows; avoid thermal/startup confounds. Do not equate exact final hash alone with proof of every unsampled tick.

## Native acceptance for changed observation policy

```powershell
.\Start-FLUTTER.cmd -SetupOnly
py -3 tests/native_observation_policy.py --engine target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --grid 64 --ticks 256 --every 32 --checkpoint-check
```

Explicit command uses a temporary run per arm, matched finite ticks and final hashes; verifies full raw payload digests if requested, asserts correct analysis packet counts and no unexpected output files. It writes optional checkpoints only when requested, deletes its temporary files, and prints JSON to stdout. Timing includes final hashing, separate checkpoint validation if requested, and setup/teardown process time; not a long-running mature benchmark. No native run performed here.

## Validation / blockers

Portable reference suite passed (including all generated kernel variants and mock campaign retry). The campaign fixture now supplies deterministic mock compiler version strings; the real resume guard still checks actual compiler versions. Ten real HTTP-manager mock-engine tests passed including transient mode, on-demand requests, error logs, explicit diagnostics, archive export and bounded latest-only waits. Five Chromium mock fixtures passed (performance, wire, developmental, seed, setup). The older native browser check now explicitly enables diagnostics/Auto for its historical comparison, but has not been run natively here. Native compile/WGSL validation, runtime policy test, actual render FPS and candidate throughput are all pending: no Rust/Cargo or hardware GPU in this environment. No claim of parity with the original reference or AMD execution.

The canonical `sim.wgsl`, `live.wgsl`, bank, checkpoint and FLA1 encoding modules are byte-identical to latest local agent source. `main.rs` changes host observation flags and scheduling only, but the strict existing `include_bytes!("main.rs")` checkpoint ABI digest changes. Keep the prior v0.29 and stripe-fast executable/source for existing checkpoints. Universe manifests also pin manager source. No migration or validation bypass. Historical native results apply to the exact prior builds, not automatically to v0.30. The canonical production engine remains selected. No numeric changes to physics, FP32 weights, lifecycle or presets.
