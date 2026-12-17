# Local baseline and verification — 12 December 2026

> Historical peer measurements and `tools/peer_probe` commands are retained as evidence only. The probe and runner were removed on 2026-12-17; they are not current FLUTTER benchmark commands. See [the retirement record](REFERENCE.md).

Input main 5cc3ec8ba5cf5dbd44e265048cacf6d7a713f99c. Existing working edits were retained: F Cargo.lock corrects package 0.15.0 to 0.16.0, Y rnn.rs accepts CRLF markers, Y dashboard lock modified. [SHA-256 inventory](evidence/sha256.json) includes these files, pre-transport F shaders and peer WGSL templates. Original F sim.wgsl SHA-256 07113D22C8CCF959CA9018DD542F38E07C859D2DC4A48691379944D075640E3E. Live shader unchanged. The branch alone lacks these local adjustments. For a pristine clone align the F package version in the lock before --locked builds and use LF peer shader inputs or the CRLF fix. No dependency upgrade.

Windows 11 Pro build 26200, 15.8 GiB visible RAM, ~804 GB free disk at start. Rust 1.100.1, Cargo 1.100.1, Python 3.14.7, Node 24.19.0. wgpu 0.19.4 vs 24.0.5. NVIDIA GeForce RTX 4050 Laptop 6141 MiB, driver 591.59, adapter 0 Vulkan. F also enumerated DX12 aliases 1/3, CPU 2, GL 4. No running simulation at start. Board use 2272 MiB at idle, 60°C, 5% GPU. One G128 sample 78°C, 56.54 W, 2640 MHz and 2887 MiB total. No sustained throttle diagnosis. vulkaninfo reported maxStorageBufferRange 4294967295, maxBufferSize 2^40, 1 ns timestamp period. F --limits reports binding 2147483648, storage buffers/stage 1048576, max buffer u64::MAX, timestamps available. Peer binding 2147483647. API ceilings are not free VRAM.

## Reproduce from maxim/FLUTTER

Use fresh output folders. The benchmark was invoked directly through the launcher’s Python entry point to avoid setup writes. Sandbox loopback error 10013 invalidated the initial attempt. All published six-mode runs used working loopback. The pre-existing release executable also needed normal Windows permissions to replace.

~~~powershell
cargo test --locked --release --target x86_64-pc-windows-msvc
cargo build --locked --release --target x86_64-pc-windows-msvc
target/x86_64-pc-windows-msvc/release/flutter-wgpu.exe --list-adapters
python tools/benchmark.py --grid 128 --initial 6144 --capacity 12288 --hidden-size 8 --ticks 4000 --every 200 --repeat 2 --output target/base128
python tools/benchmark.py --hidden-size 8 --ticks 1000 --every 200 --repeat 2 --output target/base64
python tools/benchmark.py --grid 256 --initial 24576 --capacity 32768 --hidden-size 8 --ticks 400 --every 200 --repeat 2 --output target/base256
python tests/peer_ecology.py target/ecobase
python tests/peer_ecology.py target/ecoafter compare
python tests/gpu_fork.py target/proof
python tests/batch_bench.py target/post
python tests/windows_memory.py target/memory
python tests/replay_baseline.py target/verify
~~~

The first ecology series used the same script supplied on stdin before edits, with no daughter option. Its quick row overlays Quick geometry on Morphology lab. The separate gpu_fork quick row uses the actual DEFAULT + Quick validation preset. Tests on the modified source use the new option's legacy default.

## Baseline measurements

Three no-op worlds per device, seed 42, H8. Medians in world-clock ticks/s, two rotated repetitions, all 36 completed with exact no-op controls and identical terminal state and genome hashes within each size. Live target 20 Hz, actual sample counts vary with wall time. Headless includes analysis, disk writes and final genome comparisons. Different durations prevent a pure size scaling inference. The first failed stream suite warmed G128, other sizes had no dedicated excluded warmup. Peer CPU compilation overlapped some initial runs.

|G / ticks|Headless|Legacy live|Packed file|Packed stream|Ungrouped|Legacy submit|Final live per world|Approx. aggregate live steps/s headless|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|64 / 1000|540.35|583.74|632.35|497.28|542.93|523.54|968|1.69M|
|128 / 4000|215.41|195.32|202.78|203.89|206.56|204.81|4542|2.81M|
|256 / 400|56.24|54.75|56.76|58.95|57.31|58.95|12992|3.14M|

Estimates use mean of sampled populations including endpoints ×3×median TPS. All start at 0.375 cells/texel. G256 capacity density 0.5 vs 0.75, immigration period held at 48, source count reaches 48. [Trajectories](evidence/trajectories.json), raw CSVs [64](evidence/g64-results.csv), [128](evidence/g128-results.csv), [256](evidence/g256-results.csv), matching config and summary files in evidence/. G128 A 6144 + 9981 + 57 − 11640 = 4542, 524 lineages. First headless 18.37 s included 13.89 s queue drain, 1.29 s submission, 2.39 s analytical read/decode and 0.63 s encoding/publication. Analytical staging 6,144,000 B/world, grouped live staging 1,769,472 B. These CPU intervals include waiting. No per-pass GPU timestamps.

## After integration

[Final release replay](evidence/replay.json) used three worlds with batch 8 and final-only file publication at all three sizes. Every state and full-genome digest reproduced the original reference. The replay script also compared the archived seed controls and checked that all 36 input rows completed.

[Paired comparison](evidence/batch.json), same G128 config and final ea90bbff1bd3b86a / 7677a548a001217d. ABBA one-step 470.52, 466.31 vs batch eight 459.55, 446.17. Submissions 4000 → 500. Batch median ~3.3% slower. Large between-session drift including the earlier sandboxed headless 224.12 and packed-file 446.55 makes a before/after speedup claim unsound. One post packed-file run 435.83 TPS, p50/95/99 live pack/read/publish 4.93/17.68/45.37 ms. [Minimal analytics](evidence/memory.json) one G128 world 1892.29 TPS, same hashes, 293429248 B peak working set, 2384 MiB peak sampled board use. Includes tick zero and final analytics, no pure compute-only or kernel isolation.

[Ecology before](evidence/ecology-before.jsonl) and [after](evidence/ecology-after.jsonl) G64 one world, ticks 1000, interval 100. All four controls reproduced both hashes. Seed 42 interval 250 gives identical hashes but neighbor retention including deaths changes 0.480 → 0.26. Seed 42 H8/16/32/64 populations 968/949/963/973 at budget 0.6, retention 0.480/0.478/0.473/0.480. Clonal 1050 and 0.63, scarcity 221, steady 1489, no resource decay 1239. Frozen, fresh, unaligned and neutral chemistry rows included. Paired seeds 42/43/101/102 mean retention reset 0.4798, copy 0.4719, ±0.08 daughter noise 0.4738. Holdouts evaluated without tuning. These are short screens with varying population, no evidence for improved organization. Peer suite overlap makes post ecology timings unsuitable for ranking.

[Exact fork](evidence/fork.json) Quick preset all three e029ced4127a2051, wire checked. Restored tick 2000 with different cadence and batch boundaries produced a byte-identical tick 2037 checkpoint to uninterrupted A. Wrong seed and corrupt payload rejected. B slot 53 born 0, resolved weight 624, 00000000 → 3c23d70a. First neural, motion and field changes 2001, first population and founder difference 2032. Final populations 1129/1130/1129. A/C identical state 1663f45e747c0a51 and exact genomes, B 577063eab2649259. Single-step ledger 64×(2048−8) + 576×(32+2) − 7 emission = 150137 units. This isolates uptake and emission. Complete dynamic sink/clamp accounting remains open.

## Peer measurement and checks

From yannik ran cargo test --release --locked -p sim-core --no-run and cargo build --release --locked -p sim-core --example bench. Started cargo test --locked --release -p sim-core -- --test-threads=1. Stopped after more than ten minutes, with checkpoint continuation, damage/header and fan-in tests passing. The queued stock 250k/1M example did not run. Instead linked [standalone probe](../tools/peer_probe/main.rs) against the built release sim_core rlib using rustc --edition 2024 -C lto=thin -O with dependency and Windows import library paths. A separate manifest is provided for cargo run --release --manifest-path tools/peer_probe/Cargo.toml --target-dir target/peer. No dependency from the FLUTTER engine to Y.

[Probe](evidence/peer.csv) G64 seed 42 H8 1536/3072, target 2400, three radius-six sources, dt 1. After 100 warmup ticks 1736 alive, then 900 measured ticks with stats every 100, ending 1875. Batches 8/32 measured 7558.74/6923.57 TPS, identical BLAKE3 and zero reported nonfinites. Separate 30-tick unity-conversion test 6566.497 → 6554.332 within floor-loss bound 90. F same geometry and cadence baseline 2309.55 TPS ending 968 with much heavier analytics. Neither energy units, population regulation, readback cost nor physical time are calibrated across models. No causal speed ratio. Peer dashboard, full viewer/server suite and Python evaluator untested.

## Validation scope

cargo fmt --check, cargo check --locked, cargo test --release --locked (14 tests, explicit MSVC target), clippy (12 warnings including chunk iteration and simplifications), python tests/run_reference.py, manager_checks.py (6), profile_cpu.py, node --check for web scripts and node tests/morphology_checks.js. [CPU fixture](evidence/cpu.json) measured lower parser allocation but slower parsing. Headless Edge with Playwright 1.66 and SwiftShader passed browser_mock_checks.py, optics_browser_checks.py and ui_checkpoint_checks.py after updating stale fixture metadata, overlay selection and collapsed settings. Forced compare fixture at 1440×1000 ~23.5 paint calls/s over 36 calls, not hardware display FPS. [Search](evidence/search.csv) extended one to two trials and restored an archived candidate. No unverified claims about functional membranes, independent replication on AMD, or cross-vendor exactness.

## December 2026 integration milestone

The historical inventory and measurements above remain the comparison baseline. Current source and build fingerprints are embedded in the new machine-readable evidence files. The preserved H8/H16 full-layout reference hashes still match the compact device layouts, and the current-build GPU fork test reproduced checkpoint continuation and the deterministic intervention trace.

The refreshed matched architecture run used adapter 0, Vulkan RTX 4050, G128, three worlds, 800 ticks, one excluded 64-tick warmup per layout and three alternating repetitions. H8 full/compact median throughput was 517.90/611.37 ticks/s (+18.05%); total allocated engine GPU buffers were 124,711,512/116,453,976 B (−6.62%). H16 full/compact was 360.44/331.60 ticks/s (−8.00%), with 235,598,424/228,520,536 B (−3.00%). Exact state and genome pairs were H8 `b0bdd830382444ab` / `f3fcc0131c01a1ee` and H16 `4ea65087fe17ff3f` / `41271a96c14bab0e`. Both live FLV1 comparisons were byte-identical. The refreshed H8/H16 changes versus the prior run show median variability; the raw repetitions and profiles are in [architecture-compact.json](evidence/architecture-compact.json).

The `--gpu-profile` smoke run used separate 16-tick warmup and 32-tick sample windows. It reported actual timestamped kernel distributions per phase; sample counts and p50/p95/p99 are kept in the evidence JSON. Host-observed map latency is kept separate from kernel time. In the H8 smoke, live readback p50/p95/p99 was 2.136/42.064/42.064 ms, while analytical p50/p95/p99 was 1.809/3.603/3.603 ms. Those short-run tails include device queue wait and must not be read as kernel latency.

The RTX 4050 Vulkan 840,000-slot H8 run exercised two genome shards: 2,170,560,000 logical genome bytes, 2,359,798,468 GPU-buffer bytes and 147,750,912 staging bytes. It completed one tick and full logical genome hashing; the low observed throughput includes this large initialization and readback and is not a simulation-performance measure. See [sharded-capacity.json](evidence/sharded-capacity.json).

A refreshed G128/H8/4,000-tick memory sample reproduced the historical `ea90bbff1bd3b86a` state and `7677a548a001217d` genome hashes. It reported 2,405.90 ticks/s, 289,107,968 B peak process working set, 1,954 MiB maximum sampled board use, 38,817,992 B engine buffers and 9,977,856 B staging buffers. This is a single run, not a before/after throughput claim. See [memory-final.json](evidence/memory-final.json).

The local manager mock now covers checkpoint creation/listing/restore, mature fork metadata and compatible search extension with optional trial checkpoints. `tests/manager_checks.py` passed with loopback enabled. The browser-specific `tests/ui_checkpoint_checks.py` could not run because Playwright is not installed. Node syntax validation passed.
