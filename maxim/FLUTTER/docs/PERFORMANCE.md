# Performance checkpoint 0.16

## Current changes and measured results

The simulation shaders and ecological configuration defaults are unchanged from v0.15. The host groups compact live readbacks on each physical adapter: A/B/C on one adapter use one submission/map/wait for the packed frame rather than three. Distinct adapters retain separate operations. This still synchronizes GPU/CPU and uses a larger combined staging region. `--ungrouped-live` restores the previous path; a small validation run compares the complete packed wire packet against the original full-state path. The benchmark includes a sixth mode, `ungrouped-live`, to isolate this optimization. Native tests and actual state/hash equivalence must be checked locally.

The discovery scorer streams morphology records instead of retaining every sample, and the same-density uniform references are processed one at a time. The pair search visits each occupied-bin pair once; brute-force tests check identical periodic neighbor pairs. The browser caches unchanged field rasters, uses a bounded cache for repeated uniform-reference calculations, avoids unnecessary terminal live polling and reports CPU draw time.

A synthetic portable CPU profile (8,192 cells, grid 128, 32 samples; see `CPU_PROFILE.json`) measured median pair-search time 65.67 → 57.40 ms, and peak traced Python allocation for scoring-log parsing 78.23 → 4.43 MiB. The parser-only result excludes the second streaming morphology pass, is not total process RSS, and is not a GPU or end-to-end speedup. Reproduce with `python tests/profile_cpu.py --help` (compare against v0.15 as documented by that script).

## Previous checkpoint (0.15)

## Behavior contract
Both WGSL shader files are byte-identical to 0.14. Ecology defaults, neural architecture, seed and tick ordering are preserved by design. Independent worlds sharing a GPU are encoded into one command buffer per tick rather than one each. Distinct adapters remain separate. Cross-version GPU state equality has not been tested here; final state/genome hashes in the benchmark provide a local check of alternate host paths, not a proof of cross-version equivalence.

## Interactive transport
The manager opens a loopback TCP listener with a random producer token. Frames consist of kind byte, little-endian length and payload. One latest analytics JSON and one compact FLV1 binary live frame are retained per run. A maximum frame size is enforced. The synchronous transport can still backpressure; this is not zero-copy or asynchronous GPU readback. Interactive snapshots are throttled to at least 750 ms apart in addition to the tick interval unless recording is enabled; early intervention, pause and final samples bypass this. Sampled diagnostics and group tracking can therefore differ even for identical physics. Recording saves the latest analytical JSON and summary logs, not a sequence of full frames or checkpoints. Config, control flags, logs, final performance report and small GPU smoke-test artifacts still use disk. Export before restarting or closing the manager. Study/discovery retains exact tick summaries and final frame. Live payload stays at 48 bytes per slot.

## Host and rendering changes
- Grouped same-adapter submissions; `--legacy-submit` switches back for matched tests.
- Direct cell decoding instead of duplicate full cell-vector allocation. Hidden-state serialization uses fixed inline storage.
- Final genome comparisons stream 4 MiB chunks rather than reading three full arrays at once. Pairwise byte equality is preserved; optional FNV digest for benchmark comparison.
- Control-file polling at 50 ms, browser playback buffer capped at 12 instead of 64, cached interpolation pairs, hidden-tab polling suspended. Neighbor-link analysis only runs when enabled.
- Soft overview uses subpixel coverage approximation for biological points. Motion coherence uses local velocity-vector agreement and sample count. Tracked groups colors actual detected density components and highlights persistent IDs. Both are sampled analytics, not physical bonds, and do not affect the engine.

## Benchmark
Stop other workloads on the same GPU. Run:

```powershell
.\Start-FLUTTER.cmd -Task Benchmark -Grid 128 -Initial 6144 -Capacity 12288 -HiddenSize 8 -Ticks 4000 -Every 200 -Repeat 1
```

Compare headless, legacy full-record live readback, packed file live readback, packed in-memory stream, per-world legacy submission, and ungrouped live readback. All three worlds use the same adapter and no intervention. Exact tick-based analytics retained. Check `all_complete`, `compared_state_hash_match`, `median_ticks_per_second` in summary.json; results.csv contains timings, bytes and submissions. Benchmark runs without browser, and stage timing is CPU wall time including waits, not GPU timestamps. No speedup claimed until measured on hardware.

Future work: GPU timestamps, asynchronous double-buffered readback, smaller analytical binary summaries, GPU-side reductions, active-slot compaction, coalesced neural layouts and weight sharding. Treat any simulation arithmetic changes as separate controlled experiments.
