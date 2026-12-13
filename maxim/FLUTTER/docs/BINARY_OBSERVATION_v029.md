# FLUTTER 0.29 — Binary Observation

## Evidence from the user's latest run

See `evidence/v029/latest-run.json`, previous reports under `evidence/v028/`, and the normalized report comparison. RTX 4050 Laptop, one world, 25,000 slots, four mutable founding cohorts: 47,365 ticks / 288.049 s = 164.434 TPS. Live publication 14.560 Hz, median publication age 24.285 ms, no busy drops. Approximately 4.167 ms summed GPU pass means, with propose 3.000 ms (72.0%). This is production observation, not a candidate benchmark. It is not a controlled comparison with the longer previous run. 7.220 GB live stream, 1.663 GB detailed analytical stream, 8.883 GB total. Data totals are cumulative, not resident memory. Genome storage remains 291 MB and the compute bottleneck is unchanged.

## Implemented: FLA1 analytical packet

- Four ASCII bytes `FLA1`, little-endian u32 metadata length, UTF-8 JSON metadata, zero padding to a 4-byte boundary.
- For each world in metadata order, `population` point records of exactly 220 bytes each; then sixteen `grid*grid` field planes, each with 32-bit elements. Three unsigned planes (density, resources, reserve), then thirteen signed signal planes. The signed i16 actions/hidden arrays are **already quantized analytical observations** from the old JSON path, not authoritative FP32 state. No additional precision reduction is introduced. Coordinates/velocities/polarity retain their exact binary32 values; these may differ in JS at sub-FP32 precision from the shortest decimal strings in old JSON.
- Record offsets: x/y/vx/vy 0..15 (4 f32); energy, founder, cohort (u32::MAX for absent), genome_index, slot, born, age, generation 16..47 (8 u32); polarity 48..55 (2 f32); actions 56..91 (18 i16); hidden 92..219 (64 i16).
- `src/analysis_wire.rs` is the native encoder. `tools/analysis_wire.py` provides explicit legacy/export conversion, not the normal hot path. `web/analysis-wire.js` is the typed-array browser decoder. Manager `/api/frame?format=binary&run=...` forwards the original bytes with ETag unchanged. The old endpoint still returns JSON for old clients. Explicit report archives retain `out/latest.json`. Recorded/headless snapshots still use JSON on disk. Live FLV3 is unchanged. No new dependencies.
- Protocol caps metadata to 1 MiB and validates dimensions, population and exact byte length at decode. Existing manager packet cap remains; extremely large worlds can still exceed it. This change is not GPU-side compaction or a binary scientific checkpoint format.
- Report `analysis_binary_bytes` counts packed payloads, `analysis_json_bytes` counts serialized JSON files in this version, `analysis_stream_bytes` measures actual analytical stream incl. framing. Historical JSON counters had a different scope. Use stream bytes/time for cross-version comparisons. No scheduling or neural equations changed.

## Measured CPU fixture

`tests/analysis_wire_bench.js` compares the actual JS decoder with JSON.parse using a deterministic synthetic 256², 18,000-cell packet (fixture from `tests/analysis_wire_checks.py`). 9 alternating measurements, explicit GC outside measured intervals, 3 warmups. JSON 16,363,940 B, binary 8,154,600 B; medians 68.611 ms and 8.032 ms (8.54x decoder speedup). Normalized decoded values equal. The fixture's JSON represents exact FP32 values in decimal (not Rust shortest-roundtrip strings) and random fields, so **size/timing are synthetic, not a native throughput prediction**. At 18,000 live points and G256 the binary packet is about 8.15 MB plus metadata (known format); compare with user's prior 13.86 MB/sample analytical JSON only as an approximate workload estimate. Live stream remains the larger source of traffic.

## UI

Discreet enter/exit fullscreen icon inside the top-right of each canvas stack. Browser native fullscreen covers viewport; a square canvas is center-cropped on rectangular screens to preserve circular cells; zoom and pan still work. Other panels are not drawn while fullscreen is active. Escape and icon exit. Compact Performance section, normalized traffic rates, estimates and CLI commands collapsed, less repetitive prose. Single-world overview now shows actual population/birth/death counts instead of A/B/C placeholders.

## Compute work and acceptance

The v0.28 candidates remain isolated: `genome-tile32` / `genome-tile64` (lossless FP32 private-genome transposition), `stencil` (reuse coefficients), `unroll`, `state-cache`, `identity-unroll`, `propose-wg32` / `propose-wg128`, and combined experiments. No native candidate promoted without measured exact equivalence and improved throughput. Run the existing campaign, preferably with the same exported setup and no other GPU processes:

```powershell
py -3 tools/kernel_campaign.py --config "benchmark-setup.json" --variants genome-tile32,stencil,propose-wg32 --ticks 2000 --every 200 --repeat 3
```

Compare matched summary plus campaign manifest. After that, rank candidates, consider a native kernel fission experiment and SoA/AoSoA for cell state, live observation compaction and direct rendering. No claim that these are implemented by this transport release. GPU-side observation traffic remains the primary transport target.

## Validation and limitations

Portable regression suite passed (includes Python/Node analytical wire tests). JS fixtures match integer arrays and coordinates exactly and identity statistics match. Real local HTTP manager forwarding/legacy JSON/report export/ETag passed with a synthetic frame. Chromium mock-manager tests: Performance, Development, analytical binary fetch and fullscreen enter/exit with viewport coverage passed. Actual GPU renderer performance at fullscreen is not measured. Rust native compiler and hardware GPU unavailable: native encoder compile/test and real binary publication, exact native replay and GPU performance pending. New native Rust wire test included. Main.rs changes alter the strict source checkpoint fingerprint; retain v0.28 for its existing checkpoints and search archives. Simulation and live WGSL unchanged. No change to physics, defaults, inheritance or genome precision. Source package only, not a native-validated release.
