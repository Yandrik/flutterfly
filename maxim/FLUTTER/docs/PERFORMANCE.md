# GPU performance and architecture — December 2026

The original v0.15/v0.16 measurements remain in [BASELINE_BENCHMARKS.md](BASELINE_BENCHMARKS.md). This page describes changes measured after that baseline. Raw matched runs and build hashes are preserved in [architecture-compact.json](evidence/architecture-compact.json), [memory-final.json](evidence/memory-final.json) and [sharded-capacity.json](evidence/sharded-capacity.json).

## Per-pass timestamp profiling

Run the release engine with `--gpu-profile`. If the adapter supports `TIMESTAMP_QUERY`, the engine excludes 16 warmup ticks, records 32 ticks, and reports GPU timestamp duration per compute pass with sample counts, mean and p50/p95/p99. Timestamp reads are collected after simulation; the engine does not wait at every tick. Unsupported adapters report `enabled:false`.

The local RTX 4050 Vulkan adapter supports timestamp queries. A separate three-world G24 profile smoke measured H8 median pass times of 33.44 µs for `propose`, 30.18 µs for `settle`, 8.03 µs for `diffuse`, 4.93 µs for `finalize`, and 3.04–4.54 µs for the common lifecycle/field passes. Each ordinary pass had 96 samples (3 worlds × 32 ticks); conditional immigration had only 3 samples at 39.78 µs. H8 live host-readback p50/p95/p99 was 1.49/33.81/33.81 ms and analytical readback was 1.49/2.88/2.88 ms. H16 live readback was 6.36/38.77/38.77 ms and analytical readback 2.97/4.76/4.76 ms. These short profiles show tail latency; use repeated matched runs for stronger latency claims. See the raw per-pass distributions in the evidence JSON.

## Lossless cell record layout

Canonical host snapshots and FLCP01 checkpoints remain 392 bytes per cell. The device record can omit unused recurrent lanes while compacting and expanding each record at readback or upload:

|Width|Device stride|Default|G128 median throughput|GPU allocation across three worlds|Change vs full|
|---|---:|---|---:|---:|---:|
|H8|168 B|Compact|611.37 ticks/s|116,453,976 B|+18.05% throughput; −6.62% allocation|
|H16|200 B|Full; compact is opt-in|331.60 ticks/s|228,520,536 B|−8.00% throughput; −3.00% allocation|

Each arm had one excluded 64-tick warmup and three alternating, isolated 800-tick repetitions on adapter 0. All full and compact outcomes had identical state and full-genome hashes: H8 `b0bdd830382444ab` / `f3fcc0131c01a1ee`; H16 `4ea65087fe17ff3f` / `41271a96c14bab0e`. Quick live-packet comparisons were byte-identical. Compact H16 is not the default because it regressed throughput. The refreshed run changed H8 from +15.71% to +18.05% and H16 from −9.17% to −8.00%, so these are run-specific medians rather than a stable forecast.

Compact state does not change slot order, fields, identities, RNG addresses, genome arithmetic, or the 48-byte-per-slot FLV1 wire. Packed or quantized weights remain separate, unimplemented experiments.

## Asynchronous readback rings and memory

Live, analytical and other copies use separate six-slot staging rings keyed by copy size and class. `map_async` starts immediately after the copy submission. Live samples can remain pending for up to two frames; analytical snapshots schedule across all worlds before retirement. Rings stop growing at six busy slots and fail with an explicit bounded-queue message if the consumer does not retire pending work.

Readback p50/p95/p99 measures host time from scheduling the mapped copy until completion. It includes queue delay and CPU waiting; it is not GPU kernel time. One H8 4,000-tick memory sample on G128 reproduced the preserved `ea90bbff1bd3b86a` state and `7677a548a001217d` genome hashes, reported 2,405.90 ticks/s, 289,107,968 B peak working set, 1,954 MiB maximum sampled board usage, 38,817,992 B engine buffer allocation and 9,977,856 B staging allocation. It is one current-build observation, not a before/after improvement claim.

Engine buffer totals exclude driver heaps and other applications. Staging bytes are reported separately. The manager's streamed frames are still host-serialized JSON; the 48-byte FLV1 live packet remains unchanged.

## Genome shards and capacity

When the logical genome exceeds one adapter binding, the shader accesses two adjacent FP32 genome storage bindings through deterministic logical offsets. The full genome remains a contiguous logical sequence for checkpoint files, FNV digest and intervention indexing. A shader with one shard compiles direct accessors; the additional branch is used only for two-shard worlds. Current limit is two storage bindings, each bounded by the selected adapter's reported storage-buffer and buffer-size limits. Cells, fields, reductions, births and live staging each still need to fit a single binding. The software limit is 1,000,000 slots, not a guarantee that every width or adapter can allocate that capacity.

The local RTX 4050 Vulkan run at H8/capacity 840,000 used two shards for 2.171 GB of logical genomes. It allocated 2.360 GB of GPU buffers and 147.8 MB of staging, completed tick 1, and produced state/genome hashes `ee306602f4e3d8d6` / `328ee931f94c60d8`. This validates the sharded allocation and logical read/hash path; it is not a speed or long-run biology result. H16/H32/H64 support is subject to the same 4 GiB aggregate genome ceiling and per-buffer constraints.

## Not adopted

- Tick batch defaults stay at 1. Existing matched batch-8 evidence did not establish a throughput gain.
- No GPU-side reduction, persistent uniform buffer, scan allocation or active-cell compaction change has been adopted. First use measured pass/CPU timings to identify its target bottleneck.
- Prefix-scan allocation changes lifecycle outcomes and must be treated as an ecological experiment.
- Quantization remains separate from lossless state compaction and requires FP32 controls over multiple evolutionary cycles.
- No server results exist yet. See the EPYC/R9700 plan in [ROADMAP.md](ROADMAP.md).
