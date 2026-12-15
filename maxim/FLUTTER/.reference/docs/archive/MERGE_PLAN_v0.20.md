# Integration decisions and acceptance gates — December 2026

This page supersedes the old priority table and 32,768-slot-only budget. The baseline measurements remain in [BASELINE_BENCHMARKS.md](../BASELINE_BENCHMARKS.md). Current status and scientific priorities are in [ROADMAP.md](../ROADMAP.md).

## Completed implementation and evidence

|Area|Current implementation|Evidence and limits|
|---|---|---|
|Observation isolation|Analytical projection writes to scratch; committed fields remain canonical.|Legacy hash and replay files remain preserved. Current GPU fork test passes.|
|Checkpoints and forks|FLCP01 stores canonical cells/fields/genomes; two-shard genome buffers are reassembled in logical order. Browser save/list/restore/fork controls are integrated.|Current `gpu_fork.py` recreates byte-identical checkpoint continuation; local manager mock tests checkpoint routes. Browser Playwright tests were blocked by missing dependency.|
|Toroidal indexing|Rust periodic access and shader signed modulo / unsigned seam neighbors have regression checks for supported widths.|`toroidal_checks.py` covers 8–1024 and native multiples of 8; `medium_gpu.py` exercises the GPU negative-side medium seam.|
|Readback|Bounded six-slot staging rings per size/class; async mapping scheduled at submit; queue wait remains measurable at retirement.|Latency percentiles include host queue delay and are separate from GPU timestamps.|
|H8/H16 cell memory|Lossless 168-byte H8 and optional 200-byte H16 device layouts reconstruct canonical 392-byte records.|Latest G128 matched states, genomes and live wires: H8 +18.05% median TPS/−6.62% buffers; H16 −8.00%/−3.00%. Previous run was +15.71%/−9.17%. Keep H16 full by default.|
|Per-pass timing|Timestamp queries for 16 warmup +32 sampled ticks, collected after simulation.|RTX 4050 supports queries. Conditional passes can have low counts; keep per-pass sample counts visible.|
|Capacity and genome storage|Two logical FP32 shards; software cap 1,000,000 slots; all other GPU bindings checked separately.|H8 capacity 840,000 passed on RTX 4050 Vulkan. This is an allocation/state-read/hash acceptance run, not a long simulation.|
|Universe continuation|Compatible manager searches can be extended; optional per-trial checkpoints feed exact candidate forks.|Search manifest records build/source/config identity. Existing incompatible legacy manifests remain readable but cannot use browser continuation.|

## Still required before a science or scaling claim

1. Build one optional, coherent Peer Ecology profile. See [ROADMAP.md](../ROADMAP.md) for the complete model boundary and study design. Existing medium-flow results do not justify promotion.
2. Run multi-seed, multi-cycle comparisons against the unchanged FLUTTER model, Peer Ecology and predeclared ablations. Match actual occupancy, source coverage/size/flux, mutation budget and ecological timescales.
3. Finish GPU-side reduction and persistent uniform-buffer investigations only after the new profile identifies a bottleneck. Tick batching stays optional and batch 1 stays default.
4. Test scan-based birth allocation separately as an ecology change. Quantization stays separate from lossless state compaction.
5. Run a three-R9700 deployment sequence; no server benchmark or AMD driver/backend result is available yet. The hardware plan is in [ROADMAP.md](../ROADMAP.md).

## Planning envelope per device

For a rough equal-density H8 planning estimate, use 2,584 B/slot FP32 genome, 168 B/slot compact cell, 8 B/slot birth claim, 48 B/slot live staging, plus approximately `208 × (1 + 1/4 + 1/64) / 0.75 ≈ 351 B/slot` for native old/mid field and reduction buffers at 0.75 capacity-density. This is about 3.16 kB of engine GPU allocation per slot before staging-ring peaks, driver overhead, host copies and display targets.

|Capacity|H8 logical genomes|Approximate engine GPU allocations|Raw FLCP01 payload (canonical cells + logical genomes + fields)|
|---:|---:|---:|---:|
|100k|258 MB|316 MB|308 MB|
|500k|1.292 GB|1.58 GB|1.54 GB|
|1M|2.584 GB|3.16 GB|3.08 GB|

These figures are decimal, exclude driver allocations, and assume a supported native field grid rounded to a valid width. At one million cells, H8 genome bytes alone exceed the local RTX 4050's 2 GiB single-binding ceiling, but fit the current two-binding design if both bindings are available. The browser and host must still hold initialization/restore state, snapshot points, files and concurrent worker state. A conservative 12 kB/slot host planning allowance is 12 GB at one million slots, before OS and unrelated services. Do not equate binding headroom with free VRAM or promise that every width/configuration fits.

At the proposed 64 GB EPYC host, keep one worker per physical GPU, bound the number of in-flight worlds, stream candidate summaries, and start capacity sweeps at 32k/64k before increasing. Each 32 GB R9700 must be budgeted independently; VRAM is not pooled across devices. Record actual GPU allocation and board memory for every H/width, not only a host estimate.
