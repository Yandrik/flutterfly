# FLUTTER 0.23 — Peer refresh, HDR optics and named setups

Baseline: FLUTTER v0.22.1 Seed Hotfix. Compared the exact contents of the old `flutterfly.zip` and new `flutterfly(1).zip`. The latter contains only `yannik/` and `yannik_singlecell/`, not a newer FLUTTER checkout or `sources/`. No Git revision metadata was supplied. The old and new archive SHA-256, full changed-file list and shader hashes are in `evidence/v023/peer_delta.json`. There are 50 changed peer files, three new peer files, 149 unchanged and no removed files. Peer code was read, not modified. No Fraser/FrankenLife parity claim is made.

## What the peer changes actually contribute

| Source path (under peer project) | Finding | FLUTTER decision |
| --- | --- | --- |
| developmental `crates/sim-core/src/{config,layout,rnn,engine,genome,checkpoint}.rs`, `shaders/{cell_sense_rnn,cell_uptake_demand}.wgsl` | 1–16 genome bank entries indexed by packed cell bits; inherited index, per-genome count in demand pass, cached hashes, hot-swapping, local conversion of existing cells into a selected genome. Identity is cleared on injection. | Keep our existing frozen shared banks, 1–64 groups, configurable founding proportions, separate private evolution and matched interventions; add actual sampled bank counts in UI from `Point.genome_index`, not guessed from founder tint. Do not copy peer's spatial injection into ordinary ecology; would be a separately logged intervention. |
| developmental `dashboard/src/genomes.ts`, server `protocol.rs`, `worker.rs` | Named genome import/export and genome selector, population and hash telemetry, multi-genome controls | Add named setup storage/import/export; keep setup vs genome vs checkpoint distinction. Existing bank I/O stays untouched. Live genome replacement and independent genome file management still need unified intervention design. |
| both `dashboard/src/viewer.ts` and related server files | Viewer extraction and changed video/streaming interfaces | Keep FLUTTER's viewer and manager; no second engine. |
| developmental `evaluator/src/flutterfly_eval/{roi,scoring,sweep,archive}.py` | Expensive ROI measurements deferred until stable tracks, CPU crop/track workers use spawn-based process pools to avoid GIL contention across GPUs; parent retains embedding model; PCA projection recomputed only when entry count changes; stage timings | Good next optimization for large discovery runs. Our stdlib morphology scorer is different and cannot blindly reuse CLIP/OE semantics. Keep deterministic ordered archive updates and candidate replay. Profile score/preview separately before moving work to processes. |
| private `evaluator/src/flutterfly_eval/embedder.py` and sweep/archive files | ROCm/CUDA vs CPU warning, evaluator and archive improvements | Keep optional external models out of default FLUTTER; no unmeasured ROCm claim. |

## Rendering diagnosis

Both peer versions' `macro_lod.wgsl`, `voronoi_splat.wgsl`, `composite.wgsl`, and `bloom.wgsl` are byte-identical to one another and to the preceding upload. `voronoi_shade.wgsl` differs between the two versions only in dome material constants (slope, diffuse base, specular power/tint/strength); its fluorescence branch is identical. The visual discrepancy was already present in our previous adaptation, not introduced by the latest peer commits.

| Stage | Peer source behavior | FLUTTER 0.22.1 | FLUTTER 0.23 |
| --- | --- | --- | --- |
| Overview | `macro_lod.wgsl`: additive Gaussian radiance + weight, density-normalized amplitude, saturating coverage; 3×–6× smoothstep blend (`layout.rs`) | No macro path | Same Gaussian, minimum 1.35px radius, amplitude and coverage equations; skip unused pass at endpoint zooms |
| Microscopy | `voronoi_splat.wgsl`: nearest normalized radial distance, finite support, linear-light color | RGBA8 intermediate, alpha stores falloff | RGBA16F color and radial distance, RGBA8 ID + 24-bit depth, finite radius |
| Seams and rims | `voronoi_shade.wgsl`: one-pixel seam, 24-neighbor rim probe, radial falloff | Approximate composite with 8-bit radiance | Source-derived one-direction seam, rim and falloff; seam/reach account for device pixel scale |
| Bloom | `bloom.wgsl`: half-resolution bright extraction, default threshold .78, soft knee, separable Gaussian with bilinear pairing | 25 full-resolution taps, threshold .2, before seam/rim shading | Half-resolution extract and two separable blur passes, .78 default, applied to shaded HDR radiance, skipped when off |
| Final | `composite.wgsl`: obsidian background, ACES, sRGB, optional 2× supersample/box resolve | Separate transparent backdrop and approximate composite | Opaque peer-tone backdrop without overlays, ACES/sRGB after HDR blend; transparent overlay adaptation for FLUTTER fields/diagnostics |

New path is in `web/optics.js::createFluorescencePipeline`, created lazily on Fluorescence selection. Existing FLUTTER biological and seam rendering is retained. WebGL2 and `EXT_color_buffer_float` required for HDR; otherwise explicit SDR/Canvas fallback. No silent claim of equivalence for fallback. The peer renderer runs from GPU-resident state and supports a distinct native brightfield/dome renderer, contours, heatmap compositing, depth precision and supersampled capture. FLUTTER still draws from CPU-transferred state in a browser. This release does not port those additional native rendering paths; RGBA16F radius precision and overlay behavior also differ. No actual WebGL/HDR pixel output or FPS measured here because the provided browser does not expose a WebGL context. Six GLSL programs compiled and linked under Mesa llvmpipe OpenGL ES 3.2; this checks shader language and linkage, not the WebGL framebuffer runtime.

### Neural coloration is a distinct unresolved difference

The new peer default is `ColorSource::Identity`; its `cell_sense_rnn.wgsl` projects all 16 persistent identity components, and can instead show 8-lane filtered activity or genome hue. Activity uses actual per-tick hidden-state increments (`Thought.activity`) and raw growth output (`g_norm`). FLUTTER's activity projection uses live sampled recurrent state (same first-eight projection coefficients), but brightness uses a proxy for activity and energy. Peer performs chroma smoothing each simulation tick; FLUTTER does it at received samples, so missed transients cannot be reconstructed. Energy emphasis is normalized by FLUTTER's own energy ceiling, not the peer's energy units. The missing persistent identity/controller architecture from v0.22.1 remains a physics research blocker. Choosing Fluorescence does not change the selected cell palette, nor should optics change cell behavior. For closest available comparison choose `Fluorescence` + `Neural activity` + `Field: None`, reset fluorescence settings, compare low zoom and >6×. Identity-colored tissues cannot be reproduced by an optics change. Founder remains default as requested.

## Named setups

Main command bar: name (optional), Export setup, Import. Named setups drawer: Save locally, choose/load/delete, Export config only, Export running config. Local library uses browser localStorage at the manager's origin, and a confirmation on replacement/deletion; not server files or a checkpoint. Named exports are versioned `.flutter.json` envelopes with `config` (the same existing engine schema), name, save time, application version, appearance, camera, profile shuffle seed and vary flag. Seed randomization controls remain independent. Imported old flat JSON works; use raw `.config.json` for other scripts or the new named-envelope support for `discover.py --base`. Exports store pending config unless explicitly exporting running config; active export captures current viewer appearance, not necessarily appearance at launch. Loading applies pending config, not current simulation state. Profile shuffle sequence resets on import; the exact resulting config is preserved. No exact live cells, weights imported by other tools, or checkpoint data are included. Adapter selection remains machine-specific. Cross-field/hardware validation is authoritative at Start; named setup loading validates types, ranges and basic population/cohort constraints before applying. Browser tests use a mock manager and mocked localStorage on a blank document because navigating to local HTTP is restricted in this environment. Actual file download/import were exercised. Keep portable JSON backups if changing browser or port.

## Performance work

- FLV1/FLV2 decoder now reads aligned little-endian typed views without per-cell getter closures or `Array.from` callbacks; big-endian/malformed-alignment fallback retains DataView. Binary payload and output object semantics are unchanged. Synthetic fixture at 100k cells/8 MB, 12 paired Node runs with GC outside timing: median 79.576 ms baseline, 6.410 ms changed (12.4× lower decode time). Initial outliers and raw samples retained in `evidence/v023/decode_bench.json.txt`. Not a GPU, browser FPS, or end-to-end benchmark.
- Browser playback retains at most 12 samples, and trims oldest while total rows exceed 600,000, except for minimum two frames. This is a row budget, not a byte hard limit. At very high occupancy shorter interpolation history may produce more visible jumps; no physics state or sample on disk is altered.
- Hoist neural gain DOM lookup out of the paint loop, avoid redundant hidden-state slice/reduce allocation, fix an existing undefined neural palette reference in retained-neighbor rendering. Actual bank counts use a WeakMap cache per analytical snapshot; no additional native readback.
- HDR removes the expensive full-resolution bloom neighborhood in favor of half-resolution separable blur and bypasses inactive LOD/bloom work. GPU speed is not measured; added HDR targets increase VRAM and passes, especially in the transition band. Rendering runs only for visible panels. No claim that FPS improves at every zoom.

### Remaining native bottlenecks from source

1. Peer desktop renderer accesses cells on GPU; FLUTTER packs every allocated slot into an 80-byte live record, CPU compacts living slots, transfers wire, then browser rebuilds per-cell objects/maps and instance buffers. At 100k living cells, one world emits ~8 MB/sample (~160 MB/s at 20 samples/s); 3 worlds ~24 MB/sample (~480 MB/s). This is arithmetic, not measured bandwidth, and excludes readback of dead slots. Prioritize a compact observation-only representation (positions, identity, selected color plus optional data), GPU compaction and/or a GPU-resident native renderer sharing the same simulation buffer. Preserve exact checkpoint and analytical formats separately. Do not drop hidden state needed for experiments without an explicit observation-only contract.
2. Peer uses batched command encoding with bounded in-flight submissions, adaptive 1–16 tick batch based on capacity/network cost; FLUTTER has grouped same-device submissions and optional batch but conservative live scheduling. Native profiling and latency tests must precede adaptive live batching.
3. Peer lifecycle uses scan/apply; FLUTTER uses hashed vacancy probing. Changing allocation changes ecology/RNG outcome, not a pure performance optimization. Measure under saturated and sparse occupancy before deciding.
4. Shared banks already reduce weight traffic; private controller memory bandwidth remains a separate regime. Quantization, identity and new output dimensions are scientific/architecture changes, not free optimizations.
5. Discovery CPU pipeline needs measured stage timing, bounded process pools and deterministic resume. Peer now demonstrates deferred expensive work; FLUTTER should first profile its own morphology/preview stages. No GIL scaling claim for our code yet.

## Validation and release boundary

All Rust source files, Cargo.toml and Cargo.lock are byte-identical to 0.22.1 (hashes in `engine_identity.json`). No change in physics, RNG, checkpoints or native CLI. This is a UI/rendering/performance revision, not a new ecological model. No Cargo toolchain/hardware GPU exposed here; native compile, exact checkpoint restore, actual GPU pass timings, shader visual parity and morphology improvement remain unverified. Historical reports are not this version's validation. `sources/` remains absent. See `evidence/v023/` for logs.

Local acceptance:

```powershell
.\Start-FLUTTER.cmd -SetupOnly
.\Start-FLUTTER.cmd
# Optional browser tests (with Playwright + compatible Chromium installed)
$env:FLUTTER_REQUIRE_HDR = '1'
python tests/fluorescence_browser_checks.py
python tests/setup_browser_checks.py
python tests/seed_browser_checks.py
node tests/live_decode_bench.js
```

Compare exact same configuration/checkpoint on v0.22.1 and v0.23, alternate Fluorescence and FLUTTER optics, use activity vs founder independently, record rendered views at 1×, 4.5×, 8× and deep zoom, and compare compute-only, live and paused renderer FPS on the same adapter. Record GPU profile and full run report, avoid simultaneous GPU sessions. Use the existing `tests/bank_gpu.py` and `tools/study.py` protocols on supported hardware for actual simulation tests. No claim of native parity until these pass.
