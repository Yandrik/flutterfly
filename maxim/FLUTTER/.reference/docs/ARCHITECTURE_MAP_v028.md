# Architecture map and staged organization

The working application has one engine, not parallel scientific backends. The current native `main.rs` is 3505 lines; `sim.wgsl` 838. The major organizational debt is not file length alone but cross-cutting state ownership, shader generation and the checkpoint ABI. Separate pure functions before changing data ownership.

| Responsibility | Current source | Target module boundary |
|---|---|---|
| Physics/configuration, CLI | `main.rs` Opt/Params/parse; `tools/config.py` | `config.rs`, keep Python schema and generated/verified ABI in agreement |
| Canonical state and packing | Cell/Texel, `pack_gpu_cells`, `unpack_gpu_cells`, `bank.rs` | `state.rs`, `layout/`, canonical codec independent of device layout |
| Shader specialization | Opt::shader_with_shards/live_shader; `sim.wgsl` | `kernels/` with generated shader manifest, explicit phase entry and workgroup metadata |
| Device and staging | Gpu/StagingRing/PendingReadback | `gpu/` (adapter, pipeline, staging, profiler) |
| World and ordered tick | World::new/encode_step, submit_steps | `world.rs`, `scheduler.rs` (authoritative ordered passes) |
| Physics controller | propose/identity_tune/sampling in `sim.wgsl` | WGSL source fragments assembled deterministically; preserve exact order and common ABI |
| Observation | Snapshot/Point/live_frame/commit_live/publish | `observation/` (binary projection, telemetry, transport), no writes to authoritative state |
| Exact experiment and checkpoint | Trace, Intervention, checkpoint.rs | `experiment/`, canonical codec and full provenance |
| UI/manager | launch.py, app.js, optics.js, morphology.js | isolate transport/worker, rendering and diagnostics; keep one UI/config |
| Performance laboratory | tools/kernel_lab.py, kernel_transforms.py, kernel_campaign.py, benchmark.py, report_compare.py | pure transformations, independent builds, evidence gates. Implemented in this release. |

## Refactoring rules

1. Preserve canonical ABI and arithmetic, not just apparent behavior. First introduce stable typed interfaces and tests; move a function unchanged, then verify exact native runs. Avoid a giant Rust split until native test infrastructure is green. Current strict fingerprint hashes all main.rs; a future modular split must extend provenance to **all** physics-relevant module and shader bytes and retain build-specific metadata. Do not weaken checkpoint compatibility to bypass that rule.
2. Generate ordered WGSL fragments with source map and unique entrypoint identifiers, hash generated shader and host ABI. Replace fragile string anchors with explicit generated interfaces gradually, with original source as reference until equality established. Candidate transforms currently fail fast if an expected anchor changes; this is intentional.
3. Build once per candidate variant, profile warm and mature windows, record binary and resolved config. Reuse Cargo dependencies in sequential lab builds; never benchmark concurrently on the same GPU. Cache generated artifacts by source and toolchain fingerprints later, not by variant name alone.
4. Production remains a validated canonical engine. Candidate executables are temporary engineering artifacts, not new UI engines or user-facing presets. Candidate results cannot overwrite old checkpoints or be auto-promoted. Merge only after exact replay and repeated performance evidence across supported devices/configs.
