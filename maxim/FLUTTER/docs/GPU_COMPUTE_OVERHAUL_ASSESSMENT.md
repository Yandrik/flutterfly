# Prioritized compute-overhaul assessment (source-grounded, implementation deferred)

This is a planning document for the checkpoint after native observation. It deliberately does
**not** change FLUTTER's simulation. Items are ranked by expected value and by risk to FLUTTER's
exact semantics. “Lossless” means a representation/transport change that can be validated against
current state/genome hashes on the same build; “numerical” means arithmetic or precision changes
that require separate experiments; “ecological” means rule changes that are explicitly out of
scope.

## Source basis

* FLUTTER: `src/main.rs` (`Cell` 392 B canonical; `cell_stride()` compact H8=168 B/H16=200 B;
  `Params` 200 B; `World` buffers; `Gpu::storage`; `submit_steps`; `PHASES`),
  `src/sim.wgsl`, `src/live.wgsl`, `src/field_view.wgsl`, `src/checkpoint.rs`,
  `docs/PERFORMANCE.md`, `docs/BASELINE_BENCHMARKS.md`.
* Yannik: `yannik_singlecell/crates/sim-core/src/layout.rs` (`Cell` 64 B, `SimStats` 52 B,
  `SimUniforms`, `RenderUniforms`), `engine.rs`, `rnn.rs`, `config.rs`, and
  `shaders/{lifecycle_scan,lifecycle_apply,cell_sense_rnn,field_step,field_resolve,field_contours}.wgsl`.

## Priority 1 — lossless infrastructure (safe to investigate first)

1. **Hot/cold state separation** — FLUTTER's live projection (`live.wgsl`, 80/96 B per slot) already
   proves a small read-only view can be derived on-GPU from the 392 B cell. Keep canonical state
   untouched; widen the projection only for renderer needs. This is the pattern used successfully
   in checkpoint A and requires no arithmetic change.
2. **Active-cell compaction / indirect dispatch** — Yannik's `lifecycle_scan.wgsl` +
   `lifecycle_apply.wgsl` build a prefix-sum and indirect dispatch args on GPU. Applying a similar
   *observation* compaction (not birth/death rewriting) to the render projection could shrink
   splat instance counts at low occupancy. Must preserve slot IDs for picking and counters.
3. **Persistent staged/queue resources** — FLUTTER already has a six-slot readback ring; the native
   renderer adds a three-slot image staging ring and worker encoding. Reusing these patterns for
   analytical snapshots removes allocation churn without touching field words.
4. **Generated/specialized WGSL** — FLUTTER already specializes `sim.wgsl` via string replacement
   (`shader_with_shards`, `live_shader`). Yannik's generated vectorized WGSL is an optimization of
   the same idea; any new specialization must keep ordered fragments, source maps and hashes
   because `checkpoint.rs` fingerprints generated shader bytes.

## Priority 2 — representation changes needing careful lossless proof

5. **Compact cell layout** — FLUTTER already has experimental `genome-tile32/tile64` and compact
   H8/H16 strides with documented hash comparisons (`docs/PERFORMANCE.md` records H8 +18 % but
   H16 −8 %, so the benefit is width-dependent). Extending compaction to more of the 392 B state
   must preserve slot order, fields, identity, RNG addresses and FLV wire semantics. Existing
   `compact_cell_layout_round_trips_canonical_state` and `live_pack_layout` tests are the gate.
6. **Shared genome caching / weight-major layout** — Yannik's world-shared genomes and transposed
   neural storage exploit a different inheritance model. FLUTTER's genomes are private and
   mutations are per-cell; a read-only transposed view of FLUTTER's existing genome shards could
   improve RNN locality, but only if it produces bit-identical activations. Requires separate
   experimental build and exact genome/state hash comparison, not a port of Yannik's rules.
7. **Packed INT8 genome storage** — quantization of weights changes arithmetic. It is a numerical
   change, not infrastructure, and must remain a separate experiment with its own checkout and
   validation. Do not adopt it to win a benchmark.

## Priority 3 — ecological / out of scope

8. **Yannik's sparse recurrent connectivity, contact adhesion, developmental identity rules and
   lifecycle policy** — these produce his morphology and performance but are different simulation
   rules. Copying them would violate the preservation contract. The native renderer deliberately
   uses zeroed adhesion and never fabricates membranes or bonds.
9. **Multiscale texture-based fields** — FLUTTER already has `native_fields` with medium/coarse
   planes and documented transport rules. Yannik's texture field solver uses different channel
   semantics. A texture-backed *display* adapter for `field_contours.wgsl` is lossless and useful;
   replacing FLUTTER's field solver is ecological and out of scope.

## Recommended next steps

1. Wire a read-only FLUTTER-field → texture adapter and enable the copied `field_contours.wgsl`
   contour/heatmap pass; validate that the pass only reads `field`.
2. Add a GPU-only active-slot compaction for rendering, with exact pick-ID preservation.
3. Benchmark each change with `tools/benchmark_native.py` plus the existing `tools/benchmark.py`
   hash/checkpoint gates; keep one excluded warmup and alternate repetition order.
4. Revisit transposed genome views only after 1–3 are validated, in an isolated build.

No code in this document has been applied.
