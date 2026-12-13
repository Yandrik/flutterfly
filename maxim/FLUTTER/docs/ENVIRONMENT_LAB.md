> Historical v0.18–0.20 environment documentation. For current entropy randomization, genome protection, and development metrics, see [v0.25 Exploration](EXPLORATION_v025.md). Seeded shuffle controls described below have been retired.

# FLUTTER v0.18 — Environment Lab

## Scope and provenance

The user-supplied `FLUTTER.zip` includes the local agent's integrated engine, GPU timing evidence, compact H8 layout, asynchronous readback, two-shard genome storage, optional medium flow and checkpoint workflows. This release preserves `src/`, Cargo.toml and Cargo.lock byte-for-byte. No new physical laws, neural outputs, membranes, fitness rewards, energy amplification or thermostat are introduced. This is an environment configuration and packaging checkpoint, not completion of the proposed Peer Ecology model.

The uploaded archive omitted the entire `tests/` directory while the Windows bootstrap invoked `tests/run_reference.py`. Thirteen portable reference test scripts were recovered or added from the earlier v0.16 archive (the original arithmetic and scientific checks are retained; obsolete whitespace/ABI constants and slot-limit assertions were updated to match the actual current engine). The local agent's newly authored tests were not present in the upload and are not claimed restored. Preserve them when merging into the shared repository. No compiled artifacts or Python caches are packaged.

## Configure a world

Choose a World example, then choose an Environment example. The two selectors are independent. World examples set grid, initial population and capacity, and clamp an invalid founder target slot. They do not silently alter chemistry, source radius, immigration, network width, duration or seed. Existing density-preserving resize retains its former immigration adjustment. The world shuffle selects only local examples (<=20,000 slots). The environment shuffle leaves world geometry untouched. Larger choices are deliberately explicit; actual adapter storage, total VRAM, host memory and readbacks may limit them. The one-million-slot ceiling is not an interactive performance guarantee. H8 uses a 168 B GPU cell record; H16 defaults to full 392 B, consistent with the local benchmark. Estimates cover engine buffers across one or three worlds, not driver or browser allocations.

| World example | Width | Founders | Slots | Intended use |
|---|---:|---:|---:|---|
| Local reference | 64 | 1,536 | 3,072 | Regression baseline |
| Local sparse | 96 | 1,152 | 4,608 | Isolated patches, empty space |
| Local expanded | 128 | 6,144 | 12,288 | Default larger exploration |
| Local dense | 128 | 11,250 | 20,000 | Peer-like population density |
| Large reference | 256 | 24,576 | 49,152 | Fourfold area vs 128 |
| Peer density 256 | 256 | 45,000 | 80,000 | Matched-density study |
| Peer geometry 512 | 512 | 180,000 | 320,000 | Explicit server-scale trial |

## Environment profiles

All four categories partition the actual ecology parameters. Each category profile resets the whole category to the current reference and applies its own overrides (no stale parameters from a previous profile). Exact values are editable, and the UI reports Custom when no complete profile matches. All eight examples use the same existing reference physics unless their selected profiles explicitly change it.

| Environment | Hypothesis to test |
|---|---|
| Reference ecology | Current Morphology lab control |
| Moving refuges | Can cell groups persist while moving between scarce resource patches? |
| Peer-scale oases | Six broad sources, low disruption, density/flow memory; peer-inspired but not full peer parity |
| Territorial colonies | Clonal founders and fixed islands; check whether groups persist after removing source dependence |
| Energy-sharing niches | Persistent reserves and chemical affinity may support shared resource use |
| Seasonal selection | Rapidly varying resources and stronger selection; compare recovery and extinction |
| Living background | More ambient supply and immigration; rare structures vs saturation |
| Uniform control | Ambient-only resources and weak coordination; test organization independent of external patches |

Broad oases uses six Gaussian sources and radius round(44 × width / 512), clamped to 1–128 field units, **when applied**. At widths 64, 128, 256 and 512 this is 6, 11, 22 and 44. The other profiles use fixed field-unit values. Static islands are hashed resource patches, not fixed Gaussian oases; moving hotspot settings have no effect there. Ambient-only supply can sustain many cells or go extinct, depending on metabolism. All examples are uncalibrated hypotheses, not known morphology outcomes.

## Shuffle, reset, exact values

- **Shuffle environment** draws a different curated profile per category using the displayed shuffle seed and current settings. The same input config + same seed + same catalog reproduce the same result; repeated shuffles from changed input may yield another result. New seed chooses a fresh shuffle seed without editing the simulation seed. Category Shuffle affects only that category. Experimental negative controls and inherited-memory ablation are intentionally excluded from general shuffle.
- **Reset environment** restores the four ecology categories to Morphology lab values, leaving all run/world and perturbation settings unchanged. Category Reset is scoped. Undo restores only the fields changed by the most recent environment action. World reset restores size and population only. Save config is the authoritative reproducible record; shuffle seed and profile labels are UI aids, not part of the simulation ABI.
- All edits take effect at Start/Restart. A checkpoint continuation restores its saved physics, not edited environment values. For a changed ecology use a new run.

## Suggested experiment sequence

Begin with Local expanded (128², H8), continuous, seed 42. Run Reference ecology, Peer-scale oases, Territorial colonies and Energy-sharing niches as separate configurations, retaining the same seed, geometry, capacity and analytical cadence. For quantitative comparisons use finite 30k–100k tick runs over multiple source cycles with recording or appropriate reports, not a single visual snapshot. Repeat with seeds 43, 101 and 102. A cohesive-looking group should be compared against source position, neighbor retention including death, motion alignment and moving-cavity persistence. Use checkpoints to preserve candidates, then exact continuation before branching. Consider Uniform control, no reserve exchange, weak coordination or frozen genomes as ablations. No preset is guaranteed to yield membranes or multicellular organisms.

## Validation and compatibility

All 13 portable test scripts pass, including exhaustive cross-products of the category profiles across 7 supported widths. The real Chromium configuration smoke uses an injected manager fixture (no real HTTP or GPU), exercising all-example application, reset/undo, reproducible shuffle, world selection, invalid shuffle seed and founder-color default. Rust/WGSL and Cargo file SHA-256 values match the upload. Native compilation, real live GPU interaction, ecological outcomes and performance on this new package remain to be verified locally. The local agent's performance reports refer to its supplied build, not new benchmarks performed here.

The search manifest hashes the manager script. Existing exact search continuation may require the old manager/build; do not rewrite historical manifests to force compatibility. Previous world checkpoints require matching engine, ABI, physics and adapter metadata. Retain originals and build identity. This release does not change canonical checkpoint serialization. The archive retains old documentation/evidence for reference, including `tools/peer_probe` which only builds inside the shared repository with Yannik's code present; it is not needed by the starter.

Next agent work: coherent peer-comparable physics, independent steering outputs, B-spline sensing, lysis/energy ledger, matched resource geometry and multi-cycle morphology studies; profiling-led GPU-side reductions and scan allocation remain separate. Merge the UI/catalog/test changes selectively into `maxim/FLUTTER` and preserve the agent's locally authored regression tests and any newer engine work.
