# FLUTTER 0.19 — Genome cohorts

## Scope

Based on the complete v0.18 Environment Lab package. The GPU simulation and live projection WGSL, dependency files, cell layout, genome stride, weight sharding and shader execution rules remain unchanged. The Rust host now supports deterministic grouped initialization and records the selection in checkpoint metadata. Python configuration/Universe search and browser controls are updated. GPU benchmark evidence in `docs/evidence/` belongs to the previous locally tested integration; it is not a new v0.19 measurement.

## Genome configuration

`genome_groups` is a new integer setting, 0–64 (default 0). The ordinary unique-per-cell initialization at 0 follows the previous code path. A positive count `K` initializes `min(K, initial)` independently generated representative genomes. Each genome consists of every neural parameter and all four heritable ecological genes. Founding slot `j` belongs to cohort `j % min(K, initial)`; counts differ by at most one. The first representatives retain the ordinary seed-specific weights. Positions, headings, energy, recurrent states, random addresses and identity `(slot, born)` are not shared. All cohorts are spatially mixed through the original initialization. Founder coloration identifies the inherited cohort, not necessarily the genome currently held by a descendant.

The new Genome configuration category presents unique genomes first, then one genome, two halves, four quarters, eight eighths, and 16/32/64 groups. Exact settings accept arbitrary integer counts up to 64. If a count exceeds starting population, the effective count is displayed and limited to starting population. The legacy `founder_mode=1` still copies one genome to all founders while retaining old individual ancestral labels. It cannot be combined with positive `genome_groups`.

Genomes are copied to the existing private per-cell buffers, not stored as a single shared runtime genome. This deliberately preserves independent mutation, existing sharding and the individual-cell Butterfly Effect intervention. Representatives alone need fresh weights at initialization in grouped mode; slots are still allocated as before. No GPU memory saving or measured speedup is claimed.

### Frozen versus evolving

Selecting an allocation changes the founding condition, not ongoing evolution. The **Freeze genomes** shortcut sets the existing `controller_mode=1` (copy without mutation) and `immigration_period=0`. Daughters copy the full genome; recurrent memory can differ according to the separately selected daughter-memory setting. The original individual-cell perturbation remains available: a neural intervention in B can deliberately create a new genome within a frozen cohort. Use Intervention → None for a pure shared-genome test, or use a position intervention to keep the genome identical in all worlds. **Allow evolution** selects `controller_mode=0` without restoring immigration automatically.

General shuffle does not change genome allocation and retains a closed frozen inheritance policy. Explicit population profiles or full environment resets may change inheritance and immigration; read the genome summary before starting. Territorial colonies explicitly chooses the single-genome allocation, while other environment examples leave allocation alone. Reset in the Genome category resets allocation only. The legacy Clonal founders example remains available.

Universe retains the base genome count, legacy initialization and inheritance policy during search; closed frozen experiments also retain zero immigration. The archive's lineage-based quality term uses the effective number of initial cohorts as its normalization reference for grouped models, so low founding diversity is not automatically penalized. It remains an outer-loop screening heuristic, never cell fitness. The UI shows Founder colors as before.

## Reproducible shuffle

The old code restarted the same PRNG at each click. The revised sequence advances a draw counter and tracks visited profile names per category (and the local world selector). Each eligible profile is visited before the bag resets, and consecutive clicks avoid choosing the same profile. Seed, starting configuration, variation setting, and sequence of actions are enough to reproduce the session; **Restart sequence** resets the counter/history without modifying the config. New or edited shuffle seed restarts the sequence. Undo restores changed settings, not the randomizer history; use Restart sequence when reproducing earlier draws. The shuffle seed is independent of the simulation seed. Save config stores exact simulation values, not UI shuffle history. General environment shuffle excludes genome allocation; shuffle that category explicitly if desired.

Optional **Vary values** applies up to three small numeric variations per applicable category, bounded to roughly ±20% before rounding and schema clamping. It does not switch discrete mechanisms or zero/off values. The user can reset individual profiles or edit the actual values. A varied profile may show as Custom. Feedback reports the selected underlying profile and draw number. No new physics is introduced.

## Suggested comparison

Use Local expanded (128², 6,144 founders, 12,288 capacity), H8, seed 42, identical environment (Peer-scale oases or Energy-sharing niches), no intervention. First compare Unique / Single / Two / Four / Eight, all frozen and closed, for at least several source cycles. Single frozen tests cooperation with identical controllers; multi-genome frozen tests competing/cooperating behavioral strategies; repeat across simulation seeds to avoid selecting a lucky genome. Then repeat with mutation enabled and immigration held off, to investigate differentiation. Use an identical reference time and checkpoint/fork when a promising structure persists. This does not guarantee cooperation or multicellularity. A single-color cluster does not prove functional structure.

## Verification and migration

- All 13 portable reference scripts passed, including new profile cross-product, config validation and frozen Universe proposal tests.
- Node regression checks covered deterministic 80-draw sequences, category bag coverage, no consecutive repeats, bounded variation and preservation of frozen/group controls.
- Chromium smoke test against mock manager exercised the actual frontend (profiles, new genome controls, sequence restart, undo and reset). No simulation GPU was used.
- Added native Rust unit test for group counts, balanced assignment, unchanged positions/state apart from cohort labels, representative genome bytes and deterministic replay for H8/H16/H32/H64. Native compilation and this test require the user's Rust toolchain; it was not available in the packaging environment.
- New build changes host-source and checkpoint metadata fingerprints. Keep the previous binary/source/config for old exact checkpoints and existing Universe archives. Older ordinary JSON configurations without `genome_groups` load as 0. Earlier checkpoints are not compatible with this build.
- Preserve local-agent test files that were not included in the original supplied archive when merging into the shared repository. Do not overwrite other teammates' files.
