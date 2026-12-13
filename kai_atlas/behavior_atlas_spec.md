# Behaviour Classification & Genome Atlas — Feature Specification

> **Status:** Draft v0.2 (2026-12-13). Implemented so far: the descriptor without fission/fusion and the burst (§5), rule taxonomy v1 (§6.1), atlas storage and the sweep hook (§7), `atlas` CLI (§9.1). See §12.
> **Scope:** `kai_atlas/` (a copy of `yannik/` with the atlas added) (`sim-core`, `sim-server`, `evaluator/`, `dashboard/`)
> **Builds on:** [spec.md](spec.md) §7 (evaluation & discovery), [README.md](README.md) (several genomes, tissue identity)

## 1. Summary

Every sweep trial already finds and tracks large cell structures ("organisms"), but it only asks one question about them: *how butterfly-like is the best one?* The answer is folded into a single merit score, and the run's genome is kept only if the macro picture was novel enough to get into the archive. Everything else the sweep learned about which genome produces which kind of structure is thrown away.

This feature turns each trial into a **behaviour measurement**:

1. **Attribute** every tracked structure to the genome that built it (not to `lineage_id`, which carries no information in today's default worlds; see §2).
2. **Describe** each structure with an interpretable *behaviour descriptor* (shape, motion, life cycle, tissue layout) plus its existing CLIP crop embedding.
3. **Classify** it into a versioned, multi-label *behaviour taxonomy* (glider, rotor, pulsar, vesicle, replicator, …), with unsupervised clustering to surface behaviours nobody named yet.
4. **Record** the result in a persistent **Genome Atlas**: a database mapping *recipes* (genome + physics config) to the behaviours they produce and **how reliably** they produce them across seeds.
5. **Use** the atlas in reverse: pick a behaviour, get recipes that grow it, start a world from one, plant a specimen of it, or steer the next sweep toward more and better examples of that behaviour.

Search stays strictly in the outer loop. Behaviour classes choose which genomes get bred and replayed; they never reach cell-level fitness inside a world (spec.md §1, principle 6).

---

## 2. Current State & Gaps

| Area | Today | Gap |
|---|---|---|
| **Structure attribution** | `roi.py` gates tracks on `lineage_purity` and links components by `dominant_lineage` and mean colour. `eval_map.wgsl` writes the `lineage_id` of the highest-energy cell per bin. | With `turnover_rate > 0` (default `0.012`) every cell starts with `lineage_id = 1` (`engine.rs`, `init` path), so lineage purity is always ~1 and tells nothing apart. In worlds with several genomes, the genome number sits in `flags_color` bits 25..28, but the eval map never exports it, so a structure cannot be traced to its genome. |
| **What is measured** | Per ROI: symmetry, calibrated butterfly similarity, isolation, organism score, plus track kinematics (speed, heading, area CV, persistence). | No notion of *kind* of behaviour. A fast glider, a pulsing blob and a splitting colony with the same organism score look identical to the archive. |
| **Tracking** | Hungarian matching (`linear_sum_assignment`) links components one-to-one between snapshots. | Fission and fusion are invisible: a splitting organism shows up as one track ending and an unrelated one starting. Replication, one of the most interesting behaviours, is never detected. |
| **What is stored** | `archive.json`: one row per *admitted* world, one `genome.json` per admitted run, CLIP macro embedding for novelty. | Runs that were not novel enough are discarded with their genomes, although they may be the most reliable producers of a behaviour. Only the best ROI is stored; the other tracked structures are lost. |
| **Reproducibility** | A run is a single seed. `breed-hero` replays the top entry. | No measure of whether a genome produces its structure *reliably* (across seeds) or once by luck. Behaviour depends on genome **and** physics config **and** seed; only one combination is ever observed. |
| **Search** | `propose_config` explores Sobol points, otherwise mutates / crosses over parents picked by butterfly + organism merit. | Trial and error toward one fixed target. No way to say "find more rotors" or "find a faster version of this glider". |
| **Throughput** | Sweeps refuse `num_genomes > 1`. | Each trial tests exactly one genome although a world can hold 16. |

---

## 3. Concepts

| Term | Definition |
|---|---|
| **Genome** | A `WorldGenome` (`genome.json`, format v2): shared RNN + identity maps + adhesion matrix. Identified by `genome_hash` = SHA-256 of the canonical weight bytes plus shape (the hash `sim-server` already writes to checkpoint meta). |
| **Recipe** | The unit the atlas makes claims about: `(genome_hash, physics_hash)`; the genome hash covers the network shape. `physics_hash` hashes the `SimConfig` fields that change dynamics, excluding `seed`, `grid_size`, `target_pop`, `init_mode` and founder counts, which are *conditions* (below). The shader hash is recorded per trial as a condition too: early-stopped trials have no checkpoint to read it from, and keying recipes on it would split one recipe in two depending on how its runs ended. A genome without its physics is not reproducible, so the atlas never stores one without the other. |
| **Conditions** | `seed`, world size (`grid_size`, `target_pop`), `init_mode`, founder count, number of co-resident genomes, shader hash, GPU. Recorded per observation so reliability can be broken down by them. |
| **Structure** | One tracked component (`TrackedROI`) that passes the coherence gate, now carrying a genome attribution. |
| **Behaviour descriptor** | Fixed-length numeric vector describing a structure (§5). Versioned (`descriptor_version`). |
| **Behaviour class** | A named label from the taxonomy (§6). Multi-label: a structure can be `glider` + `bilateral` + `differentiated`. Versioned (`taxonomy_version`). |
| **Observation** | "Recipe R, under conditions C, produced structure S with descriptor D and classes K." The atom of the atlas. |
| **Reliability** | For recipe R and class K: share of independent seeds in which R produced at least one confident structure of class K, with a Wilson lower bound so 1/1 does not beat 9/10. |

---

## 4. Genome Attribution (replaces lineage)

### 4.1 Eval map `FLM2`

Extend `eval_map.wgsl` / `eval_map.rs` with three planes and bump the format version (the Python reader `flm.py` keeps reading older maps, which come from one-genome worlds: every occupied bin reads as genome 1, the other planes as empty):

| Plane | Type | Content |
|---|---|---|
| `dominant_genome` | `u8` | Genome number + 1 (1..16) of the highest-energy cell in the bin, `0` if empty. Taken from the same `dom_packed` winner as `dominant_lineage`, so it costs no extra atomics. |
| `genome_mask` | `u16` | Bitmask of genome slots present in the bin (`atomicOr` of `1 << slot`). Detects mixed bins without per-genome counters. |
| `identity` | `4 × i8` | Mean of the cell's first four identity values (the ones driving adhesion), fixed-point sums divided on the CPU like `vx`/`vy`. Gives the tracker tissue layout, independent of display colour mode. |

Cost: four more atomics per bin (`BinAccum` 9 → 13 words, +1 MiB at 256²) and +5 bytes per bin in the file (≈ +320 KiB per map). `dominant_lineage` stays for legacy worlds (`turnover_rate == 0`).

### 4.2 Tracker changes (`roi.py`)

- **Purity:** `genome_purity` = density-weighted share of a component's bins whose `dominant_genome` equals the component's majority genome, scaled down by the share of bins whose `genome_mask` has more than one bit set. Replaces `lineage_purity` in the gate when the world has `turnover_rate > 0`; legacy worlds keep using lineage.
- **Linking:** components only link to components of the same majority genome (hard constraint in the cost matrix), then by distance, area ratio and colour as today. Colour stays as a tie-breaker because it reflects tissue state.
- **Chimeras:** components whose purity is below `min_genome_purity` (default `0.8`) but that pass every other gate are kept and recorded as `chimera` observations with all participating genomes, instead of being dropped. They are interesting (cooperation between genomes) but never credited to a single recipe.
- **Fission / fusion:** after one-to-one matching, unmatched components of snapshot *t+1* whose area overlaps (on the torus, after advecting by the track velocity) a matched component's predecessor are linked as **children**. A track gets `parent_track` and `children`; an event is a *fission* when one track yields ≥ 2 children of the same genome each ≥ 25 % of the parent's mass that both persist ≥ 2 snapshots. Fusion is the mirror case. This is the basis of the `replicator` class.

### 4.3 Multi-genome screening

Lift the sweep's `num_genomes == 1` restriction for a new `screen` mode (§9.2). Up to 16 genomes share one world; each structure is attributed by §4.2. This multiplies genomes tested per GPU-hour by up to 16, at the price of interaction effects (competition, chimeras). Screening results are therefore marked `context = "shared"` and count toward reliability only after confirmation in single-genome worlds (§8).

---

## 5. Behaviour Descriptor

Computed per structure from the eval-map sequence of its track (CPU only, no extra GPU work), plus the crop embedding where crops exist. All lengths are in cell diameters, times in ticks, so descriptors compare across world sizes (spec.md §3.1).

### 5.1 Sampling

Today's window (`track_window = 8` snapshots at `eval_interval = 160`) is too coarse for oscillation and rotation. Add a **behaviour burst**: the last `burst_ticks` (default 320) of a trial dump eval maps every `burst_interval` (default 20) ticks, 16 extra maps ≈ 5 MiB per trial on tmpfs. The coarse window detects and gates structures; the burst measures fast dynamics on tracks alive at the end.

### 5.2 Features

| Group | Feature | Definition |
|---|---|---|
| **Size** | `mass` | Median live cells in the component. |
| | `radius` | Median equivalent-disc radius. |
| **Shape** | `elongation` | `1 − λ₂/λ₁` of the density-weighted second-moment tensor. 0 disc, →1 rod. |
| | `compactness` | Equivalent radius / extent (exists). |
| | `hollowness` | `1 − ρ(r < 0.35 R) / ρ(0.6 R < r < R)`, clipped to [0, 1]. High for vesicles and rings. |
| | `lobes` | Number of peaks of the boundary radius `r(θ)` sampled at 64 angles, after smoothing. |
| | `bilateral_sym` | Existing motion-aligned symmetry (crop-based when a crop exists, eval-map density otherwise). |
| | `radial_sym` | Max autocorrelation of `r(θ)` over rotations 2π/k, k = 2..8; also records the best `k`. |
| **Tissue** | `tissue_types` | Number of clusters in the `identity` plane over the component (same procedure as `count_color_regions`, on identity instead of RGB). |
| | `tissue_layout` | `radial` / `polar` / `mixed`: whether tissue types separate by distance from centre (core vs cortex) or along the heading axis (head vs tail), from the correlation of identity with `r` and with the heading coordinate. |
| **Motion** | `speed` | Track speed in d_c per 100 ticks. |
| | `straightness` | Net displacement / path length over the track (1 straight, →0 wandering). |
| | `turn_rate` | Mean signed heading change per 100 ticks. Sign gives chirality. |
| | `spin` | Density-weighted internal angular velocity around the centroid from the `vx`/`vy` planes, after subtracting the track velocity. Separates a rotating body from a body moving in circles. |
| **Life cycle** | `area_cv` | Exists. |
| | `pulse_period`, `pulse_power` | Dominant period and spectral power share of the burst's area series (Lomb–Scargle, robust to dropped frames). |
| | `growth` | Slope of log-mass over the track. |
| | `fission_count`, `fusion_count` | From §4.2, normalised per 1000 ticks. |
| | `lifetime` | Track length in ticks (lower bound when it spans the whole window). |
| **Ecology** | `copies` | Number of other concurrent structures of the same genome within descriptor distance `ε` (same kind repeated across the world). |
| | `isolation` | Exists (void fraction). |
| **Appearance** | `clip` | Crop embedding (exists for scored ROIs; computed for one representative per (trial, genome, class) otherwise). Not used by the rules, used by clustering and similarity search. |

The descriptor is stored raw; standardisation (robust z-scores per feature over the whole atlas) happens at query and clustering time so new observations never rewrite old rows.

---

## 6. Behaviour Taxonomy

### 6.1 Rule-based classes (v1)

Deterministic thresholds on the descriptor; each class also gets a **confidence** in [0, 1] (soft margin to the thresholds) so queries can ask for confident examples only. Thresholds live in one versioned table (`taxonomy.py`, `TAXONOMY_VERSION`), and changing them reclassifies stored descriptors without rerunning simulations.

| Class | Rule sketch | Notes |
|---|---|---|
| `blob` | Persistent, `speed` low, `spin` low, no pulse | Baseline organism. |
| `glider` | `speed` high, `straightness ≥ 0.7` | Swimmers (`cells1` comets). |
| `wanderer` | `speed` high, `straightness < 0.4` | Searchers / random walkers. |
| `circler` | `speed` high, `abs(turn_rate)` high, consistent sign | Orbiting swimmers. |
| `rotor` | `abs(spin)` high, `speed` low | Spinning discs, spirals. |
| `pulsar` | `pulse_power ≥ 0.4` | Breathing / oscillating bodies. |
| `vesicle` | `hollowness ≥ 0.5` | Membranes, rings (`cells1` vesicles). |
| `filament` | `elongation ≥ 0.8`, `compactness` low | Worms, strands. |
| `replicator` | `fission_count > 0` and children inherit class | The most valuable class: the structure makes copies of itself. |
| `grower` | `growth` clearly positive over the whole track | Expanding colonies. |
| `differentiated` | `tissue_types ≥ 2` | Modifier class. |
| `bilateral` | `bilateral_sym` high, `radial_sym` low | Modifier; the existing butterfly score becomes a further modifier `butterfly`. |
| `radial-k` | `radial_sym` high with best `k` | Modifier, e.g. `radial-3`. |
| `chimera` | Multi-genome component (§4.2) | Never attributed to one recipe. |

Modifier classes combine with the motion and shape classes, so the atlas can answer "bilateral differentiated glider".

### 6.2 Unsupervised clusters

Rules only find what someone thought of. A periodic job (`atlas cluster`) runs HDBSCAN on standardised descriptors concatenated with PCA-reduced CLIP embeddings. Each cluster gets an id, a medoid structure and a motion strip. Clusters that no rule class covers (< 50 % overlap) are flagged **unnamed** in the dashboard. A person can name one, which stores the cluster's medoid and radius as a prototype class (`proto:<name>`) that later observations match by nearest-prototype distance. This is how new classes enter the taxonomy.

### 6.3 Ground truth

A small labelled set (target: 200 structures, picked by stratified sampling over clusters) is labelled in the dashboard. Per-class precision/recall of the rules on that set is shown next to each class and checked in tests (§11), so threshold changes are measured, not guessed.

---

## 7. Genome Atlas Storage

### 7.1 Layout

The atlas lives next to the archive and survives across sweeps:

```text
archive[-tag][-nN]/
  archive.json            # unchanged: novelty archive for the scatter atlas
  atlas/
    atlas.sqlite          # source of truth (WAL mode, one writer, many readers)
    genomes/<hash[:2]>/<hash>.json.gz    # content-addressed, deduplicated (gzip: standard library)
    specimens/<obs_id>.flsp              # optional, best structures per (recipe, class)
    media/<obs_id>_strip.png             # motion strip of stored representatives
    atlas_index.json      # compact export served to the dashboard
```

SQLite keeps it a single file, needs no server, is in the Python standard library, and handles ad-hoc queries. `sim-server` does not open SQLite; it serves `atlas_index.json` and media like it serves the archive today, so the Rust side only gains static routes.

### 7.2 Schema

```sql
genome(hash PK, rnn_hidden, rnn_fan_in, format_version, bytes, first_seen_ms,
       parent_hash NULL, parent_b_hash NULL, op)          -- genealogy: mutate / crossover / random / import
recipe(id PK, genome_hash FK, physics_hash, physics_json,
       UNIQUE(genome_hash, physics_hash))
trial(exp_id PK, mode, status,                             -- mode: sweep / screen / confirm / manual
      seed, grid_size, target_pop, init_mode, num_genomes, ticks, adapter_name, shader_hash,
      config_json, created_ms)
trial_genome(exp_id FK, slot, recipe_id FK, final_share)   -- which recipe ran in which slot
observation(id PK, exp_id FK, recipe_id FK NULL, slot, context,   -- context: solo / shared / chimera
            track_json, descriptor BLOB, descriptor_version,
            clip BLOB NULL, crop_path NULL, strip_path NULL, specimen_path NULL,
            butterfly_score, organism_score)
observation_class(obs_id FK, class, confidence, taxonomy_version)
recipe_class_stats(recipe_id, class, taxonomy_version,     -- materialised, rebuilt on demand
                   seeds_tested, seeds_hit, reliability_lb, best_obs_id, mean_descriptor BLOB)
label(obs_id FK, class, author, created_ms)                -- human ground truth (§6.3)
```

### 7.3 Retention

- **Genomes:** every genome that ran in a trial reaching Tier 1 is stored (a 16-neuron genome is a few KiB; a 4096-neuron one about 2 MiB before compression). Genomes from early-stopped trials are stored only as hash + genealogy, so negative results ("this mutation killed it") still count without the bytes. A size cap (`--atlas-max-gib`, default 20) evicts weights of recipes with no confident class first.
- **Observations:** all gated structures, not just the top 4 that get crops. Descriptor rows are ~300 bytes.
- **Media & specimens:** only for the top `k` (default 3) observations per (recipe, class) by confidence, and for the top 50 per class atlas-wide.

The archive keeps its job (visual novelty for the scatter plot and hero picks); the atlas never rejects an observation for not being novel.

---

## 8. Reliability & Confirmation

A single seed proves little. The atlas separates **seen** from **confirmed**:

1. **Seen:** the recipe produced class K once (any context).
2. **Confirm queue:** a recipe is queued when it produces a confident K (`confidence ≥ 0.6`) that is rare in the atlas or better than that class's current best on a class-specific quality (e.g. `speed` for gliders, `fission_count` for replicators, `butterfly_score` for `butterfly`).
3. **Confirmation runs:** `confirm_seeds` (default 3) fresh seeds, single-genome, at `--fast` length and the sweep's world size. Workers take them interleaved with normal trials (default share 25 % of trials).
4. **Reliability:** Wilson 95 % lower bound of `seeds_hit / seeds_tested`. A recipe is **confirmed for K** at `reliability_lb ≥ 0.4`, which 3 hits in 3 seeds reach (0.44) and 2 in 3 do not (0.21).
5. **Transfer check (optional):** confirmed recipes for which a hero world is requested are also run once at the larger size; success is recorded as a condition-specific observation, so the atlas learns which behaviours survive scaling.

---

## 9. Using the Atlas

### 9.1 CLI (`flutterfly-eval atlas …`)

```sh
# Which classes exist, how many recipes are confirmed for each
uv run flutterfly-eval atlas summary

# Recipes that reliably make bilateral gliders, best first
uv run flutterfly-eval atlas query --class glider --class bilateral --min-reliability 0.5 --top 10

# Recipes that behave like a given structure (descriptor + CLIP nearest neighbours)
uv run flutterfly-eval atlas similar <obs_id> --top 10

# Write genome.json + preset.json for a recipe, ready for start_flutterfly.sh / the dashboard
uv run flutterfly-eval atlas export <recipe_id> --out ./recipes/glider-01

# Re-run classification after a taxonomy change (no simulation)
uv run flutterfly-eval atlas reclassify
uv run flutterfly-eval atlas cluster
```

### 9.2 Sweep modes

| Mode | Flag | What it does |
|---|---|---|
| `explore` | default | Today's sweep; every trial now also writes observations. |
| `screen` | `--screen --genomes 16` | Multi-genome worlds of random or mutated genomes. Attribution by §4. Cheap breadth. |
| `target` | `--target-class glider [--target-class bilateral]` | Behaviour-directed search (§9.3). |
| `confirm` | `--confirm-only` | Works off the confirm queue only. |

### 9.3 Behaviour-directed search

Instead of the fixed butterfly merit, parent selection in `propose_config` can draw from the atlas:

- **Target mode:** parents are recipes with the target class(es), weighted by `reliability_lb × class quality`. Offspring are mutations / crossovers of the parents' genomes with the parents' physics kept fixed in 80 % of proposals (so behaviour changes are attributable to DNA) and jittered in 20 %.
- **Quality-diversity mode:** a MAP-Elites grid over three interpretable, user-chosen descriptor axes (default `speed × radius × tissue_types`) with one elite recipe per cell; parents are drawn uniformly over filled cells. This replaces "novel macro picture" as the diversity driver for structure-level search, while the existing CLIP archive continues to drive world-level novelty.
- **Genealogy-aware mutation (later):** the `genome` table records parent→child edges with their class changes. Neuron indices whose mutation flipped a class often can be mutated preferentially in target mode.

### 9.4 Creating a specific structure

Two routes, with different guarantees:

| Route | How | Guarantee |
|---|---|---|
| **Grow** | Load a confirmed recipe (genome + physics) into a world: `start_flutterfly.sh --recipe <dir>`, the dashboard's **Grow** button, or the existing genome **Import** into a slot plus applying the recipe's physics. | Probabilistic: the structure develops from founders with probability ≈ reliability. It is a real organism of that DNA and can keep developing. |
| **Plant** | Transplant the stored `.flsp` specimen of an observation (existing `export-specimen` / transplant path) into a world running the same recipe. | Immediate: the exact structure appears, with its cell states and tissue identity. Survival still depends on physics and neighbours. |

`breed-hero` gains `--recipe` and `--observation` so a hero video can be made of a specific class rather than only of the top archive entry.

---

## 10. Dashboard

The atlas panel gets a **Behaviours** tab next to the existing scatter:

- **Class chips** with counts (seen / confirmed) and rule precision from §6.3. Selecting chips filters everything below.
- **Behaviour scatter**: any two descriptor axes or the PCA of standardised descriptors; points are observations, coloured by class, sized by reliability of their recipe.
- **Recipe card**: genome hash and genealogy, physics diff against the default preset, per-class reliability bars (`3/3 seeds`, `1/3 seeds`), representative motion strips, and actions **Grow on GPU n**, **Import into genome slot**, **Plant specimen**, **Find more like this** (starts or queues a target-mode sweep), **Export**.
- **Unnamed clusters** list (§6.2) with medoid strips and a **Name this behaviour** action.
- **Label mode**: keyboard-driven labelling of sampled observations for the ground-truth set.

The live view gains **Physics → Cell colour → Genome** (exists) plus an overlay outlining tracked structures in the current world with their live class, using the same tracker run on the live eval map stream at low rate.

---

## 11. Testing & Validation

- **Unit (no GPU):** synthetic eval-map sequences in Python fixtures for each rule class: a translating disc (glider), a disc with a rotating velocity field (rotor), a disc with sinusoidal area (pulsar), a ring (vesicle), a disc that splits into two drifting discs (replicator, fission linking), two touching discs of different genomes (chimera, purity). Each must be classified correctly and nothing else at high confidence.
- **Format:** `FLM2` round trip in Rust; `flm.py` reads `FLM1` and `FLM2`; `dominant_genome` empty ⇔ density 0 (mirrors the existing lineage test in `eval_map.rs`).
- **Attribution (GPU, ignored by default):** a 2-genome clonal world where genome 2 is the zero genome must attribute every gated structure to slot 0.
- **Determinism:** reclassifying an atlas twice gives identical rows; descriptors are pure functions of the eval maps.
- **Ground truth gate:** per-class precision on the labelled set must not drop by more than 0.05 when thresholds change (test reads a checked-in label export).
- **End-to-end:** a 20-trial `--fast` sweep fills the atlas, `atlas query` returns rows, `atlas export` output loads in `sim-server run`.

---

## 12. Milestones

| # | Deliverable | Depends on | State |
|---|---|---|---|
| **M1** | `FLM2` planes, genome purity + genome-aware linking in `roi.py`, chimera tracks. Lineage only for legacy worlds. | — | The genome plane is being added by the structure-detection work; `behavior.py` already reads `dominant_genome` when a map has it. |
| **M2** | Fission/fusion linking, behaviour burst, descriptor (§5), rule taxonomy v1 (§6.1), synthetic tests. | M1 | Descriptor, taxonomy and synthetic tests done (`behavior.py`, `taxonomy.py`). Open: fission/fusion (`replicator` cannot fire yet), burst, identity plane (tissue types come from display colour). |
| **M3** | `atlas.sqlite` + content-addressed genomes; every sweep trial writes observations; `atlas summary/query/export/reclassify`. | M2 | Done (`atlas.py`, `atlas` CLI, also `show` and `classes`). Open: size cap, media and specimens per observation, `atlas_index.json`. |
| **M4** | Confirm queue & reliability (§8); `--recipe` for `start_flutterfly.sh`, `run` and `breed-hero`; specimens for top observations. | M3 | Reliability scoring done; confirmation runs open. |
| **M5** | Dashboard Behaviours tab with recipe cards and Grow / Import / Plant. | M3 (M4 for reliability) | Open |
| **M6** | `screen` mode with 16 genomes per world; `target` and quality-diversity proposal modes. | M4 | Open |
| **M7** | Clustering, unnamed clusters, labelling, prototype classes, ground-truth gate. | M5 | Open |

M1–M3 already pay off on their own: sweeps stop throwing away genomes and behaviours, even before search uses them.

---

## 13. Open Questions

1. **Which classes matter most?** The taxonomy above is a starting point. If the goal remains "butterfly-ish", `bilateral` + `differentiated` + `glider` + `replicator` are the classes to tune first.
2. **Is physics part of the search?** If the physics stays fixed for a project, recipes collapse to genomes and reliability gets cheaper to establish. If it keeps being swept, the atlas has to keep them paired, as specified.
3. **Interaction-dependent behaviour.** Some structures only appear next to other genomes (predator–prey). Should a recipe be allowed to be a *set* of genomes? The schema can carry it (`trial_genome`), the reliability model currently cannot.
4. **Cross-shape transfer.** A genome only runs on its own `rnn_hidden`/fan-in. Should the atlas be split per shape (as archives already are via `-nN`) or shared with shape as a filter? Proposed: one atlas per archive directory, i.e. per shape, matching today's layout.
5. **Storage budget** for large networks (4096 neurons) and specimen files at 1M-cell scale.
6. **Live classification cost** in the dashboard overlay at 3M cells.
