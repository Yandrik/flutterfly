# flutterfly-eval

Finds lifeforms in Flutterfly worlds, ranks them by how they behave, harvests their DNA, and
merges or trains that DNA. Everything runs on the local GPU and CPU. No language or vision model
judges anything in the search or the scoring.

```sh
uv sync
uv run pytest                                   # no GPU or simulator needed
uv run flutterfly-eval sweep --gpus 0 --trials 140 --explore-trials 50 --merge-fraction 0.6
uv run flutterfly-eval inspect --run-dir <run dir> --out-dir /tmp/sheets
uv run flutterfly-eval report --output ../archive/report.html
```

`--sim-server` defaults to `../target/release/sim-server`, `--archive-dir` to `../archive` and
`--checkpoints-dir` to `../checkpoints`. `sim-server serve` reads the same two directories when it
is started from the parent directory. `../run_eval.sh` builds the simulator and starts a sweep.

## What counts as a lifeform

`roi.py` segments each of the newest ten eval maps at several density levels, and also by contrast
against the local background so that a body inside a lawn is found. It links components into
tracks; two components are only linked if their outlines overlap. `lifeform.py` scores each track:

```
lifeform_score = 1.6 * identity * distinctness^0.7 * richness * (0.15 + 0.85 * organs^0.6)
```

| Term | What it measures |
|---|---|
| identity | Snapshots tracked, outline and color layout that stay the same from snapshot to snapshot (rotation allowed), cells in one touching piece, at least ~600 cells |
| distinctness | Denser than its surroundings at its own scale, or another color and lineage than the lawn around it |
| organs | Colors arranged in shells or sectors, counted on the body's own cells: not its outermost bins, and not bins in the color of the lawn unless the body stands out by density |
| richness | 40% organs, 20% movement and internal flow, 20% replication, 12% outline, 8% distinctness |
| replication | Share of cells in the body younger than one snapshot interval (from checkpoints), in a body that keeps its mass, plus a bonus for a verified fission |

A body of one color keeps 15% of its score, which is below `LIFEFORM_PASS = 0.10`. Soup fragments
fail on identity. A track made of two or more separate bodies is dropped where the bodies are
tracked on their own as well.

Fission is only counted when a body of 1000 or more cells, cohesive and denser than its
surroundings, becomes two tracked bodies that add up to its mass, lie inside its old outline and
both persist for three snapshots.

`flutterfly-eval inspect` writes a contact sheet per run: the macro view with the tracked bodies,
and per body its mask outline on the eval map and a rendered crop for every snapshot, with the
score terms. A fission gets a strip of its own. Use it to check any change to the scoring by eye.

## Butterfly tag

`scoring.py` compares aligned crops with synthetic butterflies (SigLIP) and measures bilateral
symmetry, as before. The result is a tag: it is 0 unless the body has `lifeform_score >= 0.10` and
at least three scored snapshots, it uses the lower quartile over snapshots, and it has no part in
archive admission or parent selection unless the objective gives it a weight. By default it only
breaks ties between equal lifeform scores.
`verify-synthetic` checks the tag on rendered butterflies and distractors.

## One sweep trial

1. `search_space.py` proposes a `SimConfig`: Sobol exploration first, then mutations of archive
   entries. With probability `--merge-fraction` the child also starts from DNA: its parent's
   (`inherit`), a Hungarian crossover with a neighbor in the archive, or both co-seeded.
2. `sim-server run` simulates it; `flm.py` stops dead or exploded worlds early (Tier 0).
3. `roi.py` and `lifeform.py` track and score bodies; `scoring.py` adds births and the butterfly tag.
4. `archive.py` admits the run if it is novel or beats its nearest neighbor under the sweep's
   objective, by default lifeform score plus open-endedness. The DNA of the best bodies (cells inside the body mask) is kept as
   `runs/<exp>/organism_dna.flgb`.
5. Every trial, admitted or not, is logged in `<archive>/trials.jsonl` with its DNA operator,
   parents and scores.

### Replaying an admitted experiment

New entries record whether the trial used a founder bank. When it did, keep
`runs/<exp>/founders.flgb` with the archive. This is the exact input to the trial, including
any merge or fallback. The other banks contain DNA harvested at the end of the run.
Launch Live and Hero checkpoint regeneration use this input and verify the tick-zero state
hash. A missing required bank stops replay. Older entries retain their previous behavior.

## Objective and steering

`steering.py` holds what a sweep optimizes and how it is steered while it runs. `--objective` picks
the weights of `selection = lifeform * L + butterfly * B + organism * O + craft * C`, which chooses parents,
and of `merit = max(selection + 0.3 * L * oe, oe * OE)`, which decides who holds a niche.

| Objective | L | B | O | C | OE | Parents chosen by open-endedness |
|---|---|---|---|---|---|---|
| `lifeform` (default) | 1 | 0 | 0 | 0 | 1.8 | 25% |
| `butterfly` | 0.6 | 1 | 0 | 0 | 1.8 | 40% |
| `organism` | 0 | 0 | 1 | 0 | 1.8 | 40% |
| `open_ended` | 0.3 | 0 | 0 | 0 | 3 | 80% |
| `crafter` | 0.5 | 0 | 0 | 1 | 1.8 | 25% |

`organism` is the older score of clean isolated bodies in void. The butterfly tag is 0 for
anything that fails as a lifeform, so `butterfly` chooses among lifeforms. An entry from before the
lifeform score counts with `butterfly + 0.6 * organism` in place of a lifeform score.

### Materials and the `crafter` objective

With materials on (`../materials_plan.md`), every trial reads `crafting_tree.json` and the materials
keys of `metrics.jsonl` (`materials.py`) into `ArchiveEntry.materials`: `materials_discovered`,
`max_tier_crafted`, `enzyme_diversity`, `specialist_count`, `material_energy_share`,
`craft_entropy`, `share_rate`, `kin_share_fraction`, `tree_s_max` and more. Counters take the
run's largest value, states its last line, rates the mean over the second half of the run. The
entry also carries flat `max_tier_crafted`, `materials_discovered` (both null without materials)
and `craft_score = max_tier_crafted / 8 + materials_discovered / num_materials` (0..2, 0 without
materials), which the craft weight `C` multiplies.

`--materials` turns materials on in every trial and also searches the `materials_params` of
`search_ranges.json` (minerals, deepest tier, spawn rate, craft cost, energy per unit, enzyme cost,
lock size, founder gene density; `a_max` stays 2.0). It is on by default for `--objective crafter`
(or any objective with a craft weight), for `materials.*` ranges in `--ranges`, and for a settings
file with `"materials": true`; `--no-materials` turns it off. Without it, a sweep proposes exactly
what it did before materials existed. `--set materials.<key>=<value>` (or `--set
materials={...}`) pins single settings and is checked against `MaterialsConfig` in
`crates/sim-core/src/config.rs`. A `crafter` objective chosen later through `steer.json` keeps the
sweep's search space, so without materials its craft term is 0.

Before every proposal the sweep reads `steer.json` in the archive directory, which the dashboard's
Sweep tab writes (`sim-server` checks it first). All keys are optional:

```json
{
  "objective": {"name": "custom", "lifeform": 1.0, "butterfly": 0.5, "organism": 0.0, "oe": 1.8, "oe_share": 0.25},
  "parents": ["exp-00012"],
  "boost": {"exp-00031": 0.5},
  "ban": ["exp-00007"],
  "explore_fraction": 0.2,
  "mutation_strength": 0.15,
  "resources": 20,
  "pop_min": 20000,
  "pop_max": 200000,
  "pop_goal": 60000
}
```

- A custom objective counts a weight it leaves out as 0 (`oe` 1.8, `oe_share` 0.25). It may
  also weigh `craft`; `{"name": "crafter"}` picks the preset.
- `parents`: while any is listed, every mutation descends from one of them. DNA merges still take
  their partners from the parent's neighbors in the archive.
- `boost` is added to an entry's merit and selection score; `ban` retires entries.
- `resources` (0 to 100) pins `ambient_energy` and `oasis_power`; 50 is the simulator default.
- Trials ending outside `pop_min..pop_max` live cells are counted but not archived. `pop_min` also
  replaces the "extinct" threshold of the Tier-0 gate. `pop_goal` scales merit by the distance of
  the live population from it.

A broken file is ignored with a warning and the last valid one stays in force. A steered sweep is
no longer reproducible from its seed alone. `sweep_status.json` next to it reports progress.

## DNA tools

```sh
uv run flutterfly-eval harvest-dna --checkpoint ckpt.flf --eval-dir <run dir> --output a.flgb
uv run flutterfly-eval merge-dna --inputs a.flgb b.flgb --mode crossover --output child.flgb
uv run flutterfly-eval merge-dna --inputs a.flgb b.flgb --mode symbiotic --output both.flgb
uv run flutterfly-eval finetune --sim-server $SIM --config world.json --seed-dna a.flgb b.flgb \
  --generations 4 --population 5 --elites 2 --eval-seeds 3 --out-dir /tmp/lab/ft
```

- `crossover` matches the hidden neurons of two parents (Hungarian) and swaps whole neurons.
- `symbiotic` interleaves the genomes of both donors as founders. Each donor's lineage hues are
  turned as a whole, so its organs keep their colors relative to each other.
- `finetune` evolves DNA in one fixed world. Each candidate runs in `--eval-seeds` worlds shared
  by all candidates of a generation and is ranked by its mean, because the score of the same DNA
  varies a lot from seed to seed. `finetune_history.json` lists every candidate per world.

## Limits

- The same config and DNA scores very differently across seeds (standard deviation around 0.1 on
  a 0 to 0.7 scale). Compare DNA over several seeds, never on one trial.
- Two bodies that touch, or a cluster of several, can still be tracked and scored as one.
- A large region of mixed colors that keeps its outline scores around 0.2 to 0.3.
- Approach B's simulator can be run and inspected (`inspect --sim-server
  <B>/target/release/sim-server --config adhesion_organs`; a preset name works as `--config`).
  The DNA tools read neither its checkpoints (format 4) nor its genome banks (another genome
  size), so births are not counted there and harvest, merge and finetune do not apply. The sweep
  does not search B's new parameters; they can only be pinned with `--set`.
- `vlm-judge` and `breed-hero` are unchanged. `vlm-judge` is optional and outside
  the search; `breed-hero` follows its ranking only if `vlm_judge.json` exists.
