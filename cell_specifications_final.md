# FLUTTER Cell Specifications — FINAL (v1.0)

> Resolved version of `cell_specifications.md`. Every point that was unclear in the
> draft has been filled in with a concrete rule chosen to fit the existing GPU
> simulation (192² toroidal grid, 96×96 energy field, per-tick compute passes).
> Each cell is additionally **controlled by a small recurrent neural network (RNN)**,
> which decides its actions every tick. All parameters below are collected in the
> "Parameter table" at the end and should live in one easily editable file
> (`cell_params`) consumed by the simulation.

---

## 1. General information (Rule set)

- Cells have five heritable **traits** (specializations) with **trait values in [0, 1]**.
- The more a cell specializes in one trait, the better it performs there, but it
  **loses** performance in other areas (trade-offs are encoded per trait).
- **Expressions** are the observable results of the traits (see §4). They are what
  the simulation actually uses each tick.
- Cells **die at 0 ATP**. ATP ≤ 0 → cell is removed, its traits and RNN state vanish.
- Initial conditions:
  - All trait values start at **0.5** (generalist founders).
  - Every cell starts with **20 ATP**.
- Cell energy bookkeeping:
  - `CellEnergy = Σ over traits ( production/consumption × trait value )`
  - Production values are positive, consumption values are negative (see §3).
  - `CellEnergy` is the *per-tick net ATP balance*, not a stored amount. The stored
    amount is simply the cell's ATP pool.
- Mutation on reproduction: each trait value changes randomly by at most **±0.04**
  (absolute), clamped to [0, 1]. The RNN weights mutate similarly (see §6).

---

## 2. Modifier lookup table

| Symbol | Value |
|--------|-------|
| `++`   | +2    |
| `+`    | +1    |
| `0`    | 0     |
| `-`    | -1    |
| `--`   | -2    |

Expression of a trait = base value + (Σ modifiers from all traits) × trait value.
All ATP amounts scale with the trait value exactly like the modifiers do:
a trait at 0.5 gives half of its listed effect.

---

## 3. List of Traits

### 3.1 Energy production
| Effect | Modifier |
|---|---|
| converts "background" energy into usable ATP (up to 71 ATP/tick at value 1.0) | energy production `++` |
| slower movement (except while inside a confined space) | movement speed `-` |
| less resilience to being killed by predators | resilience `-` |

- ATP: **+71** per unit trait value per tick (income).
- Upkeep: this trait's own ATP line already covers it (income > 0); no extra upkeep.

### 3.2 Reproduction
| Effect | Modifier |
|---|---|
| higher rate of reproduction | reproduction rate `++` |
| slower movement (except while inside a confined space) | movement speed `-` |
| less resilience to being killed by predators | resilience `-` |

- ATP: **−20** per unit trait value per tick (upkeep).
- Lowers the ATP threshold required to trigger division (see §8).

### 3.3 Structural
| Effect | Modifier |
|---|---|
| can bind to other cells / form walls of confined spaces | connecting `++` |
| more resilience to being killed by predators | resilience `+` |
| slower | movement speed `--` |
| worse at overtaking | overtaking `-` |

- ATP: **−10** per unit trait value per tick (upkeep).
- Bound pairs of cells move as one (shared velocity, see §5).

### 3.4 Movement efficiency
| Effect | Modifier |
|---|---|
| faster movement | movement speed `+` |
| less resilience to being killed by predators | resilience `-` |

- ATP: **−10** per unit trait value per tick (upkeep).

### 3.5 Overtaking
| Effect | Modifier |
|---|---|
| can kill other cells more easily | overtaking `++` |
| cannot bind well to other cells | connecting `-` |
| slower reproduction rate | reproduction rate `-` |

- ATP: **−30** per unit trait value per tick (upkeep).

> **Design note:** every trait except Energy production carries an ATP upkeep that
> scales with its value, which is what prevents "max everything" strategies and
> enforces specialization pressure.

---

## 4. List of Expressions (with base values)

Each expression is computed from the trait modifiers. Base values are what a cell
with all traits at 0 performs with:

| Expression | Base | Formula |
|---|---|---|
| energy production | 0 ATP/tick | `base + 2 × Σ(++ × trait)` (from Energy production) |
| reproduction rate | 1.0 | `1.0 + 2 × Σ(repro modifiers × trait)`; gates division threshold |
| movement speed | 1.0 texel/tick | `1.0 + Σ(speed modifiers × trait)`, clamped ≥ 0.1 |
| connecting | 0.0 | `0 + 2 × Σ(connect modifiers × trait)`; ≥ 0.5 required to bind |
| resilience | 1.0 | `1.0 + Σ(resilience modifiers × trait)`, clamped ≥ 0.1 |
| overtaking | 0.5 | `0.5 + 2 × Σ(overtake modifiers × trait)`, clamped ≥ 0 |

---

## 5. Binding and confined spaces

- **Binding:** two cells with `connecting ≥ 0.5` that move into contact (distance
  ≤ 1 texel) become bound. Bound cells share one velocity; the RNN of each cell
  steers the shared velocity (their desired velocities are averaged).
- **Confined spaces** are created when a chain of bound cells forms a **closed
  loop** (a cell connects back to itself through other cells).
  - Detection: incremental **union–find** over the binding graph each tick; a
    confined space exists when a loop closes (edge joining two vertices already in
    the same component). Interior cells are found by **flood-fill from the grid
    border** on the torus; cells not reachable from the border are inside.
- **Walls:** all cells on the loop form the "wall".
  - Wall movement is the **average velocity of all wall cells** (each wall cell's
    RNN contributes its desired direction; the average is the wall velocity).
- **Interior cells** can still move, but not break out of the wall:
  - `final_cell_movement = wall_movement + cell_movement`
  - Escape is only possible by **killing a wall cell** (which opens a gap, see §7).
- If the loop is broken (a wall cell dies), interior cells are released and return
  to normal movement.

---

## 6. RNN control (new)

Every cell is controlled by a small **recurrent neural network**:

- **Architecture:** single-layer GRU-style RNN, hidden size 8, implemented fully in
  the compute shader (weights stored in a buffer, one row per cell).
  - Inputs (per tick, normalized): local energy field value (8 neighbor samples of
    the 96×96 field around the cell), own ATP (normalized), nearest-neighbor vector
    and nearest-neighbor type (same / bound / wall / predator-like high-overtaking),
    own trait vector (5), wall membership flag (1).
  - Hidden state: 8 floats, persisted per cell between ticks.
  - Outputs (softmax-gated action vector, 4):
    1. **Move** — desired direction/velocity (2 outputs, tanh).
    2. **Bind / unbind** — attempt to bind with nearest free cell (sigmoid gate).
    3. **Kill** — start/continue an overtaking attack on nearest cell (sigmoid gate).
    4. **Reproduce** — request division when eligible (sigmoid gate).
- **Eligibility gates (RNN cannot bypass):**
  - Kill requires ATP > 100 (see §7).
  - Reproduce requires CellEnergy ≥ division threshold (see §8).
  - Bind requires `connecting ≥ 0.5`.
- **Heritability:** the RNN weights are heritable. On reproduction, offspring
  weights = parent weights + Gaussian noise (σ = 0.04, same magnitude as trait
  mutation). The founder population starts with randomized weights
  (uniform in [−1, 1], seeded per world).
- This makes traits the *slow, heritable* specialization layer and the RNN the
  *fast, individual* behavior layer.

---

## 7. Killing other cells

- **Initiation:** the cell's RNN outputs a kill action; the kill only starts if the
  attacker's ATP > **100**.
- **Cost:** killing costs **100 ATP**, reduced by the attacker's overtaking
  expression: `cost = 100 × (1 − 0.5 × overtaking)` (so a maxed overtaking cell
  pays 75).
- **Duration:** the kill takes **20 ticks** of continuous contact (distance ≤ 1
  texel). If the victim leaves contact, the attack resets (no partial progress).
- **Resolution at completion:** compare `overtaking × (ATP/100 capped at 2)` of the
  attacker vs `resilience × (ATP/100 capped at 2)` of the victim — **higher wins**.
  The loser dies; a tie favors the attacker.
- **On death:**
  - The cell's ATP is released and **spills**: it spreads over an area of twice the
    cell's radius.
  - Every cell within the spill radius (including non-killers) receives
    `share = ATP × (1 − d / radius_max)` normalized so the total spilled ATP is
    conserved (purely proximity-based, no killer bonus).
  - All of the dead cell's bindings are removed; any confined space containing it
    loses a wall cell (interior cells released if the loop breaks).

---

## 8. Reproduction

- **Trigger:** the cell's RNN outputs a reproduce action, eligible only when
  `CellEnergy ≥ 400 − 100 × reproduction trait value` (the reproduction trait
  lowers the threshold, down to 300 at value 1.0).
- **Cost:** the parent loses **350 ATP**; the newborn starts with **20 ATP**.
- **Cooldown:** a cell cannot reproduce more than once per 50 ticks.
- **Offspring:**
  - Spawned at a random free neighboring texel (toroidal wrap).
  - Trait values inherited with ±0.04 absolute mutation per trait, clamped to [0, 1].
  - RNN weights inherited with Gaussian noise (σ = 0.04).
- **Population cap:** if a world exceeds `MAX_CELLS` (grid²/3), the oldest-reproducing
  overflow cells are removed to keep the GPU buffers fixed-size.

---

## 9. Energy

- Background energy already exists in the simulation as the 96×96 energy field.
- Background energy must be **converted to ATP** by the Energy production trait
  (up to 71 ATP/tick per unit trait value) before it is usable by the cell.
- Conversion draws from the field: the cell consumes field energy in its radius
  (1 texel) proportionally to its energy-production trait value; the field
  regenerates slowly each tick (regeneration rate = 0.1 field units/texel/tick).
- Every tick, all ATP upkeeps (§3) are deducted; ATP < 0 → death at 0.

---

## Parameter table (for the easily editable params file)

| Parameter | Value |
|---|---|
| `TRAIT_MIN / TRAIT_MAX` | 0.0 / 1.0 |
| `TRAIT_INIT` | 0.5 |
| `TRAIT_MUTATION` | 0.04 (absolute, per trait) |
| `RNN_HIDDEN` | 8 |
| `RNN_WEIGHT_MUTATION_SIGMA` | 0.04 |
| `ENERGY_PRODUCTION_MAX` | 71 ATP/tick per unit trait |
| `UPKEEP_REPRODUCTION` | 20 ATP/tick per unit trait |
| `UPKEEP_STRUCTURAL` | 10 ATP/tick per unit trait |
| `UPKEEP_MOVEMENT` | 10 ATP/tick per unit trait |
| `UPKEEP_OVERTAKING` | 30 ATP/tick per unit trait |
| `START_ATP` | 20 |
| `KILL_ATP_THRESHOLD` | 100 |
| `KILL_COST` | 100 (× (1 − 0.5 × overtaking)) |
| `KILL_DURATION_TICKS` | 20 |
| `SPILL_RADIUS_FACTOR` | 2.0 (× cell radius) |
| `DIVIDE_BASE_THRESHOLD` | 400 |
| `DIVIDE_TRAIT_REDUCTION` | 100 × reproduction trait |
| `DIVIDE_PARENT_COST` | 350 |
| `DIVIDE_OFFSPRING_ATP` | 20 |
| `REPRODUCE_COOLDOWN_TICKS` | 50 |
| `BIND_CONNECTING_MIN` | 0.5 |
| `FIELD_REGEN` | 0.1 field units/texel/tick |
| `BASE_MOVEMENT_SPEED` | 1.0 texel/tick |
| `BASE_RESILIENCE` | 1.0 |
| `BASE_OVERTAKING` | 0.5 |