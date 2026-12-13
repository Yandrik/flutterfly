# Minerals, Materials & Crafting: Design and Implementation Plan

Status: phases 0–3 are implemented in the engine; phase 4 renderer work is tracked separately. Section 8 records the current contract.

## 1. The idea

Each world generates a random crafting tree. Cells collect raw **minerals** from deposits, pass minerals and materials to each other, craft them into **materials** inside a single cell, and burn a material together with the food they eat to get more energy out of it. Cells that craft deeper materials grow and divide faster, so evolution selects for collecting, sharing and crafting without a hand-written fitness term.

### 1.0 Decisions so far

| Question | Decision |
|---|---|
| Energy rule | Burning: `bonus = used · energy_per_unit · (a − 1)`, applied to the food the cell takes in that tick (1.1) |
| Raw minerals | `a = 1.0`: only crafted materials give a buff |
| `a_max = 2.0` | Hard cap, reached by a scaling on crafting steps over the finished tree, not by rejecting recipes (1.2) |
| Sharing | Cells can hand minerals and materials to touching cells and drop or pick them up from the ground |
| Crafting | Happens only inside one cell: every input must be in that cell's own inventory |
| Genetics | Each material has a genetic lock generated with the tree; only cells whose enzyme genes fit it can craft it (2.1, 3.7). Burning and sharing need no genes |

### 1.1 Energy rule

A unit of material boosts `energy_per_unit` of the food energy the cell takes in:

```text
used  = min(amount_in_slot, intake / energy_per_unit)     // intake = nutrient gain + pellet meal this tick
bonus = used · energy_per_unit · (a − 1)
energy += bonus;  amount_in_slot -= used
```

With `energy_per_unit = 1`, this is "1 unit of material + 1 unit of food energy → `a` units of energy". The difference from a fixed rule is that a cell can only burn as fast as it eats. Hoarding material doesn't let a starving cell survive, so the buff rewards cells that both feed and craft. Raw minerals have `a = 1.0`, so burning one gives exactly zero bonus. Minerals only matter as crafting inputs.

### 1.2 Tree values: raw formula, then scaling to `a_max`

The generator first computes every material's **raw** value with the arity formula:

| Recipe arity | Chance | Raw value |
|---:|---:|---|
| 2 inputs | 70 % | `a = 1.1 · a₁ · a₂` |
| 3 inputs | 25 % | `a = 1.2 · a₁ · a₂ · a₃` |
| 4 inputs | 5 % | `a = 1.3 · a₁ · a₂ · a₃ · a₄` |

The raw values grow double-exponentially with tier: a balanced binary tree reaches 1.33 at tier 2, 4.18 at tier 4, 19.2 at tier 5 and 402 at tier 6. So the raw value only decides the **order** of materials. The effective value cells actually burn comes from a scaling on **crafting steps**:

```text
s      = ln(a_raw) / ln(1.1)                 // raw value in 2-input crafting steps; minerals: s = 0
s_max  = largest s in the tree
a      = 1 + (a_max − 1) · ln(1 + s) / ln(1 + s_max)
```

`s` counts how many 2-input crafting steps the raw value corresponds to: a tier-1 2-input material is 1 step, a tier-1 3-input one is about 1.9, and a balanced tier-3 binary material is 7. Each further step adds a little less value than the one before, and the deepest material lands exactly on the cap.

| Largest raw `a` in the tree | `s_max` | Tier 1, 2 inputs | Tier 1, 3 inputs | Tier 1, 4 inputs | Tier 2 | Tier 3 | Tier 4 | Tier 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4.18 (tier 4) | 15 | 1.25 | 1.39 | 1.48 | 1.50 | 1.75 | 2.00 | — |
| 19.2 (tier 5) | 31 | 1.20 | 1.31 | 1.38 | 1.40 | 1.60 | 1.80 | 2.00 |
| 402 (tier 6) | 63 | 1.17 | 1.26 | 1.32 | 1.33 | 1.50 | 1.67 | 1.83 |

(Tier 2 to 5 are balanced binary materials; the tier-6 tree tops out at 2.00.)

Why this scaling:

- **Minerals stay at exactly 1.0** (`s = 0`), so only crafted materials give a buff.
- **The cap is exact.** The deepest material gives `a = 2.0`, and the shader clamps `a ≤ a_max` as a float safety net.
- **Order is preserved.** More steps, and 3- or 4-input recipes over 2-input ones, are always worth more, so the 1.1 / 1.2 / 1.3 rule still decides what is better.
- **Shallow materials keep a real bonus whatever the tree's depth.** A first 2-input material is worth 1.17–1.25 in every tree above, because the scaling only depends on `s_max` through a logarithm. These first steps are what evolution has to find first, so they must pay off.
- **Each tier is worth roughly the same increase** (about +0.2 per tier in the table) instead of almost everything sitting at the top.

Rejected alternatives:

- *Multiplying all values by `2 / max raw a`* pushes minerals and shallow materials below 1.0 and turns them into penalties.
- *Raising all values to the same power* (`a' = a^k`, the previous draft) keeps minerals at 1.0 but crushes shallow materials when the tree is deep: with a raw maximum of 402, a tier-1 material is worth only 1.01.

**Trade-off this creates:** per mineral used, deep materials are now less efficient than shallow ones. A tier-1 material uses 2 minerals for +0.2; a tier-4 one uses 16 for +0.8. Per unit carried and per tick of burning, deep materials are clearly better. Burning is limited by how much the cell eats (1.1) and a cell has only 4 slots, so deep materials pay off wherever food or inventory space is the limit, and shallow ones where minerals are scarce. That gives cells a real strategic choice instead of "always go to the top". If deep crafting turns out to be too rare, the scaling can be made less concave by replacing `ln(1 + s)` with `(1 + s)^γ − 1` (with `γ` between 0 and 1, normalised the same way).

### 1.3 Energy accounting and the supply offset

**How energy moves today.** The world is an open system. Energy enters every tick through ambient and oasis nutrient injection in `field_step.wgsl` (and pellet spawns in particle worlds). It leaves through field decay, the cells' basal, motor, emission and division costs, pellet decay and rounding. The engine's conservation guarantee is local: uptake, predation and lysis can never *create* energy, only move or destroy it. The thermostat (`update_thermostat`) scales the supply by the population relative to `target_pop`.

**What materials change.** The material bonus `(a − 1) · used · energy_per_unit` is a second inflow. It doesn't break the local rules (it's an explicit source, like injection), but it raises the world's total energy budget. Two limits keep it bounded: `a ≤ 2`, so burning at most doubles the food it's burned with, and burning is limited by intake, which in steady state can't exceed the supply. So the bonus is always at most the supply, and in practice much less. The thermostat would partly hide the extra energy by cutting supply once the population overshoots, but it regulates the population, not energy, and only after a delay.

**Supply offset (`material_offset`, default 1.0).** Each tick the GPU measures the bonus paid out and takes it off the next tick's supply, so materials redistribute energy instead of adding it:

```text
B   = material bonus paid out this tick                (stats.material_energy_fixed, from cell_sense_rnn + apply_meals)
I   = energy actually injected this tick               (stats.supply_injected_fixed, measured in field_step + pellet spawns)
B̄, Ī = EMAs of B and I                                  (smooth over ~50 ticks so the offset doesn't oscillate)
f   = clamp(1 − material_offset · B̄ / Ī, f_min, 1)     // f_min = 0.05 keeps some supply flowing
supply_next = thermostat supply · f                      // ambient, oases and pellet spawn chance all scaled by f
```

- `material_offset = 1` keeps the total inflow (injection + bonus) at what a world without materials would get: materials become **energy-neutral for the world**, and crafters gain at everyone else's expense. `0` turns the offset off (materials add energy), and values in between allow partial compensation.
- The offset uses the **bonus energy**, not the material amount. Units of different materials are worth different amounts (`a` from 1.17 to 2.0), so the energy is what has to be balanced. The amount burned is tracked separately for the statistics.
- It runs entirely on the GPU, in `update_thermostat`, like the thermostat, with no readback. The one-tick delay (bonus measured in tick `t`, supply reduced from tick `t + 1`) is the same delay the thermostat already has.
- **Pellet-only worlds** ("Replace field energy"): `I` is then the energy of spawned pellets, and `f` scales the spawn chance.
- **If `B̄ > Ī`** (only possible briefly, after a sudden supply drop), `f` stops at `f_min`. The rest of the bonus is still paid and shows up in the ledger as unbalanced inflow. Scaling the bonus itself down as well would be the stricter alternative, but it would change what a material is worth while a cell is using it.
- **Measuring `I`:** the ambient part is exactly `ambient_eff · dt · G²`. The oasis part varies with pulsing and drift, so `field_step` sums it per workgroup and adds it to a fixed-point atomic (integer atomics keep it deterministic). Pellet spawns add `food_energy` per spawned pellet.

What the offset does **not** make exact: removing `B` from the supply reduces what cells eat by less than `B`, because part of the supply would have decayed in the field anyway. With the offset on, the total energy *entering* the world is unchanged; the share of it that reaches cells goes up slightly. That's the intended effect, since crafters are meant to use the world's energy more efficiently.

**Energy ledger.** To verify all this, `SimStats` gets a per-tick ledger in fixed point: injected supply, pellet energy spawned, material bonus, uptake, pellet meals, predation transfers, the cost terms (basal, motor, emission, division, crafting), lysis returned, field decay. A debug test checks that the change in total world energy (field + pellets + cells) matches inflow − outflow within the rounding bound. The dashboard shows it as an energy-budget chart (4.4), and the evaluator gets `material_energy_share = B / (I + B)`.

## 2. World generation: the crafting tree

New module `crates/sim-core/src/crafting.rs` (CPU, deterministic).

```text
generate(seed, cfg) -> CraftingTree
  items[0..M)   minerals: a = 1.0, tier 0, abundance weight, colour, name
  for k in M..M+N:
    r      = sample {2: p2, 3: p3, 4: p4}          // 0.70 / 0.25 / 0.05
    inputs = r distinct items from items[0..k)      // weighted towards recent / higher tiers
    reject if: sorted(inputs) already used by another recipe
               1 + max(tier_i)       >  max_tier
    (retry up to K times, then shrink r, then skip)
    items[k] = { inputs, a_raw = bonus[r] · Π a_i, tier, colour, name }
  s_max = max over items of ln(a_raw) / ln(1.1)     // scaling, 1.2
  for every item: a = 1 + (a_max − 1) · ln(1 + s) / ln(1 + s_max)   // minerals stay 1.0
```

Both `a_raw` and `a` are kept. The GPU uses `a`; the GUI shows both, along with `s_max`.

- **Seed:** `recipe_seed` defaults to the world seed. A separate value lets you keep a tree while re-rolling the world, or the other way round.
- **Depth:** `max_tier` (default 6) limits how deep the tree goes. With the step scaling, depth no longer makes shallow materials worthless, so this mainly sets how far there is to climb.
- **Sizes:** `num_minerals` 1–15 (default 8), `num_materials` (default `2·M`, at most 48). Ids stay under 64, so an id fits in 6 bits and per-material counters stay small.
- **Ingredient bias:** sample from earlier items with weight `(1 + tier)^bias`. Without a bias almost every recipe uses minerals and the tree stays flat.
- **Coverage:** after generation, make sure every mineral feeds at least one recipe, replacing an input of the shallowest recipe if needed. A dead mineral only adds noise.
- **Names and colours:** generated from the seed (syllable names such as "Vexite" or "Orrium"; hue spread by golden angle, darker for minerals). They are display-only but make the GUI and logs much easier to follow.
- **Duplicate inputs** such as `A + A`: not allowed in v1. That keeps recipe matching to a set check and every recipe unambiguous.

### 2.1 Genetic locks: who can craft what

Every cell carries 32 heritable **enzyme bits** in its genome (3.7). When the tree is generated, each material also gets a **lock**: bits that must be on (`require`) and bits that must be off (`forbid`). A cell can craft a material only if its genes fit the lock:

```text
can_craft(cell, m) = (enzymes & require[m]) == require[m]  &&  (enzymes & forbid[m]) == 0
```

The locks are generated from the same `recipe_seed`, in the same pass as the recipes, so each world has its own genetic map of the tree:

- **Lock size grows with tier.** `|require| = min(1 + tier, 6)`, so tier 1 needs 2 bits and tier 5 or deeper needs 6. A random founder with 20 % of its bits on fits a tier-1 lock with probability 0.2² = 4 % and a tier-5 lock with 0.2⁶ ≈ 0.006 %. So the first steps exist in the founder population, and deep materials have to be evolved.
- **Locks follow the branches of the tree.** About half of a material's `require` bits are copied from the lock of its highest-tier input; the rest are new. A lineage that can craft an input is then only a few mutations away from crafting what is made from it, so evolution can climb a branch step by step instead of needing a lucky jump.
- **Sibling branches exclude each other.** From tier 2 on, a material gets one `forbid` bit chosen from the `require` bits of a sibling: another material made from the same input. No single genome can craft both branches, so a world with several branches needs **specialists**, and the sharing mechanics (3.2) become the way for a body or a colony to use more than one branch.
- **Every lock is satisfiable** (`require ∩ forbid = ∅`, checked by the generator), and the generator reports each material's genetic distance from its input's lock ("2 new genes") for the GUI.
- **Minerals have no lock.** Anyone can collect, share and burn anything; the genes only decide who can *craft*.

The GPU gets the tree as a small storage buffer, one 32-byte record per item:

```wgsl
struct Recipe {
    inputs: u32,        // 4×u8 ids, 0xFF = none
    a: f32,
    tier_arity: u32,
    craft_cost: f32,
    require: u32,       // enzyme bits that must be on
    forbid: u32,        // enzyme bits that must be off
    _pad: vec2<u32>,
}
```

## 3. Simulation changes (sim-core)

Everything is gated behind `materials.enabled`. When it is off, no buffer is allocated and no pass runs, so the reference hashes, v3–v5 checkpoints and genome banks stay bit-identical. This follows the precedent of food particles.

### 3.1 Per-cell inventory

`Cell` is exactly 64 bytes and full, so the inventory goes in a separate SoA buffer:

```text
cell_items: array<vec4<u32>, max_cells>     // 16 B/cell
  slot word = id (bits 0..5) | amount Q12.12 fixed (bits 8..31), id 63 = empty
```

- 4 slots, matching the largest recipe arity, so a cell can hold every input of any recipe.
- Amounts are fixed-point (deterministic and exact). Crafting needs ≥ 1.0 of each input. `max_stack` (default 4 units) caps a slot.
- **Division:** each slot's amount is split 50/50 between parent and daughter, done in `lifecycle_apply.wgsl` next to the energy split.
- **Death:** the inventory drops into the world as items (see 3.2). Corpses become loot, and through predation the hunter can pick them up.

### 3.2 Sharing: hand-over between cells, plus items on the ground

Cells can pass minerals and materials around in two ways. Crafting itself only ever reads the crafting cell's own 4 slots (3.5).

**a) Direct hand-over to a touching cell.** This is the main sharing path. It allows supply chains in a body: miners at the edge, couriers, a crafter in the core.

- It's consent-based on both sides, through one output, `exchange` (3.4). A cell with `exchange < −0.25` **offers** its selected slot (up to 1 unit). A touching cell with `exchange > +0.25` **accepts**, if it has an empty slot or a slot holding the same id with room left. Cells can't be stuffed against their will, and they can't take from a cell that isn't offering.
- Neighbours are found with the spatial index the feeding passes already build for predation (`index_cells` / `heads`, used by `hunt`).
- Determinism uses the two-phase request/apply pattern from `meals`: each giver picks one recipient (the accepting neighbour with the largest `exchange`, stable cell id breaking ties) and writes a request. Each recipient takes at most one gift per tick: an `atomicMax` on a priority key derived from the giver's stable id, then an apply pass moves the amount. Amounts are exact fixed-point, so nothing is created or lost.
- There's no lineage restriction. Sharing with kin and trading with strangers are both allowed; whether kin-only sharing evolves is something to measure (see 5).

**b) Ground items.** These cover minerals from deposits, offers that found no accepting neighbour, and loot from dead cells. They're particles like food pellets: per-texel storage, contact detection, deterministic contention and rendering already exist.

```text
items: array<u32, G×G>   // id (6b) | amount (10b, 1/16 units) | sub-texel offset (16b)
```

- **Mineral deposits:** each mineral gets 1–3 static "veins" placed from the seed. Rarer minerals get fewer and smaller veins. They spawn using the oasis falloff from `feeding.wgsl`'s `spawn_probability`, so building a recipe usually needs inputs from several places, which rewards sharing and transport. Settings: `mineral_spawn_rate`, `deposit_radius`, `deposit_count`. A *Moving / relocating deposits* option can reuse the food oasis modes later.
- **Pickup:** an accepting cell (`exchange > +0.25`) touching a ground item takes it, through the same `eater()` contention as pellets. A direct gift takes priority over ground pickup in the same tick.
- **Drop:** an offer with no accepting neighbour is written to the cell's texel. Contention for that texel is resolved the same way as hand-overs.
- Dropped items drift with `move_food`, the same as pellets. Mineral veins don't move.

### 3.3 Sensing: an item field

Cells need to sense deposits to evolve foraging. Add one medium-resolution `rgba32float` texture, `items_med`, rebuilt each tick by scattering from `items` (bilinear, like `D_med`) and then blurred in `field_step`:

| Channel | Meaning |
|---|---|
| r | mineral density (all minerals) |
| g | crafted-material density |
| b | value density `Σ (a−1) · amount` |
| a | "complementary" density: items that complete a recipe with what the sensing cell holds (computed at sample time, see below) |

The fourth channel can't be precomputed per cell. A cheaper v1 drops it and keeps `rgb`.

Input 31 is computed in the neighbour pass from the previous tick's outputs, so it has a one-tick lag like the other contact information.

### 3.4 RNN inputs and outputs

The genome currently has `24 inputs → H → 16 outputs`, and all 16 outputs are used (7 motor, 8 emission, 1 division). Make `inputs` and `outputs` part of `RnnShape`, like `hidden`. `rnn.rs` already generates the WGSL from the shape, so worlds with materials just use a wider shape:

This initial numbering predates the merged contact-adhesion block. The implemented material lanes are 32..39 and 20..23; section 8.6 is authoritative for the final architecture and input scaling.

**+8 inputs (24 → 32):**

| # | Input |
|---|---|
| 24 | item field: mineral density |
| 25–26 | gradient pair (`|∇|`, `p·∇`) of the value density |
| 27 | crafted-material density |
| 28 | best held `a` (`(a−1)/(a_max−1)`) |
| 29 | inventory fullness (slots used / 4) |
| 30 | craftable: 1 if the held items complete some recipe the cell's genes allow |
| 31 | accepting neighbour nearby: 1 if a touching cell is accepting this tick (lets givers learn when offering will succeed) |

**+4 outputs (16 → 20):**

| # | Output | Effect |
|---|---|---|
| 16 | `exchange` | > +0.25 accept (gifts and ground pickup), < −0.25 offer the selected slot (to an accepting neighbour, otherwise drop it) |
| 17 | `craft` | > 0 craft if a recipe matches (pays `craft_cost`) |
| 18 | `burn` | > 0 burn the selected slot with this tick's intake |
| 19 | `slot` | tanh quantised into 4 bins: which slot offering and burning act on |

A gradient gain on the value field (as with `∇M₀`) is worth adding to the motor term so cells can steer straight to deposits. Folding it into an existing gain keeps the output count at 20.

For the core-only network at `H = 8`, the original estimate was `416 → 516` bytes (+24 %); the current contact-capable sizes are in 8.6. Compatible genome banks and specimens are now converted by zero-padding the new material rows, with deterministic founder enzyme bits when the source has none.

### 3.5 Crafting and burning in `cell_sense_rnn.wgsl`

Both run after metabolism, before the energy budget:

```text
if craft > 0:                    // own inventory only: nothing is borrowed from neighbours
  scan recipes (≤ 48, only for cells with craft > 0 and ≥ 2 filled slots)
  first recipe whose input set ⊆ held ids with amount ≥ 1 and can_craft(enzymes, recipe):   // 2.1
     subtract 1 from each input, write the output into a freed slot (+1 unit)
     energy -= craft_cost_base · arity
     atomicAdd(material_counters[out].crafted, 1)
if burn > 0 and slot holds a crafted material:        // minerals have a = 1.0: no effect
  used   = min(amount, intake / energy_per_unit)       // intake = gain (+ pellet meal)
  bonus  = used · energy_per_unit · (min(a, a_max) − 1)
  energy += bonus; amount -= used
  atomicAdd(stats.material_energy_fixed, bonus)
```

- `energy_per_unit` (default 1.0): how much intake one unit boosts. With `uptake_max = 0.095`, a unit lasts about 10 ticks of full feeding. The deepest material (`a = 2.0`) is worth up to 1.0 extra energy per unit, about 43 % of `divide_threshold = 2.35`. A first 2-input material (`a ≈ 1.2`) is worth about 0.2, or 9 %. Tune `energy_per_unit` and `max_stack` together if that turns out too strong.
- Pellet meals are credited in `feeding.wgsl`'s `apply_meals`. Apply the multiplier there as well, so pellet-only worlds work too.
- Ordering within a tick: hand-overs and pickups (feeding passes) run before `cell_sense_rnn`, so a cell can craft with an input it was given that same tick.
- Optional "automatic mode" (`materials.auto = true`): the engine always accepts, crafts and burns, and offers a slot only when it holds an input of some recipe it can't complete itself, including recipes its genes don't allow. No new RNN I/O. Use it in phase 1, and as a control experiment to see whether evolved decisions beat a fixed policy.

### 3.6 Telemetry, checkpoints and rewind

- `SimStats` gains `crafts_this_tick`, `material_energy_fixed`, `material_units_burned_fixed`, `supply_injected_fixed`, the EMAs `bonus_ema` / `supply_ema` and the current offset factor `supply_factor` (all part of the checkpoint, so rewind and reload replay exactly), the energy ledger (1.3), `items_picked`, `items_dropped`, `items_given`, `items_given_kin` (giver and recipient have the same lineage id). A separate small `material_counters[64]` buffer (`held`, `on_ground`, `crafted_total`, `first_tick`) is read back with the stats.
- The tree's `s_max` and `max a_raw` are written to `metrics.jsonl` once per world.
- `first_tick` is the discovery time of each material and drives the GUI timeline.
- Checkpoint **version 6**: tree (full records, not just the seed, so future generator changes keep old files loadable), `cell_items`, `items`, counters. Rewind snapshots include `cell_items` and `items`.
- `freeze_supply` for comparable forks should also pin mineral spawning and the current `supply_factor`.

### 3.7 Enzyme genes

- **Storage:** one extra `u32` word at the end of each genome (`Offsets.enzymes` in `rnn.rs`), next to the network weights. Genomes are already copied to daughters only and are part of genome banks, specimens and checkpoints, so the genes are inherited, banked and transplanted with no extra machinery. The `Cell` struct stays at 64 bytes.
- **Mutation:** in `lifecycle_apply.wgsl`, each bit of a daughter's enzyme word flips with probability `enzyme_mutation_rate` (default 1/64, so about 0.5 flips per division), using its own PRNG stream. The word is excluded from the int8 weight mutation, which would otherwise scramble it byte-wise.
- **Founders:** each bit is on with probability `enzyme_founder_density` (default 0.2). Clonal founders share their founder's word, so a clonal colony starts as one genotype.
- **Expression cost:** each bit that is on costs `enzyme_cost` per tick (default 0.0003, about 3 % of `cost_basal` per bit), added to the basal cost. Without a cost, evolution would turn every bit on and every cell could craft everything except the excluded branches. With it, cells only keep the genes they use, which favours specialists and division of labour.
- **Telemetry:** every sampled tick, a small pass counts how many live cells can craft each material (`material_counters[m].capable`) and how many distinct enzyme words are alive (sampled, approximate). The checks are bit operations, so 48 materials per cell is cheap, and it only runs on sampling ticks.
- **Automatic mode (phase 1)** keeps the genetic gate, so genetic specialisation can already be tested before the network gets new inputs and outputs.

### 3.8 Configuration (`SimConfig.materials`)

| Setting | Default | Live? |
|---|---|---|
| `enabled`, `auto` | false, false | restart |
| `num_minerals`, `num_materials`, `recipe_seed` | 8, 16, = seed | restart |
| `arity_probs` | [0.70, 0.25, 0.05] | restart |
| `arity_bonus` | [1.1, 1.2, 1.3] | restart |
| `a_max` (hard cap, scaling target), `max_tier`, `tier_bias` | 2.0, 6, 1.0 | restart |
| `mineral_spawn_rate`, `deposit_count`, `deposit_radius` | tuned | live |
| `craft_cost_base`, `energy_per_unit`, `max_stack` | 0.05, 1.0, 4 | live |
| `share_enabled` (hand-over between cells; ground drop and pickup stay) | true | live |
| `lock_max_bits`, `lock_inherit_share`, `lock_forbid` (sibling exclusion on/off) | 6, 0.5, true | restart |
| `enzyme_founder_density` | 0.2 | restart |
| `enzyme_mutation_rate`, `enzyme_cost` | 1/64, 0.0003 | live |
| `material_offset` (0 = materials add energy, 1 = energy-neutral), `offset_floor` (`f_min`) | 1.0, 0.05 | live |

"Restart" settings change the tree or the genome shape, like the neuron count does today.

## 4. GUI

### 4.1 Dashboard drawer: new "Materials" section

Placed after *Feeding*, using the existing `physicsSlider` and `Select` widgets:

```text
▾ Materials
  [x] Enabled (restarts world)      [ ] Automatic behaviour
  Minerals        ●──────── 8       Materials   ●──────── 16
  Arity 2/3/4     70 / 25 / 5 %     Bonus 1.1 / 1.2 / 1.3
  a max (cap)     ──●────── 2.0     Max tier    ───●───── 6
  Recipe seed     [ 1234567 ] [🎲 Re-roll]   [Show tree ▸]
  ── live ──
  Mineral spawn / tick  ●─────    Deposits per mineral  ●──
  Deposit radius %      ●─────    Craft cost            ●──
  Energy per unit       ●─────    Stack size            ●──
  [x] Cells can hand items to touching cells
  Gene cost / bit   ●─────    Gene mutation rate   ●─────    Founder gene density ●──
  Tree: 16 materials · deepest tier 4 (15 steps) · first-step bonus 1.25
```

The tree line updates as soon as a restart setting changes (the generator is cheap and runs on the server for a preview), so you can see before restarting how deep a seed's tree is and what its first crafting step is worth.

Restart settings are collected and applied with one *Apply & restart* button, the same way as the neurons slider.

### 4.2 Crafting tree panel (the centrepiece)

A collapsible overlay or tab, like the Discovery Atlas, drawn as SVG in a new `dashboard/src/crafting.ts` with no new dependency. It's a layered DAG: tiers are columns from minerals on the left to deep materials on the right, rows are ordered with a few barycenter sweeps to reduce edge crossings, and edges run from inputs to outputs.

```text
 tier 0        tier 1           tier 2              tier 3
 ◆ Ferrite ─┐
            ├─▶ ● Vexite 1.10 ─┐
 ◆ Calcine ─┘                  ├─▶ ● Orrium 1.21 ─┐
 ◆ Lumen ──────────────────────┘                  ├─▶ ◉ Thalide 1.33
 ◆ Sorrel ─────────────────────────────────────────┘     (undiscovered)
```

- **Node:** colour chip, name, effective `a` (raw `a` in the tooltip), an arity badge (2/3/4), current stock (held + on the ground), and a crafts-per-minute sparkline.
- **Lock:** a 32-cell strip under each node (filled = required gene, crossed = forbidden gene), "2 new genes" relative to its input, and how many live cells can craft it ("capable: 1,240 cells, 0.5 %"). A *Colour by capability* toggle shades nodes by that share, which shows at a glance which branches the population has genetically unlocked.
- **Discovery state:** grey and dashed until first crafted, then solid with "discovered at tick 12,345". A *Fog of war* toggle hides undiscovered materials to make watching more exciting.
- **Hover:** highlights ancestors (the full recipe path down to minerals) and descendants.
- **Click:** sets the cell colouring and heatmap filter to that material (4.3).
- A header strip shows "Discovered 7 / 16 · deepest tier 4 · materials energy 12 %".
- Edge thickness (optional): how often each recipe has been crafted, so the routes actually in use stand out.

### 4.3 Viewport

- **Item rendering** in `composite.wgsl`, next to the pellet code: minerals as small diamonds in their mineral colour, crafted materials as filled circles, larger by tier, with a faint ring. Pellets stay grey dots.
- **Field heatmap** options: *Minerals*, *Crafted materials*, *Material value*, plus *Single material…* when one is selected in the tree.
- **Cell colouring** select under *Visualization*: `State` (current) · `Best held material` (its colour, grey if empty) · `Tier held` (sequential ramp) · `Exchange role` (offering / accepting / neutral) · `Can craft selected material` (capable cells bright, others dim) · `Enzyme genotype` (hue from a hash of the enzyme word, so specialist groups show up as colour patches). This makes specialisation (miners, couriers, crafters) visible at a glance.
- **Hand-over flashes** (optional overlay): a short line between giver and recipient for a few frames, drawn from a small ring buffer of transfers. That makes supply chains inside a body visible.

### 4.4 HUD, inspector, metrics, toasts

- **HUD rows:** *Crafts / tick*, *Hand-overs / tick* (kin share in the note), *Deepest tier*, *Discovered x/N*, *Energy from materials %*, *Supply factor* (`f`, e.g. "0.88: supply reduced 12 % for materials").
- **Inspector:** a cell's 4 slots as colour chips with amount and `a`, its current exchange state (offering / accepting), plus "Can craft → Orrium" when a recipe matches, or "Missing: Lumen" for the closest recipe. It also shows the cell's 32 enzyme bits and the materials its genes allow, with "1 gene away" hints for locks it almost fits.
- **Metrics chart:** stacked area of stock per tier over time, plus a material-energy share line.
- **Energy budget chart:** inflows (injection, pellets, material bonus) against outflows (costs, field decay) per tick, from the ledger. It shows at a glance whether materials are being offset and where the energy goes.
- **Drawer:** a *Material energy offset* slider (0–100 %) in the Materials section, live.
- **Toasts** (`toasts.ts`): "New material: Thalide (tier 3, a = 1.33) at tick 41,200".

### 4.5 Protocol

- `CraftingTree` message (JSON), sent on connect, reset and checkpoint load: items with id, name, colour, tier, `a`, `a_raw`, inputs and arity, plus the tree's `s_max`.
- `Telemetry` gains `materials: { held[], ground[], crafted[], first_tick[] }` (≤ 64 entries each) and the HUD scalars.
- New `MaterialsConfig` set/apply messages, mirroring the physics ones.

### 4.6 Native viewer (`sim-viewer`)

The same settings in an egui collapsing header, the tree as an `egui::Grid` table (tier, name, inputs, `a`, discovered, stock), and the same cell-colouring option. The full DAG drawing is dashboard-only at first.

## 5. Discovery pipeline (`evaluator/`)

- **Metrics** written to `metrics.jsonl`: `enzyme_diversity` (distinct enzyme words alive), `specialist_count` (genotypes that are the only ones able to craft some material), `materials_discovered`, `max_tier`, `material_energy_share`, `craft_entropy` (diversity of materials crafted), `share_rate` (hand-overs per live cell) and `kin_share_fraction`, plus the tree's `s_max`.
- **Objective `crafter`** in `steering.py`, plus a `craft` weight for custom objectives: `selection += craft · (max_tier/max_tier_cap + discovered/N)`. Everything else keeps working unchanged.
- **Search space:** `materials.*` sweep ranges (minerals, max_tier, spawn rate, craft cost; `a_max` stays fixed at 2.0) in `search_space.py`, exposed in the dashboard sweep panel's settings export.
- **Atlas:** colour points by `max_tier`. It's a cheap way to see which physics regimes produce crafting.

## 6. Implementation phases

| Phase | Content | Done when |
|---|---|---|
| **0. Tree** | `crafting.rs` generator with the step scaling, config, unit tests (determinism, arity statistics, uniqueness, max effective `a` exactly 2.0, minerals exactly 1.0, effective `a` strictly increasing with raw `a`, every lock satisfiable, lock sizes per tier, sibling branches mutually exclusive), `CraftingTree` protocol message, read-only tree panel | The dashboard shows a different random tree per seed, with its depth and first-step bonus |
| **1. Automatic economy** | `cell_items`, `items` grid, deposits, enzyme word with mutation and expression cost, genetic gate on crafting, hand-over between touching cells, auto accept/offer/craft/burn, division split and death drop, stats, item rendering, HUD, inspector | In a clonal world, materials appear, bonus energy is non-zero, the total item amount is conserved through hand-overs, the ledger balances, with `material_offset = 1` the total inflow matches a materials-off run with the same seed within a few percent, `enabled = false` hashes are unchanged |
| **2. Evolved behaviour** | `RnnShape` with variable I/O, item field texture, 8 inputs and 4 outputs, zero-padding genome converter | With the same seeds, evolved worlds beat automatic mode on material energy share, or at least reach it |
| **3. Persistence** | Checkpoint v6, rewind, video replay | Save, load and rewind round-trip with an identical hash |
| **4. Full GUI** | Drawer section, DAG interactions, heatmaps, cell colouring, metrics chart, toasts, sim-viewer table | — |
| **5. Discovery** | Evaluator metrics, `crafter` objective, sweep ranges, atlas colouring | A sweep with `--objective crafter` runs end to end |

Phase 1 alone answers the biggest question cheaply: is the economy tuned so that crafting pays off? Phase 2 only makes sense once the answer is yes.

## 7. Risks and open questions

1. **Deep crafting may be too rare.** The step scaling gives diminishing returns per tier, so per mineral used, shallow materials are the better deal (1.2). Deep materials only win where food intake or the 4 slots are the limit. If evolution stops at tier 1–2, make the scaling less concave (`(1 + s)^γ − 1`, see 1.2) or lower `craft_cost_base` for deeper recipes.
2. **Hand-over spam.** Cells offering and accepting at random could move items back and forth without purpose. That costs nothing at the moment. If it shows up, add a small energy cost per hand-over (`share_cost`).
3. **Performance.** The release bench on Radeon 890M measured 11.90 ms/tick with materials versus the phase-1 reference of about 7.0 ms/tick. Profile the new material sensing and RNN work before tuning; the run's materials-off search baseline was 6.61 ms/tick.
4. **Locks too strict or too loose.** If deep locks are too large, nothing past tier 2 evolves; if `enzyme_cost` is too low, generalists win and branches never specialise. The capability counts per material (3.7) show both directly; tune `lock_max_bits`, `enzyme_founder_density` and `enzyme_cost` in a sweep.
5. **Exploitation.** Cells might farm the bonus by crafting and immediately burning near a deposit, staying sessile. That's a legitimate strategy, but `deposit` relocation (the existing fade-and-relocate mode) keeps the pressure on movement. Since burning is limited to what a cell eats, hoarding alone doesn't help.

## 8. Implementation contract

Single source of truth for the parallel work after phase 0. Where this section and sections 1–7 disagree, this section wins. Phases 0–3 are implemented; the renderer contract remains in 8.9.

### 8.1 Rust modules and types (done)

`crates/sim-core/src/crafting.rs`, re-exported from `sim_core`:

| Item | Meaning |
|---|---|
| `CraftingTree { recipe_seed: u64, items: Vec<Item>, summary: TreeSummary }` | The tree. `items[0..num_minerals)` are minerals, then materials; every input id is smaller than the material's id. |
| `CraftingTree::generate(seed, &MaterialsConfig)` | Deterministic generator. Uses only the restart settings, plus `deposit_count` for `Item::deposits`. Separate PRNG streams (`layout::pcg4d`, keyed by seed and a stream id) for minerals, recipes, locks, names and deposits. |
| `CraftingTree::for_world(&SimConfig)` | `generate(materials.resolved_seed(seed), &materials)`. |
| `tree.minerals()`, `tree.materials()`, `tree.num_minerals()` | Slices of `items`. |
| `tree.gpu_records(craft_cost_base) -> Vec<Recipe>` | One 32-byte record per item, indexed by item id (8.5). Repack when `craft_cost_base` changes. |
| `tree.deposit_sites(&MaterialsConfig, grid_size) -> Vec<DepositSite>` | Mineral veins `{ mineral, center: [f32; 2] (texels), radius (texels) }`. A vein's position depends only on (seed, mineral, vein index), so live changes of `deposit_count` add or remove veins without moving the rest. Radius = `deposit_radius % · G · (0.6 + 0.4 · abundance)`. |
| `Item` | `id, name, color ("#rrggbb"), kind (Mineral/Material), tier, arity (0 for minerals), inputs (ascending), a (f32), a_raw (f64), steps (f64), abundance (minerals, (0.25, 1]), deposits (minerals), require, forbid, new_genes`. `item.can_craft(enzymes)`. |
| `TreeSummary` | `num_minerals, num_materials (generated; can be < asked), s_max, max_a_raw, a_max (1.0 if no materials), deepest_tier, first_step_bonus, unused_minerals`. |
| `effective_a(steps, s_max, a_max)` | `1 + (a_max − 1) · ln(1 + s) / ln(1 + s_max)`; returns exactly `1.0` for `s = 0` and exactly `a_max` for `s ≥ s_max`. |
| `mineral_deposits(abundance, deposit_count)` | `max(1, round(deposit_count · abundance))`. Use this, not `Item::deposits`, after a live change. |
| `Recipe`, `MaterialStats`, `MaterialCounter` | `Pod` GPU layouts (8.5). |
| Constants | `MAX_ITEMS = 64`, `MAX_MINERALS = 15`, `MAX_MATERIALS = 48`, `EMPTY_ITEM = 63`, `NO_INPUT = 0xFF`, `ENZYME_BITS = 32`, `MAX_ARITY = 4`, `MAX_TIER = 8`, `MATERIAL_ENERGY_SCALE = 1024`, `SLOT_AMOUNT_SCALE = 4096`, `COUNTER_AMOUNT_SCALE = 16`, `NEVER = u32::MAX`. |

Generator rules as implemented:

- Raw value `a_raw = arity_bonus[r] · Π a_i`; the bonus is taken as the decimal it was written as (`1.1f32` → `1.1`), so a tier-1 2-input material is exactly 1 step. `steps = ln(bonus_r)/ln(1.1) + Σ steps_i` (additive, computed in f64, so deep trees never overflow; `a_raw` saturates at `f64::MAX`).
- Arity drawn from the normalised `arity_probs`. Ingredients are drawn without replacement from items with `tier < max_tier`, weight `(1 + tier)^tier_bias`. An ingredient set already used is redrawn up to 32 times, then the recipe loses an input (down to 2), then it is skipped.
- Coverage: each unused mineral replaces an input of the shallowest recipe (by tier, then id) that can take it, first a mineral input used by ≥ 2 recipes, else a material input; tiers and values are then recomputed.
- Locks: `|require| = min(1 + tier, lock_max_bits)`. `round(|require| · lock_inherit_share)` bits come from the lock of the highest-tier input (ties: more steps, then larger id); the rest are new bits that no item below forbids. With `lock_forbid`, a material of tier ≥ 2 forbids one bit that an earlier sibling (a material sharing an input) requires, chosen among bits that neither the material nor anything below it requires. Hence `require ∩ forbid = ∅`, the forbid bit never blocks the material's own branch, and the two siblings cannot both be crafted by one genome. `new_genes = |require \ require(highest-tier input)|`.
- Names: syllables plus `-ite/-ine/-ar/-ane/-ose/-ase` (minerals) or `-ium/-ide/-on/-ex/-yne/-ate/-um/-al` (materials), unique within a tree. Colours: golden-angle hues; minerals `s = 0.45, v = 0.62`, materials `s = 0.72`, `v` rising with tier.
- `first_step_bonus` = `effective_a` of a tier-1 recipe with 2 inputs (whether the tree has one or not).

### 8.2 Configuration (done)

`SimConfig.materials: MaterialsConfig` in `crates/sim-core/src/config.rs`. `#[serde(default)]`; the field is **left out of the JSON while it equals `MaterialsConfig::default()`**, so presets, `config.json`, checkpoint headers and genome banks of worlds without materials are byte-identical to before, and older files parse unchanged. `SimConfig::validate` calls `MaterialsConfig::validate` (always, even when disabled).

| Key | Type | Default | Valid | Live? |
|---|---|---|---|---|
| `enabled` | bool | false | | restart |
| `auto` | bool | false | | restart |
| `num_minerals` | u32 | 8 | 1..=15 | restart |
| `num_materials` | u32 | 16 | 0..=48 | restart |
| `recipe_seed` | u64 or null | null (= world seed) | | restart |
| `arity_probs` | [f32; 3] | [0.70, 0.25, 0.05] | ≥ 0, sum > 0 | restart |
| `arity_bonus` | [f32; 3] | [1.1, 1.2, 1.3] | each in (1, 4] | restart |
| `a_max` | f32 | 2.0 | 1..=4 | restart |
| `max_tier` | u32 | 6 | 1..=8 | restart |
| `tier_bias` | f32 | 1.0 | −4..=8 | restart |
| `lock_max_bits` | u32 | 6 | 0..=32 (0 = no locks) | restart |
| `lock_inherit_share` | f32 | 0.5 | 0..=1 | restart |
| `lock_forbid` | bool | true | | restart |
| `enzyme_founder_density` | f32 | 0.2 | 0..=1 | restart |
| `mineral_spawn_rate` | f32 | 0.002 | 0..=1 | live |
| `deposit_count` | u32 | 2 | 1..=8 | live |
| `deposit_radius` | f32 | 4.0 (% of world width) | 0.5..=50 | live |
| `craft_cost_base` | f32 | 0.05 | 0..=1 | live |
| `energy_per_unit` | f32 | 1.0 | (0, 10] | live |
| `max_stack` | u32 | 4 | 1..=16 | live |
| `share_enabled` | bool | true | | live |
| `material_offset` | f32 | 1.0 | 0..=1 | live |
| `offset_floor` | f32 | 0.05 | 0..=1 | live |
| `enzyme_mutation_rate` | f32 | 0.015625 (1/64) | 0..=0.5 | live |
| `enzyme_cost` | f32 | 0.0003 | 0..=0.01 | live |

`mineral_spawn_rate`, `deposit_count`, `deposit_radius` are first guesses; phase 1 tunes them. Helpers: `MaterialsConfig::resolved_seed(world_seed)`, `is_default()`, `validate()`.

**Addressing keys from outside.** JSON configs nest them: `{"materials": {"enabled": true, ...}}`. `SimConfig::from_json_str` (used by `resolve_preset`, i.e. every `--preset <file>` of `sim-server run`/`serve`, and by the viewer's preset loader) also accepts flat dotted top-level keys and moves them into place, overriding the nested value: `{"materials.enabled": true, "materials.mineral_spawn_rate": 0.004}`. The evaluator's `--set materials.mineral_spawn_rate=0.004` therefore works end to end today with the default `allow_unknown=True` (the key is passed through as an unknown finite JSON value into the trial's config file). **Evaluator TODO:** add the `materials.*` keys to `search_space.py`'s schema (types and ranges above) so they are validated and work with `strict_schema`; a checkpoint header of a materials world contains a nested `"materials"` object, which `strict_schema` currently rejects as an unknown field. `--set materials={...}` (whole object) also works.

### 8.3 Protocol (done; engine fills the telemetry)

Rust: `crates/sim-server/src/protocol.rs`; TypeScript mirror: `dashboard/src/protocol.ts` (`MaterialsConfig`, `MaterialsLive`, `CraftingItem`, `CraftingTreeSummary`, `CraftingTree`, `CraftingTreeMessage`, `MaterialsTelemetry`).

**Server → client `crafting_tree`.** Sent (a) on connect when the running world has materials, (b) to all viewers after every `load_job` and `breed_specimen` (with `"tree": null` when the new world has no materials, so the client clears its tree), (c) as the reply to `preview_crafting_tree` with `"preview": true`. The worker keeps the latest one in `GpuWorkerHandle::latest_crafting_tree`. `tree` is the serde form of `sim_core::CraftingTree`:

```json
{"type": "crafting_tree", "preview": false, "tree": {
  "recipe_seed": 42,
  "items": [
    {"id": 0, "name": "Crelane", "color": "#9e5787", "kind": "mineral", "tier": 0, "arity": 0,
     "inputs": [], "a": 1.0, "a_raw": 1.0, "steps": 0.0, "abundance": 0.9993337, "deposits": 2,
     "require": 0, "forbid": 0, "new_genes": 0},
    {"id": 3, "name": "Kesstex", "color": "#d0583a", "kind": "material", "tier": 1, "arity": 2,
     "inputs": [0, 1], "a": 1.5, "a_raw": 1.1, "steps": 1.0, "abundance": 0.0, "deposits": 0,
     "require": 1073741856, "forbid": 0, "new_genes": 2}
  ],
  "summary": {"num_minerals": 3, "num_materials": 3, "s_max": 3.0, "max_a_raw": 1.331,
              "a_max": 2.0, "deepest_tier": 3, "first_step_bonus": 1.5, "unused_minerals": 0}
}}
```

`require`/`forbid` are u32 bit masks (bit i = enzyme gene i). Without `recipe_seed`, `recipe_seed` in the tree is the world seed. The worker sends the engine's tree (`SimEngine::crafting_tree()`), which the engine generates from the config on reset and whenever the resolved recipe seed changes; on checkpoint load the full stored tree is restored and remains authoritative.

**Server → client `telemetry`** gains two fields:

```json
{"type": "telemetry", "...": "...",
 "materials_config": {"enabled": true, "auto": false, "num_minerals": 8, "num_materials": 16,
   "recipe_seed": null, "arity_probs": [0.7, 0.25, 0.05], "arity_bonus": [1.1, 1.2, 1.3],
   "a_max": 2.0, "max_tier": 6, "tier_bias": 1.0, "lock_max_bits": 6, "lock_inherit_share": 0.5,
   "lock_forbid": true, "enzyme_founder_density": 0.2, "mineral_spawn_rate": 0.002,
   "deposit_count": 2, "deposit_radius": 4.0, "craft_cost_base": 0.05, "energy_per_unit": 1.0,
   "max_stack": 4, "share_enabled": true, "material_offset": 1.0, "offset_floor": 0.05,
   "enzyme_mutation_rate": 0.015625, "enzyme_cost": 0.0003},
 "materials": {"held": [12.5, 3.0], "ground": [140.0, 88.5], "crafted": [0, 0], "capable": [0, 0],
   "first_tick": [null, null], "crafts_per_tick": 0.0, "handovers_per_tick": 0.0,
   "handovers_kin_per_tick": 0.0, "material_energy_share": 0.0, "supply_factor": 1.0,
   "deepest_tier": 0, "discovered": 0}}
```

`materials_config` is always present. `materials` (`MaterialsTelemetry`) is **absent** (not null) when the world has no materials, and filled by `materials_telemetry` in `worker.rs` otherwise (it runs the census, 8.11). Arrays have one entry per item id (length = `items.len()`). Definitions in 8.4.

**Client → server.**

| Message | Routed | Effect |
|---|---|---|
| `{"type": "update_materials", "mineral_spawn_rate": 0.004, "share_enabled": false}` | worker, no reply | Any subset of the 11 live keys (`MaterialsLiveUpdate`), clamped to the ranges in 8.2, written to `config.materials`, then `engine.update_config(config)`, which rewrites the material uniforms (rates, repacked `Recipe::craft_cost`, deposit sites) from the next tick on. Restart settings arriving through `update_config` are ignored with a warning. |
| `{"type": "preview_crafting_tree", "materials": {"num_minerals": 10, "recipe_seed": null}, "seed": null}` | worker, replies | `materials` is a (partial) `MaterialsConfig`; missing keys take defaults. `seed` = world seed for a null `recipe_seed` (null/absent = running world's seed). Replies `crafting_tree` with `"preview": true`, or `status` `ok: false` if invalid. The world is untouched; `enabled` does not matter. |
| `{"type": "load_job", "preset": "clonal", "materials": {"enabled": true, "num_minerals": 8}}` | worker, replies | New optional `materials` (full or partial `MaterialsConfig`) replaces the preset's materials settings, applied after `physics`. For inline `config` jobs and checkpoints, the materials come from that config. This is the *Apply & restart* path for restart settings. |

### 8.4 Telemetry fields (engine fills, dashboard reads)

From `MaterialStats` and `MaterialCounter` (8.5), read back with the stats:

| Field | Source |
|---|---|
| `held[i]`, `ground[i]` | `counter[i].held / 16`, `counter[i].ground / 16` (units) |
| `crafted[i]` | `counter[i].crafted_total` |
| `capable[i]` | `counter[i].capable` |
| `first_tick[i]` | `counter[i].first_tick`, `null` if `NEVER` |
| `crafts_per_tick` | `stats.crafts_this_tick` |
| `handovers_per_tick`, `handovers_kin_per_tick` | `stats.items_given`, `stats.items_given_kin` |
| `material_energy_share` | `bonus_ema / (supply_ema + bonus_ema)`, 0 if both are 0 |
| `supply_factor` | `stats.supply_factor` |
| `deepest_tier` | largest `tier` with `crafted_total > 0`, else 0 |
| `discovered` | materials with `first_tick != NEVER` |

### 8.5 GPU layouts (contract for the engine)

- **`Recipe`** (32 B, `array<Recipe>` storage buffer, indexed by item id, length `items.len()`; materials start at `num_minerals`): `inputs` (4 × u8 ids, ascending from bit 0, `0xFF` = none), `a` (f32), `tier_arity` (`tier | arity << 8`), `craft_cost` (`craft_cost_base · arity`), `require`, `forbid`, `_pad: vec2<u32>`. Minerals: no inputs, `a = 1`, arity 0, cost 0, no lock.
- **`cell_items`**: `array<vec4<u32>, max_cells>`, slot word = `id (bits 0..5) | amount << 8` with amount Q12.12 (`SLOT_AMOUNT_SCALE = 4096`, bits 8..31); id `63` = empty.
- **`items`** (ground): `array<u32, G×G>` = `id (6 b) | amount (10 b, 1/16 units) << 6 | sub-texel offset (16 b) << 16`.
- **`MaterialStats`** (144 B, 36 words; **deviation from 3.6**, which put these into `SimStats`: `SimStats` stays 52 bytes and untouched, so the existing layout, `checkpoint_bytes` and reference hashes cannot change). Word order: `crafts_this_tick, material_energy_fixed, units_burned_fixed, supply_injected_fixed, bonus_ema (f32), supply_ema (f32), supply_factor (f32), items_picked, items_dropped, items_given, items_given_kin, ledger_field_injected, ledger_pellets_spawned, ledger_uptake, ledger_meals, ledger_predation, ledger_cost_basal, ledger_cost_enzyme, ledger_cost_motor, ledger_cost_emit, ledger_cost_adhesion, ledger_cost_divide, ledger_cost_craft, ledger_lysis, ledger_field_decay, ledger_pellet_decay, _pad × 2`, then (appended in phase 1) `items_spawned, units_lost_fixed, ledger_uptake_debit, ledger_cost_toxic, ledger_death (i32), ledger_clamp, full_supply_ema (f32), _pad2`. Energies (`*_fixed`, `ledger_*`) are at `MATERIAL_ENERGY_SCALE = 1024` per tick; `units_burned_fixed` and `units_lost_fixed` at 4096; `items_*` are counts (`items_spawned` = units of minerals spawned, one each). `bonus_ema`, `supply_ema`, `supply_factor`, `full_supply_ema` persist across ticks and are part of the state hash (and of checkpoint v6 in phase 3); all other words are cleared at the start of every tick, so a read after a tick describes exactly that tick. `supply_injected_fixed = ledger_field_injected + ledger_pellets_spawned` (`I` in 1.3, what was actually injected under the factor in force). Further words may be appended (keep the size a multiple of 16), never reordered. On the GPU, `MaterialStats` and the 64 `MaterialCounter`s are one buffer (stats first, counters at byte 144); `SimEngine::read_materials()` returns both as a `MaterialSnapshot`.
  - Ledger meanings: `ledger_uptake` = what cells gained from nutrient uptake (after efficiency), `ledger_uptake_debit` = what uptake took out of the field (the difference is metabolic loss), `ledger_meals` = pellet energy eaten, `ledger_predation` = energy hunters gained, `ledger_lysis` = energy deposited into the field by starved cells, `ledger_death` = energy the dying cells still had (negative for starved cells, positive for prey), `ledger_clamp` = energy cut off by `max_cell_energy`, `ledger_cost_divide` = `E − 2 · share` per birth, `ledger_field_decay` = decay of `E` (plus the whole field when pellets replace it), `ledger_pellet_decay` = pellet energy leaked (into the field unless pellets replace it). Balance: Δ(field E + live cell energy) = `field_injected + material_energy + lysis − field_decay − (uptake_debit − uptake) − Σ cost_* − cost_toxic − clamp − death` (+ `pellet_decay` into the field, + meals and predation on the cell side, − meals and pellet decay on the pellet side in particle worlds). The test `energy_ledger_balances` checks it within the fixed-point rounding bound.
  - Offset: `supply_ema` and `bonus_ema` are EMAs (α = 0.02) of `I` and `B`. **Deviation from 1.3**: the factor is not computed from `Ī` but from `full_supply_ema`, the EMA of `I / f` (the supply as it would have been without the offset): `f = clamp(1 − material_offset · bonus_ema / full_supply_ema, offset_floor, 1)`. Dividing by an `Ī` that itself shrinks with `f` feeds back and oscillates. `material_energy_share = bonus_ema / (supply_ema + bonus_ema)` stays as defined.
- **`MaterialCounter`** (32 B, `array<MaterialCounter, 64>`, indexed by item id): `held, ground` (1/16 units, rounded down per slot; recounted by the census), `crafted_total` (cumulative, state), `crafted_tick` (this tick), `first_tick` (`atomicMin`, `NEVER` = undiscovered, state), `capable` (census; 0 for minerals), `_pad × 2`. `held`, `ground` and `capable` are left out of the state hash because reading the stats recounts them.

The common material bind group uses binding 0 `MatUniforms`, 1 `cell_items`, 2 ground `items`, 3 `MaterialStats` + counters, 4 per-tick scratch (9 words per cell, 2 per texel), 8 sampled `items_med`, and 9 persistent `material_outputs` (one packed `u32` per cell). The item-field passes use restricted bind groups to avoid binding the same texture as read and write in one usage scope: binding 5 is the raw storage target for item-field scatter; bindings 6 and 7 are the raw sampled texture and blurred storage target for `field_step.step_items`. `items_med` is rebuilt every tick after ground exchange, so it is derived state and is not checkpointed.

### 8.6 Genome and network I/O (deviation from 3.4)

Contact adhesion (merged from origin/main) already took the slots that 3.4 planned. The final architecture is 40 inputs → H → 24 outputs: core inputs 0..23 and outputs 0..15, contact inputs 24..31 and adhesion outputs 16..19, then materials inputs 32..39 and outputs 20..23. The material block is a third block, appended after the enzyme word (`rnn.rs`):

| Index | Input (`Inputs.i`, `Inputs.j`) | | Index | Output (`Thought.y5`) |
|---:|---|---|---:|---|
| 32 | `tanh(clamp(mineral_density, 0, 10))` from `items_med.r` | | 20 | `exchange` (> +0.25 accept, < −0.25 offer selected slot) |
| 33–34 | value gradient, `softsign(10 · ∇value / (0.2 + |value|))`, then `(|g|, p·g)` by default or Cartesian `g` when `sensor_frame != 0` | | 21 | `craft` (> 0) |
| 35 | `tanh(clamp(crafted_density, 0, 10))` from `items_med.g` | | 22 | `burn` (> 0) |
| 36 | `clamp((best_a − 1) / max(a_max − 1, ε), 0, 1)`; empty inventory gives 0 | | 23 | `slot` (tanh quantised to 4 bins; also selects the burn slot) |
| 37 | filled inventory slots / 4 | | | |
| 38 | 1 if held items complete a recipe allowed by this cell's enzyme word, else 0 | | | |
| 39 | 1 if a touching neighbour accepted in this tick's intent pass, else 0 (the intent used the previous RNN action) | | | |

Genome words, in order, only with `materials.enabled`: the existing core and contact/adhesion blocks, then `Offsets.enzymes` (one word), `m_in` (`H · 2` words), `m_out` (`4 · H/4` words), and `m_b` (one word). `RnnMeta.materials_io` distinguishes phase-2 genomes; it is omitted when false, as is `enzymes` for worlds without materials. The enzyme word is excluded from int8 weight mutation and gets its own bit-flip stream. Material input terms are added after contact terms, preserving prior sums. At H=8, the current contact-capable shape grows from 129 to 155 words per genome (516 to 620 bytes).

Compatible genome banks and specimens with the same hidden size and fan-in can be loaded into a materials world by appending zero rows; zero material weights leave the new actions neutral until evolution selects them. If the source has no enzyme word, the inserted enzyme word gets deterministic founder-density bits using the target world's seed and founder index (bank index, or source lineage id for a specimen). Existing enzyme words are preserved. Phase-1 genomes with enzymes but no material I/O keep that word and receive zero material rows.

### 8.7 Headless runner output (`sim-server run`, `video.rs`)

- `crafting_tree.json` in the output directory: the `CraftingTree` JSON (8.3 `tree`), written once at the start when materials are on (done).
- `metrics.jsonl`: each line stays a `Tier0Metrics` object. With materials on, these keys are added to every line (flattened; absent without materials). Done: `sim_core::MaterialMetrics::new` computes them, `run_headless_trial` writes them:

| Key | Type | Meaning |
|---|---|---|
| `materials_discovered` | u32 | materials crafted at least once |
| `max_tier_crafted` | u32 | deepest tier crafted so far (plan 5 called it `max_tier`; renamed to avoid the config key) |
| `material_energy_share` | f32 | `bonus_ema / (supply_ema + bonus_ema)` |
| `crafts_per_tick` | f32 | crafts in the sampled tick |
| `share_rate` | f32 | hand-overs per live cell in the sampled tick |
| `kin_share_fraction` | f32 | `items_given_kin / items_given` (0 if none) |
| `craft_entropy` | f32 | Shannon entropy (bits) of crafts per material since the previous line (0 if none) |
| `enzyme_diversity` | u32 | distinct enzyme words among live cells (sampled) |
| `specialist_count` | u32 | enzyme words that are the only live genotype able to craft some material |
| `supply_factor` | f32 | current `f` |
| `items_held`, `items_ground` | f32 | total units held / on the ground |
| `tree_s_max`, `tree_max_a_raw` | f64 | from the tree summary (repeated per line instead of a special first line, so every line parses the same) |
| `tree_deepest_tier`, `tree_num_materials` | u32 | from the tree summary |

### 8.8 Invariants every agent keeps

- `materials.enabled = false`: no material buffer, binding or pass is created, the genome shape and `SimStats` are unchanged, and reference hashes, v3–v6 checkpoints and genome banks stay bit-identical. Config JSON is unchanged too (8.2).
- Item ids < 64; inventory id 63 = empty; ≤ 4 inputs per recipe; inputs distinct.
- Burning uses `min(a, a_max)`; minerals (`a = 1`) give no bonus.
- `can_craft(e, m) = (e & require) == require && (e & forbid) == 0`; crafting reads only the cell's own 4 slots.

### 8.9 View settings (dashboard done; renderer TODO)

Shared render settings of the materials view, wired end to end like `field_view`: `RenderConfig` (`crates/sim-core/src/config.rs`, `#[serde(default)]`, so old JSON parses), `RenderStyleSnapshot` in telemetry `render_style` (each field `#[serde(default)]`), and `ClientMessage::RenderStyle` (`protocol.rs`, as the flattened `materials_view: MaterialsViewUpdate`, applied in `worker.rs` by `materials_view.apply_to(render_cfg)`). TypeScript: `RenderStyle`, `FieldView`, `CellColor` in `dashboard/src/protocol.ts`.

| Field | Type / values | Default | Meaning for the renderer |
|---|---|---|---|
| `field_view` | `FieldView` gains `minerals`, `crafted`, `material_value`, `single_material` (Rust `Minerals`, `Crafted`, `MaterialValue`, `SingleMaterial`, in `FieldView::MATERIALS`, not in `FieldView::ALL`) | | Heatmaps of ground minerals (all kinds), crafted materials, value density `Σ (a − 1) · amount`, and the amount of `selected_material` only. **Until implemented, `FieldView::as_u32` returns 0 for them** (drawn as Off; remove that branch and give them 12..=15 in `field_contours.wgsl`, `measure_field_range` and `FieldView::ALL` when the shader can draw them). |
| `cell_color` | `CellColor`: `state` · `best_material` · `tier_held` · `exchange_role` · `can_craft_selected` · `enzyme_genotype` | `state` | 4.3: `state` = today's colouring; `best_material` = colour of the held item with the largest `a` (grey if empty); `tier_held` = sequential ramp over the deepest tier held; `exchange_role` = offering / accepting / neutral from output 20 (or the auto policy); `can_craft_selected` = bright if `can_craft(enzymes, selected_material)`, dim otherwise (all dim when nothing is selected); `enzyme_genotype` = hue from a hash of the enzyme word. |
| `selected_material` | `Option<u32>` (`null` = none; ids ≥ 64 are dropped) | `null` | Picked in the crafting tree; drives `single_material` and `can_craft_selected`. In `render_style` messages: absent = unchanged, `null` = clear. |
| `show_items` | bool | `true` | Draw ground minerals (diamonds) and materials (circles, larger by tier) in `composite.wgsl`. |
| `handover_flashes` | bool | `false` | Short giver → recipient lines from a ring buffer of hand-overs. |

The dashboard shows these controls (Visualization: "Cell colouring", "Draw minerals and materials", "Hand-over flashes"; the four heatmaps in "Field heatmap") only in worlds with materials. Item colours come from `CraftingItem.color`; the tier ramp the dashboard uses is `TIER_RAMP` in `dashboard/src/materials.ts`, if the renderer wants to match it.

### 8.10 Inspector and ledger telemetry (dashboard done; engine done)

Both are `Option` and left out of the JSON while `None`. The engine fills both in worlds with materials: `CellInspectInfo::materials` (`sim_core::CellMaterials { slots, enzymes, exchange, selected_slot }`, mapped in `ServerMessage::from_inspect`) and `MaterialsTelemetry::ledger` (in `worker.rs`). `exchange` is the last intent decision: the automatic policy reports +1 (accept), −1 (offer), or 0; manual mode reports the network output from the selected slot.

- **`cell_inspect.materials`** (`CellMaterialsInspect`, `protocol.rs`; set to `None` in `ServerMessage::from_inspect`, filled from a new field of `sim_core::CellInspectInfo`): `slots` (4 entries in slot order, each `null` for id 63 or `{"id": u32, "amount": f32}` in units = Q12.12 / 4096), `enzymes` (u32, the genome's enzyme word), `exchange` (f32, output 20 of the last tick; auto mode: +1 accept / −1 offer / 0), `selected_slot` (u32, 0..4, output 23 quantised). Absent without materials. The dashboard derives "Can craft → X", "Missing: Y for X", the craftable list and "1 gene away" from these and the tree.
- **`telemetry.materials.ledger`** (`EnergyLedger`): the `ledger_*` words of `MaterialStats` for the sampled tick, converted to energy units (`/ MATERIAL_ENERGY_SCALE`): `field_injected, pellets_spawned, material_bonus` (= `material_energy_fixed`), `uptake, meals, predation, lysis` (transfers, not summed), `cost_basal, cost_enzyme, cost_motor, cost_emit, cost_adhesion, cost_divide, cost_craft, field_decay, pellet_decay`. The dashboard's energy-budget chart stacks the three inflows above zero and cell costs (sum of `cost_*`), `field_decay` and `pellet_decay` below; without `ledger` it says the server does not send it yet.

### 8.11 Engine phases 1–3 (done)

Code: `crates/sim-core/shaders/materials.wgsl` (new), `MATERIALS` regions in `field_step`, `feeding`, `cell_sense_rnn`, `field_resolve` and `lifecycle_apply.wgsl`, `crates/sim-core/src/engine/materials.rs`, `rnn.rs` (enzyme word, material I/O and `select_materials`), `checkpoint.rs`, `engine/rewind.rs`, and `sim-server/worker.rs`.

- **Gating.** Shader code between `// BEGIN MATERIALS` and `// ELSE MATERIALS` / `// END MATERIALS` is kept only with materials on, the `ELSE` part only with them off (`rnn::select_materials`, driven by `RnnShape::materials_io()`). Without materials every shader and genome stays byte-identical, `materials.wgsl` is not compiled, and no material buffer or pass exists. With materials, compute pipelines bind group 1 with the material resources; the RNN, scatter and blur pipelines use restricted texture layouts where needed. Scratch is cleared every tick (9 words per cell, 2 per texel).
- **Pass order per tick.** `field_step` (supply × `supply_factor`, injection and decay measured) → feeding → materials.wgsl `item_drift`, `item_move` → `intent` → `neighbour_sense` → `offer`, `settle_gift`, `receive` (hand-over) → `pick`, `take` (pickup) → `drop_claim`, `drop_apply` → contact → bilinear-equivalent `item_field_scatter` and `field_step.step_items` blur → demand → `cell_sense_rnn` (enzyme cost, craft, burn, ledger) → `death_claim`, `death_apply` → resolve and thermostat (offset) → lifecycle (inventory split, enzyme bit flips, divide ledger).
- **Decisions** use `Decision { exchange, craft, burn, slot, burn_slot }`. The `intent` pass reads the previous tick's persistent `material_outputs[i]` when `materials.auto = false`, or calls `auto_decision` when it is true; it packs the current intent into scratch `S_DECISION`. `cell_sense_rnn` stores outputs 20..23 as the next persistent action because scratch is cleared every tick. In manual mode exchange accepts above +0.25 and offers below −0.25, craft and burn activate above 0, and the tanh slot output selects both offer and burn slots. Automatic mode keeps the deepest-affordable craft and valuable-burn policy.
- **Automatic policy (deviation from 3.5).** A cell *wants* the inputs of every recipe its genes allow plus every crafted material (it can burn them). It offers the first slot holding something it does not want, otherwise it accepts; it only accepts and picks up what it wants and has room for. Accepting everything would make useless minerals circulate forever. It always crafts (deepest recipe first: scanned from the highest id down, first complete one whose lock fits and whose cost the cell can pay) and always burns its most valuable crafted material.
- **Hand-over**: an offering cell bids (`atomicMax` of its stable id) for the touching (centres within 1.25 diameters) accepting cell that wants the item, with the largest exchange value, then stable id, then slot; ties of the id are settled by the largest giver slot. The recipient moves up to one unit. Givers whose recipient took another gift keep the item and try again next tick. An offer with no accepting neighbour (or with `share_enabled = false`) is dropped on the cell's texel.
- **Pickup**: each ground item picks the touching accepting cell with room (pellet `eater()` order: energy, id, slot) that got no gift this tick; each cell takes at most one item (largest texel index), as much as fits.
- **Ground rules**: at most one item kind per texel, 1/16-unit steps, ≤ 63.9 units. A drop moves up to one unit in whole 1/16 steps; a slot holding less than 1/16 is lost when dropped. A dead cell's slots go to two candidate texels each (own and neighbours); what does not fit, loses the claim, or is below 1/16 is lost. Losses are counted in `units_lost_fixed`, so item amounts are exactly conserved: Δ(held + ground) = spawned − burned − lost + Σ crafts · (1 − arity) (test `item_amounts_are_conserved`).
- **Burning** happens only in `cell_sense_rnn`, with `intake = uptake gain + this tick's meal credit` (pellets and prey, recorded by `apply_meals`), so pellet meals are boosted without burning in `apply_meals` itself (location deviation from 3.5; same rule).
- **Enzyme genes**: founders' bits from `enzyme_founder_density` (per founder, so clonal clusters share a word); daughters flip each bit with `enzyme_mutation_rate` (streams `0x1006..0x100D`); the word is skipped by the int8 mutation; `enzyme_cost · popcount · dt` adds to the basal cost (also in the network's net-rate input).
- **API**: `SimEngine::crafting_tree()`, `read_materials()` (runs the census: `held`, `ground`, `capable`; blocking; call it on sampling ticks only), `live_enzymes()`, `inspect_cell(..).materials`, `EngineState::{cell_items, items, material_stats, material_counters}` (empty without materials; `upload_state` with empty material fields starts empty inventories), `freeze_supply()` also pins `supply_factor` (mineral spawning has no thermostat and is fixed anyway).
- **Persistence**: rewind snapshots and hashes include `cell_items`, ground items, persistent outputs, material stats/counters and the stored tree. Materials checkpoints use version 6; see 8.12. The derived `items_med` textures rebuild after exchange each tick and are not saved.
- **Renderer (phase 4 TODO)**: nothing draws ground items or inventories yet; `SimResources` does not expose the material buffers.
- **Cost**: search preset (512², 100k slots) on a Radeon 890M: 5.9 → 7.0 ms per tick with materials on (about +18 %); unchanged with materials off.

### 8.12 Checkpoint v6 layout and replay

Materials checkpoints use the existing version 6 container. Their JSON header stores the full `CraftingTree` records (`items`, names, colours, recipes, and summary), so loading does not depend on the current tree generator. The compressed body keeps the existing v6 prefix unchanged: tick, `SimStats`, ten section lengths, the cell/network/field/id/adhesion sections, then the food plane when enabled. When the header has a tree, five more lengths and sections follow: `cell_items`, ground `items`, `material_outputs`, one `MaterialStats`, and 64 `MaterialCounter`s. Each length is an element count; the stats section length is 1. The raw and blurred `items_med` textures are derived and rebuilt after the next tick's exchange.

The state hash covers those material sections, persistent outputs, the stateful stats/counter fields, and the full JSON tree. Recounted `held`, `ground`, and `capable` counters remain excluded. A loaded tree is restored into the engine uniforms and is the tree published by the worker, even if a future generator would produce different records. Rewind snapshots include the same material buffers and replay them with the same hash.

Version 6 checkpoints without materials keep their existing version, header fields, payload lengths, and bytes. A phase-1 version 6 materials file has no tree or material sections: it is read with the enzyme-only genome shape, padded with zero material rows, and its material buffers start empty. New materials checkpoints always carry a tree and the full state sections.

