//! Crafting tree of a world: minerals, the materials crafted from them, and the genetic locks that
//! decide which cells can craft what (materials_plan.md sections 1.2, 2 and 2.1).
//!
//! The tree is generated on the CPU from `recipe_seed` and depends on nothing else than the seed and
//! the restart settings of [`MaterialsConfig`]. Each part of the generator draws from its own PRNG
//! stream, so e.g. the lock settings change the locks but not the recipes, and the names never
//! change anything.
//!
//! Values: a material's raw value is `arity_bonus[r] · Π a_i` (minerals: 1). Its crafting steps
//! `s = ln(a_raw) / ln(1.1)` are additive over the recipe, and the effective value the cells burn is
//! `a = 1 + (a_max − 1) · ln(1 + s) / ln(1 + s_max)`: minerals stay at exactly 1, the deepest
//! material lands exactly on `a_max`, and the order of the raw values is kept.

use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::config::{MaterialsConfig, SimConfig};
use crate::layout::{hsv_to_rgb, pcg4d};

/// Item ids are below this, so an id fits in 6 bits.
pub const MAX_ITEMS: u32 = 64;
pub const MAX_MINERALS: u32 = 15;
pub const MAX_MATERIALS: u32 = 48;
/// Item id of an empty inventory slot.
pub const EMPTY_ITEM: u32 = 63;
/// Byte of an unused input in [`Recipe::inputs`].
pub const NO_INPUT: u32 = 0xFF;
/// Heritable enzyme bits per genome (one `u32` word).
pub const ENZYME_BITS: u32 = 32;
pub const MAX_ARITY: u32 = 4;
/// Deepest tier `max_tier` may ask for.
pub const MAX_TIER: u32 = 8;
/// Attempts at an unused ingredient set before a recipe loses an input.
const RETRIES: u32 = 32;

const STREAM_MINERALS: u32 = 0xC4AF_0001;
const STREAM_RECIPES: u32 = 0xC4AF_0002;
const STREAM_LOCKS: u32 = 0xC4AF_0003;
const STREAM_NAMES: u32 = 0xC4AF_0004;
const STREAM_DEPOSITS: u32 = 0xC4AF_0005;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemKind {
    Mineral,
    Material,
}

/// One mineral or material. Ids are indices into [`CraftingTree::items`]: minerals first, and every
/// material's inputs have smaller ids than the material.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub id: u32,
    /// Display only.
    pub name: String,
    /// Display colour, `#rrggbb`.
    pub color: String,
    pub kind: ItemKind,
    /// 0 for minerals, otherwise 1 + the largest input tier.
    pub tier: u32,
    /// Number of inputs; 0 for minerals.
    pub arity: u32,
    /// Input ids, distinct and ascending.
    pub inputs: Vec<u32>,
    /// Effective value that burning uses (1.0 for minerals, at most `a_max`).
    pub a: f32,
    /// Raw value `arity_bonus[r] · Π a_i` (saturates at `f64::MAX`).
    pub a_raw: f64,
    /// Crafting steps `ln(a_raw) / ln(1.1)`, summed over the recipe.
    pub steps: f64,
    /// Minerals: relative abundance in (0.25, 1]; scales deposit count and size. Materials: 0.
    pub abundance: f32,
    /// Minerals: veins at the current `deposit_count` ([`mineral_deposits`]). Materials: 0.
    pub deposits: u32,
    /// Enzyme bits that must be on to craft this (0 for minerals).
    pub require: u32,
    /// Enzyme bits that must be off to craft this (0 for minerals).
    pub forbid: u32,
    /// Required bits that the lock of the highest-tier input does not require.
    pub new_genes: u32,
}

impl Item {
    pub fn is_mineral(&self) -> bool {
        self.kind == ItemKind::Mineral
    }

    /// `(enzymes & require) == require && (enzymes & forbid) == 0`; minerals are never crafted.
    pub fn can_craft(&self, enzymes: u32) -> bool {
        !self.is_mineral() && enzymes & self.require == self.require && enzymes & self.forbid == 0
    }
}

/// Figures of the whole tree for the GUI and the logs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TreeSummary {
    pub num_minerals: u32,
    /// Materials actually generated; fewer than asked for when recipes ran out of ingredient sets.
    pub num_materials: u32,
    /// Largest crafting-step count; the material with it has `a = a_max`.
    pub s_max: f64,
    pub max_a_raw: f64,
    pub a_max: f32,
    pub deepest_tier: u32,
    /// Effective `a` of a tier-1 recipe with 2 mineral inputs, whether the tree has one or not.
    pub first_step_bonus: f32,
    /// Minerals that no recipe uses (0 unless there are too few recipes to cover them).
    pub unused_minerals: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CraftingTree {
    /// Seed the tree was generated from (`recipe_seed`, or the world seed).
    pub recipe_seed: u64,
    pub items: Vec<Item>,
    pub summary: TreeSummary,
}

/// GPU record of one item, indexed by item id (WGSL `struct Recipe`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Recipe {
    /// Input ids, one per byte from bit 0 (ascending), `NO_INPUT` for unused bytes.
    pub inputs: u32,
    /// Effective value.
    pub a: f32,
    /// `tier | arity << 8`.
    pub tier_arity: u32,
    /// Energy one craft costs: `craft_cost_base · arity` (0 for minerals).
    pub craft_cost: f32,
    pub require: u32,
    pub forbid: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<Recipe>() == 32);

/// Fixed-point scale of `MaterialStats` energies (= `layout::FIXED_SCALE`).
pub const MATERIAL_ENERGY_SCALE: f32 = 1024.0;
/// Fixed-point scale of a slot amount in `cell_items` (Q12.12) and of `units_burned_fixed`.
pub const SLOT_AMOUNT_SCALE: f32 = 4096.0;
/// Fixed-point scale of ground item amounts and of `MaterialCounter::held` / `ground` (1/16 units).
pub const COUNTER_AMOUNT_SCALE: f32 = 16.0;
/// `MaterialCounter::first_tick` of an undiscovered material.
pub const NEVER: u32 = u32::MAX;

/// Per-tick material statistics (materials_plan.md 1.3, 3.6), one GPU buffer that exists only with
/// materials on. Energies are fixed point at `MATERIAL_ENERGY_SCALE`, per tick unless noted.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MaterialStats {
    pub crafts_this_tick: u32,
    /// Bonus paid out by burning (`B`).
    pub material_energy_fixed: u32,
    /// Units burned, at `SLOT_AMOUNT_SCALE`.
    pub units_burned_fixed: u32,
    /// Supply that entered the world (`I`): ambient + oasis injection + spawned pellet energy.
    pub supply_injected_fixed: u32,
    /// EMAs of `B` and `I` in energy units (not fixed point), carried across ticks.
    pub bonus_ema: f32,
    pub supply_ema: f32,
    /// `clamp(1 − material_offset · bonus_ema / supply_ema, offset_floor, 1)`, carried across ticks.
    pub supply_factor: f32,
    /// Ground pickups, drops and cell-to-cell hand-overs (all and between equal lineage ids).
    pub items_picked: u32,
    pub items_dropped: u32,
    pub items_given: u32,
    pub items_given_kin: u32,
    /// Energy ledger. Inflows:
    pub ledger_field_injected: u32,
    pub ledger_pellets_spawned: u32,
    /// Transfers into cells:
    pub ledger_uptake: u32,
    pub ledger_meals: u32,
    pub ledger_predation: u32,
    /// Cell costs:
    pub ledger_cost_basal: u32,
    pub ledger_cost_enzyme: u32,
    pub ledger_cost_motor: u32,
    pub ledger_cost_emit: u32,
    pub ledger_cost_adhesion: u32,
    pub ledger_cost_divide: u32,
    pub ledger_cost_craft: u32,
    /// Outflows and returns:
    pub ledger_lysis: u32,
    pub ledger_field_decay: u32,
    pub ledger_pellet_decay: u32,
    pub _pad: [u32; 2],
    /// Appended after the contract's first 28 words (materials_plan.md 8.5).
    /// Units of minerals that spawned on the ground (one per spawn).
    pub items_spawned: u32,
    /// Item amounts destroyed, at `SLOT_AMOUNT_SCALE`: remainders below 1/16 unit that the ground
    /// cannot hold, and the inventory of a dead cell that found no free ground.
    pub units_lost_fixed: u32,
    /// Nutrient that uptake took out of the field (`ledger_uptake` is what the cells gained).
    pub ledger_uptake_debit: u32,
    /// Energy lost to toxic chemistry.
    pub ledger_cost_toxic: u32,
    /// Energy the dying cells still had (negative for starved cells; i32).
    pub ledger_death: i32,
    /// Energy cut off by `max_cell_energy`.
    pub ledger_clamp: u32,
    /// EMA of the supply as it would have been without the offset (`I / f` of each tick), in
    /// energy units, carried across ticks. `supply_factor` is computed from this one, so that it
    /// does not feed back on itself.
    pub full_supply_ema: f32,
    pub _pad2: u32,
}

const _: () = assert!(std::mem::size_of::<MaterialStats>() == 144);

impl MaterialStats {
    /// `bonus_ema / (supply_ema + bonus_ema)`, 0 while both are 0.
    pub fn material_energy_share(&self) -> f32 {
        let total = self.supply_ema + self.bonus_ema;
        if total > 0.0 {
            self.bonus_ema / total
        } else {
            0.0
        }
    }
}

/// Material stats and per-item counters read back together (`SimEngine::read_materials`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialSnapshot {
    pub stats: MaterialStats,
    /// One per item id of the tree.
    pub counters: Vec<MaterialCounter>,
}

impl MaterialSnapshot {
    /// Materials crafted at least once.
    pub fn discovered(&self) -> u32 {
        self.counters
            .iter()
            .filter(|c| c.first_tick != NEVER)
            .count() as u32
    }

    /// Deepest tier crafted so far, 0 if none.
    pub fn deepest_tier(&self, tree: &CraftingTree) -> u32 {
        tree.items
            .iter()
            .zip(&self.counters)
            .filter(|(_, c)| c.crafted_total > 0)
            .map(|(item, _)| item.tier)
            .max()
            .unwrap_or(0)
    }

    /// Units held by live cells and lying on the ground, from the last census.
    pub fn units_held(&self) -> f32 {
        self.counters.iter().map(|c| c.held as f32).sum::<f32>() / COUNTER_AMOUNT_SCALE
    }

    pub fn units_ground(&self) -> f32 {
        self.counters.iter().map(|c| c.ground as f32).sum::<f32>() / COUNTER_AMOUNT_SCALE
    }
}

/// Per-item counters, `array<MaterialCounter, 64>` indexed by item id.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MaterialCounter {
    /// Units held by live cells, at `COUNTER_AMOUNT_SCALE` (recounted every sampling tick).
    pub held: u32,
    /// Units on the ground, at `COUNTER_AMOUNT_SCALE` (recounted every sampling tick).
    pub ground: u32,
    /// Crafts since the world began (checkpointed).
    pub crafted_total: u32,
    /// Crafts this tick.
    pub crafted_tick: u32,
    /// Tick of the first craft (`atomicMin`), `NEVER` before (checkpointed).
    pub first_tick: u32,
    /// Live cells whose enzymes fit the lock (recounted every sampling tick; 0 for minerals).
    pub capable: u32,
    pub _pad: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<MaterialCounter>() == 32);

/// Material keys of a `metrics.jsonl` line (materials_plan.md 8.7), flattened into the
/// `Tier0Metrics` object by the headless runner.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MaterialMetrics {
    pub materials_discovered: u32,
    pub max_tier_crafted: u32,
    pub material_energy_share: f32,
    pub crafts_per_tick: f32,
    /// Hand-overs per live cell in the sampled tick.
    pub share_rate: f32,
    pub kin_share_fraction: f32,
    /// Shannon entropy (bits) of the crafts per material since the previous line.
    pub craft_entropy: f32,
    /// Distinct enzyme words among the live cells.
    pub enzyme_diversity: u32,
    /// Enzyme words that are the only live genotype able to craft some material.
    pub specialist_count: u32,
    pub supply_factor: f32,
    pub items_held: f32,
    pub items_ground: f32,
    pub tree_s_max: f64,
    pub tree_max_a_raw: f64,
    pub tree_deepest_tier: u32,
    pub tree_num_materials: u32,
}

impl MaterialMetrics {
    /// `enzymes` are the live cells' enzyme words, `crafted_before` the `crafted_total` counters
    /// of the previous line (empty for the first).
    pub fn new(
        tree: &CraftingTree,
        snapshot: &MaterialSnapshot,
        enzymes: &[u32],
        crafted_before: &[u32],
    ) -> Self {
        let s = &snapshot.stats;
        let live = enzymes.len().max(1) as f32;
        let crafts: Vec<f64> = snapshot
            .counters
            .iter()
            .enumerate()
            .map(|(i, c)| {
                f64::from(
                    c.crafted_total
                        .wrapping_sub(crafted_before.get(i).copied().unwrap_or(0)),
                )
            })
            .collect();
        let total: f64 = crafts.iter().sum();
        let craft_entropy = if total > 0.0 {
            -crafts
                .iter()
                .filter(|&&n| n > 0.0)
                .map(|&n| n / total * (n / total).log2())
                .sum::<f64>()
        } else {
            0.0
        };
        let genotypes: HashSet<u32> = enzymes.iter().copied().collect();
        let mut specialists = HashSet::new();
        for m in tree.materials() {
            let mut able = genotypes.iter().filter(|&&e| m.can_craft(e));
            if let (Some(&only), None) = (able.next(), able.next()) {
                specialists.insert(only);
            }
        }
        Self {
            materials_discovered: snapshot.discovered(),
            max_tier_crafted: snapshot.deepest_tier(tree),
            material_energy_share: s.material_energy_share(),
            crafts_per_tick: s.crafts_this_tick as f32,
            share_rate: s.items_given as f32 / live,
            kin_share_fraction: if s.items_given > 0 {
                s.items_given_kin as f32 / s.items_given as f32
            } else {
                0.0
            },
            // `+ 0.0` turns the -0.0 of a single kind into 0.
            craft_entropy: craft_entropy as f32 + 0.0,
            enzyme_diversity: genotypes.len() as u32,
            specialist_count: specialists.len() as u32,
            supply_factor: s.supply_factor,
            items_held: snapshot.units_held(),
            items_ground: snapshot.units_ground(),
            tree_s_max: tree.summary.s_max,
            tree_max_a_raw: tree.summary.max_a_raw,
            tree_deepest_tier: tree.summary.deepest_tier,
            tree_num_materials: tree.summary.num_materials,
        }
    }
}

/// Static mineral vein: spawn chance falls off from `center` like a food oasis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepositSite {
    pub mineral: u32,
    /// World texels.
    pub center: [f32; 2],
    /// World texels.
    pub radius: f32,
}

/// Veins of a mineral with `abundance` at `deposit_count`: rarer minerals get fewer, at least one.
pub fn mineral_deposits(abundance: f32, deposit_count: u32) -> u32 {
    ((deposit_count as f32 * abundance).round() as u32).max(1)
}

/// Effective value of a material with `steps` crafting steps in a tree whose largest is `s_max`.
pub fn effective_a(steps: f64, s_max: f64, a_max: f32) -> f32 {
    if steps <= 0.0 || s_max <= 0.0 {
        return 1.0;
    }
    if steps >= s_max {
        return a_max;
    }
    (1.0 + (a_max as f64 - 1.0) * steps.ln_1p() / s_max.ln_1p()) as f32
}

/// The decimal a config value was written as (`1.1f32` -> `1.1f64`), so that a tier-1 2-input
/// material is exactly one step.
fn decimal(x: f32) -> f64 {
    x.to_string().parse().unwrap_or(x as f64)
}

/// Crafting steps that one recipe with `bonus` adds on top of its inputs.
fn bonus_steps(bonus: f32) -> f64 {
    decimal(bonus).ln() / 1.1f64.ln()
}

/// Counter-based stream of the generator, keyed by seed and stream id.
struct Rng {
    key: [u32; 2],
    stream: u32,
    counter: u32,
}

impl Rng {
    fn new(seed: u64, stream: u32) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            stream,
            counter: 0,
        }
    }

    fn next_u32(&mut self) -> u32 {
        let v = pcg4d([self.key[0], self.key[1], self.stream, self.counter]);
        self.counter = self.counter.wrapping_add(1);
        v[0]
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        self.next_u32() as f64 / 4_294_967_296.0
    }

    /// Uniform in 0..n (n > 0).
    fn below(&mut self, n: u32) -> u32 {
        ((self.next_u32() as u64 * n as u64) >> 32) as u32
    }

    /// Index drawn with probability proportional to `weights` (not all zero).
    fn weighted(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        let mut x = self.unit() * total;
        for (i, &w) in weights.iter().enumerate() {
            if x < w {
                return i;
            }
            x -= w;
        }
        weights.iter().rposition(|&w| w > 0.0).unwrap_or(0)
    }

    /// `n` distinct set bits of `mask` (fewer if it has fewer).
    fn bits(&mut self, mut mask: u32, n: u32) -> u32 {
        let mut out = 0;
        for _ in 0..n.min(mask.count_ones()) {
            let mut k = self.below(mask.count_ones());
            let mut m = mask;
            while k > 0 {
                m &= m - 1;
                k -= 1;
            }
            let bit = m & m.wrapping_neg();
            out |= bit;
            mask &= !bit;
        }
        out
    }
}

/// Recipe of a material before values and locks are known.
struct Draft {
    inputs: Vec<u32>,
}

impl CraftingTree {
    /// Tree of a world: generated from `recipe_seed`, or the world seed without one.
    pub fn for_world(config: &SimConfig) -> Self {
        Self::generate(
            config.materials.resolved_seed(config.seed),
            &config.materials,
        )
    }

    /// Deterministic tree for `seed`; only the restart settings of `cfg` (and `deposit_count` for
    /// [`Item::deposits`]) matter. `cfg` should have passed [`MaterialsConfig::validate`].
    pub fn generate(seed: u64, cfg: &MaterialsConfig) -> Self {
        let num_minerals = cfg.num_minerals.clamp(1, MAX_MINERALS);
        let max_tier = cfg.max_tier.clamp(1, MAX_TIER);

        // Minerals.
        let mut rng = Rng::new(seed, STREAM_MINERALS);
        let abundance: Vec<f32> = (0..num_minerals)
            .map(|_| (0.25 + 0.75 * (1.0 - rng.unit())) as f32)
            .collect();

        // Recipes. Tiers are tracked while drafting so that `max_tier` and the ingredient bias apply.
        let mut rng = Rng::new(seed, STREAM_RECIPES);
        let probs = cfg.arity_probs.map(|p| (p.max(0.0)) as f64);
        let mut tiers: Vec<u32> = vec![0; num_minerals as usize];
        let mut drafts: Vec<Draft> = Vec::new();
        let mut used: HashSet<Vec<u32>> = HashSet::new();
        for _ in 0..cfg.num_materials.min(MAX_MATERIALS) {
            let pool: Vec<u32> = (0..tiers.len() as u32)
                .filter(|&i| tiers[i as usize] < max_tier)
                .collect();
            let weights: Vec<f64> = pool
                .iter()
                .map(|&i| (1.0 + tiers[i as usize] as f64).powf(cfg.tier_bias as f64))
                .collect();
            let sampled = 2 + rng.weighted(&probs) as u32;
            let mut found = None;
            for arity in (2..=sampled.min(pool.len() as u32)).rev() {
                for _ in 0..RETRIES {
                    let mut w = weights.clone();
                    let mut inputs: Vec<u32> = (0..arity)
                        .map(|_| {
                            let k = rng.weighted(&w);
                            w[k] = 0.0;
                            pool[k]
                        })
                        .collect();
                    inputs.sort_unstable();
                    if !used.contains(&inputs) {
                        found = Some(inputs);
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            let Some(inputs) = found else { continue };
            used.insert(inputs.clone());
            tiers.push(1 + inputs.iter().map(|&i| tiers[i as usize]).max().unwrap_or(0));
            drafts.push(Draft { inputs });
        }

        cover_minerals(num_minerals, &mut drafts, &mut tiers, &mut used);

        // Values, in id order (inputs come first).
        let n = num_minerals as usize + drafts.len();
        let mut steps = vec![0.0f64; n];
        let mut a_raw = vec![1.0f64; n];
        for (k, d) in drafts.iter().enumerate() {
            let id = num_minerals as usize + k;
            let bonus = cfg.arity_bonus[d.inputs.len() - 2];
            steps[id] =
                bonus_steps(bonus) + d.inputs.iter().map(|&i| steps[i as usize]).sum::<f64>();
            a_raw[id] = d
                .inputs
                .iter()
                .fold(decimal(bonus), |acc, &i| acc * a_raw[i as usize])
                .min(f64::MAX);
            tiers[id] = 1 + d
                .inputs
                .iter()
                .map(|&i| tiers[i as usize])
                .max()
                .unwrap_or(0);
        }
        let s_max = steps.iter().copied().fold(0.0, f64::max);

        let locks = generate_locks(seed, cfg, num_minerals, &drafts, &tiers, &steps);
        let names = generate_names(seed, num_minerals as usize, n);
        let hue0 = Rng::new(seed, STREAM_NAMES ^ 0x00FF_0000).unit();

        let mut items = Vec::with_capacity(n);
        for id in 0..n {
            let mineral = id < num_minerals as usize;
            let tier = tiers[id];
            let hue = (hue0 + id as f64 * 0.381_966_011_250_105) as f32;
            let rgb = if mineral {
                hsv_to_rgb(hue, 0.45, 0.62)
            } else {
                hsv_to_rgb(hue, 0.72, (0.78 + 0.035 * tier.min(6) as f32).min(1.0))
            };
            let inputs = if mineral {
                Vec::new()
            } else {
                drafts[id - num_minerals as usize].inputs.clone()
            };
            let ab = if mineral { abundance[id] } else { 0.0 };
            items.push(Item {
                id: id as u32,
                name: names[id].clone(),
                color: hex(rgb),
                kind: if mineral {
                    ItemKind::Mineral
                } else {
                    ItemKind::Material
                },
                tier,
                arity: inputs.len() as u32,
                inputs,
                a: if mineral {
                    1.0
                } else {
                    effective_a(steps[id], s_max, cfg.a_max)
                },
                a_raw: a_raw[id],
                steps: steps[id],
                abundance: ab,
                deposits: if mineral {
                    mineral_deposits(ab, cfg.deposit_count)
                } else {
                    0
                },
                require: locks[id].0,
                forbid: locks[id].1,
                new_genes: locks[id].2,
            });
        }

        let mut uses = vec![0u32; num_minerals as usize];
        for d in &drafts {
            for &i in &d.inputs {
                if i < num_minerals {
                    uses[i as usize] += 1;
                }
            }
        }
        let summary = TreeSummary {
            num_minerals,
            num_materials: drafts.len() as u32,
            s_max,
            max_a_raw: a_raw.iter().copied().fold(1.0, f64::max),
            a_max: if drafts.is_empty() { 1.0 } else { cfg.a_max },
            deepest_tier: tiers.iter().copied().max().unwrap_or(0),
            first_step_bonus: effective_a(bonus_steps(cfg.arity_bonus[0]), s_max, cfg.a_max),
            unused_minerals: uses.iter().filter(|&&u| u == 0).count() as u32,
        };
        Self {
            recipe_seed: seed,
            items,
            summary,
        }
    }

    pub fn num_minerals(&self) -> u32 {
        self.summary.num_minerals
    }

    pub fn minerals(&self) -> &[Item] {
        &self.items[..self.summary.num_minerals as usize]
    }

    pub fn materials(&self) -> &[Item] {
        &self.items[self.summary.num_minerals as usize..]
    }

    /// One record per item, indexed by item id; the materials start at `num_minerals()`.
    pub fn gpu_records(&self, craft_cost_base: f32) -> Vec<Recipe> {
        self.items
            .iter()
            .map(|item| {
                let inputs = (0..MAX_ARITY as usize).fold(0u32, |acc, j| {
                    acc | item.inputs.get(j).copied().unwrap_or(NO_INPUT) << (8 * j)
                });
                Recipe {
                    inputs,
                    a: item.a,
                    tier_arity: item.tier | item.arity << 8,
                    craft_cost: craft_cost_base * item.arity as f32,
                    require: item.require,
                    forbid: item.forbid,
                    _pad: [0; 2],
                }
            })
            .collect()
    }

    /// Mineral veins on a `grid_size` torus at the current `deposit_count` / `deposit_radius`.
    /// A vein's position depends only on the seed, its mineral and its index, so changing the
    /// count adds or removes veins without moving the others.
    pub fn deposit_sites(&self, cfg: &MaterialsConfig, grid_size: u32) -> Vec<DepositSite> {
        let g = grid_size as f32;
        let key = [self.recipe_seed as u32, (self.recipe_seed >> 32) as u32];
        let mut out = Vec::new();
        for m in self.minerals() {
            for vein in 0..mineral_deposits(m.abundance, cfg.deposit_count) {
                let h = pcg4d([key[0], key[1], STREAM_DEPOSITS, m.id << 8 | vein]);
                let unit = |x: u32| (x >> 8) as f32 / 16_777_216.0;
                out.push(DepositSite {
                    mineral: m.id,
                    center: [unit(h[0]) * g, unit(h[1]) * g],
                    radius: cfg.deposit_radius * 0.01 * g * (0.6 + 0.4 * m.abundance),
                });
            }
        }
        out
    }
}

/// Makes every mineral an input of some recipe: an unused mineral replaces an input of the
/// shallowest recipe that can take it, preferring mineral inputs that other recipes also use.
fn cover_minerals(
    num_minerals: u32,
    drafts: &mut [Draft],
    tiers: &mut [u32],
    used: &mut HashSet<Vec<u32>>,
) {
    let mut uses = vec![0u32; num_minerals as usize];
    for d in drafts.iter() {
        for &i in &d.inputs {
            if i < num_minerals {
                uses[i as usize] += 1;
            }
        }
    }
    let mut order: Vec<usize> = (0..drafts.len()).collect();
    for m in 0..num_minerals {
        if uses[m as usize] > 0 {
            continue;
        }
        order.sort_by_key(|&k| (tiers[num_minerals as usize + k], k));
        // Pass 0 replaces a mineral used elsewhere, pass 1 a material.
        let pick = (0..2).find_map(|pass| {
            order.iter().find_map(|&k| {
                let inputs = &drafts[k].inputs;
                if inputs.contains(&m) {
                    return None;
                }
                inputs.iter().enumerate().find_map(|(j, &x)| {
                    let ok = if pass == 0 {
                        x < num_minerals && uses[x as usize] >= 2
                    } else {
                        x >= num_minerals
                    };
                    if !ok {
                        return None;
                    }
                    let mut next = inputs.clone();
                    next[j] = m;
                    next.sort_unstable();
                    (!used.contains(&next)).then_some((k, x, next))
                })
            })
        });
        let Some((k, replaced, next)) = pick else {
            continue;
        };
        used.remove(&drafts[k].inputs);
        used.insert(next.clone());
        drafts[k].inputs = next;
        uses[m as usize] += 1;
        if replaced < num_minerals {
            uses[replaced as usize] -= 1;
        }
        for (k, d) in drafts.iter().enumerate() {
            tiers[num_minerals as usize + k] = 1 + d
                .inputs
                .iter()
                .map(|&i| tiers[i as usize])
                .max()
                .unwrap_or(0);
        }
    }
}

/// `(require, forbid, new_genes)` per item id.
fn generate_locks(
    seed: u64,
    cfg: &MaterialsConfig,
    num_minerals: u32,
    drafts: &[Draft],
    tiers: &[u32],
    steps: &[f64],
) -> Vec<(u32, u32, u32)> {
    let mut rng = Rng::new(seed, STREAM_LOCKS);
    let n = num_minerals as usize + drafts.len();
    let mut locks = vec![(0u32, 0u32, 0u32); n];
    // Bits required / forbidden anywhere below an item, so a branch stays climbable by one lineage.
    let mut below_req = vec![0u32; n];
    let mut below_forbid = vec![0u32; n];
    for (k, d) in drafts.iter().enumerate() {
        let id = num_minerals as usize + k;
        let tier = tiers[id];
        let size = (1 + tier).min(cfg.lock_max_bits).min(ENZYME_BITS);
        for &i in &d.inputs {
            let i = i as usize;
            below_req[id] |= below_req[i] | locks[i].0;
            below_forbid[id] |= below_forbid[i] | locks[i].1;
        }
        // Highest-tier input; ties go to more steps, then the larger id.
        let parent = d
            .inputs
            .iter()
            .copied()
            .max_by(|&x, &y| {
                (tiers[x as usize], steps[x as usize], x)
                    .partial_cmp(&(tiers[y as usize], steps[y as usize], y))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0) as usize;
        let parent_req = locks[parent].0;
        let inherit = ((size as f32 * cfg.lock_inherit_share).round() as u32).min(size);
        let mut require = rng.bits(parent_req, inherit);
        let missing = size - require.count_ones();
        let fresh = !require & !parent_req & !below_forbid[id];
        let mut extra = rng.bits(fresh, missing);
        if extra.count_ones() < missing {
            extra |= rng.bits(!require & !extra, missing - extra.count_ones());
        }
        require |= extra;

        let mut forbid = 0;
        if cfg.lock_forbid && tier >= 2 {
            let allowed = !require & !below_req[id];
            let siblings: Vec<u32> = (0..k)
                .filter(|&q| drafts[q].inputs.iter().any(|i| d.inputs.contains(i)))
                .map(|q| locks[num_minerals as usize + q].0 & allowed)
                .filter(|&bits| bits != 0)
                .collect();
            if !siblings.is_empty() {
                let pick = siblings[rng.below(siblings.len() as u32) as usize];
                forbid = rng.bits(pick, 1);
            }
        }
        locks[id] = (require, forbid, (require & !parent_req).count_ones());
    }
    locks
}

const ONSETS: [&str; 24] = [
    "b", "c", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "th", "br", "cr",
    "dr", "gl", "kr", "pl", "st", "vr",
];
const VOWELS: [&str; 6] = ["a", "e", "i", "o", "u", "y"];
const CODAS: [&str; 8] = ["", "", "n", "r", "l", "x", "s", "th"];
const MINERAL_SUFFIXES: [&str; 6] = ["ite", "ine", "ar", "ane", "ose", "ase"];
const MATERIAL_SUFFIXES: [&str; 8] = ["ium", "ide", "on", "ex", "yne", "ate", "um", "al"];

/// Unique syllable names such as "Vexite" or "Orrium"; ids below `num_minerals` get mineral endings.
fn generate_names(seed: u64, num_minerals: usize, n: usize) -> Vec<String> {
    let mut rng = Rng::new(seed, STREAM_NAMES);
    let mut taken = HashSet::new();
    let mut out = Vec::with_capacity(n);
    for id in 0..n {
        let suffixes: &[&str] = if id < num_minerals {
            &MINERAL_SUFFIXES
        } else {
            &MATERIAL_SUFFIXES
        };
        let mut name = String::new();
        for _ in 0..16 {
            let mut stem = String::new();
            for _ in 0..1 + rng.below(2) {
                stem += ONSETS[rng.below(ONSETS.len() as u32) as usize];
                stem += VOWELS[rng.below(VOWELS.len() as u32) as usize];
                stem += CODAS[rng.below(CODAS.len() as u32) as usize];
            }
            let suffix = suffixes[rng.below(suffixes.len() as u32) as usize];
            if stem.ends_with(|c| "aeiouy".contains(c))
                && suffix.starts_with(|c| "aeiouy".contains(c))
            {
                stem.pop();
            }
            name = stem + suffix;
            name[..1].make_ascii_uppercase();
            if !taken.contains(&name) {
                break;
            }
        }
        if taken.contains(&name) {
            name = format!("{name} {id}");
        }
        taken.insert(name.clone());
        out.push(name);
    }
    out
}

fn hex(rgb: [f32; 3]) -> String {
    let c = rgb.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8);
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trees(count: u64) -> impl Iterator<Item = CraftingTree> {
        let cfg = MaterialsConfig::default();
        (0..count).map(move |seed| CraftingTree::generate(seed * 7919 + 1, &cfg))
    }

    #[test]
    fn same_seed_same_tree() {
        let cfg = MaterialsConfig::default();
        let a = CraftingTree::generate(42, &cfg);
        assert_eq!(a, CraftingTree::generate(42, &cfg));
        assert_ne!(a.items, CraftingTree::generate(43, &cfg).items);
        // The world seed stands in for a missing recipe seed.
        let world = SimConfig {
            seed: 42,
            ..SimConfig::default()
        };
        assert_eq!(CraftingTree::for_world(&world), a);
        let mut fixed = world.clone();
        fixed.seed = 7;
        fixed.materials.recipe_seed = Some(42);
        assert_eq!(CraftingTree::for_world(&fixed), a);
    }

    #[test]
    fn arity_follows_probabilities() {
        let mut counts = [0u32; 3];
        for tree in trees(400) {
            for m in tree.materials() {
                counts[m.arity as usize - 2] += 1;
            }
        }
        let total = counts.iter().sum::<u32>() as f64;
        let share = counts.map(|c| c as f64 / total);
        // Lost inputs (no unused set left) move a few recipes to lower arities.
        assert!((share[0] - 0.70).abs() < 0.04, "{share:?}");
        assert!((share[1] - 0.25).abs() < 0.04, "{share:?}");
        assert!((share[2] - 0.05).abs() < 0.02, "{share:?}");
    }

    #[test]
    fn recipes_are_unique_with_distinct_earlier_inputs() {
        for tree in trees(200) {
            assert_eq!(tree.summary.num_materials, 16);
            let mut sets = HashSet::new();
            for m in tree.materials() {
                assert!((2..=4).contains(&m.arity) && m.inputs.len() == m.arity as usize);
                assert!(m.inputs.windows(2).all(|w| w[0] < w[1]), "{:?}", m.inputs);
                assert!(m.inputs.iter().all(|&i| i < m.id));
                assert!(
                    sets.insert(m.inputs.clone()),
                    "duplicate recipe {:?}",
                    m.inputs
                );
                let tier = 1 + m
                    .inputs
                    .iter()
                    .map(|&i| tree.items[i as usize].tier)
                    .max()
                    .unwrap();
                assert_eq!(m.tier, tier);
                assert!(m.tier <= 6);
            }
            let names: HashSet<_> = tree.items.iter().map(|i| &i.name).collect();
            assert_eq!(names.len(), tree.items.len());
        }
    }

    #[test]
    fn max_tier_is_respected() {
        let cfg = MaterialsConfig {
            max_tier: 2,
            num_materials: 40,
            tier_bias: 4.0,
            ..MaterialsConfig::default()
        };
        for seed in 0..50 {
            let tree = CraftingTree::generate(seed, &cfg);
            assert!(tree.items.iter().all(|i| i.tier <= 2));
        }
    }

    #[test]
    fn values_are_scaled_to_a_max() {
        for tree in trees(200) {
            assert!(
                tree.minerals()
                    .iter()
                    .all(|m| m.a == 1.0 && m.a_raw == 1.0 && m.steps == 0.0)
            );
            let best = tree.materials().iter().map(|m| m.a).fold(0.0, f32::max);
            assert_eq!(best, 2.0);
            assert!(tree.items.iter().all(|i| i.a <= 2.0));
            for m in tree.materials() {
                assert!(m.a > 1.0);
                let raw = tree.items_raw(m);
                assert!((m.a_raw / raw - 1.0).abs() < 1e-9);
                assert!((m.steps - m.a_raw.ln() / 1.1f64.ln()).abs() < 1e-6);
            }
            for x in &tree.items {
                for y in &tree.items {
                    if y.a_raw > x.a_raw * (1.0 + 1e-6) {
                        assert!(y.a > x.a, "{} ({}) vs {} ({})", x.a_raw, x.a, y.a_raw, y.a);
                    }
                }
            }
            assert_eq!(
                tree.summary.first_step_bonus,
                effective_a(1.0, tree.summary.s_max, 2.0)
            );
        }
        // Table of plan section 1.2: s_max = 15 puts a tier-1 2-input material at 1.25.
        assert!((effective_a(1.0, 15.0, 2.0) - 1.25).abs() < 1e-6);
        assert!((effective_a(7.0, 15.0, 2.0) - 1.75).abs() < 1e-6);
    }

    #[test]
    fn locks_are_satisfiable_and_sized_by_tier() {
        let mut forbids = 0;
        for tree in trees(200) {
            for m in tree.minerals() {
                assert_eq!((m.require, m.forbid, m.new_genes), (0, 0, 0));
            }
            for m in tree.materials() {
                assert_eq!(
                    m.require.count_ones(),
                    (1 + m.tier).min(6),
                    "tier {}",
                    m.tier
                );
                assert_eq!(m.require & m.forbid, 0);
                assert!(m.can_craft(m.require));
                assert!(m.forbid.count_ones() <= 1);
                if m.tier < 2 {
                    assert_eq!(m.forbid, 0);
                }
                let parent = m
                    .inputs
                    .iter()
                    .map(|&i| &tree.items[i as usize])
                    .max_by(|x, y| {
                        (x.tier, x.steps, x.id)
                            .partial_cmp(&(y.tier, y.steps, y.id))
                            .unwrap()
                    })
                    .unwrap();
                assert_eq!(m.new_genes, (m.require & !parent.require).count_ones());
                if !parent.is_mineral() {
                    let size = m.require.count_ones();
                    let inherited = (m.require & parent.require).count_ones();
                    let want =
                        ((size as f32 * 0.5).round() as u32).min(parent.require.count_ones());
                    assert!(inherited >= want, "{inherited} < {want}");
                }
                forbids += u32::from(m.forbid != 0);
            }
        }
        assert!(forbids > 200, "only {forbids} sibling exclusions");
    }

    #[test]
    fn sibling_branches_exclude_each_other() {
        for tree in trees(200) {
            for m in tree.materials().iter().filter(|m| m.forbid != 0) {
                let sibling = tree.materials().iter().find(|q| {
                    q.id != m.id
                        && q.inputs.iter().any(|i| m.inputs.contains(i))
                        && q.require & m.forbid != 0
                });
                let q =
                    sibling.unwrap_or_else(|| panic!("forbid of {} matches no sibling", m.name));
                // No genome fits both locks.
                let both = m.require | q.require;
                assert!(!(m.can_craft(both) && q.can_craft(both)));
                // The forbidden bit is not needed anywhere below the material.
                let mut stack = m.inputs.clone();
                while let Some(i) = stack.pop() {
                    let item = &tree.items[i as usize];
                    assert_eq!(item.require & m.forbid, 0);
                    stack.extend(&item.inputs);
                }
            }
        }
    }

    #[test]
    fn every_mineral_is_used() {
        for tree in trees(300) {
            assert_eq!(tree.summary.unused_minerals, 0);
            for m in tree.minerals() {
                assert!(
                    tree.materials().iter().any(|x| x.inputs.contains(&m.id)),
                    "{} unused",
                    m.name
                );
            }
        }
        let cfg = MaterialsConfig {
            num_minerals: 15,
            num_materials: 10,
            ..MaterialsConfig::default()
        };
        for seed in 0..100 {
            assert_eq!(
                CraftingTree::generate(seed, &cfg).summary.unused_minerals,
                0
            );
        }
    }

    #[test]
    fn gpu_records_pack_the_tree() {
        let tree = CraftingTree::generate(5, &MaterialsConfig::default());
        let records = tree.gpu_records(0.05);
        assert_eq!(records.len(), tree.items.len());
        for (item, r) in tree.items.iter().zip(&records) {
            let ids: Vec<u32> = (0..4)
                .map(|j| r.inputs >> (8 * j) & 0xFF)
                .filter(|&b| b != NO_INPUT)
                .collect();
            assert_eq!(ids, item.inputs);
            assert_eq!(
                (r.tier_arity & 0xFF, r.tier_arity >> 8),
                (item.tier, item.arity)
            );
            assert_eq!(
                (r.a, r.require, r.forbid),
                (item.a, item.require, item.forbid)
            );
            assert_eq!(r.craft_cost, 0.05 * item.arity as f32);
        }
        assert_eq!(
            bytemuck::cast_slice::<Recipe, u8>(&records).len(),
            32 * records.len()
        );
    }

    #[test]
    fn deposits_stay_put_when_the_count_changes() {
        let mut cfg = MaterialsConfig::default();
        let tree = CraftingTree::generate(9, &cfg);
        let two = tree.deposit_sites(&cfg, 512);
        cfg.deposit_count = 4;
        let four = tree.deposit_sites(&cfg, 512);
        assert!(two.iter().all(|s| four.contains(s)));
        assert!(four.len() > two.len());
        for m in tree.minerals() {
            assert!(two.iter().any(|s| s.mineral == m.id));
        }
        assert!(
            four.iter()
                .all(|s| (0.0..512.0).contains(&s.center[0]) && s.radius > 0.0)
        );
    }

    impl CraftingTree {
        /// Raw value recomputed from the inputs.
        fn items_raw(&self, item: &Item) -> f64 {
            let cfg = MaterialsConfig::default();
            item.inputs.iter().fold(
                decimal(cfg.arity_bonus[item.arity as usize - 2]),
                |acc, &i| acc * self.items[i as usize].a_raw,
            )
        }
    }
}
