// Pass 3: sense (bicubic B-spline value + analytic gradient), metabolise, think (leaky tanh RNN),
// move, emit, and flag deaths/divisions. Reads fields from ping-pong side [1].
//
// Dispatched once per weight shard: `weights` is bound to weights_lo or weights_hi and `shard`
// names the slot range it covers, so all weight loads are branch-free.

// BEGIN COMMON (identical in all simulation shaders; enforced by a unit test in engine.rs)
// Field order mirrors `SimUniforms` in layout.rs.
struct SimUniforms {
    grid_size: u32, med_size: u32, coarse_size: u32, max_cells: u32,
    weights_half_slots: u32, tick: u32, seed_lo: u32, seed_hi: u32,
    target_pop: u32, sensor_frame: u32, num_oases: u32, birth_rotation: u32,
    cell_diameter_texels: f32, dt: f32, diff_fine: f32, diff_med: f32,
    diff_coarse: f32, decay_energy: f32, decay_density: f32, decay_momentum: f32,
    decay_m0: f32, decay_m1: f32, decay_m2: f32, decay_corpse: f32,
    decay_m3: f32, decay_m4: f32, decay_m5: f32, decay_m6: f32,
    decay_m7: f32, oasis_power: f32, oasis_radius: f32, oasis_drift_speed: f32,
    ambient_energy: f32, thermostat_gamma: f32, thermostat_ema_alpha: f32, uptake_max: f32,
    uptake_km: f32, affinity_eta_max: f32, affinity_gain: f32, affinity_bias: f32,
    corpse_toxicity: f32, cost_basal: f32, cost_age_factor: f32, cost_move: f32,
    cost_emit: f32, divide_threshold: f32, divide_cost: f32, lysis_energy_fraction: f32,
    lysis_corpse_amount: f32, max_cell_energy: f32, drag: f32, max_speed: f32,
    motor_strength: f32, chirality_scale: f32, polarity_relax: f32, lenia_dog_weight: f32,
    lenia_strength: f32, lenia_sigma: f32, crowd_max: f32, crowd_repulsion: f32,
    emit_strength: f32, mutations_per_genome: f32, mutation_step_i8: f32, trait_mutation_sigma: f32,
    epigenetic_asym_sigma: f32, lineage_drift_prob: f32, num_scan_blocks: u32, num_super_blocks: u32,
    quorum_km: f32, food_spawn_rate: f32, predation_ratio: f32, predation_efficiency: f32,
    food_energy_tenths: u32, replace_energy: u32, food_oasis_count: u32, food_background_rate: f32,
    adhesion: u32, adhesion_strength: f32, adhesion_base: f32, adhesion_range: f32,
    adhesion_repulsion: f32, adhesion_polarity: f32, cost_adhesion: f32, contact_inhibition: f32,
    food_oases: array<vec4<f32>, 8>,
}

// 64-byte cell slot, mirrors `Cell` in layout.rs.
struct Cell {
    pos: vec2<f32>,
    vel: vec2<f32>,
    polarity: vec2<f32>,
    energy: f32,
    age: f32,
    hidden: vec4<u32>,
    traits: vec2<u32>,
    lineage_id: u32,
    flags_color: u32,
}

const ALIVE_BIT: u32 = 0x01000000u;
const FIXED_SCALE: f32 = 1024.0;
const TAU: f32 = 6.28318530718;

// Counter-based PRNG, bit-identical to `layout::pcg4d`.
fn pcg4d(seed: vec4<u32>) -> vec4<u32> {
    var v = seed * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> vec4<u32>(16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

// Uniform [0, 1) with 24 bits of precision (never rounds up to 1.0).
fn unorm4(r: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(r >> vec4<u32>(8u)) * (1.0 / 16777216.0);
}

// Toroidal wrap of a texel coordinate in [-n, 2n).
fn wrap1(i: i32, n: i32) -> i32 {
    return select(select(i, i - n, i >= n), i + n, i < 0);
}
// END COMMON

// BEGIN CONTACT (identical in contact.wgsl and cell_sense_rnn.wgsl)
// What one cell feels of its neighbours this tick.
struct Contact {
    // Sum of the pair forces, in the units of `motor` and `passive`.
    force: vec2<f32>,
    // Mean direction to the neighbours, shorter than 1 (2 x snorm16): near zero deep inside a
    // tissue, long and pointing inward at its surface.
    toward: u32,
    // Mean adhesion values of the neighbours and mean alignment with their polarity (4 x snorm8).
    neighbours: u32,
    // Crowding in [0, 1): about 0.5 at a surface and 0.67 inside a close packing.
    count: f32,
    // Net grip of all bonds, in (-1, 1).
    bond: f32,
    // How fast `force` grows against a step of this cell, summed over its neighbours.
    stiff: f32,
    // How far the neighbours overlap this cell, in cell diameters, summed: 0 in a relaxed tissue.
    squeeze: f32,
}
// END CONTACT

struct Shard {
    base: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

struct StatsAtomic {
    live_count: u32, free_count: u32, birth_requests: u32, births_accepted: u32,
    deaths_this_tick: atomic<u32>, non_finite_count: atomic<u32>,
    speed_sum_fixed: atomic<u32>, energy_sum_fixed: atomic<u32>,
    pop_ema: f32, oasis_power_eff: f32, ambient_energy_eff: f32, kills_this_tick: u32,
    pellets_eaten: u32,
}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<uniform> shard: Shard;
@group(0) @binding(2) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var fine_a: texture_2d<f32>;
@group(0) @binding(5) var fine_b: texture_2d<f32>;
@group(0) @binding(6) var med: texture_2d<f32>;
@group(0) @binding(7) var coarse: texture_2d<f32>;
@group(0) @binding(8) var<storage, read_write> accum_fine: array<atomic<i32>>;
@group(0) @binding(9) var<storage, read_write> accum_med: array<atomic<i32>>;
@group(0) @binding(10) var<storage, read_write> accum_coarse: array<atomic<i32>>;
@group(0) @binding(11) var<storage, read_write> free_flag: array<u32>;
@group(0) @binding(12) var<storage, read_write> birth_flag: array<u32>;
@group(0) @binding(13) var<storage, read_write> stats: StatsAtomic;
// Activations 8.. of larger networks: hidden_ext[word * max_cells + slot].
@group(0) @binding(14) var<storage, read_write> hidden_ext: array<u32>;
// Written by contact.wgsl earlier in this tick; stale while adhesion is off.
@group(0) @binding(15) var<storage, read> contacts: array<Contact>;
// Adhesion values 0..2 and polarity bias of every cell (4 x snorm8), read by next tick's contacts.
@group(0) @binding(16) var<storage, read_write> adhesion: array<u32>;

// BEGIN MATERIALS
// BEGIN MATBIND (identical in every shader with material code; enforced by a unit test in engine.rs)
// Group 1 exists only in worlds with materials (materials_plan.md 3, 8.5). Mirrors
// `MaterialUniforms` in engine/materials.rs and `Recipe`, `MaterialStats`, `MaterialCounter` in
// crafting.rs.
struct Recipe {
    inputs: u32, a: f32, tier_arity: u32, craft_cost: f32,
    require: u32, forbid: u32, pad0: u32, pad1: u32,
}

struct MatUniforms {
    num_items: u32, num_minerals: u32, auto_policy: u32, share_enabled: u32,
    max_stack: u32, num_deposits: u32, factor_frozen: u32, enzyme_word: u32,
    mineral_spawn_rate: f32, energy_per_unit: f32, a_max: f32, material_offset: f32,
    offset_floor: f32, enzyme_mutation_rate: f32, enzyme_cost: f32, ema_alpha: f32,
    recipes: array<Recipe, 64>,
    // Mineral veins: centre xy (texels), 1 / radius², mineral id.
    deposits: array<vec4<f32>, 128>,
}

struct MatCounter {
    held: atomic<u32>, ground: atomic<u32>, crafted_total: atomic<u32>, crafted_tick: atomic<u32>,
    first_tick: atomic<u32>, capable: atomic<u32>, pad0: u32, pad1: u32,
}

// Energies at FIXED_SCALE per tick; bonus_ema, supply_ema and supply_factor carry over.
struct MatStats {
    crafts_this_tick: atomic<u32>, material_energy_fixed: atomic<u32>,
    units_burned_fixed: atomic<u32>, supply_injected_fixed: atomic<u32>,
    bonus_ema: f32, supply_ema: f32, supply_factor: f32, items_picked: atomic<u32>,
    items_dropped: atomic<u32>, items_given: atomic<u32>, items_given_kin: atomic<u32>,
    ledger_field_injected: atomic<u32>,
    ledger_pellets_spawned: atomic<u32>, ledger_uptake: atomic<u32>, ledger_meals: atomic<u32>,
    ledger_predation: atomic<u32>,
    ledger_cost_basal: atomic<u32>, ledger_cost_enzyme: atomic<u32>, ledger_cost_motor: atomic<u32>,
    ledger_cost_emit: atomic<u32>,
    ledger_cost_adhesion: atomic<u32>, ledger_cost_divide: atomic<u32>,
    ledger_cost_craft: atomic<u32>, ledger_lysis: atomic<u32>,
    ledger_field_decay: atomic<u32>, ledger_pellet_decay: atomic<u32>, pad0: u32, pad1: u32,
    items_spawned: atomic<u32>, units_lost_fixed: atomic<u32>, ledger_uptake_debit: atomic<u32>,
    ledger_cost_toxic: atomic<u32>,
    ledger_death: atomic<i32>, ledger_clamp: atomic<u32>, full_supply_ema: f32, pad2: u32,
    counters: array<MatCounter, 64>,
}

@group(1) @binding(0) var<uniform> mu: MatUniforms;
// Four inventory slots per cell: id (bits 0..5) | amount << 8 (Q12.12 units); id 63 = empty.
@group(1) @binding(1) var<storage, read_write> cell_items: array<vec4<u32>>;
// Items on the ground, one per texel: id (6 b) | amount << 6 (10 b, 1/16 units) | offset << 16.
@group(1) @binding(2) var<storage, read_write> ground: array<u32>;
@group(1) @binding(3) var<storage, read_write> mstats: MatStats;
// Per tick, cleared before it: SCRATCH_WORDS per cell, then two words per texel (claim, offset).
@group(1) @binding(4) var<storage, read_write> scratch: array<atomic<u32>>;
@group(1) @binding(5) var items_med_raw_out: texture_storage_2d<rgba32float, write>;
@group(1) @binding(6) var items_med_raw: texture_2d<f32>;
@group(1) @binding(7) var items_med_out: texture_storage_2d<rgba32float, write>;
@group(1) @binding(8) var items_med: texture_2d<f32>;
@group(1) @binding(9) var<storage, read_write> material_outputs: array<u32>;

const EMPTY_ITEM: u32 = 63u;
// One unit in a slot (Q12.12) and on the ground (1/16).
const SLOT_UNIT: u32 = 4096u;
const GROUND_UNIT: u32 = 16u;
const GROUND_STEP: u32 = 256u;  // SLOT_UNIT / GROUND_UNIT
const GROUND_MAX: u32 = 1023u;
// Energies of one cell or texel are rounded to these steps and summed per workgroup, so the
// ledger loses at most half a FIXED_SCALE step per workgroup and word.
const LEDGER_STEPS: f32 = 65536.0;
const LEDGER_PER_FIXED: u32 = 64u;

// Scratch words of a cell.
const SCRATCH_WORDS: u32 = 9u;
const S_DECISION: u32 = 0u;  // see `Decision`
const S_WANTS_LO: u32 = 1u;  // item ids 0..31 the cell takes
const S_WANTS_HI: u32 = 2u;  // item ids 32..63
const S_TARGET: u32 = 3u;    // recipient slot + 1, or DROP
const S_GIFT_KEY: u32 = 4u;  // largest giver key offering to this cell
const S_GIFT_FROM: u32 = 5u; // giver slot + 1 among those with that key
const S_PICKUP: u32 = 6u;    // ground texel + 1 this cell takes from
const S_MEAL: u32 = 7u;      // pellet and prey energy credited this tick (FIXED_SCALE)
const S_ACCEPTING_NEIGHBOUR: u32 = 8u;
const DROP: u32 = 0xFFFFFFFFu;

fn slot_id(w: u32) -> u32 { return w & 63u; }
fn slot_amount(w: u32) -> u32 { return w >> 8u; }
fn pack_slot(id: u32, amount: u32) -> u32 { return select(EMPTY_ITEM, id | (amount << 8u), amount != 0u); }

fn ground_id(w: u32) -> u32 { return w & 63u; }
fn ground_amount(w: u32) -> u32 { return (w >> 6u) & GROUND_MAX; }
fn ground_offset(w: u32) -> vec2<f32> { return unpack4x8snorm(w).zw * (127.0 / 256.0); }
fn pack_ground(id: u32, amount: u32, offset: vec2<f32>) -> u32 {
    if (amount == 0u) { return 0u; }
    let o = pack4x8snorm(vec4<f32>(0.0, 0.0, offset * (256.0 / 127.0))) & 0xFFFF0000u;
    return id | (amount << 6u) | o;
}

fn cell_word(slot: u32, word: u32) -> u32 { return slot * SCRATCH_WORDS + word; }
fn claim_word(texel: u32) -> u32 { return u.max_cells * SCRATCH_WORDS + 2u * texel; }

// What a cell does with its items this tick: exchange (> 0.25 accept, < -0.25 offer `slot`),
// craft and burn (> 0), as 4 x snorm8, then the slot to offer and the slot to burn (2 bits each).
struct Decision {
    exchange: f32,
    craft: f32,
    burn: f32,
    slot: u32,
    burn_slot: u32,
}

fn pack_decision(d: Decision) -> u32 {
    return (pack4x8snorm(vec4<f32>(d.exchange, d.craft, d.burn, 0.0)) & 0x00FFFFFFu)
        | (d.slot << 24u) | (d.burn_slot << 26u);
}

fn unpack_decision(w: u32) -> Decision {
    let v = unpack4x8snorm(w);
    return Decision(v.x, v.y, v.z, (w >> 24u) & 3u, (w >> 26u) & 3u);
}

fn decision_of(slot: u32) -> Decision {
    return unpack_decision(atomicLoad(&scratch[cell_word(slot, S_DECISION)]));
}

fn can_craft(enzymes: u32, r: Recipe) -> bool {
    return (enzymes & r.require) == r.require && (enzymes & r.forbid) == 0u;
}
// END MATBIND

fn craftable(held: vec4<u32>, enzymes: u32) -> bool {
    for (var m = mu.num_items; m > mu.num_minerals; m--) {
        let r = mu.recipes[m - 1u];
        if (!can_craft(enzymes, r)) { continue; }
        var complete = true;
        for (var k = 0u; k < 4u; k++) {
            let input = extractBits(r.inputs, 8u * k, 8u);
            if (input == 0xFFu) { break; }
            var found = false;
            for (var s = 0u; s < 4u; s++) {
                if (slot_id(held[s]) == input && slot_amount(held[s]) >= SLOT_UNIT) {
                    found = true;
                    break;
                }
            }
            if (!found) { complete = false; break; }
        }
        if (complete) { return true; }
    }
    return false;
}

// Ledger words this pass sums per workgroup (see `flush_ledger`).
const L_UPTAKE: u32 = 0u;
const L_BASAL: u32 = 1u;
const L_ENZYME: u32 = 2u;
const L_MOTOR: u32 = 3u;
const L_EMIT: u32 = 4u;
const L_ADHESION: u32 = 5u;
const L_CRAFT: u32 = 6u;
const L_BONUS: u32 = 7u;
const L_TOXIC: u32 = 8u;
const L_CLAMP: u32 = 9u;
const L_BURNED: u32 = 10u;  // units, at SLOT_UNIT
const LEDGER_WORDS: u32 = 11u;
var<workgroup> wg_ledger: array<atomic<u32>, 11>;
var<workgroup> wg_death: atomic<i32>;

fn ledger(k: u32, energy: f32) {
    let q = u32(round(max(energy, 0.0) * LEDGER_STEPS));
    if (q != 0u) { atomicAdd(&wg_ledger[k], q); }
}

fn flush_ledger(k: u32) {
    let raw = atomicLoad(&wg_ledger[k]);
    if (raw == 0u) { return; }
    let v = (raw + LEDGER_PER_FIXED / 2u) / LEDGER_PER_FIXED;
    switch k {
        case 0u: { atomicAdd(&mstats.ledger_uptake, v); }
        case 1u: { atomicAdd(&mstats.ledger_cost_basal, v); }
        case 2u: { atomicAdd(&mstats.ledger_cost_enzyme, v); }
        case 3u: { atomicAdd(&mstats.ledger_cost_motor, v); }
        case 4u: { atomicAdd(&mstats.ledger_cost_emit, v); }
        case 5u: { atomicAdd(&mstats.ledger_cost_adhesion, v); }
        case 6u: { atomicAdd(&mstats.ledger_cost_craft, v); }
        case 7u: { atomicAdd(&mstats.material_energy_fixed, v); }
        case 8u: { atomicAdd(&mstats.ledger_cost_toxic, v); }
        case 9u: { atomicAdd(&mstats.ledger_clamp, v); }
        default: { atomicAdd(&mstats.units_burned_fixed, raw); }
    }
}

struct Work {
    bonus: f32,
    cost: f32,
}

// Crafting and burning (materials_plan.md 3.5) on the cell's own inventory, as its decision of
// this tick says. `intake` is the food it took in this tick (uptake gain and meals).
fn craft_and_burn(slot: u32, enzymes: u32, intake: f32, energy: f32) -> Work {
    var work = Work(0.0, 0.0);
    let d = decision_of(slot);
    var held = cell_items[slot];
    var filled = 0u;
    for (var k = 0u; k < 4u; k++) { filled += u32(slot_id(held[k]) != EMPTY_ITEM); }
    if (d.craft > 0.0 && filled >= 2u) {
        // Deepest first; inputs always have smaller ids than what is made from them.
        for (var m = mu.num_items; m > mu.num_minerals; m--) {
            let out = m - 1u;
            let r = mu.recipes[out];
            if (!can_craft(enzymes, r) || energy <= r.craft_cost) { continue; }
            var after = held;
            var complete = true;
            for (var k = 0u; k < 4u; k++) {
                let input = extractBits(r.inputs, 8u * k, 8u);
                if (input == 0xFFu) { break; }
                var found = false;
                for (var s = 0u; s < 4u; s++) {
                    if (slot_id(after[s]) == input && slot_amount(after[s]) >= SLOT_UNIT) {
                        after[s] = pack_slot(input, slot_amount(after[s]) - SLOT_UNIT);
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    complete = false;
                    break;
                }
            }
            if (!complete) { continue; }
            // The product goes onto a stack of its own kind with room, else into a free slot.
            var place = 4u;
            for (var s = 0u; s < 4u; s++) {
                if (slot_id(after[s]) == out && slot_amount(after[s]) + SLOT_UNIT <= mu.max_stack) {
                    place = s;
                    break;
                }
            }
            for (var s = 0u; s < 4u && place == 4u; s++) {
                if (slot_id(after[s]) == EMPTY_ITEM) { place = s; }
            }
            if (place == 4u) { continue; }
            after[place] = pack_slot(out, slot_amount(after[place]) + SLOT_UNIT);
            held = after;
            work.cost = r.craft_cost;
            atomicAdd(&mstats.crafts_this_tick, 1u);
            atomicAdd(&mstats.counters[out].crafted_total, 1u);
            atomicAdd(&mstats.counters[out].crafted_tick, 1u);
            atomicMin(&mstats.counters[out].first_tick, u.tick);
            break;
        }
    }
    if (d.burn > 0.0) {
        var s = d.burn_slot;
        if (mu.auto_policy != 0u) {
            // The most valuable material held after crafting.
            var best = 1.0;
            for (var k = 0u; k < 4u; k++) {
                let id = slot_id(held[k]);
                if (id != EMPTY_ITEM && mu.recipes[id].a > best) {
                    best = mu.recipes[id].a;
                    s = k;
                }
            }
        }
        let w = held[s];
        let id = slot_id(w);
        if (id != EMPTY_ITEM) {
            // Minerals have a = 1 and give nothing.
            let a = min(mu.recipes[id].a, mu.a_max);
            let limit = u32(floor(clamp(intake / mu.energy_per_unit, 0.0, 1024.0) * f32(SLOT_UNIT)));
            let used = min(slot_amount(w), limit);
            if (a > 1.0 && used > 0u) {
                work.bonus = f32(used) / f32(SLOT_UNIT) * mu.energy_per_unit * (a - 1.0);
                held[s] = pack_slot(id, slot_amount(w) - used);
                atomicAdd(&wg_ledger[L_BURNED], used);
            }
        }
    }
    cell_items[slot] = held;
    return work;
}
// END MATERIALS

const PLANE_FINE_DEMAND: u32 = 0u;
const PLANE_FINE_M0: u32 = 4u;
const PLANE_FINE_E_LYSIS: u32 = 7u;
const PLANE_FINE_D_CORPSE: u32 = 8u;
const PLANE_MED_M3: u32 = 1u;
const PLANE_COARSE_M6: u32 = 0u;

const EPS: f32 = 1e-5;
const ENERGY_STAT_SCALE: f32 = 256.0;

// Characteristic gradient lengths (fine texels) per grid tier. Gradients are sensed relative to
// the local concentration (Weber-Fechner), and wide fields have proportionally shallow slopes;
// without this a cell could never climb M6/M7 plumes.
const LEN_FINE: f32 = 3.0;
const LEN_MED: f32 = 10.0;
const LEN_COARSE: f32 = 40.0;
const WEBER_EPS: f32 = 0.2;
// Fraction of the way the shown adhesion values move towards the network's outputs per tick.
const ADHESION_RATE: f32 = 0.1;

// Per-workgroup telemetry sums: one storage atomic per 64 cells instead of one per cell.
var<workgroup> wg_speed: atomic<u32>;
var<workgroup> wg_energy: atomic<u32>;

// BEGIN BILINEAR (identical in cell_uptake_demand.wgsl and cell_sense_rnn.wgsl)
// Both passes must derive exactly the same footprint and uptake request, otherwise a cell would
// be credited for energy it never registered as demand.

// Per-contribution clamp: an i32 texel needs > 32k saturated contributions before it can overflow.
const DEPOSIT_CLAMP: f32 = 64.0;
const DEPOSIT_EPS: f32 = 1e-5;

struct Footprint {
    idx: vec4<u32>,
    w: vec4<f32>,
}

// 2x2 texel footprint of `p` (in texel units of an n*n grid, texel centres at +0.5).
fn footprint(p: vec2<f32>, n: i32) -> Footprint {
    let q = p - 0.5;
    let b = floor(q);
    let f = q - b;
    let i = vec2<i32>(b);
    let x0 = u32(wrap1(i.x, n));
    let x1 = u32(wrap1(i.x + 1, n));
    let y0 = u32(wrap1(i.y, n)) * u32(n);
    let y1 = u32(wrap1(i.y + 1, n)) * u32(n);
    var r: Footprint;
    r.idx = vec4<u32>(y0 + x0, y0 + x1, y1 + x0, y1 + x1);
    r.w = vec4<f32>(
        (1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y),
        (1.0 - f.x) * f.y,
        f.x * f.y,
    );
    return r;
}

fn to_fixed(v: vec4<f32>) -> vec4<i32> {
    return vec4<i32>(round(clamp(v, vec4<f32>(-DEPOSIT_CLAMP), vec4<f32>(DEPOSIT_CLAMP)) * FIXED_SCALE));
}

// Nutrient E at the four footprint texels.
fn footprint_energy(fp: Footprint) -> vec4<f32> {
    let n = u.grid_size;
    return vec4<f32>(
        textureLoad(fine_a, vec2<u32>(fp.idx.x % n, fp.idx.x / n), 0).x,
        textureLoad(fine_a, vec2<u32>(fp.idx.y % n, fp.idx.y / n), 0).x,
        textureLoad(fine_a, vec2<u32>(fp.idx.z % n, fp.idx.z / n), 0).x,
        textureLoad(fine_a, vec2<u32>(fp.idx.w % n, fp.idx.w / n), 0).x,
    );
}

// Fixed-point uptake demand registered at each footprint texel (Michaelis-Menten request).
fn uptake_demand(fp: Footprint, e_texels: vec4<f32>) -> vec4<i32> {
    let e = max(dot(fp.w, e_texels), 0.0);
    let u_req = u.uptake_max * e / (e + max(u.uptake_km, 1e-6)) * u.dt;
    return to_fixed(fp.w * max(u_req, 0.0));
}
// END BILINEAR

fn add_fine(plane: u32, idx: vec4<u32>, q: vec4<i32>) {
    let o = plane * u.grid_size * u.grid_size;
    if (q.x != 0) { atomicAdd(&accum_fine[o + idx.x], q.x); }
    if (q.y != 0) { atomicAdd(&accum_fine[o + idx.y], q.y); }
    if (q.z != 0) { atomicAdd(&accum_fine[o + idx.z], q.z); }
    if (q.w != 0) { atomicAdd(&accum_fine[o + idx.w], q.w); }
}

fn add_med(plane: u32, idx: vec4<u32>, q: vec4<i32>) {
    let o = plane * u.med_size * u.med_size;
    if (q.x != 0) { atomicAdd(&accum_med[o + idx.x], q.x); }
    if (q.y != 0) { atomicAdd(&accum_med[o + idx.y], q.y); }
    if (q.z != 0) { atomicAdd(&accum_med[o + idx.z], q.z); }
    if (q.w != 0) { atomicAdd(&accum_med[o + idx.w], q.w); }
}

fn add_coarse(plane: u32, idx: vec4<u32>, q: vec4<i32>) {
    let o = plane * u.coarse_size * u.coarse_size;
    if (q.x != 0) { atomicAdd(&accum_coarse[o + idx.x], q.x); }
    if (q.y != 0) { atomicAdd(&accum_coarse[o + idx.y], q.y); }
    if (q.z != 0) { atomicAdd(&accum_coarse[o + idx.z], q.z); }
    if (q.w != 0) { atomicAdd(&accum_coarse[o + idx.w], q.w); }
}

// ---------------------------------------------------------------------------------------------
// Bicubic B-spline sampling with exact analytic gradient
// ---------------------------------------------------------------------------------------------

struct Cubic {
    v: vec4<f32>,
    dx: vec4<f32>,
    dy: vec4<f32>,
}

struct CubicRow {
    v: vec4<f32>,
    dx: vec4<f32>,
}

fn bspline(f: f32) -> vec4<f32> {
    let g = 1.0 - f;
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4<f32>(g * g * g, 3.0 * f3 - 6.0 * f2 + 4.0, -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0, f3) / 6.0;
}

fn bspline_d(f: f32) -> vec4<f32> {
    let g = 1.0 - f;
    let f2 = f * f;
    return vec4<f32>(-g * g, 3.0 * f2 - 4.0 * f, -3.0 * f2 + 2.0 * f + 1.0, f2) * 0.5;
}

fn cubic_row(t: texture_2d<f32>, x: vec4<i32>, y: i32, w: vec4<f32>, d: vec4<f32>) -> CubicRow {
    let a = textureLoad(t, vec2<i32>(x.x, y), 0);
    let b = textureLoad(t, vec2<i32>(x.y, y), 0);
    let c = textureLoad(t, vec2<i32>(x.z, y), 0);
    let e = textureLoad(t, vec2<i32>(x.w, y), 0);
    return CubicRow(
        a * w.x + b * w.y + c * w.z + e * w.w,
        a * d.x + b * d.y + c * d.z + e * d.w,
    );
}

// Samples an n*n grid at `pos * scale`; derivatives are returned per *fine* texel (chain rule).
fn bicubic(t: texture_2d<f32>, pos: vec2<f32>, scale: f32, n: i32) -> Cubic {
    let q = pos * scale - 0.5;
    let b = floor(q);
    let f = q - b;
    let i = vec2<i32>(b);
    let x = vec4<i32>(wrap1(i.x - 1, n), wrap1(i.x, n), wrap1(i.x + 1, n), wrap1(i.x + 2, n));
    let wx = bspline(f.x);
    let wy = bspline(f.y);
    let dx = bspline_d(f.x);
    let dy = bspline_d(f.y);
    let r0 = cubic_row(t, x, wrap1(i.y - 1, n), wx, dx);
    let r1 = cubic_row(t, x, wrap1(i.y, n), wx, dx);
    let r2 = cubic_row(t, x, wrap1(i.y + 1, n), wx, dx);
    let r3 = cubic_row(t, x, wrap1(i.y + 2, n), wx, dx);
    var c: Cubic;
    c.v = r0.v * wy.x + r1.v * wy.y + r2.v * wy.z + r3.v * wy.w;
    c.dx = (r0.dx * wy.x + r1.dx * wy.y + r2.dx * wy.z + r3.dx * wy.w) * scale;
    c.dy = (r0.v * dy.x + r1.v * dy.y + r2.v * dy.z + r3.v * dy.w) * scale;
    return c;
}

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------

// Bit test: backends may assume NaN/Inf never occur and fold float comparisons away.
fn non_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn non_finite2(v: vec2<f32>) -> bool {
    return non_finite(v.x) || non_finite(v.y);
}

fn non_finite4(v: vec4<f32>) -> bool {
    return non_finite2(v.xy) || non_finite2(v.zw);
}

fn softsign2(v: vec2<f32>) -> vec2<f32> {
    return v / (1.0 + length(v));
}

fn softsign4(v: vec4<f32>) -> vec4<f32> {
    return v / (1.0 + abs(v));
}

// Relative gradient in (-1, 1): L * grad(c) / |c|, smoothly saturated.
fn weber(grad: vec2<f32>, c: f32, len: f32) -> vec2<f32> {
    return softsign2(grad * (len / (WEBER_EPS + abs(c))));
}

// (|g|, p.g) by default, raw (d/dx, d/dy) in the Cartesian frame.
fn grad_feature(g: vec2<f32>, p: vec2<f32>) -> vec2<f32> {
    if (u.sensor_frame == 0u) {
        return vec2<f32>(length(g), dot(p, g));
    }
    return g;
}

fn hue_to_rgb(h: f32) -> vec3<f32> {
    let k = fract(vec3<f32>(h) + vec3<f32>(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0;
    return clamp(abs(k) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn pack_color(rgb: vec3<f32>) -> u32 {
    let q = vec3<u32>(round(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
    return q.x | (q.y << 8u) | (q.z << 16u);
}

// ---------------------------------------------------------------------------------------------
// RNN (24 + 8 inputs -> leaky tanh -> 16 + 4 outputs)
// ---------------------------------------------------------------------------------------------

// `g` and `h` are the contact senses; they stay zero while adhesion is off.
struct Inputs {
    a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>, f: vec4<f32>,
    g: vec4<f32>, h: vec4<f32>,
    // BEGIN MATERIALS
    i: vec4<f32>, j: vec4<f32>,
    // END MATERIALS
}

// BEGIN RNN
// Generated by rnn.rs for the configured network and replaced when the shader is compiled; the
// copy in this file is the default network. Edit the generator, not this block.
// 24 + 8 inputs -> 8 leaky tanh (fan-in 8) -> 16 + 4 outputs, 129 words per genome.
const W_IN: u32 = 0u;
const W_REC: u32 = 48u;
const B_H: u32 = 64u;
const B_LEAK: u32 = 66u;
const W_OUT: u32 = 68u;
const B_OUT: u32 = 100u;
const X_IN: u32 = 104u;
const X_OUT: u32 = 120u;
const X_B: u32 = 128u;
const GAIN_REC: f32 = 1.0;
const GAIN_OUT: f32 = 1.0;

// Four weights; one word of all genomes is contiguous, so neighbouring threads share
// cache lines.
fn w4(word: u32, local: u32) -> vec4<f32> {
    return unpack4x8snorm(weights[word * shard.count + local]) * 4.0;
}

struct Hidden {
    v0: vec4<f32>,
    v1: vec4<f32>,
}

fn load_hidden(packed: vec4<u32>, slot: u32) -> Hidden {
    return Hidden(
        vec4<f32>(unpack2x16snorm(packed.x), unpack2x16snorm(packed.y)),
        vec4<f32>(unpack2x16snorm(packed.z), unpack2x16snorm(packed.w)),
    );
}

// Writes the activations that do not fit into `Cell` and returns those that do.
fn store_hidden(h: Hidden, slot: u32) -> vec4<u32> {
    return vec4<u32>(
        pack2x16snorm(h.v0.xy), pack2x16snorm(h.v0.zw), pack2x16snorm(h.v1.xy), pack2x16snorm(h.v1.zw),
    );
}

fn non_finite_hidden(h: Hidden) -> bool {
    return non_finite4(h.v0)
        || non_finite4(h.v1);
}

// Input drive of neuron `n`; `r*` are the groups it listens to.
fn hidden_drive(n: u32, local: u32, x: Inputs, r0: vec4<f32>, r1: vec4<f32>) -> f32 {
    let i = W_IN + n * 6u;
    let r = W_REC + n * 2u;
    let c = X_IN + n * 2u;
    return dot(w4(i, local), x.a)
        + dot(w4(i + 1u, local), x.b)
        + dot(w4(i + 2u, local), x.c)
        + dot(w4(i + 3u, local), x.d)
        + dot(w4(i + 4u, local), x.e)
        + dot(w4(i + 5u, local), x.f)
        + dot(w4(r, local), r0)
        + dot(w4(r + 1u, local), r1)
        + dot(w4(c, local), x.g)
        + dot(w4(c + 1u, local), x.h);
}

fn output(o: u32, local: u32, h0: vec4<f32>, h1: vec4<f32>) -> f32 {
    let i = W_OUT + o * 2u;
    return dot(w4(i, local), h0)
        + dot(w4(i + 1u, local), h1);
}

fn adhesion_output(o: u32, local: u32, h0: vec4<f32>, h1: vec4<f32>) -> f32 {
    let i = X_OUT + o * 2u;
    return dot(w4(i, local), h0)
        + dot(w4(i + 1u, local), h1);
}

struct Thought {
    h: Hidden,
    activity: f32,  // mean |dh|
    y0: vec4<f32>,  // thrust, chemotaxis E, U, M0
    y1: vec4<f32>,  // chemotaxis M3, M6, chirality, emit M0
    y2: vec4<f32>,  // emit M1..M4
    y3: vec4<f32>,  // emit M5..M7, division drive
    y4: vec4<f32>,  // adhesion values 0..2, polarity bias
}

fn think(x: Inputs, h: Hidden, local: u32) -> Thought {
    let r0 = h.v0 * GAIN_REC;
    let r1 = h.v1 * GAIN_REC;
    let z0 = act(w4(B_H, local) + vec4<f32>(
        hidden_drive(0u, local, x, r0, r1),
        hidden_drive(1u, local, x, r0, r1),
        hidden_drive(2u, local, x, r0, r1),
        hidden_drive(3u, local, x, r0, r1),
    ));
    let z1 = act(w4(B_H + 1u, local) + vec4<f32>(
        hidden_drive(4u, local, x, r0, r1),
        hidden_drive(5u, local, x, r0, r1),
        hidden_drive(6u, local, x, r0, r1),
        hidden_drive(7u, local, x, r0, r1),
    ));
    let d0 = (1.0 / (1.0 + exp(-w4(B_LEAK, local)))) * (z0 - h.v0);
    let d1 = (1.0 / (1.0 + exp(-w4(B_LEAK + 1u, local)))) * (z1 - h.v1);
    var t: Thought;
    t.h.v0 = h.v0 + d0;
    t.h.v1 = h.v1 + d1;
    t.activity = (dot(abs(d0), vec4<f32>(1.0))
        + dot(abs(d1), vec4<f32>(1.0))) * 0.125;
    let h0 = t.h.v0 * GAIN_OUT;
    let h1 = t.h.v1 * GAIN_OUT;
    t.y0 = w4(B_OUT, local) + vec4<f32>(
        output(0u, local, h0, h1),
        output(1u, local, h0, h1),
        output(2u, local, h0, h1),
        output(3u, local, h0, h1),
    );
    t.y1 = w4(B_OUT + 1u, local) + vec4<f32>(
        output(4u, local, h0, h1),
        output(5u, local, h0, h1),
        output(6u, local, h0, h1),
        output(7u, local, h0, h1),
    );
    t.y2 = w4(B_OUT + 2u, local) + vec4<f32>(
        output(8u, local, h0, h1),
        output(9u, local, h0, h1),
        output(10u, local, h0, h1),
        output(11u, local, h0, h1),
    );
    t.y3 = w4(B_OUT + 3u, local) + vec4<f32>(
        output(12u, local, h0, h1),
        output(13u, local, h0, h1),
        output(14u, local, h0, h1),
        output(15u, local, h0, h1),
    );
    t.y4 = w4(X_B, local) + vec4<f32>(
        adhesion_output(0u, local, h0, h1),
        adhesion_output(1u, local, h0, h1),
        adhesion_output(2u, local, h0, h1),
        adhesion_output(3u, local, h0, h1),
    );
    return t;
}
// END RNN

// Saturating readout; the clamp keeps tanh well-defined on every driver.
fn act(y: vec4<f32>) -> vec4<f32> {
    return tanh(clamp(y, vec4<f32>(-10.0), vec4<f32>(10.0)));
}

// ---------------------------------------------------------------------------------------------

fn update_cell(slot: u32, local: u32) {
    var cell = cells[slot];
    if ((cell.flags_color & ALIVE_BIT) == 0u) {
        free_flag[slot] = 1u;
        birth_flag[slot] = 0u;
        return;
    }

    let g = f32(u.grid_size);
    let dc = u.cell_diameter_texels;
    let dt = u.dt;

    // --- Sense -------------------------------------------------------------------------------
    let fa = bicubic(fine_a, cell.pos, 1.0, i32(u.grid_size));      // E, D_fine, P_x, P_y
    let fb = bicubic(fine_b, cell.pos, 1.0, i32(u.grid_size));      // M0, M1, M2, D_corpse
    let md = bicubic(med, cell.pos, 0.5, i32(u.med_size));          // D_med, M3, M4, M5
    let co = bicubic(coarse, cell.pos, 0.125, i32(u.coarse_size));  // M6, M7, P_x, P_y

    let e_field = max(fa.v.x, 0.0);
    let grad_e = vec2<f32>(fa.dx.x, fa.dy.x);
    // Dimensionless area packing densities (cells per cell-area) and gradients per cell-diameter.
    // Both d_fine and md.v.x are rebuilt instantaneously in prepare_* (zero lag, zero wake).
    let dc2 = dc * dc;
    let dc3 = dc2 * dc;
    let d_fine = max(fa.v.y, 0.0) * dc2;
    let grad_d = vec2<f32>(fa.dx.y, fa.dy.y) * dc3;
    let d_med = max(md.v.x, 0.0) * dc2;
    let grad_med = vec2<f32>(md.dx.x, md.dy.x) * dc3;
    // Strictly non-negative medium-range neighborhood density U (zero negative moat outside bodies).
    let dog_w = 0.15 * clamp(u.lenia_dog_weight, 0.0, 1.0);
    let u_raw = d_med - dog_w * d_fine;
    let u_dens = max(u_raw, 0.0);
    let grad_u = select(vec2<f32>(0.0), grad_med - dog_w * grad_d, u_raw > 0.0);

    // --- Metabolise --------------------------------------------------------------------------
    // Pro-rata share of every footprint texel's nutrient, floored once per cell so fixed-point
    // rounding can only destroy energy.
    let fp = footprint(cell.pos, i32(u.grid_size));
    let e_texels = footprint_energy(fp);
    let demand = vec4<f32>(uptake_demand(fp, e_texels));
    let area = PLANE_FINE_DEMAND * u.grid_size * u.grid_size;
    let total_demand = vec4<f32>(vec4<i32>(
        atomicLoad(&accum_fine[area + fp.idx.x]), atomicLoad(&accum_fine[area + fp.idx.y]),
        atomicLoad(&accum_fine[area + fp.idx.z]), atomicLoad(&accum_fine[area + fp.idx.w]),
    ));
    let ratio = min(vec4<f32>(1.0), e_texels * FIXED_SCALE / max(total_demand, vec4<f32>(1.0)));
    let credit = floor(dot(ratio, demand)) / FIXED_SCALE;

    let traits = vec4<f32>(unpack2x16snorm(cell.traits.x), unpack2x16snorm(cell.traits.y));
    // Unit-bounded affinity prevents evolution from cheating quorum thresholds by inflating |aff|.
    let aff = traits.xyz / max(length(traits.xyz), 1.0);
    // Quorum-gated morphogen normalization: lone stragglers in void have |m_hat| << 1 and starve.
    let m_mag = length(fb.v.xyz);
    let m_hat = fb.v.xyz / (m_mag + max(u.quorum_km, EPS));
    let chem = dot(aff, m_hat) - u.corpse_toxicity * max(fb.v.w, 0.0);
    let eta_pos = u.affinity_eta_max
        * max(tanh(clamp(u.affinity_gain * (chem - u.affinity_bias), -10.0, 10.0)), 0.0);
    // Toxicity triggers only on actively hostile chemistry below both zero and affinity_bias
    // (enemy morphogens or corpses), never merely in clean void and never overlapping eta_pos.
    let tox_drive = -u.affinity_gain * (chem - min(u.affinity_bias, 0.0));
    let eta_neg = u.affinity_eta_max * max(tanh(clamp(tox_drive, -10.0, 10.0)), 0.0);
    let gain = credit * eta_pos;
    let toxic = credit * eta_neg;
    let basal = u.cost_basal * (1.0 + u.cost_age_factor * cell.age) * dt;
    // BEGIN MATERIALS
    // Every enzyme gene that is on adds `enzyme_cost` to the basal cost.
    let enzymes = weights[ENZYME_WORD * shard.count + local];
    let enzyme_cost = mu.enzyme_cost * f32(countOneBits(enzymes)) * dt;
    let net_rate = (gain - toxic - basal - enzyme_cost) / max(0.25 * u.uptake_max * dt, EPS);
    // ELSE MATERIALS
    let net_rate = (gain - toxic - basal) / max(0.25 * u.uptake_max * dt, EPS);
    // END MATERIALS

    // --- Polarity ----------------------------------------------------------------------------
    var p = cell.polarity;
    let flow = fa.v.zw;
    let flow_len = length(flow);
    if (flow_len > EPS) {
        let q = mix(p, flow / flow_len, clamp(u.polarity_relax * dt, 0.0, 1.0));
        let q_len = length(q);
        if (q_len > EPS) { p = q / q_len; }
    }

    // --- Think -------------------------------------------------------------------------------
    // Saturated relative gradients; the same vectors are sensed and steered along.
    let ge = weber(grad_e, e_field, LEN_FINE);
    let gu = softsign2(grad_u * 6.0);
    let g0 = weber(vec2<f32>(fb.dx.x, fb.dy.x), fb.v.x, LEN_FINE);
    let g3 = weber(vec2<f32>(md.dx.y, md.dy.y), md.v.y, LEN_MED);
    let g6 = weber(vec2<f32>(co.dx.x, co.dy.x), co.v.x, LEN_COARSE);

    let m_fine = softsign4(fb.v);
    let m_med = softsign4(md.v);
    let m_coarse = softsign4(co.v);
    let f_e = grad_feature(ge, p);
    let f_u = grad_feature(gu, p);
    let f_0 = grad_feature(g0, p);
    let f_3 = grad_feature(g3, p);
    let f_6 = grad_feature(g6, p);

    let speed_max = max(u.max_speed * dc, EPS);
    // What the contact pass found around this cell; nothing while adhesion is off.
    var touch: Contact;
    if (u.adhesion != 0u) { touch = contacts[slot]; }

    // Input order: E, U, M0..M7 | gradient pairs for E, U, M0, M3, M6 | four intrinsics |
    // crowding, grip, direction to the neighbours | their adhesion values, polarity alignment.
    var x: Inputs;
    x.a = vec4<f32>(e_field / (e_field + max(u.uptake_km, EPS)), tanh(clamp(u_dens, -10.0, 10.0)), m_fine.x, m_fine.y);
    x.b = vec4<f32>(m_fine.z, m_med.y, m_med.z, m_med.w);
    x.c = vec4<f32>(m_coarse.x, m_coarse.y, f_e);
    x.d = vec4<f32>(f_u, f_0);
    x.e = vec4<f32>(f_3, f_6);
    x.f = vec4<f32>(
        min(cell.energy / max(u.divide_threshold, EPS), 2.0),
        cell.age / (cell.age + 500.0),
        length(cell.vel) / speed_max,
        tanh(clamp(net_rate, -10.0, 10.0)),
    );
    if (u.adhesion != 0u) {
        x.g = vec4<f32>(touch.count, touch.bond, grad_feature(unpack2x16snorm(touch.toward), p));
        x.h = unpack4x8snorm(touch.neighbours);
    }
    // BEGIN MATERIALS
    let item_sample = bicubic(items_med, cell.pos, 0.5, i32(u.med_size));
    let item_value_gradient = weber(
        vec2<f32>(item_sample.dx.z, item_sample.dy.z), item_sample.v.z, LEN_MED
    );
    let item_value_features = grad_feature(item_value_gradient, p);
    let held = cell_items[slot];
    var filled_slots = 0u;
    var best_a = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let id = slot_id(held[k]);
        if (id != EMPTY_ITEM) {
            filled_slots++;
            best_a = max(best_a, mu.recipes[id].a);
        }
    }
    let normalised_best_a = clamp((best_a - 1.0) / max(mu.a_max - 1.0, EPS), 0.0, 1.0);
    let accepting_neighbour = select(
        0.0, 1.0, atomicLoad(&scratch[cell_word(slot, S_ACCEPTING_NEIGHBOUR)]) != 0u
    );
    x.i = vec4<f32>(
        tanh(clamp(item_sample.v.x, 0.0, 10.0)),
        item_value_features.x,
        item_value_features.y,
        tanh(clamp(item_sample.v.y, 0.0, 10.0)),
    );
    x.j = vec4<f32>(
        normalised_best_a,
        f32(filled_slots) * 0.25,
        select(0.0, 1.0, craftable(held, enzymes)),
        accepting_neighbour,
    );
    // END MATERIALS

    let thought = think(x, load_hidden(cell.hidden, slot), local);
    var h = thought.h;
    let activity = thought.activity;
    let y0 = thought.y0;
    let y1 = thought.y1;
    let y2 = thought.y2;
    let y3 = thought.y3;
    let a0 = act(y0);
    let a1 = act(y1);
    // BEGIN MATERIALS
    let material_action = act(thought.y5);
    let selected_slot = min(u32(floor((material_action.w + 1.0) * 2.0)), 3u);
    let material_decision = Decision(
        material_action.x, material_action.y, material_action.z, selected_slot, selected_slot
    );
    material_outputs[slot] = pack_decision(material_decision);
    // END MATERIALS
    // Adhesion values 0..2 and polarity bias, for the cells that touch this one next tick. What a
    // cell shows follows what its network asks for slowly, like proteins on a membrane: a tissue
    // keeps its identity through a flicker of the network, and bonds do not snap on and off.
    var stick = mix(unpack4x8snorm(adhesion[slot]), act(thought.y4), ADHESION_RATE);

    // --- Move --------------------------------------------------------------------------------
    // Balance self-propulsion (0.45 * p) with chemotaxis gradients so cells do not collapse into
    // runaway Vicsek streaming bands.
    let motor = u.motor_strength * (
        0.45 * a0.x * p + a0.y * ge + a0.z * gu + a0.w * g0 + a1.x * g3 + a1.y * g6
        // BEGIN MATERIALS
        + a1.y * item_value_gradient
        // END MATERIALS
        + u.chirality_scale * a1.z * vec2<f32>(-p.y, p.x)
    );

    // What moves a cell besides its own motor. With adhesion on it is the cells it touches: the
    // contact pass keeps cells apart and holds them together, and the density field moves nothing.
    var passive = touch.force;
    if (u.adhesion == 0u) {
        // Non-negative Particle-Lenia cohesion + differential adhesion sorting:
        // mu in [0.15, 1.00] is strictly positive (low mu -> outer membrane shell, high mu -> core).
        let mu = 0.15 + 0.85 * (0.5 * traits.w + 0.5);
        let sigma = max(u.lenia_sigma, 0.08);
        let du = (u_dens - mu) / sigma;
        let dG = -(du / sigma) * exp(-0.5 * du * du);
        passive = u.lenia_strength * dG * grad_u;

        // Instantaneous zero-lag elastic steric repulsion: gentle hexagonal spacing above 0.70*crowd_max
        // plus an incompressible wall above crowd_max prevents pie-slice pinching, 1D collapse, and waves.
        let soft_excess = max(d_fine - 0.70 * u.crowd_max, 0.0);
        let hard_excess = max(d_fine - u.crowd_max, 0.0);
        if (soft_excess > 0.0) {
            let repulse = u.crowd_repulsion * (0.40 * min(soft_excess, 2.0) + min(hard_excess, 6.0));
            passive -= repulse * softsign2(grad_d * 3.0);
        }
    }

    var vel = cell.vel * clamp(1.0 - u.drag * dt, 0.0, 1.0) + (motor + passive) * dc * dt;
    if (u.adhesion != 0u) {
        // One tick is a long time for a stiff contact, and a cell sits between several: taken at
        // face value their forces would overshoot, and a packed tissue would ring. This is the
        // implicit step for this cell alone, stable for any stiffness. It leaves the balance of
        // motor and contact forces as it is and slows a cell that is held: free cells are fast,
        // cells in a tissue are not.
        vel /= 1.0 + touch.stiff * dt * dt;
    }
    let speed0 = length(vel);
    if (speed0 > speed_max) { vel *= speed_max / speed0; }
    var pos = cell.pos + vel * dt;
    pos -= floor(pos / g) * g;
    pos = select(pos, vec2<f32>(0.0), pos >= vec2<f32>(g));  // floor() rounding at the seam

    // --- Emission & energy budget ------------------------------------------------------------
    let emit_lo = u.emit_strength * dt * act(vec4<f32>(y1.w, y2.xyz));  // M0..M3
    let emit_hi = u.emit_strength * dt * act(vec4<f32>(y2.w, y3.xyz));  // M4..M7
    let emit_total = dot(abs(emit_lo), vec4<f32>(1.0)) + dot(abs(emit_hi), vec4<f32>(1.0));
    // BEGIN MATERIALS
    let meal = f32(atomicLoad(&scratch[cell_word(slot, S_MEAL)])) / FIXED_SCALE;
    let work = craft_and_burn(slot, enzymes, gain + meal, cell.energy);
    var energy = cell.energy + gain - toxic - basal - enzyme_cost
        - u.cost_move * dot(motor, motor) * dt
        - u.cost_emit * emit_total
        + work.bonus - work.cost;
    // ELSE MATERIALS
    var energy = cell.energy + gain - toxic - basal
        - u.cost_move * dot(motor, motor) * dt
        - u.cost_emit * emit_total;
    // END MATERIALS
    if (u.adhesion != 0u) {
        energy -= u.cost_adhesion * dot(abs(stick.xyz), vec3<f32>(1.0)) * dt;
    }
    // BEGIN MATERIALS
    ledger(L_UPTAKE, gain);
    ledger(L_BASAL, basal);
    ledger(L_ENZYME, enzyme_cost);
    ledger(L_MOTOR, u.cost_move * dot(motor, motor) * dt);
    ledger(L_EMIT, u.cost_emit * emit_total);
    if (u.adhesion != 0u) { ledger(L_ADHESION, u.cost_adhesion * dot(abs(stick.xyz), vec3<f32>(1.0)) * dt); }
    ledger(L_CRAFT, work.cost);
    ledger(L_BONUS, work.bonus);
    ledger(L_TOXIC, toxic);
    ledger(L_CLAMP, energy - u.max_cell_energy);
    // END MATERIALS
    energy = min(energy, u.max_cell_energy);

    // --- Non-finite guard --------------------------------------------------------------------
    if (non_finite2(pos) || non_finite2(vel) || non_finite2(p) || non_finite(energy)
        || non_finite_hidden(h)) {
        atomicAdd(&stats.non_finite_count, 1u);
        pos = select(cell.pos, vec2<f32>(g * 0.5), non_finite2(cell.pos));
        energy = select(cell.energy, 0.0, non_finite(cell.energy));
        vel = vec2<f32>(0.0);
        p = vec2<f32>(1.0, 0.0);
        h = Hidden();
        stick = vec4<f32>(0.0);
    } else {
        // Emissions (the guard above means a corrupted cell never reaches the fields).
        let ff = footprint(cell.pos, i32(u.grid_size));
        if (abs(emit_lo.x) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_M0, ff.idx, to_fixed(ff.w * emit_lo.x)); }
        if (abs(emit_lo.y) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_M0 + 1u, ff.idx, to_fixed(ff.w * emit_lo.y)); }
        if (abs(emit_lo.z) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_M0 + 2u, ff.idx, to_fixed(ff.w * emit_lo.z)); }
        let fm = footprint(cell.pos * 0.5, i32(u.med_size));
        if (abs(emit_lo.w) >= DEPOSIT_EPS) { add_med(PLANE_MED_M3, fm.idx, to_fixed(fm.w * emit_lo.w)); }
        if (abs(emit_hi.x) >= DEPOSIT_EPS) { add_med(PLANE_MED_M3 + 1u, fm.idx, to_fixed(fm.w * emit_hi.x)); }
        if (abs(emit_hi.y) >= DEPOSIT_EPS) { add_med(PLANE_MED_M3 + 2u, fm.idx, to_fixed(fm.w * emit_hi.y)); }
        let fc = footprint(cell.pos * 0.125, i32(u.coarse_size));
        if (abs(emit_hi.z) >= DEPOSIT_EPS) { add_coarse(PLANE_COARSE_M6, fc.idx, to_fixed(fc.w * emit_hi.z)); }
        if (abs(emit_hi.w) >= DEPOSIT_EPS) { add_coarse(PLANE_COARSE_M6 + 1u, fc.idx, to_fixed(fc.w * emit_hi.w)); }
    }

    cell.pos = pos;
    cell.vel = vel;
    cell.polarity = p;
    cell.energy = energy;
    cell.age += dt;
    cell.hidden = store_hidden(h, slot);
    adhesion[slot] = pack4x8snorm(stick);

    // --- Death -------------------------------------------------------------------------------
    if (energy <= 0.0) {
        // The only energy left in a starved body is the structural energy its mitosis burned
        // (`divide_cost`); returning a fraction of that can never create free energy.
        let fl = footprint(pos, i32(u.grid_size));
        let lysis = clamp(u.lysis_energy_fraction, 0.0, 1.0) * max(u.divide_cost, 0.0);
        if (lysis >= DEPOSIT_EPS) { add_fine(PLANE_FINE_E_LYSIS, fl.idx, to_fixed(fl.w * lysis)); }
        // BEGIN MATERIALS
        if (lysis >= DEPOSIT_EPS) {
            let q = to_fixed(fl.w * lysis);
            atomicAdd(&mstats.ledger_lysis, u32(q.x + q.y + q.z + q.w));
        }
        atomicAdd(&wg_death, i32(round(energy * LEDGER_STEPS)));
        // END MATERIALS
        if (u.lysis_corpse_amount >= DEPOSIT_EPS) {
            add_fine(PLANE_FINE_D_CORPSE, fl.idx, to_fixed(fl.w * u.lysis_corpse_amount));
        }
        cell.vel = vec2<f32>(0.0);
        cell.energy = 0.0;
        cell.flags_color &= ~ALIVE_BIT;
        cells[slot] = cell;
        free_flag[slot] = 1u;
        birth_flag[slot] = 0u;
        atomicAdd(&stats.deaths_this_tick, 1u);
        return;
    }

    // --- Live colour: cohesive lineage hue shifted smoothly by functional RNN state & emission
    let lineage_angle = TAU * f32(cell.lineage_id >> 8u) / 16777216.0;
    let state_len = length(h.v0.xy);
    let emit_scale = max(u.emit_strength * dt, 0.05);
    let emit_vec = vec2<f32>(
        emit_lo.x - 0.5 * (emit_lo.y + emit_lo.z),
        0.8660254 * (emit_lo.y - emit_lo.z),
    ) / emit_scale;
    var hue_vec = 0.58 * vec2<f32>(cos(lineage_angle), sin(lineage_angle))
        + 0.34 * (h.v0.xy / (state_len + 0.35))
        + 0.28 * softsign2(emit_vec);
    // Cells with different adhesion values get different hues, so tissues show.
    if (u.adhesion != 0u) {
        hue_vec += 1.1 * vec2<f32>(
            stick.x - 0.5 * (stick.y + stick.z),
            0.8660254 * (stick.y - stick.z),
        );
    }
    var hue = lineage_angle;
    if (length(hue_vec) > 1e-3) { hue = atan2(hue_vec.y, hue_vec.x); }
    let fullness = clamp(energy / max(u.divide_threshold, EPS), 0.0, 1.0);
    let value = clamp(0.32 + 0.52 * fullness + 0.55 * activity, 0.0, 1.0);
    let saturation = clamp(0.94 - 0.30 * activity, 0.62, 1.0);
    let rgb = value * mix(vec3<f32>(1.0), hue_to_rgb(hue / TAU), saturation);
    cell.flags_color = pack_color(rgb) | ALIVE_BIT;

    cells[slot] = cell;
    free_flag[slot] = 0u;
    // Contact inhibition: a squeezed cell needs more energy to divide, so a tissue grows where it
    // has room and does not pile up where it has none.
    var divide_at = u.divide_threshold;
    if (u.adhesion != 0u) { divide_at *= 1.0 + u.contact_inhibition * touch.squeeze; }
    birth_flag[slot] = select(0u, 1u, energy >= divide_at && y3.w > 0.0);

    atomicAdd(&wg_speed, u32(length(vel) * FIXED_SCALE));
    atomicAdd(&wg_energy, u32(energy * ENERGY_STAT_SCALE));
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (gid.x < shard.count) {
        update_cell(shard.base + gid.x, gid.x);
    }
    workgroupBarrier();
    if (lid == 0u) {
        atomicAdd(&stats.speed_sum_fixed, atomicLoad(&wg_speed));
        atomicAdd(&stats.energy_sum_fixed, atomicLoad(&wg_energy));
    }
    // BEGIN MATERIALS
    if (lid < LEDGER_WORDS) { flush_ledger(lid); }
    if (lid == LEDGER_WORDS) {
        let death = atomicLoad(&wg_death);
        if (death != 0) { atomicAdd(&mstats.ledger_death, i32(round(f32(death) / f32(LEDGER_PER_FIXED)))); }
    }
    // END MATERIALS
}
