// Pass 1: separable 5-tap binomial diffusion + exponential decay on the persistent grids, plus
// thermostat-scaled ambient & oasis nutrient replenishment on E.
//
// `step_fine_x` and `step_med_x` run [0] -> [1] (horizontal pass); `step_fine` and `step_med` run
// [1] -> [0] (vertical pass + decay + oases); `step_coarse` runs [0] -> [1] in one 3x3 pass.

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

struct StatsRO {
    live_count: u32, free_count: u32, birth_requests: u32, births_accepted: u32,
    deaths_this_tick: u32, non_finite_count: u32, speed_sum_fixed: u32, energy_sum_fixed: u32,
    pop_ema: f32, oasis_power_eff: f32, ambient_energy_eff: f32, kills_this_tick: u32,
    pellets_eaten: u32,
}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var fine_a_in: texture_2d<f32>;
@group(0) @binding(2) var fine_b_in: texture_2d<f32>;
@group(0) @binding(3) var med_in: texture_2d<f32>;
@group(0) @binding(4) var coarse_in: texture_2d<f32>;
@group(0) @binding(5) var fine_a_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var fine_b_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(7) var med_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var coarse_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(9) var<storage, read> stats: StatsRO;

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

// Supply injected into E and E lost to decay, summed per workgroup at LEDGER_STEPS.
var<workgroup> wg_injected: atomic<u32>;
var<workgroup> wg_decayed: atomic<u32>;
// END MATERIALS

// 1D 5-tap binomial blur ([1, 4, 6, 4, 1]/16) along X, blended with centre. Strictly doubly
// stochastic so total nutrient energy is conserved exactly.
fn diffuse_x5(t: texture_2d<f32>, c: vec2<i32>, n: i32, amount: f32) -> vec4<f32> {
    let xm2 = wrap1(c.x - 2, n);
    let xm1 = wrap1(c.x - 1, n);
    let xp1 = wrap1(c.x + 1, n);
    let xp2 = wrap1(c.x + 2, n);
    let mid = textureLoad(t, c, 0);
    let blur = (textureLoad(t, vec2<i32>(xm2, c.y), 0) + textureLoad(t, vec2<i32>(xp2, c.y), 0)) * 0.0625
        + (textureLoad(t, vec2<i32>(xm1, c.y), 0) + textureLoad(t, vec2<i32>(xp1, c.y), 0)) * 0.25
        + mid * 0.375;
    return mix(mid, blur, clamp(amount, 0.0, 1.0));
}

// 1D 5-tap binomial blur ([1, 4, 6, 4, 1]/16) along Y, blended with centre.
fn diffuse_y5(t: texture_2d<f32>, c: vec2<i32>, n: i32, amount: f32) -> vec4<f32> {
    let ym2 = wrap1(c.y - 2, n);
    let ym1 = wrap1(c.y - 1, n);
    let yp1 = wrap1(c.y + 1, n);
    let yp2 = wrap1(c.y + 2, n);
    let mid = textureLoad(t, c, 0);
    let blur = (textureLoad(t, vec2<i32>(c.x, ym2), 0) + textureLoad(t, vec2<i32>(c.x, yp2), 0)) * 0.0625
        + (textureLoad(t, vec2<i32>(c.x, ym1), 0) + textureLoad(t, vec2<i32>(c.x, yp1), 0)) * 0.25
        + mid * 0.375;
    return mix(mid, blur, clamp(amount, 0.0, 1.0));
}

// Centre texel blended toward its 3x3 binomial blur ([1,2,1]/4 in x and y).
fn diffuse(t: texture_2d<f32>, c: vec2<i32>, n: i32, amount: f32) -> vec4<f32> {
    let xm = wrap1(c.x - 1, n);
    let xp = wrap1(c.x + 1, n);
    let ym = wrap1(c.y - 1, n);
    let yp = wrap1(c.y + 1, n);
    let mid = textureLoad(t, c, 0);
    let edges = textureLoad(t, vec2<i32>(xm, c.y), 0) + textureLoad(t, vec2<i32>(xp, c.y), 0)
        + textureLoad(t, vec2<i32>(c.x, ym), 0) + textureLoad(t, vec2<i32>(c.x, yp), 0);
    let corners = textureLoad(t, vec2<i32>(xm, ym), 0) + textureLoad(t, vec2<i32>(xp, ym), 0)
        + textureLoad(t, vec2<i32>(xm, yp), 0) + textureLoad(t, vec2<i32>(xp, yp), 0);
    let blur = mid * 0.25 + edges * 0.125 + corners * 0.0625;
    return mix(mid, blur, clamp(amount, 0.0, 1.0));
}

fn decay(rate: vec4<f32>) -> vec4<f32> {
    return exp(-max(rate, vec4<f32>(0.0)) * u.dt);
}

// Sum of drifting, pulsing, toroidally wrapped Gaussian oases. A pure function of (seed, tick).
fn oases(p: vec2<f32>) -> f32 {
    let g = f32(u.grid_size);
    let sigma = max(u.oasis_radius * u.cell_diameter_texels, 1.0);
    let travelled = f32(u.tick) * u.dt * u.oasis_drift_speed * u.cell_diameter_texels;
    var sum = 0.0;
    for (var i = 0u; i < min(u.num_oases, 8u); i++) {
        let r0 = unorm4(pcg4d(vec4<u32>(u.seed_lo, u.seed_hi, i, 0x0A515u)));
        let r1 = pcg4d(vec4<u32>(u.seed_lo, u.seed_hi, i, 0x0A516u));
        let r1f = unorm4(r1);
        let heading = vec2<f32>(cos(TAU * r0.z), sin(TAU * r0.z));
        // Integer modulo keeps the phase exact at large tick counts.
        let pulse_period = 500u + r1.x % 700u;
        let sway_period = 1500u + r1.y % 2000u;
        let pulse_phase = TAU * (f32(u.tick % pulse_period) / f32(pulse_period) + r0.w);
        let sway_phase = TAU * (f32(u.tick % sway_period) / f32(sway_period) + r1f.z);
        let sway = vec2<f32>(-heading.y, heading.x) * sin(sway_phase) * sigma;
        let centre = r0.xy * g + heading * travelled + sway;
        var d = p - centre;
        d -= g * round(d / g);
        sum += (0.65 + 0.35 * sin(pulse_phase)) * exp(-0.5 * dot(d, d) / (sigma * sigma));
    }
    return sum;
}

@compute @workgroup_size(8, 8)
fn step_fine_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.grid_size || gid.y >= u.grid_size) { return; }
    let c = vec2<i32>(gid.xy);
    let n = i32(u.grid_size);
    textureStore(fine_a_out, c, diffuse_x5(fine_a_in, c, n, u.diff_fine));
    textureStore(fine_b_out, c, diffuse_x5(fine_b_in, c, n, u.diff_fine));
}

// BEGIN MATERIALS
// As below, with the supply scaled by the material offset and both the supply and the decay of E
// measured for the energy ledger.
fn step_fine_texel(gid: vec2<u32>) {
    let c = vec2<i32>(gid);
    let n = i32(u.grid_size);

    let blurred = diffuse_y5(fine_a_in, c, n, u.diff_fine);
    var a = blurred * decay(vec4<f32>(u.decay_energy, u.decay_density, u.decay_momentum, u.decay_momentum));
    let p = vec2<f32>(gid) + 0.5;
    // Decay takes E out of the world; so does clearing it when pellets replace the field.
    var lost = blurred.x - a.x;
    if (u.replace_energy != 0u) {
        lost = blurred.x;
        a.x = 0.0;
    } else {
        let inject = u.dt * (stats.ambient_energy_eff + stats.oasis_power_eff * oases(p)) * mstats.supply_factor;
        a.x = max(a.x + inject, 0.0);
        atomicAdd(&wg_injected, u32(round(max(inject, 0.0) * LEDGER_STEPS)));
    }
    atomicAdd(&wg_decayed, u32(round(max(lost, 0.0) * LEDGER_STEPS)));
    textureStore(fine_a_out, c, a);

    let b = diffuse_y5(fine_b_in, c, n, u.diff_fine)
        * decay(vec4<f32>(u.decay_m0, u.decay_m1, u.decay_m2, u.decay_corpse));
    textureStore(fine_b_out, c, b);
}

@compute @workgroup_size(8, 8)
fn step_fine(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (gid.x < u.grid_size && gid.y < u.grid_size) { step_fine_texel(gid.xy); }
    workgroupBarrier();
    if (lid == 0u) {
        let injected = atomicLoad(&wg_injected);
        let decayed = atomicLoad(&wg_decayed);
        let half = LEDGER_PER_FIXED / 2u;
        if (injected != 0u) { atomicAdd(&mstats.ledger_field_injected, (injected + half) / LEDGER_PER_FIXED); }
        if (decayed != 0u) { atomicAdd(&mstats.ledger_field_decay, (decayed + half) / LEDGER_PER_FIXED); }
    }
}
// ELSE MATERIALS
@compute @workgroup_size(8, 8)
fn step_fine(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.grid_size || gid.y >= u.grid_size) { return; }
    let c = vec2<i32>(gid.xy);
    let n = i32(u.grid_size);

    // (E, D_fine, P_x, P_y); D_fine is rebuilt instantaneously in prepare_fine.
    var a = diffuse_y5(fine_a_in, c, n, u.diff_fine)
        * decay(vec4<f32>(u.decay_energy, u.decay_density, u.decay_momentum, u.decay_momentum));
    let p = vec2<f32>(gid.xy) + 0.5;
    if (u.replace_energy != 0u) {
        // Clear stored nutrients before demand, including on the first live toggle.
        a.x = 0.0;
    } else {
        a.x = max(a.x + u.dt * (stats.ambient_energy_eff + stats.oasis_power_eff * oases(p)), 0.0);
    }
    textureStore(fine_a_out, c, a);

    // (M0, M1, M2, D_corpse)
    let b = diffuse_y5(fine_b_in, c, n, u.diff_fine)
        * decay(vec4<f32>(u.decay_m0, u.decay_m1, u.decay_m2, u.decay_corpse));
    textureStore(fine_b_out, c, b);
}
// END MATERIALS

@compute @workgroup_size(8, 8)
fn step_med_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.med_size || gid.y >= u.med_size) { return; }
    let c = vec2<i32>(gid.xy);
    textureStore(med_out, c, diffuse_x5(med_in, c, i32(u.med_size), u.diff_med));
}

@compute @workgroup_size(8, 8)
fn step_med(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.med_size || gid.y >= u.med_size) { return; }
    let c = vec2<i32>(gid.xy);
    // (D_med, M3, M4, M5); D_med is rebuilt instantaneously in prepare_med.
    let v = diffuse_y5(med_in, c, i32(u.med_size), u.diff_med)
        * decay(vec4<f32>(u.decay_density, u.decay_m3, u.decay_m4, u.decay_m5));
    textureStore(med_out, c, v);
}

// The material ground field is scattered after exchange and blurred here before cell sensing.
// BEGIN MATERIALS
@compute @workgroup_size(8, 8)
fn step_items(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(items_med_out);
    if (any(gid.xy >= size)) { return; }
    let n = i32(size.x);
    let c = vec2<i32>(gid.xy);
    var field = vec4<f32>(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let weight = select(1.0, 2.0, x == 0) * select(1.0, 2.0, y == 0);
            field += textureLoad(
                items_med_raw,
                vec2<i32>(wrap1(c.x + x, n), wrap1(c.y + y, n)),
                0,
            ) * weight;
        }
    }
    textureStore(items_med_out, c, field * (1.0 / 16.0));
}
// END MATERIALS

@compute @workgroup_size(8, 8)
fn step_coarse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.coarse_size || gid.y >= u.coarse_size) { return; }
    let c = vec2<i32>(gid.xy);
    // (M6, M7, P_coarse_x, P_coarse_y)
    let v = diffuse(coarse_in, c, i32(u.coarse_size), u.diff_coarse)
        * decay(vec4<f32>(u.decay_m6, u.decay_m7, u.decay_momentum, u.decay_momentum));
    textureStore(coarse_out, c, v);
}
