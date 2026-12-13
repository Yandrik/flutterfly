// Pass 2.5 (`prepare_*`, [0] -> [1]): builds instantaneous zero-lag fine & medium density fields
// from the current tick's accumulators and finishes medium morphogen smoothing before sensing.
// Pass 4 (`resolve_*`, [1] -> [0]): merges uptake, lysis, emissions and momentum into the
// authoritative post-tick grids, then `update_thermostat` scales both oases and ambient energy.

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

struct Stats {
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
@group(0) @binding(9) var<storage, read> accum_fine: array<i32>;
@group(0) @binding(10) var<storage, read> accum_med: array<i32>;
@group(0) @binding(11) var<storage, read> accum_coarse: array<i32>;
@group(0) @binding(12) var<storage, read_write> stats: Stats;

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

// Nutrient taken out of the field by uptake, summed per workgroup at LEDGER_STEPS.
var<workgroup> wg_debit: atomic<u32>;
// END MATERIALS

const MORPHOGEN_MAX: f32 = 50.0;
// Accumulated amounts are per cell; dividing by texel area keeps every grid in per-fine-texel units.
const MED_TEXEL_AREA: f32 = 4.0;
const COARSE_TEXEL_AREA: f32 = 64.0;

// Plane order matches PLANE_* in layout.rs:
// demand, dens, mom_x, mom_y, M0, M1, M2, e_lysis, d_corpse.
fn fine(plane: u32, i: u32) -> f32 {
    return f32(accum_fine[plane * u.grid_size * u.grid_size + i]) / FIXED_SCALE;
}

fn fine_dens_at(x: i32, y: i32, n: i32) -> f32 {
    let base = u.grid_size * u.grid_size; // PLANE_FINE_DENS = 1
    let idx = u32(wrap1(y, n)) * u.grid_size + u32(wrap1(x, n));
    return f32(accum_fine[base + idx]) / FIXED_SCALE;
}

fn med_dens_at(x: i32, y: i32, m: i32) -> f32 {
    // PLANE_MED_DENS = 0
    let idx = u32(wrap1(y, m)) * u.med_size + u32(wrap1(x, m));
    return f32(accum_med[idx]) / (FIXED_SCALE * MED_TEXEL_AREA);
}

// Pass 2.5a ([0] -> [1]): inject instantaneous zero-lag 3x3-smoothed fine density into fine_a.y
// (leaving E untouched for exact conservation) and stage fine_b for sensing.
@compute @workgroup_size(8, 8)
fn prepare_fine(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.grid_size || gid.y >= u.grid_size) { return; }
    let c = vec2<i32>(gid.xy);
    let n = i32(u.grid_size);

    let mid = fine_dens_at(c.x, c.y, n);
    let edges = fine_dens_at(c.x - 1, c.y, n) + fine_dens_at(c.x + 1, c.y, n)
        + fine_dens_at(c.x, c.y - 1, n) + fine_dens_at(c.x, c.y + 1, n);
    let corners = fine_dens_at(c.x - 1, c.y - 1, n) + fine_dens_at(c.x + 1, c.y - 1, n)
        + fine_dens_at(c.x - 1, c.y + 1, n) + fine_dens_at(c.x + 1, c.y + 1, n);
    let d_inst = max(mid * 0.25 + edges * 0.125 + corners * 0.0625, 0.0);

    let a = textureLoad(fine_a_in, c, 0);
    textureStore(fine_a_out, c, vec4<f32>(a.x, d_inst, a.z, a.w));
    textureStore(fine_b_out, c, textureLoad(fine_b_in, c, 0));
}

// Pass 2.5b ([0] -> [1]): inject instantaneous zero-lag 5x5-smoothed medium density into med.x
// (sigma ~= 2.45 fine texels after bicubic sampling; zero lag, zero negative moat) and apply one
// extra conservative 3x3 diffusion step to M3..M5 so organism body-plan morphogens span 10-25 cells.
@compute @workgroup_size(8, 8)
fn prepare_med(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.med_size || gid.y >= u.med_size) { return; }
    let c = vec2<i32>(gid.xy);
    let m = i32(u.med_size);

    var w5 = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    var d_med = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        let wy = w5[dy + 2];
        for (var dx = -2; dx <= 2; dx++) {
            d_med += wy * w5[dx + 2] * med_dens_at(c.x + dx, c.y + dy, m);
        }
    }

    let xm = wrap1(c.x - 1, m);
    let xp = wrap1(c.x + 1, m);
    let ym = wrap1(c.y - 1, m);
    let yp = wrap1(c.y + 1, m);
    let mid = textureLoad(med_in, c, 0);
    let edges = textureLoad(med_in, vec2<i32>(xm, c.y), 0) + textureLoad(med_in, vec2<i32>(xp, c.y), 0)
        + textureLoad(med_in, vec2<i32>(c.x, ym), 0) + textureLoad(med_in, vec2<i32>(c.x, yp), 0);
    let corners = textureLoad(med_in, vec2<i32>(xm, ym), 0) + textureLoad(med_in, vec2<i32>(xp, ym), 0)
        + textureLoad(med_in, vec2<i32>(xm, yp), 0) + textureLoad(med_in, vec2<i32>(xp, yp), 0);
    let blur = mid * 0.25 + edges * 0.125 + corners * 0.0625;
    let morph = mix(mid.yzw, blur.yzw, clamp(u.diff_med, 0.0, 1.0));
    textureStore(med_out, c, vec4<f32>(max(d_med, 0.0), morph));
}

// BEGIN MATERIALS
// As below, measuring the uptake debit for the energy ledger.
fn resolve_fine_texel(gid: vec3<u32>) {
    let c = vec2<i32>(gid.xy);
    let i = gid.y * u.grid_size + gid.x;

    let a = textureLoad(fine_a_in, c, 0);
    let debit = min(a.x, fine(0u, i));
    atomicAdd(&wg_debit, u32(round(max(debit, 0.0) * LEDGER_STEPS)));
    textureStore(fine_a_out, c, vec4<f32>(
        select(max(a.x - debit, 0.0) + max(fine(7u, i), 0.0), 0.0, u.replace_energy != 0u),
        max(a.y, 0.0),
        a.z + fine(2u, i),
        a.w + fine(3u, i),
    ));

    let b = textureLoad(fine_b_in, c, 0);
    let m = b.xyz + vec3<f32>(fine(4u, i), fine(5u, i), fine(6u, i));
    textureStore(fine_b_out, c, vec4<f32>(
        clamp(m, vec3<f32>(-MORPHOGEN_MAX), vec3<f32>(MORPHOGEN_MAX)),
        max(b.w + fine(8u, i), 0.0),
    ));
}

@compute @workgroup_size(8, 8)
fn resolve_fine(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (gid.x < u.grid_size && gid.y < u.grid_size) { resolve_fine_texel(gid); }
    workgroupBarrier();
    let debit = atomicLoad(&wg_debit);
    if (lid == 0u && debit != 0u) {
        atomicAdd(&mstats.ledger_uptake_debit, (debit + LEDGER_PER_FIXED / 2u) / LEDGER_PER_FIXED);
    }
}
// ELSE MATERIALS
@compute @workgroup_size(8, 8)
fn resolve_fine(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.grid_size || gid.y >= u.grid_size) { return; }
    let c = vec2<i32>(gid.xy);
    let i = gid.y * u.grid_size + gid.x;

    let a = textureLoad(fine_a_in, c, 0);
    let debit = min(a.x, fine(0u, i));
    textureStore(fine_a_out, c, vec4<f32>(
        select(max(a.x - debit, 0.0) + max(fine(7u, i), 0.0), 0.0, u.replace_energy != 0u),
        max(a.y, 0.0),
        a.z + fine(2u, i),
        a.w + fine(3u, i),
    ));

    let b = textureLoad(fine_b_in, c, 0);
    let m = b.xyz + vec3<f32>(fine(4u, i), fine(5u, i), fine(6u, i));
    textureStore(fine_b_out, c, vec4<f32>(
        clamp(m, vec3<f32>(-MORPHOGEN_MAX), vec3<f32>(MORPHOGEN_MAX)),
        max(b.w + fine(8u, i), 0.0),
    ));
}
// END MATERIALS

@compute @workgroup_size(8, 8)
fn resolve_med(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.med_size || gid.y >= u.med_size) { return; }
    let c = vec2<i32>(gid.xy);
    let area = u.med_size * u.med_size;
    let i = gid.y * u.med_size + gid.x;
    // M3, M4, M5 (D_med in .x is already the instantaneous zero-lag density from prepare_med).
    let dm = vec3<f32>(vec3<i32>(
        accum_med[area + i], accum_med[2u * area + i], accum_med[3u * area + i],
    )) / (FIXED_SCALE * MED_TEXEL_AREA);
    let v = textureLoad(med_in, c, 0);
    textureStore(med_out, c, vec4<f32>(
        max(v.x, 0.0),
        clamp(v.yzw + dm, vec3<f32>(-MORPHOGEN_MAX), vec3<f32>(MORPHOGEN_MAX)),
    ));
}

@compute @workgroup_size(8, 8)
fn resolve_coarse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.coarse_size || gid.y >= u.coarse_size) { return; }
    let c = vec2<i32>(gid.xy);
    let area = u.coarse_size * u.coarse_size;
    let i = gid.y * u.coarse_size + gid.x;
    // M6, M7, mom_x, mom_y
    let d = vec4<f32>(vec4<i32>(
        accum_coarse[i], accum_coarse[area + i], accum_coarse[2u * area + i], accum_coarse[3u * area + i],
    )) / (FIXED_SCALE * COARSE_TEXEL_AREA);
    let v = textureLoad(coarse_in, c, 0) + d;
    textureStore(coarse_out, c, vec4<f32>(
        clamp(v.xy, vec2<f32>(-MORPHOGEN_MAX), vec2<f32>(MORPHOGEN_MAX)),
        v.zw,
    ));
}

// `live_count` here is the exact count left by the previous tick's lifecycle pass.
@compute @workgroup_size(1)
fn update_thermostat() {
    let ema = mix(stats.pop_ema, f32(stats.live_count), clamp(u.thermostat_ema_alpha, 0.0, 1.0));
    stats.pop_ema = ema;
    let ratio = max(f32(u.target_pop), 1.0) / max(ema, 1.0);
    let scale = clamp(pow(ratio, u.thermostat_gamma), 0.02, 10.0);
    stats.oasis_power_eff = u.oasis_power * scale;
    stats.ambient_energy_eff = u.ambient_energy * scale;
    // BEGIN MATERIALS
    // Material offset (materials_plan.md 1.3): the bonus paid out is taken off the next tick's
    // supply. Injection is proportional to the factor in force, so dividing by it gives the supply
    // without the offset, which the factor is computed from.
    let injected = atomicLoad(&mstats.ledger_field_injected) + atomicLoad(&mstats.ledger_pellets_spawned);
    atomicStore(&mstats.supply_injected_fixed, injected);
    let alpha = clamp(mu.ema_alpha, 0.0, 1.0);
    let supply = f32(injected) / FIXED_SCALE;
    mstats.bonus_ema = mix(mstats.bonus_ema, f32(atomicLoad(&mstats.material_energy_fixed)) / FIXED_SCALE, alpha);
    mstats.supply_ema = mix(mstats.supply_ema, supply, alpha);
    mstats.full_supply_ema = mix(mstats.full_supply_ema, supply / max(mstats.supply_factor, 1e-6), alpha);
    if (mu.factor_frozen == 0u) {
        var factor = 1.0;
        if (mstats.full_supply_ema > 0.0) {
            factor = 1.0 - mu.material_offset * mstats.bonus_ema / mstats.full_supply_ema;
        }
        mstats.supply_factor = clamp(factor, mu.offset_floor, 1.0);
    }
    // END MATERIALS
}
