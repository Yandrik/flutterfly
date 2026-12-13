// Material passes (materials_plan.md 3.1, 3.2, 3.5; contract in section 8). Compiled and dispatched
// only in worlds with materials. Per tick, after feeding.wgsl has indexed the cells and settled
// the meals: `item_drift`, `item_move` (ground items move, minerals spawn at their veins),
// `intent` (what every cell wants), `offer`, `settle_gift`, `receive` (hand-over between touching
// cells), `pick`, `take` (pickup from the ground), `drop_claim`, `drop_apply` (offers that found
// nobody). After cell_sense_rnn, which crafts and burns: `death_claim`, `death_apply` (the dead
// drop their inventory). The census passes run only when the stats are read.
//
// Every texel and every cell has one writer per pass; contention is resolved by integer atomics on
// keys that do not depend on dispatch order.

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

// Mirrors `Meal` in feeding.wgsl; only the links are read here.
struct Link {
    link: u32,
    hunter: u32,
    credit: u32,
    push_x: i32,
    push_y: i32,
}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
// The contact grid that feeding.wgsl's `index_cells` built this tick.
@group(0) @binding(3) var<storage, read> heads: array<u32>;
@group(0) @binding(4) var<storage, read> links: array<Link>;
@group(0) @binding(5) var<storage, read> weights_lo: array<u32>;
@group(0) @binding(6) var<storage, read> weights_hi: array<u32>;

const STREAM_SPAWN: u32 = 0x4D1E0001u;
// Claim keys of the ground passes: each later pass outbids the stale claims of the earlier ones,
// so one cleared word per texel serves all of them.
const KEY_DROP: u32 = 0x40000000u;
const KEY_DEATH: u32 = 0x80000000u;
// Cells closer than this many diameters touch and can hand items over.
const TOUCH: f32 = 1.25;

fn alive(slot: u32) -> bool {
    return (cells[slot].flags_color & ALIVE_BIT) != 0u;
}

fn enzymes_of(slot: u32) -> u32 {
    let half = u.weights_half_slots;
    if (slot < half) { return weights_lo[mu.enzyme_word * half + slot]; }
    return weights_hi[mu.enzyme_word * (u.max_cells - half) + (slot - half)];
}

fn bin_of(pos: vec2<f32>) -> u32 {
    let p = vec2<u32>(pos) % vec2<u32>(u.grid_size);
    return p.y * u.grid_size + p.x;
}

fn texel_bin(p: vec2<i32>) -> u32 {
    let n = i32(u.grid_size);
    return u32(wrap1(p.y, n) * n + wrap1(p.x, n));
}

fn wants(slot: u32, id: u32) -> bool {
    let word = select(S_WANTS_LO, S_WANTS_HI, id >= 32u);
    return ((atomicLoad(&scratch[cell_word(slot, word)]) >> (id & 31u)) & 1u) != 0u;
}

// Room for `id` in `held`: the slot to add to (same id first, else the first empty one) and how
// much it takes, at SLOT_UNIT.
fn room_for(held: vec4<u32>, id: u32) -> vec2<u32> {
    var empty = 4u;
    for (var k = 0u; k < 4u; k++) {
        let w = held[k];
        if (slot_id(w) == id && slot_amount(w) < mu.max_stack) {
            return vec2<u32>(k, mu.max_stack - slot_amount(w));
        }
        if (slot_id(w) == EMPTY_ITEM && empty == 4u) { empty = k; }
    }
    if (empty < 4u) { return vec2<u32>(empty, mu.max_stack); }
    return vec2<u32>(4u, 0u);
}

// Whether `slot` accepts `id` this tick: it wants it and has room for it.
fn accepts(slot: u32, id: u32) -> bool {
    let policy = decision_of(slot).exchange > 0.25;
    let desired = mu.auto_policy == 0u || wants(slot, id);
    return policy && desired && room_for(cell_items[slot], id).y > 0u;
}

// ---------------------------------------------------------------------------------------------
// Ground items: drift (like pellets in feeding.wgsl's `graze` and `move_food`) and mineral spawns
// ---------------------------------------------------------------------------------------------

// Overdamped soft repulsion from neighbouring items and cells; cells feel nothing back.
fn item_push(bin: vec2<i32>, offset: vec2<f32>) -> vec2<f32> {
    var push = vec2<f32>(0.0);
    var from_cells = vec2<i32>(0);
    let pos = vec2<f32>(bin) + 0.5 + offset;
    let g = f32(u.grid_size);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let step = vec2<i32>(x, y);
            let j = texel_bin(bin + step);
            let other = ground[j];
            if (other != 0u && (x != 0 || y != 0)) {
                let d = offset - vec2<f32>(step) - ground_offset(other);
                let r = max(length(d), 0.001);
                push += 0.055 * max(1.0 - r / 1.24, 0.0) * d / r;
            }
            var cursor = heads[j];
            while (cursor != 0u) {
                let slot = cursor - 1u;
                cursor = links[slot].link;
                let raw = pos - cells[slot].pos;
                let d = raw - round(raw / g) * g;
                let r = max(length(d), 0.001);
                // Integer sum: the order of the contact list depends on GPU scheduling.
                from_cells += vec2<i32>(round(0.018 * max(1.0 - r / 1.2, 0.0) * d / r * 65536.0));
            }
        }
    }
    return clamp((push + vec2<f32>(from_cells) / 65536.0) * u.dt, vec2<f32>(-0.08), vec2<f32>(0.08));
}

// Reads only the previous item plane; reserves empty destinations by source index.
@compute @workgroup_size(8, 8)
fn item_drift(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= vec2<u32>(u.grid_size))) { return; }
    let i = gid.y * u.grid_size + gid.x;
    let word = ground[i];
    if (word == 0u) { return; }
    let offset = ground_offset(word);
    let bin = vec2<i32>(gid.xy);
    let packed = pack2x16snorm(offset + item_push(bin, offset));
    atomicStore(&scratch[claim_word(i) + 1u], packed);
    let dest = texel_bin(bin + vec2<i32>(floor(unpack2x16snorm(packed) + 0.5)));
    if (dest != i && ground[dest] == 0u) { atomicMax(&scratch[claim_word(dest)], i + 1u); }
}

// Spawn chance of each mineral at `pos`: the oasis profile of feeding.wgsl around every vein.
fn spawn_weight(pos: vec2<f32>, k: u32) -> f32 {
    let site = mu.deposits[k];
    let g = f32(u.grid_size);
    let raw = pos - site.xy;
    let d = raw - g * round(raw / g);
    let w = max(0.0, 1.0 - dot(d, d) * site.z);
    return w * w * mu.mineral_spawn_rate;
}

@compute @workgroup_size(8, 8)
fn item_move(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= vec2<u32>(u.grid_size))) { return; }
    let i = gid.y * u.grid_size + gid.x;
    if (atomicLoad(&scratch[claim_word(i)]) != 0u) { return; } // The winner writes this texel.
    let word = ground[i];
    if (word == 0u) {
        let r = unorm4(pcg4d(vec4<u32>(u.seed_lo, u.seed_hi ^ STREAM_SPAWN, i, u.tick)));
        let pos = vec2<f32>(gid.xy) + r.yz;
        var total = 0.0;
        for (var k = 0u; k < mu.num_deposits; k++) { total += spawn_weight(pos, k); }
        if (r.x >= min(total, 1.0)) { return; }
        // Pick the vein in proportion to its weight.
        var pick = r.w * total;
        var mineral = u32(mu.deposits[0].w);
        for (var k = 0u; k < mu.num_deposits; k++) {
            let w = spawn_weight(pos, k);
            if (w > 0.0) { mineral = u32(mu.deposits[k].w); }
            pick -= w;
            if (pick < 0.0) { break; }
        }
        ground[i] = pack_ground(mineral, GROUND_UNIT, r.yz - 0.5);
        atomicAdd(&mstats.items_spawned, 1u);
        return;
    }
    let offset = unpack2x16snorm(atomicLoad(&scratch[claim_word(i) + 1u]));
    let step = floor(offset + 0.5);
    let dest = texel_bin(vec2<i32>(gid.xy) + vec2<i32>(step));
    if (dest != i && atomicLoad(&scratch[claim_word(dest)]) == i + 1u) {
        ground[dest] = pack_ground(ground_id(word), ground_amount(word), offset - step);
        ground[i] = 0u;
    } else {
        // Saturating pack keeps a blocked item just inside its texel.
        ground[i] = pack_ground(ground_id(word), ground_amount(word), offset);
    }
}

// ---------------------------------------------------------------------------------------------
// Decisions
// ---------------------------------------------------------------------------------------------

// The automatic policy (`materials.auto = true`): offer the first slot
// holding something the cell can neither craft with nor burn, otherwise accept; always craft and
// burn, burning the most valuable crafted material.
// Manual mode uses the network outputs 20..23 of the previous tick when `auto` is off.
fn auto_decision(held: vec4<u32>, wants_lo: u32, wants_hi: u32) -> Decision {
    var d = Decision(1.0, 1.0, 1.0, 0u, 0u);
    var best = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let id = slot_id(held[k]);
        if (id == EMPTY_ITEM) { continue; }
        let wanted = select(wants_lo >> id, wants_hi >> (id - 32u), id >= 32u) & 1u;
        if (wanted == 0u && d.exchange > 0.0) {
            d.exchange = -1.0;
            d.slot = k;
        }
        let a = mu.recipes[id].a;
        if (a > best) {
            best = a;
            d.burn_slot = k;
        }
    }
    return d;
}

// Which items a cell takes (bit per id): the inputs of every recipe its genes allow, and every
// crafted material, which it can burn.
@compute @workgroup_size(128)
fn intent(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < 64u) { atomicStore(&mstats.counters[i].crafted_tick, 0u); }
    if (i >= u.max_cells || !alive(i)) { return; }
    let enzymes = enzymes_of(i);
    var wants_lo = 0u;
    var wants_hi = 0u;
    for (var m = mu.num_minerals; m < mu.num_items; m++) {
        let r = mu.recipes[m];
        var bits = vec2<u32>(select(0u, 1u << m, m < 32u), select(0u, 1u << (m & 31u), m >= 32u));
        if (can_craft(enzymes, r)) {
            for (var k = 0u; k < 4u; k++) {
                let input = extractBits(r.inputs, 8u * k, 8u);
                if (input < 32u) { bits.x |= 1u << input; } else if (input < 64u) { bits.y |= 1u << (input - 32u); }
            }
        }
        wants_lo |= bits.x;
        wants_hi |= bits.y;
    }
    atomicStore(&scratch[cell_word(i, S_WANTS_LO)], wants_lo);
    atomicStore(&scratch[cell_word(i, S_WANTS_HI)], wants_hi);
    var d = auto_decision(cell_items[i], wants_lo, wants_hi);
    if (mu.auto_policy == 0u) {
        d = unpack_decision(material_outputs[i]);
    }
    atomicStore(&scratch[cell_word(i, S_DECISION)], pack_decision(d));
}

// Every intent is written before this pass, so the neighbour signal is independent of dispatch
// order. In manual mode these are the previous tick's persistent RNN outputs.
@compute @workgroup_size(128)
fn neighbour_sense(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || !alive(i)) { return; }
    let n = i32(u.grid_size);
    let g = f32(n);
    let radius = TOUCH * u.cell_diameter_texels;
    let pos = cells[i].pos;
    let lo = vec2<i32>(floor(pos - radius));
    let hi = vec2<i32>(floor(pos + radius));
    var found = false;
    for (var y = lo.y; y <= hi.y && !found; y++) {
        for (var x = lo.x; x <= hi.x && !found; x++) {
            var cursor = heads[u32(wrap1(y, n) * n + wrap1(x, n))];
            while (cursor != 0u && !found) {
                let j = cursor - 1u;
                cursor = links[j].link;
                if (j == i || !alive(j) || decision_of(j).exchange <= 0.25) { continue; }
                let delta = abs(cells[j].pos - pos);
                let wrapped = min(delta, g - delta);
                found = dot(wrapped, wrapped) <= radius * radius;
            }
        }
    }
    atomicStore(&scratch[cell_word(i, S_ACCEPTING_NEIGHBOUR)], u32(found));
}

fn raw_item_field(c: vec2<i32>) -> vec4<f32> {
    let n = i32(u.grid_size);
    var field = vec3<f32>(0.0);
    let origin = 2 * c;
    for (var y = -1; y <= 2; y++) {
        for (var x = -1; x <= 2; x++) {
            let fine = vec2<i32>(wrap1(origin.x + x, n), wrap1(origin.y + y, n));
            let word = ground[u32(fine.y) * u.grid_size + u32(fine.x)];
            if (word == 0u) { continue; }
            let id = ground_id(word);
            let amount = f32(ground_amount(word)) / 16.0;
            let q = (vec2<f32>(fine) + 0.5 + ground_offset(word)) * 0.5 - 0.5;
            let delta = abs(q - vec2<f32>(c));
            let weight = max(1.0 - delta.x, 0.0) * max(1.0 - delta.y, 0.0);
            if (id < mu.num_minerals) {
                field.x += amount * weight;
            } else {
                field.y += amount * weight;
                field.z += max(mu.recipes[id].a - 1.0, 0.0) * amount * weight;
            }
        }
    }
    return vec4<f32>(field, 0.0);
}

@compute @workgroup_size(8, 8)
fn item_field_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(items_med_raw_out);
    if (any(gid.xy >= size)) { return; }
    textureStore(items_med_raw_out, vec2<i32>(gid.xy), raw_item_field(vec2<i32>(gid.xy)));
}

// ---------------------------------------------------------------------------------------------
// Hand-over between touching cells (two-phase, like the meals in feeding.wgsl)
// ---------------------------------------------------------------------------------------------

fn gift_key(slot: u32) -> u32 {
    return max(ids[slot], 1u);
}

// Every offering cell picks the touching accepting cell with the largest exchange value (stable
// id, then slot, breaking ties) and bids for it with its own stable id.
@compute @workgroup_size(128)
fn offer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || !alive(i)) { return; }
    let d = decision_of(i);
    let id = slot_id(cell_items[i][d.slot]);
    if (d.exchange >= -0.25 || id == EMPTY_ITEM) { return; }
    var recipient = DROP;
    if (mu.share_enabled != 0u) {
        let n = i32(u.grid_size);
        let g = f32(n);
        let pos = cells[i].pos;
        let radius = TOUCH * u.cell_diameter_texels;
        let lo = vec2<i32>(floor(pos - radius));
        let hi = vec2<i32>(floor(pos + radius));
        var best = -2.0;
        var best_id = 0u;
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                var cursor = heads[u32(wrap1(y, n) * n + wrap1(x, n))];
                while (cursor != 0u) {
                    let j = cursor - 1u;
                    cursor = links[j].link;
                    if (j == i || !alive(j) || !accepts(j, id)) { continue; }
                    let delta = abs(cells[j].pos - pos);
                    let wrapped = min(delta, g - delta);
                    if (dot(wrapped, wrapped) > radius * radius) { continue; }
                    let e = decision_of(j).exchange;
                    let key = ids[j];
                    if (e > best || (e == best && (key > best_id || (key == best_id && j + 1u > recipient + 1u)))) {
                        recipient = j;
                        best = e;
                        best_id = key;
                    }
                }
            }
        }
    }
    if (recipient != DROP) {
        atomicStore(&scratch[cell_word(i, S_TARGET)], recipient + 1u);
        atomicMax(&scratch[cell_word(recipient, S_GIFT_KEY)], gift_key(i));
    } else {
        atomicStore(&scratch[cell_word(i, S_TARGET)], DROP);
    }
}

// Givers with the winning key (ids may repeat) settle on the largest slot.
@compute @workgroup_size(128)
fn settle_gift(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells) { return; }
    let t = atomicLoad(&scratch[cell_word(i, S_TARGET)]);
    if (t == 0u || t == DROP) { return; }
    if (atomicLoad(&scratch[cell_word(t - 1u, S_GIFT_KEY)]) == gift_key(i)) {
        atomicMax(&scratch[cell_word(t - 1u, S_GIFT_FROM)], i + 1u);
    }
}

// The recipient moves up to one unit out of the giver's offered slot. A giver never accepts in the
// same tick and bids for one recipient only, so no other thread touches either inventory.
@compute @workgroup_size(128)
fn receive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= u.max_cells) { return; }
    let sender = atomicLoad(&scratch[cell_word(j, S_GIFT_FROM)]);
    if (sender == 0u) { return; }
    let giver = sender - 1u;
    let s = decision_of(giver).slot;
    var given = cell_items[giver];
    var held = cell_items[j];
    let id = slot_id(given[s]);
    let room = room_for(held, id);
    let amount = min(min(slot_amount(given[s]), SLOT_UNIT), room.y);
    if (amount == 0u) { return; }
    given[s] = pack_slot(id, slot_amount(given[s]) - amount);
    held[room.x] = pack_slot(id, slot_amount(held[room.x]) + amount);
    cell_items[giver] = given;
    cell_items[j] = held;
    atomicAdd(&mstats.items_given, 1u);
    if (cells[giver].lineage_id == cells[j].lineage_id) { atomicAdd(&mstats.items_given_kin, 1u); }
}

// ---------------------------------------------------------------------------------------------
// Pickup from the ground: like a pellet's `eater()`, then one item per cell
// ---------------------------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn pick(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= vec2<u32>(u.grid_size))) { return; }
    let t = gid.y * u.grid_size + gid.x;
    let word = ground[t];
    if (word == 0u) { return; }
    let id = ground_id(word);
    let n = i32(u.grid_size);
    let g = f32(n);
    let pos = vec2<f32>(gid.xy) + 0.5 + ground_offset(word);
    let radius = 0.5 * u.cell_diameter_texels + 0.22;
    let lo = vec2<i32>(floor(pos - radius));
    let hi = vec2<i32>(floor(pos + radius));
    var winner = 0u;
    var best = -1.0;
    var best_id = 0u;
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            var cursor = heads[u32(wrap1(y, n) * n + wrap1(x, n))];
            while (cursor != 0u) {
                let j = cursor - 1u;
                cursor = links[j].link;
                // A gift this tick takes priority over the ground.
                if (!alive(j) || atomicLoad(&scratch[cell_word(j, S_GIFT_FROM)]) != 0u || !accepts(j, id)) {
                    continue;
                }
                let d = abs(cells[j].pos - pos);
                let delta = min(d, g - d);
                if (dot(delta, delta) > radius * radius) { continue; }
                let e = cells[j].energy;
                let key = ids[j];
                if (e > best || (e == best && (key > best_id || (key == best_id && j + 1u > winner)))) {
                    winner = j + 1u;
                    best = e;
                    best_id = key;
                }
            }
        }
    }
    if (winner != 0u) { atomicMax(&scratch[cell_word(winner - 1u, S_PICKUP)], t + 1u); }
}

@compute @workgroup_size(128)
fn take(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= u.max_cells) { return; }
    let p = atomicLoad(&scratch[cell_word(j, S_PICKUP)]);
    if (p == 0u) { return; }
    let t = p - 1u;
    let word = ground[t];
    let id = ground_id(word);
    var held = cell_items[j];
    let room = room_for(held, id);
    let amount = min(ground_amount(word), room.y / GROUND_STEP);
    if (amount == 0u) { return; }
    held[room.x] = pack_slot(id, slot_amount(held[room.x]) + amount * GROUND_STEP);
    cell_items[j] = held;
    ground[t] = pack_ground(id, ground_amount(word) - amount, ground_offset(word));
    atomicAdd(&mstats.items_picked, 1u);
}

// ---------------------------------------------------------------------------------------------
// Dropping: offers without an accepting neighbour, and the inventory of the dead
// ---------------------------------------------------------------------------------------------

// Whether `amount` (SLOT_UNIT) of `id` fits on the texel word `w`.
fn fits_ground(w: u32, id: u32, amount: u32) -> bool {
    return w == 0u || (ground_id(w) == id && ground_amount(w) + amount / GROUND_STEP <= GROUND_MAX);
}

// Up to one unit, in whole 1/16 units; what the ground cannot represent is lost (and counted).
fn drop_amount(w: u32) -> u32 {
    return (min(slot_amount(w), SLOT_UNIT) / GROUND_STEP) * GROUND_STEP;
}

fn sub_texel(pos: vec2<f32>) -> vec2<f32> {
    return clamp(fract(pos) - 0.5, vec2<f32>(-0.49), vec2<f32>(0.49));
}

@compute @workgroup_size(128)
fn drop_claim(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || atomicLoad(&scratch[cell_word(i, S_TARGET)]) != DROP) { return; }
    let w = cell_items[i][decision_of(i).slot];
    let t = bin_of(cells[i].pos);
    if (fits_ground(ground[t], slot_id(w), drop_amount(w))) {
        atomicMax(&scratch[claim_word(t)], KEY_DROP | (i + 1u));
    }
}

@compute @workgroup_size(128)
fn drop_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || atomicLoad(&scratch[cell_word(i, S_TARGET)]) != DROP) { return; }
    let s = decision_of(i).slot;
    var held = cell_items[i];
    let w = held[s];
    let amount = drop_amount(w);
    if (amount == 0u) {
        // Crumbs below 1/16 unit cannot lie on the ground.
        atomicAdd(&mstats.units_lost_fixed, slot_amount(w));
        held[s] = EMPTY_ITEM;
        cell_items[i] = held;
        return;
    }
    let t = bin_of(cells[i].pos);
    if (atomicLoad(&scratch[claim_word(t)]) != (KEY_DROP | (i + 1u))) { return; }
    let old = ground[t];
    let offset = select(ground_offset(old), sub_texel(cells[i].pos), old == 0u);
    ground[t] = pack_ground(slot_id(w), ground_amount(old) + amount / GROUND_STEP, offset);
    held[s] = pack_slot(slot_id(w), slot_amount(w) - amount);
    cell_items[i] = held;
    atomicAdd(&mstats.items_dropped, 1u);
}

// Where the k-th slot of a dying cell goes: the first of two texels next to it (its own one or a
// neighbour; each slot has its own pair) that can take it, or none (4).
fn death_texel(pos: vec2<f32>, w: u32, k: u32, amount: u32) -> u32 {
    let offsets = array<vec2<i32>, 8>(
        vec2<i32>(0, 0), vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(-1, 0),
        vec2<i32>(0, -1), vec2<i32>(1, 1), vec2<i32>(-1, 1), vec2<i32>(-1, -1),
    );
    for (var c = 0u; c < 2u; c++) {
        let t = texel_bin(vec2<i32>(floor(pos)) + offsets[k + 4u * c]);
        if (fits_ground(ground[t], slot_id(w), amount)) { return t; }
    }
    return DROP;
}

fn death_key(i: u32, k: u32) -> u32 {
    return KEY_DEATH | (i * 4u + k + 1u);
}

// Runs after cell_sense_rnn, when this tick's deaths are known and before a birth can reuse a slot.
@compute @workgroup_size(128)
fn death_claim(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || alive(i)) { return; }
    let held = cell_items[i];
    for (var k = 0u; k < 4u; k++) {
        let w = held[k];
        let amount = (slot_amount(w) / GROUND_STEP) * GROUND_STEP;
        if (slot_id(w) == EMPTY_ITEM || amount == 0u) { continue; }
        let t = death_texel(cells[i].pos, w, k, amount);
        if (t != DROP) { atomicMax(&scratch[claim_word(t)], death_key(i, k)); }
        // The exchange words of the dead are free by now; the apply pass must not look at the
        // ground again while others write it.
        atomicStore(&scratch[cell_word(i, S_TARGET + k)], t + 1u);
    }
}

// What found no texel, or lost it to another dying cell, is lost (and counted).
@compute @workgroup_size(128)
fn death_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || alive(i)) { return; }
    let held = cell_items[i];
    if (all(held == vec4<u32>(EMPTY_ITEM))) { return; }
    var lost = 0u;
    for (var k = 0u; k < 4u; k++) {
        let w = held[k];
        if (slot_id(w) == EMPTY_ITEM) { continue; }
        let amount = (slot_amount(w) / GROUND_STEP) * GROUND_STEP;
        lost += slot_amount(w) - amount;
        if (amount == 0u) { continue; }
        let t = atomicLoad(&scratch[cell_word(i, S_TARGET + k)]) - 1u;
        if (t == DROP || atomicLoad(&scratch[claim_word(t)]) != death_key(i, k)) {
            lost += amount;
            continue;
        }
        let old = ground[t];
        let offset = select(ground_offset(old), sub_texel(cells[i].pos), old == 0u);
        ground[t] = pack_ground(slot_id(w), ground_amount(old) + amount / GROUND_STEP, offset);
        atomicAdd(&mstats.items_dropped, 1u);
    }
    if (lost != 0u) { atomicAdd(&mstats.units_lost_fixed, lost); }
    cell_items[i] = vec4<u32>(EMPTY_ITEM);
}

// ---------------------------------------------------------------------------------------------
// Census (on demand, outside the tick): stock per item and who can craft what
// ---------------------------------------------------------------------------------------------

var<workgroup> wg_count: array<atomic<u32>, 64>;
var<workgroup> wg_capable: array<atomic<u32>, 64>;

@compute @workgroup_size(64)
fn census_clear(@builtin(local_invocation_index) lid: u32) {
    atomicStore(&mstats.counters[lid].held, 0u);
    atomicStore(&mstats.counters[lid].ground, 0u);
    atomicStore(&mstats.counters[lid].capable, 0u);
}

@compute @workgroup_size(128)
fn census_cells(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let i = gid.x;
    if (i < u.max_cells && alive(i)) {
        let held = cell_items[i];
        for (var k = 0u; k < 4u; k++) {
            let id = slot_id(held[k]);
            if (id != EMPTY_ITEM) { atomicAdd(&wg_count[id], slot_amount(held[k]) / GROUND_STEP); }
        }
        let enzymes = enzymes_of(i);
        for (var m = mu.num_minerals; m < mu.num_items; m++) {
            if (can_craft(enzymes, mu.recipes[m])) { atomicAdd(&wg_capable[m], 1u); }
        }
    }
    workgroupBarrier();
    if (lid < 64u) {
        let held = atomicLoad(&wg_count[lid]);
        let capable = atomicLoad(&wg_capable[lid]);
        if (held != 0u) { atomicAdd(&mstats.counters[lid].held, held); }
        if (capable != 0u) { atomicAdd(&mstats.counters[lid].capable, capable); }
    }
}

@compute @workgroup_size(8, 8)
fn census_ground(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (all(gid.xy < vec2<u32>(u.grid_size))) {
        let w = ground[gid.y * u.grid_size + gid.x];
        if (w != 0u) { atomicAdd(&wg_count[ground_id(w)], ground_amount(w)); }
    }
    workgroupBarrier();
    let count = atomicLoad(&wg_count[lid]);
    if (count != 0u) { atomicAdd(&mstats.counters[lid].ground, count); }
}
