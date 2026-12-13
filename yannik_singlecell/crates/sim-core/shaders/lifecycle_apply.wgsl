// Pass 6 (indirect): accepted birth k pairs parent = birth_list[k] with slot dst = free_list[k].
// Only daughters' weights are written; parents keep theirs in place.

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
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> weights_lo: array<u32>;
@group(0) @binding(3) var<storage, read_write> weights_hi: array<u32>;
@group(0) @binding(4) var<storage, read> stats: StatsRO;
@group(0) @binding(5) var<storage, read> free_list: array<u32>;
@group(0) @binding(6) var<storage, read> birth_list: array<u32>;
@group(0) @binding(7) var<storage, read_write> hidden_ext: array<u32>;
@group(0) @binding(8) var<storage, read_write> cell_ids: array<u32>;
@group(0) @binding(9) var<storage, read_write> adhesion: array<u32>;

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

// First of eight streams, four enzyme bits each.
const STREAM_ENZYMES: u32 = 0x1006u;

// Bits of a daughter's enzyme word that flip, each with `enzyme_mutation_rate`.
fn enzyme_flips(id: u32) -> u32 {
    var flips = 0u;
    for (var k = 0u; k < 8u; k++) {
        let hit = vec4<u32>(unorm4(rand(id, STREAM_ENZYMES + k)) < vec4<f32>(mu.enzyme_mutation_rate));
        flips |= (hit.x | (hit.y << 1u) | (hit.z << 2u) | (hit.w << 3u)) << (4u * k);
    }
    return flips;
}
// END MATERIALS

// BEGIN RNN
// Generated by rnn.rs for the configured network and replaced when the shader is compiled; the
// copy in this file is the default network. Edit the generator, not this block.
const WEIGHT_WORDS: u32 = 129u;
// Words of the core network. Mutations are counted per this many words, as they were
// before the contact and adhesion weights followed them.
const CORE_WORDS: u32 = 104u;
// Groups of four neurons kept in `hidden_ext` (the first two live in `Cell`).
const EXT_GROUPS: u32 = 0u;
// END RNN

// PRNG stream ids; weight mutation uses `weight_stream(word)`, which never reaches these.
const STREAM_MOTION: u32 = 0x1000u;
const STREAM_TRAITS: u32 = 0x1001u;
const STREAM_HIDDEN_A: u32 = 0x1002u;
const STREAM_HIDDEN_B: u32 = 0x1003u;
const STREAM_LINEAGE: u32 = 0x1004u;
const STREAM_CELL_ID: u32 = 0x1005u;
const STREAM_HIDDEN_EXT: u32 = 0x2000u;

// Words below 0x1000 keep their index as stream (old runs replay unchanged); larger genomes move to
// the top half of the stream space. Mirrors `weight_stream` in rnn.rs.
fn weight_stream(word: u32) -> u32 {
    return select(word, word | 0x80000000u, word >= 0x1000u);
}

// Keyed by the parent's stable id, never by a slot: slots come from one world-wide free list, so a
// single extra death would re-roll every later birth on the planet (and fake a butterfly effect).
// A cell divides at most once per tick, so (seed, tick, id) identifies the birth.
fn rand(id: u32, stream: u32) -> vec4<u32> {
    return pcg4d(vec4<u32>(u.seed_lo, u.seed_hi ^ u.tick, id, stream));
}

// Four zero-mean, unit-variance (triangular) deviates built from 8 x 16 random bits.
fn noise4(r: vec4<u32>) -> vec4<f32> {
    let s = (r & vec4<u32>(0xffffu)) + (r >> vec4<u32>(16u));
    return (vec4<f32>(s) / 65535.0 - 1.0) * 2.4494897;
}

// Adds a signed quantized step to one i8 lane of a packed weight word (never reaching -128).
fn mutate_word(w: u32, r: vec4<u32>) -> u32 {
    let shift = (r.y & 3u) * 8u;
    let old = extractBits(i32(w), shift, 8u);
    let magnitude = max(1.0, round(u.mutation_step_i8 * (0.5 + f32(r.z >> 16u) / 65535.0)));
    let delta = select(-i32(magnitude), i32(magnitude), (r.w & 0x10000u) != 0u);
    return insertBits(w, u32(clamp(old + delta, -127, 127)), shift, 8u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= stats.births_accepted) { return; }
    let parent = birth_list[k];
    let dst = free_list[k];
    let id = cell_ids[parent];
    cell_ids[dst] = rand(id, STREAM_CELL_ID).x;

    var cell = cells[parent];
    let share = max(cell.energy - u.divide_cost, 0.0) * 0.5;
    cells[parent].energy = share;
    // BEGIN MATERIALS
    atomicAdd(&mstats.ledger_cost_divide, u32(round(max(cell.energy - 2.0 * share, 0.0) * FIXED_SCALE)));
    // Every stack is split in half; an odd last step stays with the mother.
    let held = cell_items[parent];
    var mine = vec4<u32>(EMPTY_ITEM);
    var hers = vec4<u32>(EMPTY_ITEM);
    for (var k = 0u; k < 4u; k++) {
        let amount = slot_amount(held[k]);
        mine[k] = pack_slot(slot_id(held[k]), amount - amount / 2u);
        hers[k] = pack_slot(slot_id(held[k]), amount / 2u);
    }
    cell_items[parent] = mine;
    cell_items[dst] = hers;
    // END MATERIALS

    // Daughter: jittered beside the parent, heading perturbed, otherwise the same phenotype.
    let g = f32(u.grid_size);
    let jitter = unorm4(rand(id, STREAM_MOTION));
    let angle = TAU * jitter.x;
    let offset = vec2<f32>(cos(angle), sin(angle)) * (0.3 + 0.4 * jitter.y) * u.cell_diameter_texels;
    var pos = cell.pos + offset;
    pos -= floor(pos / g) * g;
    cell.pos = select(pos, vec2<f32>(0.0), pos >= vec2<f32>(g));
    let turn = 0.3 * (jitter.z - 0.5);
    let c = cos(turn);
    let s = sin(turn);
    cell.polarity = vec2<f32>(
        c * cell.polarity.x - s * cell.polarity.y,
        s * cell.polarity.x + c * cell.polarity.y,
    );
    cell.energy = share;
    cell.age = 0.0;

    // Heritable traits (pack2x16snorm clamps to [-1, 1]).
    let traits = vec4<f32>(unpack2x16snorm(cell.traits.x), unpack2x16snorm(cell.traits.y))
        + u.trait_mutation_sigma * noise4(rand(id, STREAM_TRAITS));
    cell.traits = vec2<u32>(pack2x16snorm(traits.xy), pack2x16snorm(traits.zw));

    // Asymmetric epigenetic split of the hidden state.
    let h0 = vec4<f32>(unpack2x16snorm(cell.hidden.x), unpack2x16snorm(cell.hidden.y))
        + u.epigenetic_asym_sigma * noise4(rand(id, STREAM_HIDDEN_A));
    let h1 = vec4<f32>(unpack2x16snorm(cell.hidden.z), unpack2x16snorm(cell.hidden.w))
        + u.epigenetic_asym_sigma * noise4(rand(id, STREAM_HIDDEN_B));
    cell.hidden = vec4<u32>(
        pack2x16snorm(h0.xy), pack2x16snorm(h0.zw), pack2x16snorm(h1.xy), pack2x16snorm(h1.zw),
    );

    for (var i = 0u; i < EXT_GROUPS; i++) {
        let lo = 2u * i * u.max_cells;
        let hi = lo + u.max_cells;
        let h = vec4<f32>(unpack2x16snorm(hidden_ext[lo + parent]), unpack2x16snorm(hidden_ext[hi + parent]))
            + u.epigenetic_asym_sigma * noise4(rand(id, STREAM_HIDDEN_EXT + i));
        hidden_ext[lo + dst] = pack2x16snorm(h.xy);
        hidden_ext[hi + dst] = pack2x16snorm(h.zw);
    }

    // lineage_id / 2^32 is the lineage hue, so a small signed offset is a new clone id of
    // nearly the same colour (+-3% of the hue circle).
    let lr = rand(id, STREAM_LINEAGE);
    if (unorm4(lr).x < u.lineage_drift_prob) {
        cell.lineage_id += (lr.y % 0x0F5C28F6u) - 0x07AE147Bu;
    }
    cells[dst] = cell;
    // A daughter sticks like her mother until she has thought for herself.
    adhesion[dst] = adhesion[parent];
    // The daughter computes its first materials action next tick; never reuse a dead slot's word.
    // BEGIN MATERIALS
    material_outputs[dst] = 0u;
    // END MATERIALS

    // Copy + mutate the genome: `mutations_per_genome` expected hits in the core words, and the
    // same rate per word in the contact and adhesion weights behind them.
    let half = u.weights_half_slots;
    let hi_slots = u.max_cells - half;
    let p_word = u.mutations_per_genome / f32(CORE_WORDS);
    for (var word = 0u; word < WEIGHT_WORDS; word++) {
        var w: u32;
        if (parent < half) {
            w = weights_lo[word * half + parent];
        } else {
            w = weights_hi[word * hi_slots + (parent - half)];
        }
        let r = rand(id, weight_stream(word));
        // BEGIN MATERIALS
        // The enzyme word mutates bit by bit; int8 steps would scramble it.
        if (word == ENZYME_WORD) {
            w ^= enzyme_flips(id);
        } else if (f32(r.x >> 8u) / 16777216.0 < p_word) {
            w = mutate_word(w, r);
        }
        // ELSE MATERIALS
        if (f32(r.x >> 8u) / 16777216.0 < p_word) { w = mutate_word(w, r); }
        // END MATERIALS
        if (dst < half) {
            weights_lo[word * half + dst] = w;
        } else {
            weights_hi[word * hi_slots + (dst - half)] = w;
        }
    }
}
