// Pass 6 (indirect): accepted birth k pairs parent = birth_list[k] with slot dst = free_list[k].
// Only daughters' weights are written; parents keep theirs in place.

// BEGIN COMMON (identical in all six compute shaders; enforced by a unit test in engine.rs)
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
    pop_ema: f32, oasis_power_eff: f32, pad0: u32, pad1: u32,
}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> weights_lo: array<u32>;
@group(0) @binding(3) var<storage, read_write> weights_hi: array<u32>;
@group(0) @binding(4) var<storage, read> stats: StatsRO;
@group(0) @binding(5) var<storage, read> free_list: array<u32>;
@group(0) @binding(6) var<storage, read> birth_list: array<u32>;

const WEIGHT_WORDS: u32 = 104u;
// PRNG stream ids; weight mutation uses the word index 0..104 as its stream.
const STREAM_MOTION: u32 = 0x1000u;
const STREAM_TRAITS: u32 = 0x1001u;
const STREAM_HIDDEN_A: u32 = 0x1002u;
const STREAM_HIDDEN_B: u32 = 0x1003u;
const STREAM_LINEAGE: u32 = 0x1004u;

fn rand(dst: u32, stream: u32) -> vec4<u32> {
    return pcg4d(vec4<u32>(u.seed_lo, u.seed_hi ^ u.tick, dst, stream));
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

    var cell = cells[parent];
    let share = max(cell.energy - u.divide_cost, 0.0) * 0.5;
    cells[parent].energy = share;

    // Daughter: jittered beside the parent, heading perturbed, otherwise the same phenotype.
    let g = f32(u.grid_size);
    let jitter = unorm4(rand(dst, STREAM_MOTION));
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
        + u.trait_mutation_sigma * noise4(rand(dst, STREAM_TRAITS));
    cell.traits = vec2<u32>(pack2x16snorm(traits.xy), pack2x16snorm(traits.zw));

    // Asymmetric epigenetic split of the hidden state.
    let h0 = vec4<f32>(unpack2x16snorm(cell.hidden.x), unpack2x16snorm(cell.hidden.y))
        + u.epigenetic_asym_sigma * noise4(rand(dst, STREAM_HIDDEN_A));
    let h1 = vec4<f32>(unpack2x16snorm(cell.hidden.z), unpack2x16snorm(cell.hidden.w))
        + u.epigenetic_asym_sigma * noise4(rand(dst, STREAM_HIDDEN_B));
    cell.hidden = vec4<u32>(
        pack2x16snorm(h0.xy), pack2x16snorm(h0.zw), pack2x16snorm(h1.xy), pack2x16snorm(h1.zw),
    );

    // lineage_id / 2^32 is the lineage hue, so a small signed offset is a new clone id of
    // nearly the same colour (+-3% of the hue circle).
    let lr = rand(dst, STREAM_LINEAGE);
    if (unorm4(lr).x < u.lineage_drift_prob) {
        cell.lineage_id += (lr.y % 0x0F5C28F6u) - 0x07AE147Bu;
    }
    cells[dst] = cell;

    // Copy + mutate the genome. `mutations_per_genome` expected hits spread over 104 words.
    let half = u.weights_half_slots;
    let hi_slots = u.max_cells - half;
    let p_word = u.mutations_per_genome / f32(WEIGHT_WORDS);
    for (var word = 0u; word < WEIGHT_WORDS; word++) {
        var w: u32;
        if (parent < half) {
            w = weights_lo[word * half + parent];
        } else {
            w = weights_hi[word * hi_slots + (parent - half)];
        }
        let r = rand(dst, word);
        if (f32(r.x >> 8u) / 16777216.0 < p_word) { w = mutate_word(w, r); }
        if (dst < half) {
            weights_lo[word * half + dst] = w;
        } else {
            weights_hi[word * hi_slots + (dst - half)] = w;
        }
    }
}
