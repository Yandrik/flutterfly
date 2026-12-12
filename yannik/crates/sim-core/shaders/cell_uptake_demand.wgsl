// Pass 2: every live cell registers its nutrient demand, density and momentum in the fixed-point
// accumulators (bilinear 4-texel scatter). Reads nutrient E from ping-pong side [0].

// BEGIN COMMON (identical in all six compute shaders; enforced by a unit test in engine.rs)
// Field order mirrors `SimUniforms` in layout.rs.
struct SimUniforms {
    grid_size: u32, med_size: u32, coarse_size: u32, max_cells: u32,
    coarse_diff_passes: u32, tick: u32, seed_lo: u32, seed_hi: u32,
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
    emit_strength: f32, turnover_rate: f32, homeo_beta: f32, homeo_kp: f32,
    epigenetic_asym_sigma: f32, lineage_drift_prob: f32, num_scan_blocks: u32, num_super_blocks: u32,
    quorum_km: f32, homeo_ki: f32, crowd_birth_inhibit: f32, energy_birth_weight: f32,
    swirl_strength: f32, polarity_vel_align: f32, polarity_turn_rate: f32, adhesion_strength: f32,
    identity_rate: f32, identity_deadzone: f32, identity_birth_sigma: f32, color_source: u32,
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

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var fine_a: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> accum_fine: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> accum_med: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> accum_coarse: array<atomic<i32>>;
// Persistent identity: 8 words of snorm16 pairs per cell, identity[slot * 8 + word].
@group(0) @binding(6) var<storage, read> identity: array<u32>;
// Live cells per genome this tick (genome number = bits 25..28 of `flags_color`).
@group(0) @binding(7) var<storage, read_write> genome_counts: array<atomic<u32>, 16>;

const PLANE_FINE_DEMAND: u32 = 0u;
const PLANE_FINE_DENS: u32 = 1u;
const PLANE_FINE_MOM_X: u32 = 2u;
const PLANE_FINE_MOM_Y: u32 = 3u;
const PLANE_FINE_ID0: u32 = 9u;
const PLANE_MED_DENS: u32 = 0u;
const PLANE_COARSE_MOM_X: u32 = 2u;
const PLANE_COARSE_MOM_Y: u32 = 3u;

// Mild share of heading mixed into deposited momentum so stationary colonies share a body axis
// without driving global Vicsek flocking waves.
const POLARITY_MOMENTUM: f32 = 0.15;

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

// 128 threads keep the dispatch below 65535 workgroups at the 4M-slot maximum.
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= u.max_cells) { return; }
    if ((cells[slot].flags_color & ALIVE_BIT) == 0u) { return; }
    atomicAdd(&genome_counts[(cells[slot].flags_color >> 25u) & 15u], 1u);
    let pos = cells[slot].pos;
    let mom = cells[slot].vel + POLARITY_MOMENTUM * cells[slot].polarity;

    let ff = footprint(pos, i32(u.grid_size));
    add_fine(PLANE_FINE_DEMAND, ff.idx, uptake_demand(ff, footprint_energy(ff)));
    add_fine(PLANE_FINE_DENS, ff.idx, to_fixed(ff.w));
    if (abs(mom.x) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_MOM_X, ff.idx, to_fixed(ff.w * mom.x)); }
    if (abs(mom.y) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_MOM_Y, ff.idx, to_fixed(ff.w * mom.y)); }

    // Identity-weighted density: what kind of cell is here, for identity-aware adhesion.
    if (u.adhesion_strength != 0.0) {
        let z = vec4<f32>(
            unpack2x16snorm(identity[slot * 8u]), unpack2x16snorm(identity[slot * 8u + 1u]),
        );
        if (abs(z.x) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_ID0, ff.idx, to_fixed(ff.w * z.x)); }
        if (abs(z.y) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_ID0 + 1u, ff.idx, to_fixed(ff.w * z.y)); }
        if (abs(z.z) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_ID0 + 2u, ff.idx, to_fixed(ff.w * z.z)); }
        if (abs(z.w) >= DEPOSIT_EPS) { add_fine(PLANE_FINE_ID0 + 3u, ff.idx, to_fixed(ff.w * z.w)); }
    }

    let fm = footprint(pos * 0.5, i32(u.med_size));
    add_med(PLANE_MED_DENS, fm.idx, to_fixed(fm.w));

    let fc = footprint(pos * 0.125, i32(u.coarse_size));
    if (abs(mom.x) >= DEPOSIT_EPS) { add_coarse(PLANE_COARSE_MOM_X, fc.idx, to_fixed(fc.w * mom.x)); }
    if (abs(mom.y) >= DEPOSIT_EPS) { add_coarse(PLANE_COARSE_MOM_Y, fc.idx, to_fixed(fc.w * mom.y)); }
}
