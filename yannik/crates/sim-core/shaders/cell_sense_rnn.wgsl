// Pass 3: sense (bicubic B-spline value + analytic gradient), metabolise, think (shared f32 leaky
// tanh RNN), move, emit, and flag deaths/divisions. Reads fields from ping-pong side [1].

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

struct StatsAtomic {
    live_count: u32, free_count: u32, birth_requests: u32, births_accepted: u32,
    deaths_this_tick: atomic<u32>, non_finite_count: atomic<u32>,
    speed_sum_fixed: atomic<u32>, energy_sum_fixed: atomic<u32>,
    pop_ema: f32, oasis_power_eff: f32, ambient_energy_eff: f32, life_mu: f32,
    life_mu_int: f32, pad0: u32, pad1: u32, pad2: u32,
}

@group(0) @binding(0) var<uniform> u: SimUniforms;
// Shared network weights, one copy for the whole world.
@group(0) @binding(1) var<storage, read> world_weights: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(3) var fine_a: texture_2d<f32>;
@group(0) @binding(4) var fine_b: texture_2d<f32>;
@group(0) @binding(5) var med: texture_2d<f32>;
@group(0) @binding(6) var coarse: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> accum_fine: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> accum_med: array<atomic<i32>>;
@group(0) @binding(9) var<storage, read_write> accum_coarse: array<atomic<i32>>;
@group(0) @binding(10) var<storage, read_write> free_flag: array<u32>;
@group(0) @binding(11) var<storage, read_write> birth_flag: array<u32>;
@group(0) @binding(12) var<storage, read_write> stats: StatsAtomic;
// Activations 8.. of larger networks: hidden_ext[word * max_cells + slot].
@group(0) @binding(13) var<storage, read_write> hidden_ext: array<u32>;
@group(0) @binding(14) var<storage, read> cell_ids: array<u32>;
// Snapshot of `hidden_ext` from the start of the tick; only looped (large) networks read it.
@group(0) @binding(15) var<storage, read> hidden_prev: array<u32>;
// Further chunks of `hidden_ext` and `hidden_prev`, used by networks too large for one buffer.
@group(0) @binding(16) var<storage, read_write> hidden_ext1: array<u32>;
@group(0) @binding(17) var<storage, read_write> hidden_ext2: array<u32>;
@group(0) @binding(18) var<storage, read_write> hidden_ext3: array<u32>;
@group(0) @binding(19) var<storage, read_write> hidden_ext4: array<u32>;
@group(0) @binding(20) var<storage, read_write> hidden_ext5: array<u32>;
@group(0) @binding(21) var<storage, read_write> hidden_ext6: array<u32>;
@group(0) @binding(22) var<storage, read_write> hidden_ext7: array<u32>;
@group(0) @binding(23) var<storage, read> hidden_prev1: array<u32>;
@group(0) @binding(24) var<storage, read> hidden_prev2: array<u32>;
@group(0) @binding(25) var<storage, read> hidden_prev3: array<u32>;
@group(0) @binding(26) var<storage, read> hidden_prev4: array<u32>;
@group(0) @binding(27) var<storage, read> hidden_prev5: array<u32>;
@group(0) @binding(28) var<storage, read> hidden_prev6: array<u32>;
@group(0) @binding(29) var<storage, read> hidden_prev7: array<u32>;

const STREAM_LIFE: u32 = 0x1010u;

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
// Packing density below which a neighbourhood counts as mostly empty for adhesion.
const ADHESION_DENSITY_FLOOR: f32 = 0.3;
// The cell's genome number lives in bits 25..28 of `flags_color`.
const GENOME_SHIFT: u32 = 25u;
const GENOME_MASK: u32 = 0x1E000000u;

// Per-workgroup telemetry sums: one storage atomic per 64 cells instead of one per cell.
var<workgroup> wg_speed: atomic<u32>;
var<workgroup> wg_energy: atomic<u32>;

// Persistent identity: 8 words of snorm16 pairs per cell, identity[slot * 8 + word].
@group(0) @binding(30) var<storage, read_write> identity: array<u32>;
// Identity fields Z0..Z3: the leading identity values of nearby cells, rebuilt every tick.
@group(0) @binding(31) var ident_field: texture_2d<f32>;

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

// Floor-rounded fixed-point conversion for non-energy-creating lysis returns.
fn to_fixed_floor(v: vec4<f32>) -> vec4<i32> {
    return vec4<i32>(floor(clamp(v, vec4<f32>(0.0), vec4<f32>(DEPOSIT_CLAMP)) * FIXED_SCALE));
}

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

// Spatial vector encoding for the three SensorFrame modes:
//   0 = Bilateral: exact O(2) reflection-invariant (|v|, p . v)
//   1 = Polar:     full SO(2) body-frame (p . v, p_perp . v)
//   2 = Cartesian: world-frame (v.x, v.y)
fn grad_feature(v: vec2<f32>, p: vec2<f32>) -> vec2<f32> {
    if (u.sensor_frame == 0u) {
        return vec2<f32>(length(v), dot(p, v));
    }
    if (u.sensor_frame == 1u) {
        let p_perp = vec2<f32>(-p.y, p.x);
        return vec2<f32>(dot(p, v), dot(p_perp, v));
    }
    return v;
}

// Contour-following tangential vector for gradient g:
// - Bilateral (0): O(2)-equivariant projection of p onto the tangent of g:
//     t(g, p) = (p - (p . g_hat) * g_hat) * |g|
// - Polar (1) / Cartesian (2): chiral 90-degree rotation (-g.y, g.x).
fn contour_tangent(g: vec2<f32>, p: vec2<f32>) -> vec2<f32> {
    if (u.sensor_frame == 0u) {
        let gl = length(g);
        if (gl <= EPS) { return vec2<f32>(0.0); }
        let g_hat = g / gl;
        return (p - dot(p, g_hat) * g_hat) * gl;
    }
    return vec2<f32>(-g.y, g.x);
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
// RNN (shared full-f32 developmental network)
// ---------------------------------------------------------------------------------------------

// BEGIN RNN
// Generated by rnn.rs for the configured network and replaced when the shader is compiled; the
// copy in this file is the default network. Edit the generator, not this block.
// 56 inputs -> 16 leaky tanh (fan-in 16) -> 40 outputs, 662 vec4<f32> shared weights.
const W_IN: u32 = 0u;
const W_REC: u32 = 224u;
const B_H: u32 = 288u;
const B_LEAK: u32 = 292u;
const W_OUT: u32 = 296u;
const B_OUT: u32 = 456u;
const ID_GAIN: u32 = 466u;
const ID_BIAS: u32 = 562u;
const ADHESION: u32 = 658u;
const GAIN_REC: f32 = 0.70710677;
const GAIN_OUT: f32 = 0.70710677;

const GENOME_VEC4S: u32 = 662u;
// Where the current cell's genome starts in `world_weights`; set per cell.
var<private> genome_base: u32 = 0u;

fn w4(word: u32) -> vec4<f32> {
    return world_weights[genome_base + word];
}

struct Inputs {
    a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, e: vec4<f32>, f: vec4<f32>, g: vec4<f32>, h: vec4<f32>, i: vec4<f32>, j: vec4<f32>, k: vec4<f32>, l: vec4<f32>, m: vec4<f32>, n: vec4<f32>,
}

// Result of one network step. `h0`/`h1` are the eight activations kept in `Cell`; the
// others have already been written to `hidden_ext`.
struct Brain {
    h0: vec4<f32>,
    h1: vec4<f32>,
    activity: f32,  // mean |dh|
    bad: bool,      // some activation is not finite
    y0: vec4<f32>,
    y1: vec4<f32>,
    y2: vec4<f32>,
    y3: vec4<f32>,
    y4: vec4<f32>,
    y5: vec4<f32>,
    y6: vec4<f32>,
    y7: vec4<f32>,
    y8: vec4<f32>,
    y9: vec4<f32>,
}

struct Hidden {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
}

fn load_hidden(packed: vec4<u32>, slot: u32) -> Hidden {
    return Hidden(
        vec4<f32>(unpack2x16snorm(packed.x), unpack2x16snorm(packed.y)),
        vec4<f32>(unpack2x16snorm(packed.z), unpack2x16snorm(packed.w)),
        vec4<f32>(unpack2x16snorm(hidden_ext[0u * u.max_cells + slot]), unpack2x16snorm(hidden_ext[1u * u.max_cells + slot])),
        vec4<f32>(unpack2x16snorm(hidden_ext[2u * u.max_cells + slot]), unpack2x16snorm(hidden_ext[3u * u.max_cells + slot])),
    );
}

// Writes the activations that do not fit into `Cell` and returns those that do.
fn store_hidden(h: Hidden, slot: u32) -> vec4<u32> {
    hidden_ext[0u * u.max_cells + slot] = pack2x16snorm(h.v2.xy);
    hidden_ext[1u * u.max_cells + slot] = pack2x16snorm(h.v2.zw);
    hidden_ext[2u * u.max_cells + slot] = pack2x16snorm(h.v3.xy);
    hidden_ext[3u * u.max_cells + slot] = pack2x16snorm(h.v3.zw);
    return vec4<u32>(
        pack2x16snorm(h.v0.xy), pack2x16snorm(h.v0.zw), pack2x16snorm(h.v1.xy), pack2x16snorm(h.v1.zw),
    );
}

fn non_finite_hidden(h: Hidden) -> bool {
    return non_finite4(h.v0)
        || non_finite4(h.v1)
        || non_finite4(h.v2)
        || non_finite4(h.v3);
}

// Input drive of neuron `n`; `r*` are the groups it listens to.
fn hidden_drive(n: u32, x: Inputs, r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, r3: vec4<f32>) -> f32 {
    let i = W_IN + n * 14u;
    let r = W_REC + n * 4u;
    return dot(w4(i), x.a)
        + dot(w4(i + 1u), x.b)
        + dot(w4(i + 2u), x.c)
        + dot(w4(i + 3u), x.d)
        + dot(w4(i + 4u), x.e)
        + dot(w4(i + 5u), x.f)
        + dot(w4(i + 6u), x.g)
        + dot(w4(i + 7u), x.h)
        + dot(w4(i + 8u), x.i)
        + dot(w4(i + 9u), x.j)
        + dot(w4(i + 10u), x.k)
        + dot(w4(i + 11u), x.l)
        + dot(w4(i + 12u), x.m)
        + dot(w4(i + 13u), x.n)
        + dot(w4(r), r0)
        + dot(w4(r + 1u), r1)
        + dot(w4(r + 2u), r2)
        + dot(w4(r + 3u), r3);
}

fn output(o: u32, h0: vec4<f32>, h1: vec4<f32>, h2: vec4<f32>, h3: vec4<f32>) -> f32 {
    let i = W_OUT + o * 4u;
    return dot(w4(i), h0)
        + dot(w4(i + 1u), h1)
        + dot(w4(i + 2u), h2)
        + dot(w4(i + 3u), h3);
}

struct Thought {
    h: Hidden,
    activity: f32,  // mean |dh|
    y0: vec4<f32>,
    y1: vec4<f32>,
    y2: vec4<f32>,
    y3: vec4<f32>,
    y4: vec4<f32>,
    y5: vec4<f32>,
    y6: vec4<f32>,
    y7: vec4<f32>,
    y8: vec4<f32>,
    y9: vec4<f32>,
}

fn think(x: Inputs, h: Hidden) -> Thought {
    let r0 = h.v0 * GAIN_REC;
    let r1 = h.v1 * GAIN_REC;
    let r2 = h.v2 * GAIN_REC;
    let r3 = h.v3 * GAIN_REC;
    let z0 = act(w4(B_H) + vec4<f32>(
        hidden_drive(0u, x, r0, r1, r2, r3),
        hidden_drive(1u, x, r0, r1, r2, r3),
        hidden_drive(2u, x, r0, r1, r2, r3),
        hidden_drive(3u, x, r0, r1, r2, r3),
    ));
    let z1 = act(w4(B_H + 1u) + vec4<f32>(
        hidden_drive(4u, x, r0, r1, r2, r3),
        hidden_drive(5u, x, r0, r1, r2, r3),
        hidden_drive(6u, x, r0, r1, r2, r3),
        hidden_drive(7u, x, r0, r1, r2, r3),
    ));
    let z2 = act(w4(B_H + 2u) + vec4<f32>(
        hidden_drive(8u, x, r0, r1, r2, r3),
        hidden_drive(9u, x, r0, r1, r2, r3),
        hidden_drive(10u, x, r0, r1, r2, r3),
        hidden_drive(11u, x, r0, r1, r2, r3),
    ));
    let z3 = act(w4(B_H + 3u) + vec4<f32>(
        hidden_drive(12u, x, r0, r1, r2, r3),
        hidden_drive(13u, x, r0, r1, r2, r3),
        hidden_drive(14u, x, r0, r1, r2, r3),
        hidden_drive(15u, x, r0, r1, r2, r3),
    ));
    let d0 = (1.0 / (1.0 + exp(-w4(B_LEAK)))) * (z0 - h.v0);
    let d1 = (1.0 / (1.0 + exp(-w4(B_LEAK + 1u)))) * (z1 - h.v1);
    let d2 = (1.0 / (1.0 + exp(-w4(B_LEAK + 2u)))) * (z2 - h.v2);
    let d3 = (1.0 / (1.0 + exp(-w4(B_LEAK + 3u)))) * (z3 - h.v3);
    var t: Thought;
    t.h.v0 = h.v0 + d0;
    t.h.v1 = h.v1 + d1;
    t.h.v2 = h.v2 + d2;
    t.h.v3 = h.v3 + d3;
    t.activity = (dot(abs(d0), vec4<f32>(1.0))
        + dot(abs(d1), vec4<f32>(1.0))
        + dot(abs(d2), vec4<f32>(1.0))
        + dot(abs(d3), vec4<f32>(1.0))) * 0.0625;
    let h0 = t.h.v0 * GAIN_OUT;
    let h1 = t.h.v1 * GAIN_OUT;
    let h2 = t.h.v2 * GAIN_OUT;
    let h3 = t.h.v3 * GAIN_OUT;
    t.y0 = w4(B_OUT) + vec4<f32>(
        output(0u, h0, h1, h2, h3),
        output(1u, h0, h1, h2, h3),
        output(2u, h0, h1, h2, h3),
        output(3u, h0, h1, h2, h3),
    );
    t.y1 = w4(B_OUT + 1u) + vec4<f32>(
        output(4u, h0, h1, h2, h3),
        output(5u, h0, h1, h2, h3),
        output(6u, h0, h1, h2, h3),
        output(7u, h0, h1, h2, h3),
    );
    t.y2 = w4(B_OUT + 2u) + vec4<f32>(
        output(8u, h0, h1, h2, h3),
        output(9u, h0, h1, h2, h3),
        output(10u, h0, h1, h2, h3),
        output(11u, h0, h1, h2, h3),
    );
    t.y3 = w4(B_OUT + 3u) + vec4<f32>(
        output(12u, h0, h1, h2, h3),
        output(13u, h0, h1, h2, h3),
        output(14u, h0, h1, h2, h3),
        output(15u, h0, h1, h2, h3),
    );
    t.y4 = w4(B_OUT + 4u) + vec4<f32>(
        output(16u, h0, h1, h2, h3),
        output(17u, h0, h1, h2, h3),
        output(18u, h0, h1, h2, h3),
        output(19u, h0, h1, h2, h3),
    );
    t.y5 = w4(B_OUT + 5u) + vec4<f32>(
        output(20u, h0, h1, h2, h3),
        output(21u, h0, h1, h2, h3),
        output(22u, h0, h1, h2, h3),
        output(23u, h0, h1, h2, h3),
    );
    t.y6 = w4(B_OUT + 6u) + vec4<f32>(
        output(24u, h0, h1, h2, h3),
        output(25u, h0, h1, h2, h3),
        output(26u, h0, h1, h2, h3),
        output(27u, h0, h1, h2, h3),
    );
    t.y7 = w4(B_OUT + 7u) + vec4<f32>(
        output(28u, h0, h1, h2, h3),
        output(29u, h0, h1, h2, h3),
        output(30u, h0, h1, h2, h3),
        output(31u, h0, h1, h2, h3),
    );
    t.y8 = w4(B_OUT + 8u) + vec4<f32>(
        output(32u, h0, h1, h2, h3),
        output(33u, h0, h1, h2, h3),
        output(34u, h0, h1, h2, h3),
        output(35u, h0, h1, h2, h3),
    );
    t.y9 = w4(B_OUT + 9u) + vec4<f32>(
        output(36u, h0, h1, h2, h3),
        output(37u, h0, h1, h2, h3),
        output(38u, h0, h1, h2, h3),
        output(39u, h0, h1, h2, h3),
    );
    return t;
}

fn clear_hidden_ext(slot: u32) {
    _ = store_hidden(Hidden(), slot);
}

fn run_network(x: Inputs, packed: vec4<u32>, slot: u32) -> Brain {
    let t = think(x, load_hidden(packed, slot));
    _ = store_hidden(t.h, slot);
    var b: Brain;
    b.h0 = t.h.v0;
    b.h1 = t.h.v1;
    b.activity = t.activity;
    b.bad = non_finite_hidden(t.h);
    b.y0 = t.y0;
    b.y1 = t.y1;
    b.y2 = t.y2;
    b.y3 = t.y3;
    b.y4 = t.y4;
    b.y5 = t.y5;
    b.y6 = t.y6;
    b.y7 = t.y7;
    b.y8 = t.y8;
    b.y9 = t.y9;
    return b;
}
// END RNN

// Saturating readout; the clamp keeps tanh well-defined on every driver.
fn act(y: vec4<f32>) -> vec4<f32> {
    return tanh(clamp(y, vec4<f32>(-10.0), vec4<f32>(10.0)));
}

// Dot product of the 16 identity values with the four weight rows starting at `row`.
fn identity_dot(row: u32, z0: vec4<f32>, z1: vec4<f32>, z2: vec4<f32>, z3: vec4<f32>) -> f32 {
    return dot(w4(row), z0) + dot(w4(row + 1u), z1) + dot(w4(row + 2u), z2) + dot(w4(row + 3u), z3);
}

// Four behaviour outputs (`group` counts fours) after the identity's gain and bias.
fn identity_tuned(
    y: vec4<f32>, group: u32, z0: vec4<f32>, z1: vec4<f32>, z2: vec4<f32>, z3: vec4<f32>,
) -> vec4<f32> {
    let g = ID_GAIN + group * 16u;
    let b = ID_BIAS + group * 16u;
    let gain = vec4<f32>(
        identity_dot(g, z0, z1, z2, z3), identity_dot(g + 4u, z0, z1, z2, z3),
        identity_dot(g + 8u, z0, z1, z2, z3), identity_dot(g + 12u, z0, z1, z2, z3),
    );
    let bias = vec4<f32>(
        identity_dot(b, z0, z1, z2, z3), identity_dot(b + 4u, z0, z1, z2, z3),
        identity_dot(b + 8u, z0, z1, z2, z3), identity_dot(b + 12u, z0, z1, z2, z3),
    );
    return (1.0 + gain) * y + bias;
}

// Maps [-1, 1] to itself with everything inside `identity_deadzone` flattened to zero.
fn deadzone(v: vec4<f32>) -> vec4<f32> {
    let dz = clamp(u.identity_deadzone, 0.0, 0.99);
    return sign(v) * max(abs(v) - dz, vec4<f32>(0.0)) / (1.0 - dz);
}

// ---------------------------------------------------------------------------------------------

fn update_cell(slot: u32) {
    var cell = cells[slot];
    if ((cell.flags_color & ALIVE_BIT) == 0u) {
        free_flag[slot] = 1u;
        birth_flag[slot] = 0u;
        return;
    }
    // Every weight read below goes to this cell's genome.
    let genome_bits = cell.flags_color & GENOME_MASK;
    genome_base = (genome_bits >> GENOME_SHIFT) * GENOME_VEC4S;

    let g = f32(u.grid_size);
    let dc = u.cell_diameter_texels;
    let dt = u.dt;

    // --- Sense -------------------------------------------------------------------------------
    let fa = bicubic(fine_a, cell.pos, 1.0, i32(u.grid_size));      // E, D_fine, P_x, P_y
    let fb = bicubic(fine_b, cell.pos, 1.0, i32(u.grid_size));      // M0, M1, M2, D_corpse
    let md = bicubic(med, cell.pos, 0.5, i32(u.med_size));          // D_med, M3, M4, M5
    let co = bicubic(coarse, cell.pos, 0.125, i32(u.coarse_size));  // M6, M7, P_x, P_y

    let fz = bicubic(ident_field, cell.pos, 1.0, i32(u.grid_size)); // Z0..Z3
    let ib = slot * 8u;
    let id0 = vec4<f32>(unpack2x16snorm(identity[ib]), unpack2x16snorm(identity[ib + 1u]));
    let id1 = vec4<f32>(unpack2x16snorm(identity[ib + 2u]), unpack2x16snorm(identity[ib + 3u]));
    let id2 = vec4<f32>(unpack2x16snorm(identity[ib + 4u]), unpack2x16snorm(identity[ib + 5u]));
    let id3 = vec4<f32>(unpack2x16snorm(identity[ib + 6u]), unpack2x16snorm(identity[ib + 7u]));

    // Neighbourhood composition Z / (D + eps) and its gradient (per fine texel). `eps` is the
    // density of a third of a packed layer, so composition fades to zero in the void.
    let comp_den = max(fa.v.y, 0.0) + ADHESION_DENSITY_FLOOR / (dc * dc);
    let comp = fz.v / comp_den;
    let comp_dx = (fz.dx - comp * fa.dx.y) / comp_den;
    let comp_dy = (fz.dy - comp * fa.dy.y) / comp_den;
    // Adhesion potential z^T A comp: how much this cell likes the neighbours it has, and the
    // direction in which that improves (per cell diameter).
    let adh_q = id0.x * w4(ADHESION) + id0.y * w4(ADHESION + 1u)
        + id0.z * w4(ADHESION + 2u) + id0.w * w4(ADHESION + 3u);
    let adh_phi = dot(adh_q, comp);
    let adh_grad = softsign2(vec2<f32>(dot(adh_q, comp_dx), dot(adh_q, comp_dy)) * dc * 2.0);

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
    // Legacy worlds evolve a heritable affinity (unit-bounded, so |aff| cannot cheat the quorum
    // threshold). Turnover worlds keep the colour filter in `traits`, which must not steer the
    // metabolism: every cell there feeds by the same fixed affinity.
    let aff = select(
        traits.xyz / max(length(traits.xyz), 1.0),
        vec3<f32>(0.57735027),
        u.turnover_rate > 0.0,
    );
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

    // --- Polarity ----------------------------------------------------------------------------
    let speed_max = max(u.max_speed * dc, EPS);
    var p = cell.polarity;
    let flow = fa.v.zw;
    let flow_len = length(flow);
    if (flow_len > EPS) {
        let q = mix(p, flow / flow_len, clamp(u.polarity_relax * dt, 0.0, 1.0));
        let q_len = length(q);
        if (q_len > EPS) { p = q / q_len; }
    }
    // Speed-weighted velocity alignment (guarded at v = 0; preserves O(2) equivariance).
    let v_len = length(cell.vel);
    if (v_len > EPS && u.polarity_vel_align > 0.0) {
        let speed_weight = clamp(v_len / speed_max, 0.0, 1.0);
        let align_w = clamp(u.polarity_vel_align * speed_weight * dt, 0.0, 0.5);
        let q = mix(p, cell.vel / v_len, align_w);
        let q_len = length(q);
        if (q_len > EPS) { p = q / q_len; }
    }

    // --- Think (56 inputs -> H leaky tanh -> 40 outputs) ------------------------------------
    // Saturated relative gradients; the same vectors are sensed and steered along.
    let ge = weber(grad_e, e_field, LEN_FINE);
    let gu = softsign2(grad_u * 6.0);
    let g0 = weber(vec2<f32>(fb.dx.x, fb.dy.x), fb.v.x, LEN_FINE);
    let g1 = weber(vec2<f32>(fb.dx.y, fb.dy.y), fb.v.y, LEN_FINE);
    let g3 = weber(vec2<f32>(md.dx.y, md.dy.y), md.v.y, LEN_MED);
    let g4 = weber(vec2<f32>(md.dx.z, md.dy.z), md.v.z, LEN_MED);
    let len_coarse = LEN_COARSE * sqrt(f32(max(u.coarse_diff_passes, 1u)));
    let g6 = weber(vec2<f32>(co.dx.x, co.dy.x), co.v.x, len_coarse);
    let g7 = weber(vec2<f32>(co.dx.y, co.dy.y), co.v.y, len_coarse);
    let flow_vec = softsign2(flow * 2.0);

    let m_fine = softsign4(fb.v);
    let m_med = softsign4(md.v);
    let m_coarse = softsign4(co.v);
    let f_e = grad_feature(ge, p);
    let f_u = grad_feature(gu, p);
    let f_0 = grad_feature(g0, p);
    let f_1 = grad_feature(g1, p);
    let f_3 = grad_feature(g3, p);
    let f_4 = grad_feature(g4, p);
    let f_6 = grad_feature(g6, p);
    let f_7 = grad_feature(g7, p);
    let f_flow = grad_feature(flow_vec, p);

    let e_norm = e_field / (e_field + max(u.uptake_km, EPS));
    let d_fine_s = tanh(clamp(d_fine, -10.0, 10.0));
    let d_med_s = tanh(clamp(u_dens, -10.0, 10.0));
    let speed_norm = clamp(v_len / speed_max, 0.0, 1.0);
    let age_norm = cell.age / (cell.age + 300.0);
    let vitality = tanh(clamp(cell.energy / max(u.divide_threshold, EPS) - 0.5, -4.0, 4.0));

    // 32 inputs = 11 scalars + 3 intrinsics + 9 vector pairs:
    var x: Inputs;
    x.a = vec4<f32>(e_norm, d_fine_s, d_med_s, m_fine.x);
    x.b = vec4<f32>(m_fine.y, m_fine.z, m_med.y, m_med.z);
    x.c = vec4<f32>(m_med.w, m_coarse.x, m_coarse.y, speed_norm);
    x.d = vec4<f32>(age_norm, vitality, f_e);
    x.e = vec4<f32>(f_u, f_0);
    x.f = vec4<f32>(f_1, f_3);
    x.g = vec4<f32>(f_4, f_6);
    x.h = vec4<f32>(f_7, f_flow);
    // 24 identity inputs: the cell's own 16 values, the average identity around it, how well
    // it fits in there, how alike it is, and where the fit improves.
    x.i = id0;
    x.j = id1;
    x.k = id2;
    x.l = id3;
    x.m = clamp(comp, vec4<f32>(-1.0), vec4<f32>(1.0));
    x.n = vec4<f32>(adh_phi / (1.0 + abs(adh_phi)), clamp(dot(id0, comp), -1.0, 1.0), grad_feature(adh_grad, p));

    let thought = run_network(x, cell.hidden, slot);
    var h0 = thought.h0;
    var h1 = thought.h1;
    let activity = thought.activity;
    // The cell's identity scales and shifts every behaviour output: y' = (1 + G z) y + B z.
    // An undifferentiated cell (z = 0) runs the shared network unchanged.
    let y0 = identity_tuned(thought.y0, 0u, id0, id1, id2, id3);
    let y1 = identity_tuned(thought.y1, 1u, id0, id1, id2, id3);
    let y2 = identity_tuned(thought.y2, 2u, id0, id1, id2, id3);
    let y3 = identity_tuned(thought.y3, 3u, id0, id1, id2, id3);
    let y4 = identity_tuned(thought.y4, 4u, id0, id1, id2, id3);
    let y5 = identity_tuned(thought.y5, 5u, id0, id1, id2, id3);

    // Outputs 24..39 push the identity. Pushes inside the dead zone do nothing, so a cell keeps
    // what it is unless its network insists; the rate keeps a full flip slow.
    if (u.identity_rate > 0.0) {
        let step = u.identity_rate * dt;
        let n0 = clamp(id0 + step * deadzone(act(thought.y6)), vec4<f32>(-1.0), vec4<f32>(1.0));
        let n1 = clamp(id1 + step * deadzone(act(thought.y7)), vec4<f32>(-1.0), vec4<f32>(1.0));
        let n2 = clamp(id2 + step * deadzone(act(thought.y8)), vec4<f32>(-1.0), vec4<f32>(1.0));
        let n3 = clamp(id3 + step * deadzone(act(thought.y9)), vec4<f32>(-1.0), vec4<f32>(1.0));
        identity[ib] = pack2x16snorm(n0.xy);
        identity[ib + 1u] = pack2x16snorm(n0.zw);
        identity[ib + 2u] = pack2x16snorm(n1.xy);
        identity[ib + 3u] = pack2x16snorm(n1.zw);
        identity[ib + 4u] = pack2x16snorm(n2.xy);
        identity[ib + 5u] = pack2x16snorm(n2.zw);
        identity[ib + 6u] = pack2x16snorm(n3.xy);
        identity[ib + 7u] = pack2x16snorm(n3.zw);
    }
    let a0 = act(y0);
    let a1 = act(y1);
    let a2 = act(y2);
    let a3 = act(y3);

    // Chiral actuators (`lateral_p_perp`, `turn_torque`) vanish identically in Bilateral mode
    // whenever `chirality_scale == 0.0`, preserving exact O(2) reflection symmetry.
    let chiral_gate = select(1.0, u.chirality_scale, u.sensor_frame == 0u);
    let p_perp = vec2<f32>(-p.y, p.x);

    // --- Move --------------------------------------------------------------------------------
    // Normalized motor sum across thrust, 8 chemotaxis channels, 4 contour swirls & lateral.
    let chemo_sum = 0.45 * a0.x * p
        + a0.y * ge + a0.z * gu + a0.w * g0
        + a1.x * g1 + a1.y * g3 + a1.z * g4 + a1.w * g6
        + a2.x * g7;
    let swirl_sum = u.swirl_strength * (
        a2.y * contour_tangent(gu, p)
        + a2.z * contour_tangent(g3, p)
        + a2.w * contour_tangent(g6, p)
        + a3.x * contour_tangent(g7, p)
    );
    let motor = (0.70 * u.motor_strength) * (chemo_sum + swirl_sum + chiral_gate * a3.y * p_perp);

    // Active RNN turning torque (Polar / Cartesian, or Bilateral only with chirality_scale != 0).
    let turn_angle = chiral_gate * u.polarity_turn_rate * a3.z * dt;
    if (abs(turn_angle) > EPS) {
        let ct = cos(turn_angle);
        let st = sin(turn_angle);
        let p_rot = vec2<f32>(ct * p.x - st * p.y, st * p.x + ct * p.y);
        let p_rot_len = length(p_rot);
        if (p_rot_len > EPS) { p = p_rot / p_rot_len; }
    }

    // Optional passive Particle-Lenia cohesion (default 0.0; RNN `chemo_D_med` drives adhesion).
    var passive = vec2<f32>(0.0);
    if (u.lenia_strength != 0.0) {
        let mu = 0.15 + 0.85 * (0.5 * select(traits.w, 0.0, u.turnover_rate > 0.0) + 0.5);
        let sigma = max(u.lenia_sigma, 0.08);
        let du = (u_dens - mu) / sigma;
        let dG = -(du / sigma) * exp(-0.5 * du * du);
        passive = u.lenia_strength * dG * grad_u;
    }

    // Instantaneous zero-lag elastic steric repulsion: gentle hexagonal spacing above 0.70*crowd_max
    // plus an incompressible wall above crowd_max prevents pie-slice pinching, 1D collapse, and waves.
    let soft_excess = max(d_fine - 0.70 * u.crowd_max, 0.0);
    let hard_excess = max(d_fine - u.crowd_max, 0.0);
    if (soft_excess > 0.0) {
        let repulse = u.crowd_repulsion * (0.40 * min(soft_excess, 2.0) + min(hard_excess, 6.0));
        passive -= repulse * softsign2(grad_d * 3.0);
    }

    // Identity-aware adhesion. `comp` is the average identity of the neighbourhood (identity
    // field over density), so it says what the neighbours are, not how many there are. Each
    // cell climbs z^T A comp: toward neighbourhoods the genome's adhesion matrix A makes it
    // like, away from ones it dislikes. Because `comp` does not grow when cells pile up,
    // adhesion sorts and holds tissue together without rewarding compression.
    if (u.adhesion_strength != 0.0) {
        var adhesion = u.adhesion_strength * adh_grad;
        // Once the tissue is packed, the part of the pull that points into denser tissue
        // fades out; sorting forces along or out of the tissue stay.
        let grad_d_len = length(grad_d);
        if (grad_d_len > EPS) {
            let inward = grad_d / grad_d_len;
            let packed = smoothstep(0.55 * u.crowd_max, 0.90 * u.crowd_max, d_fine);
            adhesion -= packed * max(dot(adhesion, inward), 0.0) * inward;
        }
        passive += adhesion;
    }

    var vel = cell.vel * clamp(1.0 - u.drag * dt, 0.0, 1.0) + (motor + passive) * dc * dt;
    let speed0 = length(vel);
    if (speed0 > speed_max) { vel *= speed_max / speed0; }
    var pos = cell.pos + vel * dt;
    pos -= floor(pos / g) * g;
    pos = select(pos, vec2<f32>(0.0), pos >= vec2<f32>(g));  // floor() rounding at the seam

    // --- Emission & energy budget ------------------------------------------------------------
    let emit_lo = u.emit_strength * dt * act(vec4<f32>(y3.w, y4.xyz));  // M0..M3
    let emit_hi = u.emit_strength * dt * act(vec4<f32>(y4.w, y5.xyz));  // M4..M7
    let emit_total = dot(abs(emit_lo), vec4<f32>(1.0)) + dot(abs(emit_hi), vec4<f32>(1.0));
    var energy = cell.energy + gain - toxic - basal
        - u.cost_move * dot(motor, motor) * dt
        - u.cost_emit * emit_total;
    energy = min(energy, u.max_cell_energy);

    // --- Non-finite guard --------------------------------------------------------------------
    if (non_finite2(pos) || non_finite2(vel) || non_finite2(p) || non_finite(energy)
        || thought.bad) {
        atomicAdd(&stats.non_finite_count, 1u);
        pos = select(cell.pos, vec2<f32>(g * 0.5), non_finite2(cell.pos));
        energy = select(cell.energy, 0.0, non_finite(cell.energy));
        vel = vec2<f32>(0.0);
        p = vec2<f32>(1.0, 0.0);
        h0 = vec4<f32>(0.0);
        h1 = vec4<f32>(0.0);
        clear_hidden_ext(slot);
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

    // --- Lifecycle: homeostatic turnover (apoptosis / mitosis) or legacy starvation mode -----
    let raw_growth = y5.w;
    var dies = false;
    var requests_birth = false;
    var lysis = 0.0;
    if (u.turnover_rate > 0.0) {
        energy = max(energy, 0.0);
        let e_term = u.energy_birth_weight
            * tanh(clamp(energy / max(u.divide_threshold, EPS) - 0.5, -4.0, 4.0));
        let crowd_pen = u.crowd_birth_inhibit * max(d_fine - u.crowd_max, 0.0);
        let g_i = tanh(clamp(raw_growth, -6.0, 6.0)) + e_term - crowd_pen;
        let rate = clamp(u.turnover_rate * dt, 0.0, 0.25);
        let z = clamp(u.homeo_beta * (g_i - stats.life_mu), -12.0, 12.0);
        let p_birth = rate / (1.0 + exp(-z));
        let p_death = rate / (1.0 + exp(z));
        let life_r = unorm4(pcg4d(vec4<u32>(u.seed_lo, u.seed_hi ^ u.tick, cell_ids[slot], STREAM_LIFE))).x;
        if (life_r < p_death) {
            dies = true;
            lysis = clamp(u.lysis_energy_fraction, 0.0, 1.0) * energy;
        } else {
            requests_birth = life_r >= 1.0 - p_birth;
        }
    } else if (energy <= 0.0) {
        dies = true;
        // Legacy starvation path: only the structural energy burned at mitosis (`divide_cost`)
        // remains in a starved body.
        lysis = clamp(u.lysis_energy_fraction, 0.0, 1.0) * max(u.divide_cost, 0.0);
    } else {
        requests_birth = energy >= u.divide_threshold && raw_growth > 0.0;
    }

    cell.pos = pos;
    cell.vel = vel;
    cell.polarity = p;
    cell.energy = energy;
    cell.age += dt;
    cell.hidden = vec4<u32>(
        pack2x16snorm(h0.xy), pack2x16snorm(h0.zw), pack2x16snorm(h1.xy), pack2x16snorm(h1.zw),
    );

    if (dies) {
        let fl = footprint(pos, i32(u.grid_size));
        if (lysis >= DEPOSIT_EPS) { add_fine(PLANE_FINE_E_LYSIS, fl.idx, to_fixed_floor(fl.w * lysis)); }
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

    // --- Live colour -------------------------------------------------------------------------
    if (u.turnover_rate > 0.0) {
        // Pure epigenetic cell-type coloring: fixed orthogonal projection of `h0..h1` onto a
        // 2D chroma vector, low-pass filtered in `traits.x` (never filtering the wrapped angle).
        // Saturation scales with projection magnitude so null/undifferentiated genomes stay gray.
        let px = dot(h0, vec4<f32>(0.7071, 0.0, -0.5, 0.5))
            + dot(h1, vec4<f32>(0.5, -0.5, 0.0, 0.7071));
        let py = dot(h0, vec4<f32>(0.0, 0.7071, 0.5, 0.5))
            + dot(h1, vec4<f32>(0.5, 0.5, -0.7071, 0.0));
        let raw_chroma = clamp(vec2<f32>(px, py) * 0.45, vec2<f32>(-1.0), vec2<f32>(1.0));
        let prev_chroma = unpack2x16snorm(cell.traits.x);
        let chroma = clamp(mix(prev_chroma, raw_chroma, 0.14), vec2<f32>(-1.0), vec2<f32>(1.0));
        let chroma_mag = length(chroma);
        let g_norm = clamp(tanh(clamp(raw_growth, -6.0, 6.0)), -1.0, 1.0);
        cell.traits.x = pack2x16snorm(chroma);
        cell.traits.y = pack2x16snorm(vec2<f32>(clamp(chroma_mag, 0.0, 1.0), g_norm));

        // Shown colour: the persistent identity (one stable colour per tissue, grey while
        // undifferentiated) or the filtered activity above.
        var shown = chroma;
        if (u.color_source == 0u) {
            shown = clamp(0.6 * vec2<f32>(
                dot(id0, vec4<f32>(0.7071, 0.0, -0.5, 0.5)) + dot(id1, vec4<f32>(0.5, -0.5, 0.0, 0.7071))
                    + dot(id2, vec4<f32>(0.35, -0.35, 0.35, 0.0)) + dot(id3, vec4<f32>(0.0, 0.35, -0.35, 0.35)),
                dot(id0, vec4<f32>(0.0, 0.7071, 0.5, 0.5)) + dot(id1, vec4<f32>(0.5, 0.5, -0.7071, 0.0))
                    + dot(id2, vec4<f32>(0.35, 0.35, 0.0, -0.35)) + dot(id3, vec4<f32>(-0.35, 0.0, 0.35, 0.35)),
            ), vec2<f32>(-1.0), vec2<f32>(1.0));
        }
        let shown_mag = length(shown);
        var hue = select(0.0, atan2(shown.y, shown.x) / TAU, shown_mag > 1e-4);
        var sat = clamp(shown_mag * 2.4, 0.0, 0.96);
        if (u.color_source == 2u) {
            // One fixed hue per genome, a golden-ratio step apart.
            hue = fract(0.07 + 0.61803399 * f32(genome_bits >> GENOME_SHIFT));
            sat = 0.85;
        }
        let value = clamp(0.42 + 0.28 * sat + 0.18 * g_norm + 0.35 * activity, 0.26, 1.0);
        let rgb = value * mix(vec3<f32>(1.0), hue_to_rgb(hue), sat);
        cell.flags_color = pack_color(rgb) | ALIVE_BIT | genome_bits;
    } else {
        // Legacy lineage-tinted functional colouring (used when turnover_rate == 0).
        let lineage_angle = TAU * f32(cell.lineage_id >> 8u) / 16777216.0;
        let state_len = length(h0.xy);
        let emit_scale = max(u.emit_strength * dt, 0.05);
        let emit_vec = vec2<f32>(
            emit_lo.x - 0.5 * (emit_lo.y + emit_lo.z),
            0.8660254 * (emit_lo.y - emit_lo.z),
        ) / emit_scale;
        var hue_vec = 0.58 * vec2<f32>(cos(lineage_angle), sin(lineage_angle))
            + 0.34 * (h0.xy / (state_len + 0.35))
            + 0.28 * softsign2(emit_vec);
        var hue = lineage_angle;
        if (length(hue_vec) > 1e-3) { hue = atan2(hue_vec.y, hue_vec.x); }
        let fullness = clamp(energy / max(u.divide_threshold, EPS), 0.0, 1.0);
        let value = clamp(0.32 + 0.52 * fullness + 0.55 * activity, 0.0, 1.0);
        let saturation = clamp(0.94 - 0.30 * activity, 0.62, 1.0);
        let rgb = value * mix(vec3<f32>(1.0), hue_to_rgb(hue / TAU), saturation);
        cell.flags_color = pack_color(rgb) | ALIVE_BIT | genome_bits;
    }

    cells[slot] = cell;
    free_flag[slot] = 0u;
    birth_flag[slot] = select(0u, 1u, requests_birth);

    atomicAdd(&wg_speed, u32(length(vel) * FIXED_SCALE));
    atomicAdd(&wg_energy, u32(energy * ENERGY_STAT_SCALE));
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (gid.x < u.max_cells) {
        update_cell(gid.x);
    }
    workgroupBarrier();
    if (lid == 0u) {
        atomicAdd(&stats.speed_sum_fixed, atomicLoad(&wg_speed));
        atomicAdd(&stats.energy_sum_fixed, atomicLoad(&wg_energy));
    }
}
