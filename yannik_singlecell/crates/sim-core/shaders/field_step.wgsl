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

@compute @workgroup_size(8, 8)
fn step_coarse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.coarse_size || gid.y >= u.coarse_size) { return; }
    let c = vec2<i32>(gid.xy);
    // (M6, M7, P_coarse_x, P_coarse_y)
    let v = diffuse(coarse_in, c, i32(u.coarse_size), u.diff_coarse)
        * decay(vec4<f32>(u.decay_m6, u.decay_m7, u.decay_momentum, u.decay_momentum));
    textureStore(coarse_out, c, v);
}
