// Pass 2.5 (`prepare_*`, [0] -> [1]): builds instantaneous zero-lag fine & medium density fields
// from the current tick's accumulators and finishes medium morphogen smoothing before sensing.
// Pass 4 (`resolve_*`, [1] -> [0]): merges uptake, lysis, emissions and momentum into the
// authoritative post-tick grids, then `update_thermostat` scales both oases and ambient energy.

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

struct Stats {
    live_count: u32, free_count: u32, birth_requests: u32, births_accepted: u32,
    deaths_this_tick: u32, non_finite_count: u32, speed_sum_fixed: u32, energy_sum_fixed: u32,
    pop_ema: f32, oasis_power_eff: f32, ambient_energy_eff: f32, life_mu: f32,
    life_mu_int: f32, pad0: u32, pad1: u32, pad2: u32,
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
// Identity fields Z0..Z3, rebuilt from the cells every tick (written by prepare_fine only).
@group(0) @binding(13) var ident_out: texture_storage_2d<rgba32float, write>;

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

// Identity-weighted density planes 9..12 (PLANE_FINE_ID0).
fn fine_ident_at(x: i32, y: i32, n: i32) -> vec4<f32> {
    let area = u.grid_size * u.grid_size;
    let idx = u32(wrap1(y, n)) * u.grid_size + u32(wrap1(x, n));
    return vec4<f32>(vec4<i32>(
        accum_fine[9u * area + idx], accum_fine[10u * area + idx],
        accum_fine[11u * area + idx], accum_fine[12u * area + idx],
    )) / FIXED_SCALE;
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

    // Same zero-lag 3x3 smoothing for the identity fields.
    var z = vec4<f32>(0.0);
    if (u.adhesion_strength != 0.0) {
        z = fine_ident_at(c.x, c.y, n) * 0.25
            + (fine_ident_at(c.x - 1, c.y, n) + fine_ident_at(c.x + 1, c.y, n)
                + fine_ident_at(c.x, c.y - 1, n) + fine_ident_at(c.x, c.y + 1, n)) * 0.125
            + (fine_ident_at(c.x - 1, c.y - 1, n) + fine_ident_at(c.x + 1, c.y - 1, n)
                + fine_ident_at(c.x - 1, c.y + 1, n) + fine_ident_at(c.x + 1, c.y + 1, n)) * 0.0625;
    }
    textureStore(ident_out, c, z);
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

// Pass 2.5c ([0] -> [1]): apply single-tick exponential decay once to coarse (M6, M7, P_coarse)
// after `coarse_diff_passes` pure separable blur pairs in Pass 1, staging coarse on [1] for sense.
@compute @workgroup_size(8, 8)
fn prepare_coarse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.coarse_size || gid.y >= u.coarse_size) { return; }
    let c = vec2<i32>(gid.xy);
    let v = textureLoad(coarse_in, c, 0);
    let rate = vec4<f32>(u.decay_m6, u.decay_m7, u.decay_momentum, u.decay_momentum);
    textureStore(coarse_out, c, v * exp(-max(rate, vec4<f32>(0.0)) * u.dt));
}

@compute @workgroup_size(8, 8)
fn resolve_fine(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.grid_size || gid.y >= u.grid_size) { return; }
    let c = vec2<i32>(gid.xy);
    let i = gid.y * u.grid_size + gid.x;

    let a = textureLoad(fine_a_in, c, 0);
    let debit = min(a.x, fine(0u, i));
    textureStore(fine_a_out, c, vec4<f32>(
        max(a.x - debit, 0.0) + max(fine(7u, i), 0.0),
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
}
