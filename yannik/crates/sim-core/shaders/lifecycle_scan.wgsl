// Pass 5: deterministic 3-level Blelloch exclusive prefix sum over
// vec2(free_flag[i], birth_flag[(i + birth_rotation) % max_cells]).
//
// No subgroup operations: only workgroup memory + workgroupBarrier(), so the result is identical
// on wave32 (NVIDIA) and wave64 (AMD). 256 threads x 2 elements = 512 elements per workgroup;
// three levels cover 512^3 slots.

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
@group(0) @binding(1) var<storage, read> free_flag: array<u32>;
@group(0) @binding(2) var<storage, read> birth_flag: array<u32>;
// Exclusive prefix inside each 512-element block / super block / the whole range respectively.
@group(0) @binding(3) var<storage, read_write> elem_prefix: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> block_sums: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> super_sums: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> free_list: array<u32>;
@group(0) @binding(7) var<storage, read_write> birth_list: array<u32>;
@group(0) @binding(8) var<storage, read_write> stats: Stats;
@group(0) @binding(9) var<storage, read_write> indirect: array<u32, 4>;

const SCAN_BLOCK_SIZE: u32 = 512u;
const APPLY_WORKGROUP_SIZE: u32 = 256u;

var<workgroup> tree: array<vec2<u32>, 512>;
var<workgroup> total: vec2<u32>;

fn rotated(i: u32) -> u32 {
    let j = i + u.birth_rotation;
    return select(j, j - u.max_cells, j >= u.max_cells);
}

// In-place exclusive scan of `tree`; leaves the block sum in `total`. Every thread of the
// workgroup must call this from uniform control flow.
fn blelloch(t: u32) {
    workgroupBarrier();
    // Up-sweep: after the step with stride d, tree[k*d + d - 1] holds the sum of its d-block.
    var d = 2u;
    for (var level = 0u; level < 9u; level++) {
        if (t < SCAN_BLOCK_SIZE / d) {
            let hi = t * d + d - 1u;
            tree[hi] += tree[hi - (d >> 1u)];
        }
        workgroupBarrier();
        d <<= 1u;
    }
    if (t == 0u) {
        total = tree[SCAN_BLOCK_SIZE - 1u];
        tree[SCAN_BLOCK_SIZE - 1u] = vec2<u32>(0u);
    }
    workgroupBarrier();
    // Down-sweep.
    d = SCAN_BLOCK_SIZE;
    for (var level = 0u; level < 9u; level++) {
        if (t < SCAN_BLOCK_SIZE / d) {
            let hi = t * d + d - 1u;
            let lo = hi - (d >> 1u);
            let left = tree[lo];
            tree[lo] = tree[hi];
            tree[hi] += left;
        }
        workgroupBarrier();
        d >>= 1u;
    }
}

fn flags_at(i: u32) -> vec2<u32> {
    if (i >= u.max_cells) { return vec2<u32>(0u); }
    return vec2<u32>(free_flag[i], birth_flag[rotated(i)]);
}

// Level 1: one workgroup per 512 slots.
@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let base = wid.x * SCAN_BLOCK_SIZE;
    let a = t * 2u;
    tree[a] = flags_at(base + a);
    tree[a + 1u] = flags_at(base + a + 1u);
    blelloch(t);
    if (base + a < u.max_cells) { elem_prefix[base + a] = tree[a]; }
    if (base + a + 1u < u.max_cells) { elem_prefix[base + a + 1u] = tree[a + 1u]; }
    if (t == 0u && wid.x < u.num_scan_blocks) { block_sums[wid.x] = total; }
}

fn block_sum_at(i: u32) -> vec2<u32> {
    if (i >= u.num_scan_blocks) { return vec2<u32>(0u); }
    return block_sums[i];
}

// Level 2: one workgroup per 512 blocks (262144 slots); block_sums becomes its own prefix.
@compute @workgroup_size(256)
fn scan_block_sums(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let base = wid.x * SCAN_BLOCK_SIZE;
    let a = t * 2u;
    tree[a] = block_sum_at(base + a);
    tree[a + 1u] = block_sum_at(base + a + 1u);
    blelloch(t);
    if (base + a < u.num_scan_blocks) { block_sums[base + a] = tree[a]; }
    if (base + a + 1u < u.num_scan_blocks) { block_sums[base + a + 1u] = tree[a + 1u]; }
    if (t == 0u && wid.x < u.num_super_blocks) { super_sums[wid.x] = total; }
}

fn super_sum_at(i: u32) -> vec2<u32> {
    if (i >= u.num_super_blocks) { return vec2<u32>(0u); }
    return super_sums[i];
}

// Level 3: a single workgroup; also publishes exact counts and the birth dispatch size.
@compute @workgroup_size(256)
fn scan_super_sums(@builtin(local_invocation_index) t: u32) {
    let a = t * 2u;
    tree[a] = super_sum_at(a);
    tree[a + 1u] = super_sum_at(a + 1u);
    blelloch(t);
    if (a < u.num_super_blocks) { super_sums[a] = tree[a]; }
    if (a + 1u < u.num_super_blocks) { super_sums[a + 1u] = tree[a + 1u]; }
    if (t == 0u) {
        let free_count = total.x;
        let requests = total.y;
        let accepted = min(free_count, requests);
        let live_count = u.max_cells - free_count + accepted;
        stats.free_count = free_count;
        stats.birth_requests = requests;
        stats.births_accepted = accepted;
        stats.live_count = live_count;
        // Zero-delay PI homeostatic controller: uses the exact post-lifecycle live count so the
        // next tick's sense pass sees the updated `life_mu` with zero tick lag. Skipped verbatim
        // when both gains are 0 (`freeze_homeostasis()`).
        if (u.turnover_rate > 0.0 && (u.homeo_kp > 0.0 || u.homeo_ki > 0.0)) {
            let target_n = max(f32(u.target_pop), 1.0);
            let err = (f32(live_count) - target_n) / target_n;
            let inv_r = 1.0 / max(u.turnover_rate * u.dt, 1e-3);
            let prop = clamp(u.homeo_kp * inv_r * err, -6.0, 6.0);
            let mu_unsat = stats.life_mu_int + prop;
            let sat_hi = mu_unsat >= 6.0 && err > 0.0;
            let sat_lo = mu_unsat <= -6.0 && err < 0.0;
            var mu_int = stats.life_mu_int;
            if (!sat_hi && !sat_lo && abs(prop) < 2.5) {
                mu_int = clamp(mu_int + clamp(u.homeo_ki * inv_r * err, -0.35, 0.35), -6.0, 6.0);
            }
            stats.life_mu_int = mu_int;
            stats.life_mu = clamp(mu_int + prop, -8.0, 8.0);
        }
        indirect[0] = (accepted + APPLY_WORKGROUP_SIZE - 1u) / APPLY_WORKGROUP_SIZE;
        indirect[1] = 1u;
        indirect[2] = 1u;
        indirect[3] = 0u;
    }
}

// Compacts the flagged slots into free_list[0..free_count) and birth_list[0..births_accepted).
@compute @workgroup_size(256)
fn scatter_lists(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells) { return; }
    let block = i / SCAN_BLOCK_SIZE;
    let rank = elem_prefix[i] + block_sums[block] + super_sums[block / SCAN_BLOCK_SIZE];
    if (free_flag[i] != 0u) { free_list[rank.x] = i; }
    let parent = rotated(i);
    if (birth_flag[parent] != 0u && rank.y < stats.births_accepted) { birth_list[rank.y] = parent; }
}
