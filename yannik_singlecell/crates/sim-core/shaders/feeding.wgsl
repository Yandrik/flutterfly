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

// One-based links leave zero as the empty sentinel. Only the index pass writes links.
// Traversal order varies between runs, so choose a total ordering by energy, id and slot.
struct Meal {
    link: u32,
    hunter: u32,
    credit: atomic<u32>,
}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> meals: array<Meal>;
@group(0) @binding(5) var<storage, read_write> food: array<u32>;
@group(0) @binding(6) var<storage, read_write> fine: array<atomic<i32>>;
struct StatsAtomic {
    live_count: u32, free_count: u32, birth_requests: u32, births_accepted: u32,
    deaths_this_tick: atomic<u32>, non_finite_count: u32,
    speed_sum_fixed: u32, energy_sum_fixed: u32,
    pop_ema: f32, oasis_power_eff: f32, ambient_energy_eff: f32, kills_this_tick: atomic<u32>,
    pellets_eaten: atomic<u32>,
}
@group(0) @binding(7) var<storage, read_write> stats: StatsAtomic;

@compute @workgroup_size(128)
fn index_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || (cells[i].flags_color & ALIVE_BIT) == 0u) { return; }
    let p = vec2<u32>(cells[i].pos) % vec2<u32>(u.grid_size);
    meals[i].link = atomicExchange(&heads[p.y * u.grid_size + p.x], i + 1u);
    meals[i].hunter = 0u;
    atomicStore(&meals[i].credit, 0u);
}

fn eater(pos: vec2<f32>, radius: f32, prey: u32) -> u32 {
    let n = i32(u.grid_size);
    let g = f32(n);
    let lo = vec2<i32>(floor(pos - radius));
    let hi = vec2<i32>(floor(pos + radius));
    var winner = 0u;
    var best = -1.0;
    var best_id = 0u;
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            let bin = u32(wrap1(y, n) * n + wrap1(x, n));
            var cursor = atomicLoad(&heads[bin]);
            while (cursor != 0u) {
                let j = cursor - 1u;
                cursor = meals[j].link;
                let e = cells[j].energy;
                if (prey != 0u) {
                    if (cells[j].lineage_id == cells[prey - 1u].lineage_id ||
                        e < u.predation_ratio * cells[prey - 1u].energy) { continue; }
                } else if (meals[j].hunter != 0u) { continue; }
                let d = abs(cells[j].pos - pos);
                let delta = min(d, g - d);
                if (dot(delta, delta) > radius * radius) { continue; }
                let id = ids[j];
                if (e > best || (e == best && (id > best_id || (id == best_id && j + 1u > winner)))) {
                    winner = j + 1u;
                    best = e;
                    best_id = id;
                }
            }
        }
    }
    return winner;
}

@compute @workgroup_size(128)
fn hunt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || (cells[i].flags_color & ALIVE_BIT) == 0u) { return; }
    meals[i].hunter = eater(cells[i].pos, u.cell_diameter_texels, i + 1u);
}

@compute @workgroup_size(8, 8)
fn graze(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid.xy >= vec2<u32>(u.grid_size))) { return; }
    let i = gid.y * u.grid_size + gid.x;
    var energy = food[i];
    if (energy == 0u) {
        let r = unorm4(pcg4d(vec4<u32>(u.seed_lo, u.seed_hi, i, u.tick)));
        if (r.x >= u.food_spawn_rate) { return; }
        energy = 512u;
    }
    let winner = eater(vec2<f32>(gid.xy) + 0.5, 0.5 * u.cell_diameter_texels + 0.22, 0u);
    if (winner != 0u) {
        atomicAdd(&meals[winner - 1u].credit, energy);
        atomicAdd(&stats.pellets_eaten, 1u);
        food[i] = 0u;
    } else {
        // Leak a nutrient trail through the lysis plane, debited from the pellet itself.
        let leak = min(energy, 4u);
        atomicAdd(&fine[7u * u.grid_size * u.grid_size + i], i32(leak));
        food[i] = energy - leak;
    }
}

// A threatened hunter cannot eat. This breaks simultaneous A -> B -> C chains.
fn killed(i: u32) -> bool {
    let h = meals[i].hunter;
    return h != 0u && meals[h - 1u].hunter == 0u;
}

@compute @workgroup_size(128)
fn settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || (cells[i].flags_color & ALIVE_BIT) == 0u || !killed(i)) { return; }
    let gain = floor(cells[i].energy * u.predation_efficiency * FIXED_SCALE);
    atomicAdd(&meals[meals[i].hunter - 1u].credit, u32(gain));
}

@compute @workgroup_size(128)
fn apply_meals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells || (cells[i].flags_color & ALIVE_BIT) == 0u) { return; }
    if (killed(i)) {
        cells[i].flags_color &= ~ALIVE_BIT;
        cells[i].energy = 0.0;
        cells[i].vel = vec2<f32>(0.0);
        atomicAdd(&stats.deaths_this_tick, 1u);
        atomicAdd(&stats.kills_this_tick, 1u);
    } else {
        let credit = f32(atomicLoad(&meals[i].credit)) / FIXED_SCALE;
        cells[i].energy = min(u.max_cell_energy, cells[i].energy + credit);
    }
}
