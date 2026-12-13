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

// Contact pass: every live cell gathers the pull of the cells it touches and what it senses of
// them. It runs after feeding has built the contact grid and before the cells think, reads only
// last tick's adhesion values and writes only its own slot, so the result does not depend on the
// order in which cells are processed.

// Mirrors `Meal` in feeding.wgsl; only the links are read here.
struct Link {
    link: u32,
    hunter: u32,
    credit: u32,
    push_x: i32,
    push_y: i32,
}

// BEGIN CONTACT (identical in contact.wgsl and cell_sense_rnn.wgsl)
// What one cell feels of its neighbours this tick.
struct Contact {
    // Sum of the pair forces, in the units of `motor` and `passive`.
    force: vec2<f32>,
    // Mean direction to the neighbours, shorter than 1 (2 x snorm16): near zero deep inside a
    // tissue, long and pointing inward at its surface.
    toward: u32,
    // Mean adhesion values of the neighbours and mean alignment with their polarity (4 x snorm8).
    neighbours: u32,
    // Crowding in [0, 1): about 0.5 at a surface and 0.67 inside a close packing.
    count: f32,
    // Net grip of all bonds, in (-1, 1).
    bond: f32,
    // How fast `force` grows against a step of this cell, summed over its neighbours.
    stiff: f32,
    // How far the neighbours overlap this cell, in cell diameters, summed: 0 in a relaxed tissue.
    squeeze: f32,
    // The part of `stiff` that comes from contacts a cell can travel with: all but the hard core.
    ride: f32,
    // Mean pull of bonded neighbours on the polarity axis, in (-1, 1): sin of twice the angle
    // to theirs, so opposite headings count as aligned. Positive turns counter-clockwise.
    turn: f32,
    // Velocities of the neighbours, each weighted like its share of `ride`, summed.
    carry: vec2<f32>,
}
// END CONTACT

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read> heads: array<u32>;
@group(0) @binding(3) var<storage, read> links: array<Link>;
// Adhesion values 0..2 and polarity bias of every cell as of the last tick (4 x snorm8).
@group(0) @binding(4) var<storage, read> adhesion: array<u32>;
@group(0) @binding(5) var<storage, read_write> contacts: array<Contact>;

// The list of a texel is in no fixed order, and float sums depend on their order. Every pair
// contribution is therefore rounded to these steps first and summed as an integer.
const FORCE_STEPS: f32 = 65536.0;
const SENSE_STEPS: f32 = 4096.0;
// Velocities are at most about half a cell diameter per tick, and slopes a few dozen.
const CARRY_STEPS: f32 = 16384.0;
// Bounds the work of one cell if a pile-up defeats the crowding wall. Only then can the result
// depend on the list order.
const MAX_VISITS: u32 = 192u;
// Fraction of the cell diameter below which the hard core sets in, and how much steeper it is.
const CORE_SIZE: f32 = 0.85;
const CORE_HARDNESS: f32 = 6.0;
// Stretch, in cell diameters, over which a bond reaches its full pull.
const BOND_RAMP: f32 = 0.2;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.max_cells) { return; }
    let me = cells[i];
    if ((me.flags_color & ALIVE_BIT) == 0u) {
        contacts[i] = Contact();
        return;
    }
    let n = i32(u.grid_size);
    let g = f32(n);
    let dc = u.cell_diameter_texels;
    let reach = clamp(u.adhesion_range, 1.1, 2.0);
    let cutoff = reach * dc;
    let stiffness = u.adhesion_repulsion;
    let mine = unpack4x8snorm(adhesion[i]);
    // With `adhesion_complement`, the third value sticks to its opposite.
    let like = vec3<f32>(1.0, 1.0, select(1.0, -1.0, (u.adhesion & 2u) != 0u));

    var force = vec2<i32>(0);
    var toward = vec2<i32>(0);
    var theirs = vec3<i32>(0);
    var weight = 0;
    var bond = 0;
    var aligned = 0;
    var stiff = 0;
    var squeeze = 0;
    var carry = vec2<i32>(0);
    var ride = 0;
    var turn = 0;
    var visits = 0u;
    let lo = vec2<i32>(floor(me.pos - cutoff));
    let hi = vec2<i32>(floor(me.pos + cutoff));
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            var cursor = heads[u32(wrap1(y, n) * n + wrap1(x, n))];
            while (cursor != 0u && visits < MAX_VISITS) {
                let j = cursor - 1u;
                cursor = links[j].link;
                visits++;
                if (j == i) { continue; }
                let other = cells[j];
                if ((other.flags_color & ALIVE_BIT) == 0u) { continue; }
                let raw = other.pos - me.pos;
                let d = raw - round(raw / g) * g;
                let r = length(d);
                if (r >= cutoff) { continue; }
                // Two cells on the same spot still need opposite directions.
                var dir = vec2<f32>(select(-1.0, 1.0, j > i), 0.0);
                if (r > 1e-4) { dir = d / r; }

                let s = r / dc;
                // 0 while the cells touch, 1 at the end of their reach.
                let t = clamp((s - 1.0) / (reach - 1.0), 0.0, 1.0);
                let near = 1.0 - t;
                let other_a = unpack4x8snorm(adhesion[j]);

                // Stickiness around each cell: a positive polarity bias favours its poles, a negative
                // one its sides.
                let ci = dot(me.polarity, dir);
                let cj = dot(other.polarity, dir);
                let gi = max(1.0 + u.adhesion_polarity * mine.w * (2.0 * ci * ci - 1.0), 0.0);
                let gj = max(1.0 + u.adhesion_polarity * other_a.w * (2.0 * cj * cj - 1.0), 0.0);
                let affinity = clamp(u.adhesion_base + dot(mine.xyz, other_a.xyz * like), -1.0, 1.0);
                let shaped = affinity * gi * gj;
                let grip = u.adhesion_strength * shaped;

                // Force along `dir`; positive pulls this cell towards its neighbour. Overlap pushes
                // like a spring, and deep overlap meets a harder core. A bond pulls with its grip
                // once it is stretched a little, and lets go at the end of the reach. `slope` is how
                // fast the force grows as the cells approach.
                var pull = -stiffness * max(1.0 - s, 0.0);
                var slope = select(0.0, stiffness, s < 1.0);
                var core = 0.0;
                if (s < CORE_SIZE) {
                    pull -= stiffness * CORE_HARDNESS * (CORE_SIZE - s);
                    core = stiffness * CORE_HARDNESS;
                }
                if (grip < 0.0) {
                    pull += grip * near;
                    slope += select(0.0, -grip / (reach - 1.0), s >= 1.0);
                } else if (s >= 1.0) {
                    let stretch = (s - 1.0) / BOND_RAMP;
                    pull += grip * min(stretch, 1.0) * (1.0 - smoothstep(0.75, 1.0, t));
                    // Counted over the whole reach, not only where the pull still grows: a bond
                    // resists its two cells moving against each other wherever it holds.
                    slope += grip / BOND_RAMP;
                }

                force += vec2<i32>(round(dir * (pull * FORCE_STEPS)));
                stiff += i32(round((slope + core) * SENSE_STEPS));
                ride += i32(round(slope * SENSE_STEPS));
                carry += vec2<i32>(round(other.vel * (slope * CARRY_STEPS / dc)));
                squeeze += i32(round(max(1.0 - s, 0.0) * SENSE_STEPS));
                weight += i32(round(near * SENSE_STEPS));
                toward += vec2<i32>(round(dir * (near * SENSE_STEPS)));
                theirs += vec3<i32>(round(other_a.xyz * (near * SENSE_STEPS)));
                bond += i32(round(shaped * near * SENSE_STEPS));
                aligned += i32(round(dot(me.polarity, other.polarity) * near * SENSE_STEPS));
                let across = me.polarity.x * other.polarity.y - me.polarity.y * other.polarity.x;
                let held = clamp(shaped, 0.0, 1.0) * near;
                turn += i32(round(2.0 * across * dot(me.polarity, other.polarity) * held * SENSE_STEPS));
            }
        }
    }

    let total = f32(weight) / SENSE_STEPS;
    let grip_sum = f32(bond) / (3.0 * SENSE_STEPS);
    var c: Contact;
    c.force = vec2<f32>(force) / FORCE_STEPS;
    c.stiff = f32(stiff) / SENSE_STEPS;
    c.squeeze = f32(squeeze) / SENSE_STEPS;
    c.ride = f32(ride) / SENSE_STEPS;
    c.turn = f32(turn) / (SENSE_STEPS * (total + 0.5));
    c.carry = vec2<f32>(carry) * (dc / CARRY_STEPS);
    c.toward = pack2x16snorm(vec2<f32>(toward) / (SENSE_STEPS * (total + 1.0)));
    c.neighbours = pack4x8snorm(
        vec4<f32>(vec3<f32>(theirs), f32(aligned)) / (SENSE_STEPS * (total + 0.5)),
    );
    c.count = total / (total + 3.0);
    c.bond = grip_sum / (1.0 + abs(grip_sum));
    contacts[i] = c;
}
