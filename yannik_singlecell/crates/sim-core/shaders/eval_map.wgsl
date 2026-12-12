// 256x256 coarse evaluation map (spec section 7.2), driven by eval_map.rs.
//
// `bin_cells` scatters every live cell into per-bin integer accumulators, `resolve_bins` compacts
// them into one small readback record per bin. Everything is integer atomics and no subgroup
// operations are used, so the result does not depend on scheduling or wave size.

struct EvalUniforms {
    max_cells: u32,
    bins_per_texel: f32,  // 256 / grid_size
    pad0: u32,
    pad1: u32,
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

struct BinAccum {
    count: atomic<u32>,
    vx_fixed: atomic<i32>,
    vy_fixed: atomic<i32>,
    r_sum: atomic<u32>,
    g_sum: atomic<u32>,
    b_sum: atomic<u32>,
    speed_fixed: atomic<u32>,
    energy_fixed: atomic<u32>,
    // max of (energy_q10 << 22 | slot): the highest-energy cell, ties to the higher slot.
    dom_packed: atomic<u32>,
}

// Mirrors `EvalBin` in eval_map.rs.
struct EvalBin {
    count: u32,
    lineage: u32,
    vx_fixed: i32,
    vy_fixed: i32,
    speed_fixed: u32,
    energy_fixed: u32,
    rgb: u32,
}

@group(0) @binding(0) var<uniform> u: EvalUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> accum: array<BinAccum>;
@group(0) @binding(3) var<storage, read_write> bins: array<EvalBin>;

const ALIVE_BIT: u32 = 0x01000000u;
const MAP_SIZE: u32 = 256u;
const VEL_SCALE: f32 = 1024.0;
const ENERGY_SCALE: f32 = 256.0;
const SLOT_BITS: u32 = 22u;  // max_cells <= 2^22
const SLOT_MASK: u32 = 0x003FFFFFu;

@compute @workgroup_size(256)
fn bin_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= u.max_cells) { return; }
    let flags = cells[slot].flags_color;
    if ((flags & ALIVE_BIT) == 0u) { return; }

    let last = vec2<f32>(f32(MAP_SIZE - 1u));
    let b = vec2<u32>(clamp(floor(cells[slot].pos * u.bins_per_texel), vec2<f32>(0.0), last));
    let i = min(b.y * MAP_SIZE + b.x, MAP_SIZE * MAP_SIZE - 1u);

    let vel = clamp(cells[slot].vel, vec2<f32>(-32.0), vec2<f32>(32.0));
    let v = vec2<i32>(round(vel * VEL_SCALE));
    let energy = max(cells[slot].energy, 0.0);
    let energy_q10 = clamp(u32(min(energy * 128.0, 1023.0)), 1u, 1023u);

    atomicAdd(&accum[i].count, 1u);
    atomicAdd(&accum[i].vx_fixed, v.x);
    atomicAdd(&accum[i].vy_fixed, v.y);
    atomicAdd(&accum[i].r_sum, flags & 0xFFu);
    atomicAdd(&accum[i].g_sum, (flags >> 8u) & 0xFFu);
    atomicAdd(&accum[i].b_sum, (flags >> 16u) & 0xFFu);
    atomicAdd(&accum[i].speed_fixed, u32(round(length(vel) * VEL_SCALE)));
    atomicAdd(&accum[i].energy_fixed, u32(round(min(energy, 1024.0) * ENERGY_SCALE)));
    atomicMax(&accum[i].dom_packed, (energy_q10 << SLOT_BITS) | slot);
}

@compute @workgroup_size(256)
fn resolve_bins(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= MAP_SIZE * MAP_SIZE) { return; }
    let n = atomicLoad(&accum[i].count);
    if (n == 0u) {
        bins[i] = EvalBin(0u, 0u, 0, 0, 0u, 0u, 0u);
        return;
    }
    let dominant = atomicLoad(&accum[i].dom_packed) & SLOT_MASK;
    let rgb_sum = vec3<u32>(
        atomicLoad(&accum[i].r_sum), atomicLoad(&accum[i].g_sum), atomicLoad(&accum[i].b_sum),
    );
    let rgb = (rgb_sum + vec3<u32>(n / 2u)) / vec3<u32>(n);
    bins[i] = EvalBin(
        n,
        cells[dominant].lineage_id,
        atomicLoad(&accum[i].vx_fixed),
        atomicLoad(&accum[i].vy_fixed),
        atomicLoad(&accum[i].speed_fixed),
        atomicLoad(&accum[i].energy_fixed),
        rgb.x | (rgb.y << 8u) | (rgb.z << 16u),
    );
}
