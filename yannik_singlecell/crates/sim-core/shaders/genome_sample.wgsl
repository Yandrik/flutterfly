// Gathers the genomes of a random sample of live cells, driven by genome_sample.rs.
//
// Every live cell is taken with the same chance, `wanted / live_count`, decided by a hash of its
// slot and the sample's seed, so the sample is uniform over the live cells whatever their slots.
// Taken cells are appended in no particular order; the CPU sorts them by slot.

struct Params {
    max_cells: u32,
    // Slots held by `weights_lo`; the rest are in `weights_hi`.
    half: u32,
    words: u32,
    capacity: u32,
    wanted: u32,
    seed: u32,
    pad0: u32,
    pad1: u32,
}

// Record of one taken cell, followed by its `words` genome words.
const HEADER_WORDS: u32 = 5u;
// `Cell` in layout.rs, as u32 words: pos at 0 and 1, lineage_id at 14, flags_color at 15.
const CELL_WORDS: u32 = 16u;
const ALIVE_BIT: u32 = 0x01000000u;

struct Sample {
    taken: atomic<u32>,
    live: u32,
    pad0: u32,
    pad1: u32,
    data: array<u32>,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> stats: array<u32>;
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(3) var<storage, read> weights_lo: array<u32>;
@group(0) @binding(4) var<storage, read> weights_hi: array<u32>;
@group(0) @binding(5) var<storage, read_write> sample: Sample;

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    // SimStats.live_count, the first word of the stats.
    let live = stats[0];
    if (slot == 0u) { sample.live = live; }
    if (slot >= p.max_cells) { return; }
    let base = slot * CELL_WORDS;
    let flags = cells[base + 15u];
    if ((flags & ALIVE_BIT) == 0u) { return; }

    let share = min(1.0, f32(p.wanted) / f32(max(live, 1u)));
    let r = pcg(slot ^ pcg(p.seed));
    if (f32(r >> 8u) >= share * 16777216.0) { return; }
    let index = atomicAdd(&sample.taken, 1u);
    if (index >= p.capacity) { return; }

    let o = index * (HEADER_WORDS + p.words);
    sample.data[o] = slot;
    sample.data[o + 1u] = cells[base];
    sample.data[o + 2u] = cells[base + 1u];
    sample.data[o + 3u] = cells[base + 14u];
    sample.data[o + 4u] = flags;
    let g = o + HEADER_WORDS;
    if (slot < p.half) {
        for (var w = 0u; w < p.words; w++) {
            sample.data[g + w] = weights_lo[w * p.half + slot];
        }
    } else {
        let hi_slots = p.max_cells - p.half;
        let column = slot - p.half;
        for (var w = 0u; w < p.words; w++) {
            sample.data[g + w] = weights_hi[w * hi_slots + column];
        }
    }
}
