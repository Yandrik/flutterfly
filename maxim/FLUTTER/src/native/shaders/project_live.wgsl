// GPU-resident render projection: FLUTTER authoritative live-cell ABI -> renderer Cell ABI.
//
// This is deliberately a read-only projection. It consumes the same 80/96-byte per-slot
// `live` buffer that FLUTTER's existing observation path packs with live.wgsl, and writes
// Yannik's 64-byte renderer Cell. No authoritative simulation buffer is modified, and no
// per-cell data is read back to the CPU.
//
// Wire layout (u32 words per slot, from live.wgsl):
//   0 alive, 1 birth, 2 founder, 3 x(bits), 4 y(bits), 5 vx(bits), 6 vy(bits),
//   7 energy, 8 age, 9 generation, 10 last action, 11 reserved,
//   12..19 h[0..7] (f32 bits), 20..23 optional signed 8-bit identity lanes.

struct ProjectParams {
    cap: u32,
    live_words: u32,
    color_mode: u32,
    neural_gain: u32,   // bits of f32
    grid: u32,
    cell_stride_words: u32,
    action_offset: u32,
    _pad1: u32,
};

struct Cell {
    pos: vec2<f32>,
    vel: vec2<f32>,
    polarity: vec2<f32>,
    energy: f32,
    age: f32,
    hidden_packed: array<u32, 4>,
    traits_packed: array<u32, 2>,
    lineage_id: u32,
    flags_color: u32,
};

@group(0) @binding(0) var<uniform> p: ProjectParams;
@group(0) @binding(1) var<storage, read> live: array<u32>;
@group(0) @binding(2) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(3) var<storage, read> cell_words: array<u32>;

const ALIVE_BIT: u32 = 0x01000000u;

fn scale8(v: f32) -> u32 {
    return u32(clamp(v * 255.0 + 0.5, 0.0, 255.0));
}

fn pack_rgb(c: vec3<f32>) -> u32 {
    let q = vec3<u32>(scale8(c.r), scale8(c.g), scale8(c.b));
    return q.r | (q.g << 8u) | (q.b << 16u);
}

// Same HSL-like hue table used by FLUTTER's `rgbHue`: s=0.62, l=0.66.
fn golden_hue(founder: u32) -> f32 {
    // 0.38196668 turns per founder (137.508 degrees). Modular integer arithmetic avoids loss of hue precision.
    let millidegrees = ((founder % 30000u) * 137508u) % 360000u;
    return f32((millidegrees + 500u) / 1000u) / 360.0;
}

fn hue_rgb(hue: f32, sat: f32, val: f32) -> vec3<f32> {
    let r = clamp(abs(fract(hue) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    let g = clamp(abs(fract(hue + 2.0 / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    let b = clamp(abs(fract(hue + 1.0 / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    return vec3<f32>(val * ((1.0 - sat) + sat * r),
                     val * ((1.0 - sat) + sat * g),
                     val * ((1.0 - sat) + sat * b));
}

fn hsl_fixed(hue_turns: f32) -> vec3<f32> {
    // Exact arithmetic of the browser's `rgbHue` LUT (s = .62, l = .66), in turns.
    let h = fract(hue_turns) * 360.0;
    let s = 0.62;
    let l = 0.66;
    let a = s * min(l, 1.0 - l);
    let base = h / 30.0;
    let k0 = (base) % 12.0;
    let k8 = (8.0 + base) % 12.0;
    let k4 = (4.0 + base) % 12.0;
    let f0 = l - a * max(-1.0, min(min(k0 - 3.0, 9.0 - k0), 1.0));
    let f8 = l - a * max(-1.0, min(min(k8 - 3.0, 9.0 - k8), 1.0));
    let f4 = l - a * max(-1.0, min(min(k4 - 3.0, 9.0 - k4), 1.0));
    return vec3<f32>(f0, f8, f4);
}

fn signed_byte(word: u32, lane: u32) -> f32 {
    let q = i32((word >> (lane * 8u)) & 255u);
    let s = select(q, q - 256, q >= 128);
    return f32(s) / 127.0;
}

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= p.cap) { return; }
    let a = id * p.live_words;

    let alive = live[a];
    let founder = live[a + 2u];
    let energy_units = f32(live[a + 7u]);
    let generation = live[a + 9u];
    let x = bitcast<f32>(live[a + 3u]);
    let y = bitcast<f32>(live[a + 4u]);
    let vx = bitcast<f32>(live[a + 5u]);
    let vy = bitcast<f32>(live[a + 6u]);

    var h: array<f32, 8>;
    var identity_state: array<f32, 16>;
    for (var k = 0u; k < 8u; k++) { h[k] = bitcast<f32>(live[a + 12u + k]); }
    if (p.live_words >= 24u) {
        for (var k = 0u; k < 4u; k++) {
            let w = live[a + 20u + k];
            for (var lane = 0u; lane < 4u; lane++) {
                identity_state[k * 4u + lane] = signed_byte(w, lane);
            }
        }
    }

    let energy = clamp(energy_units / 4096.0, 0.0, 2.0);
    let activity = clamp((abs(h[0]) + abs(h[1]) + abs(h[2]) + abs(h[3])
                        + abs(h[4]) + abs(h[5]) + abs(h[6]) + abs(h[7])) / 8.0, 0.0, 1.0);

    var rgb = vec3<f32>(0.42);
    if (p.color_mode == 0u) {
        rgb = hsl_fixed(golden_hue(founder));
    } else if (p.color_mode == 1u) {
        // `neuralColorInto`: signed chroma of the first eight hidden activations.
        let c1 = clamp(0.45 * (0.7071 * h[0] - 0.5 * h[2] + 0.5 * h[3]
                    + 0.5 * h[4] - 0.5 * h[5] + 0.7071 * h[7]), -1.0, 1.0);
        let c2 = clamp(0.45 * (0.7071 * h[1] + 0.5 * h[2] + 0.5 * h[3]
                    + 0.5 * h[4] + 0.5 * h[5] - 0.7071 * h[6]), -1.0, 1.0);
        let gain = bitcast<f32>(p.neural_gain);
        let sat = clamp(length(vec2<f32>(c1, c2)) * gain, 0.0, 0.96);
        let hue = fract(atan2(c2, c1) / 6.2831853 + 1.0);
        let val = clamp(0.42 + 0.28 * sat + 0.18 * clamp(energy_units / 4096.0, 0.0, 1.0)
                        + 0.35 * activity, 0.26, 1.0);
        rgb = hue_rgb(hue, sat, val);
    } else if (p.color_mode == 2u && p.live_words >= 24u) {
        // `identityColorInto`: the 16-lane learned identity projection.
        let c1 = clamp(0.6 * (0.7071 * identity_state[0] - 0.5 * identity_state[2] + 0.5 * identity_state[3] + 0.5 * identity_state[4]
                    - 0.5 * identity_state[5] + 0.7071 * identity_state[7] + 0.35 * identity_state[8] - 0.35 * identity_state[9]
                    + 0.35 * identity_state[10] + 0.35 * identity_state[13] - 0.35 * identity_state[14] + 0.35 * identity_state[15]), -1.0, 1.0);
        let c2 = clamp(0.6 * (0.7071 * identity_state[1] + 0.5 * identity_state[2] + 0.5 * identity_state[3] + 0.5 * identity_state[4]
                    + 0.5 * identity_state[5] - 0.7071 * identity_state[6] + 0.35 * identity_state[8] + 0.35 * identity_state[9]
                    - 0.35 * identity_state[11] - 0.35 * identity_state[12] + 0.35 * identity_state[14]), -1.0, 1.0);
        let sat = clamp(length(vec2<f32>(c1, c2)) * 2.4, 0.0, 0.96);
        let hue = fract(atan2(c2, c1) / 6.2831853 + 1.0);
        let val = clamp(0.42 + 0.28 * sat + 0.18 * clamp(energy_units / 4096.0, 0.0, 1.0), 0.26, 1.0);
        rgb = hue_rgb(hue, sat, val);
    } else if (p.color_mode == 3u) {
        rgb = hsl_fixed(clamp(30.0 + 150.0 * clamp(energy_units / 8192.0, 0.0, 1.0), 0.0, 360.0) / 360.0);
    } else if (p.color_mode == 4u) {
        rgb = hsl_fixed(f32(((generation % 360u) * 37u) % 360u) / 360.0);
    } else if (p.color_mode == 5u) {
        rgb = hsl_fixed(fract(atan2(vy, vx) / 6.2831853 + 1.0));
    } else if (p.color_mode == 6u) {
        rgb = hsl_fixed((220.0 - 180.0 * clamp(f32(live[a + 8u]) / 3000.0, 0.0, 1.0)) / 360.0);
    } else if (p.color_mode == 7u) {
        rgb = vec3<f32>(0.58, 0.77, 0.78);
    } else if (p.color_mode == 8u) {
        let exchange = bitcast<f32>(cell_words[id * p.cell_stride_words + p.action_offset + 17u]);
        rgb = hsl_fixed(select(185.0, 35.0, exchange < 0.0) / 360.0);
    }

    var cell: Cell;
    cell.pos = vec2<f32>(x, y);
    cell.vel = vec2<f32>(vx, vy);
    cell.polarity = vec2<f32>(0.0);
    cell.energy = energy;
    cell.age = f32(live[a + 8u]);
    // Keep the original activity word; two previously unused render-only words hold
    // a signed activation signature for contrast. No genome, simulation or FLV layout changes.
    cell.hidden_packed = array<u32, 4>(bitcast<u32>(activity),
        pack4x8snorm(clamp(vec4<f32>(h[0], h[1], h[2], h[3]), vec4<f32>(-1.0), vec4<f32>(1.0))),
        pack4x8snorm(clamp(vec4<f32>(h[4], h[5], h[6], h[7]), vec4<f32>(-1.0), vec4<f32>(1.0))), 0u);
    // Preserve identity for picking from the exact projected frame.
    cell.traits_packed = array<u32, 2>(live[a + 1u], generation);
    cell.lineage_id = founder;
    let color = pack_rgb(rgb);
    cell.flags_color = select(color, color | ALIVE_BIT, alive != 0u);
    cells[id] = cell;
}
