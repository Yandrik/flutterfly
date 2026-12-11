// ============================================================
// FLUTTER — rendering: energy-field heatmap (fullscreen quad)
// + instanced cell point sprites colored by lineage hue.
// All geometry comes from committed simulation state.
// ============================================================

const F: u32 = 8u; // must match common.wgsl

struct ViewParams {
    grid_size: u32,
    max_cells: u32,
    tick: u32,
    _pad0: u32,
    zoom: f32,        // clip-space scale factor
    show_field: f32,  // 0/1 toggle (raw vs heatmap)
    show_density: f32,// 0/1 density overlay
    _pad1: f32,
};

struct CellGpu {
    id_lo: u32,
    id_hi: u32,
    parent_lo: u32,
    parent_hi: u32,
    gen: u32,
    birth_ordinal: u32,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    energy: f32,
    age: u32,
    hue: f32,
    alive: u32,
    dead_flag: u32,
    child_slot: u32,
    _pad: u32,
    _pad2: u32,
    h0: f32, h1: f32, h2: f32, h3: f32,
    h4: f32, h5: f32, h6: f32, h7: f32,
    h8: f32, h9: f32, h10: f32, h11: f32,
    h12: f32, h13: f32, h14: f32, h15: f32,
    h16: f32, h17: f32, h18: f32, h19: f32,
    h20: f32, h21: f32, h22: f32, h23: f32,
    h24: f32, h25: f32, h26: f32, h27: f32,
    h28: f32, h29: f32, h30: f32, h31: f32,
};

@group(0) @binding(0) var<uniform> view: ViewParams;
@group(0) @binding(1) var<storage, read> cells: array<CellGpu>;
@group(0) @binding(2) var<storage, read> energy_field: array<f32>; // G*G*F

// ---------------- Field heatmap (fullscreen triangle) ----------------
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn field_vs(@builtin(vertex_index) vi: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(p[vi], 0.0, 1.0);
    out.uv = (p[vi] + 1.0) * 0.5;
    out.uv.y = 1.0 - out.uv.y; // grid row 0 at top
    return out;
}

@fragment
fn field_fs(v: VsOut) -> @location(0) vec4<f32> {
    let n = view.grid_size;
    let g = v.uv * f32(n);
    let ix = u32(clamp(i32(floor(g.x)), 0, i32(n) - 1));
    let iy = u32(clamp(i32(floor(g.y)), 0, i32(n) - 1));
    let e = energy_field[(iy * n + ix) * F + 0u];
    let d = energy_field[(iy * n + ix) * F + 1u];

    var col = vec3<f32>(0.015, 0.02, 0.045); // near-black microscope bg

    if view.show_field > 0.5 {
        // Energy: dark blue -> teal -> warm amber
        let t = clamp(e * 0.45, 0.0, 1.0);
        let c1 = vec3<f32>(0.02, 0.05, 0.14);
        let c2 = vec3<f32>(0.0, 0.30, 0.38);
        let c3 = vec3<f32>(0.90, 0.58, 0.16);
        col = mix(c1, c2, clamp(t * 2.0, 0.0, 1.0));
        col = mix(col, c3, clamp(t * 2.0 - 1.0, 0.0, 1.0));
    }

    if view.show_density > 0.5 {
        // Density overlay: additive magenta glow
        let dt = clamp(d * 0.35, 0.0, 1.0);
        col += vec3<f32>(0.55, 0.10, 0.45) * dt;
    }

    return vec4<f32>(col, 1.0);
}

// ---------------- Cells (instanced quads) ----------------
struct CellVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) hue: f32,
    @location(1) energy_n: f32,
};

fn hsv2rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = (h * 6.0 + vec3<f32>(0.0, 4.0, 2.0)) % 6.0;
    return v * clamp(min(k, vec3<f32>(4.0) - k), vec3<f32>(0.0), vec3<f32>(1.0)) * s
         + vec3<f32>(1.0 - s) * v;
}

@vertex
fn cell_vs(@builtin(vertex_index) vi: u32,
           @builtin(instance_index) inst: u32) -> CellVsOut {
    let c = cells[inst];
    let n = f32(view.grid_size);

    // Grid -> clip space, y flipped.
    var pos = vec2<f32>(c.x, c.y) / n * 2.0 - 1.0;
    pos.y = -pos.y;

    // Unit quad corner selection (naga needs constant indexing).
    var corner = vec2<f32>(-1.0, -1.0);
    if vi == 1u {
        corner = vec2<f32>(1.0, -1.0);
    } else if vi == 2u {
        corner = vec2<f32>(-1.0, 1.0);
    } else if vi == 3u {
        corner = vec2<f32>(1.0, 1.0);
    }
    let size = view.zoom / n * 2.0;
    pos += corner * size;

    var out: CellVsOut;
    out.pos = vec4<f32>(pos, 0.0, 1.0);
    out.hue = c.hue;
    out.energy_n = clamp(c.energy / 8.0, 0.0, 1.0);
    return out;
}

@fragment
fn cell_fs(v: CellVsOut) -> @location(0) vec4<f32> {
    // Soft round sprite with lineage hue; brightness by energy.
    // (Distance not interpolated here; quads are small — center glow
    //  approximated by vertex-driven falloff would need uv; keep flat.)
    let base = hsv2rgb(v.hue, 0.85, 1.0);
    let col = base * (0.45 + 0.55 * v.energy_n);
    return vec4<f32>(col, 0.9);
}