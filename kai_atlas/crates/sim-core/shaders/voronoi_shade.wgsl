// Shades the Voronoi G-buffer: stained glass, lit domes or brightfield absorption.

// Mirrors Rust `FrameUniforms` (layout::RenderUniforms + renderer-private tail).
// This block must stay identical in all render shaders (checked by a unit test).
struct FrameUniforms {
    cam: vec2<f32>,
    zoom: f32,
    world_size: f32,

    viewport: vec2<f32>,
    cell_diameter_texels: f32,
    splat_radius_cells: f32,

    bokeh_gamma: f32,
    seam_strength: f32,
    exposure: f32,
    bloom_strength: f32,

    bloom_threshold: f32,
    macro_gain: f32,
    voronoi_blend: f32,
    macro_blend: f32,

    contour_opacity: f32,
    contour_freq: f32,
    contour_grad_min: f32,
    contour_grad_max: f32,

    contour_channels: vec4<u32>,

    render_mode: u32,
    contours_enabled: u32,
    grid_size: u32,
    max_cells: u32,

    // Internal pixels per output pixel (1 = native, 2 = supersampled). Keeps seams, contour
    // lines and macro splats the same size in the final image.
    px_scale: f32,
    // Field heatmap: 0 = off, else 1 + channel (see `FieldView` in config.rs).
    field_view: u32,
    field_range: f32,
    field_opacity: f32,
};
// end FrameUniforms

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var voronoi_color_tex: texture_2d<f32>;
@group(0) @binding(2) var voronoi_id_tex: texture_2d<u32>;
// Same r_norm as rt0.a but in f32: at 200x neighbouring pixels differ by ~1e-3, which f16
// quantises visibly once differentiated for the dome normals.
@group(0) @binding(3) var voronoi_depth_tex: texture_depth_2d;

const MODE_DOME: u32 = 1u;
const MODE_BRIGHTFIELD: u32 = 2u;

// Keep both in sync with composite.wgsl.
const OBSIDIAN: vec3<f32> = vec3<f32>(0.0030, 0.0042, 0.0068);
// Linear-light value of the sRGB colour (0.94, 0.95, 0.93).
const BRIGHTFIELD_BG: vec3<f32> = vec3<f32>(0.86890, 0.89001, 0.84809);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Single oversized triangle covering the viewport.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn load_id(p: vec2<i32>) -> u32 {
    let hi = vec2<i32>(textureDimensions(voronoi_id_tex)) - 1;
    return textureLoad(voronoi_id_tex, clamp(p, vec2<i32>(0), hi), 0).r;
}

fn load_r(p: vec2<i32>) -> f32 {
    let hi = vec2<i32>(textureDimensions(voronoi_depth_tex)) - 1;
    return textureLoad(voronoi_depth_tex, clamp(p, vec2<i32>(0), hi), 0);
}

// 2-neighbour test: each border pixel pair is marked once, giving a 1 px line. Cell/background
// borders are no seams; the radial falloff already fades them out.
fn is_seam(p: vec2<i32>, id: u32) -> bool {
    let o = i32(max(round(u.px_scale), 1.0));
    let right = load_id(p + vec2<i32>(o, 0));
    let below = load_id(p + vec2<i32>(0, o));
    return (right != id && right != 0u) || (below != id && below != 0u);
}

// 0 in the cell interior .. 1 next to a neighbouring cell.
fn rim_proximity(p: vec2<i32>, id: u32, cell_px: f32) -> f32 {
    var dirs = array<vec2<f32>, 8>(
        vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
        vec2<f32>(0.707, 0.707), vec2<f32>(-0.707, 0.707),
        vec2<f32>(0.707, -0.707), vec2<f32>(-0.707, -0.707),
    );
    let reach = clamp(0.14 * cell_px, 1.5 * u.px_scale, 10.0 * u.px_scale);
    var hits = 0.0;
    for (var i = 0u; i < 8u; i++) {
        for (var ring = 1u; ring <= 3u; ring++) {
            let q = p + vec2<i32>(round(dirs[i] * reach * f32(ring) / 3.0));
            let other = load_id(q);
            hits += select(0.0, 1.0, other != id && other != 0u);
        }
    }
    return clamp(hits / 12.0, 0.0, 1.0);
}

// Gradient of r_norm per pixel, never differencing across a seam.
fn radial_gradient(p: vec2<i32>, id: u32, r: f32) -> vec2<f32> {
    var g = vec2<f32>(0.0);
    for (var axis = 0; axis < 2; axis++) {
        let e = select(vec2<i32>(0, 1), vec2<i32>(1, 0), axis == 0);
        let has_hi = load_id(p + e) == id;
        let has_lo = load_id(p - e) == id;
        let hi = select(r, load_r(p + e), has_hi);
        let lo = select(r, load_r(p - e), has_lo);
        let span = select(0.0, 1.0, has_hi) + select(0.0, 1.0, has_lo);
        g[axis] = (hi - lo) / max(span, 1.0);
    }
    return g;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let id = textureLoad(voronoi_id_tex, p, 0).r;
    let brightfield = u.render_mode == MODE_BRIGHTFIELD;
    let backdrop = select(OBSIDIAN, BRIGHTFIELD_BG, brightfield);
    if (id == 0u) {
        return vec4<f32>(backdrop, 1.0);
    }

    let color = textureLoad(voronoi_color_tex, p, 0).rgb;
    let r = load_r(p);
    let falloff = pow(clamp(1.0 - r, 0.0, 1.0), u.bokeh_gamma);
    let cell_px = min(u.viewport.x, u.viewport.y) / u.world_size * u.zoom * u.cell_diameter_texels;
    let seam = select(0.0, clamp(u.seam_strength, 0.0, 1.0), is_seam(p, id));

    if (brightfield) {
        // Beer-Lambert: pigment absorbs the complement of the cell colour.
        let tint = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
        let density = 2.1 * falloff;
        var col = backdrop * exp(-density * (1.06 - tint));
        // Refractive membrane: faint light fringe hugging a thin dark line.
        col *= 1.0 + 0.10 * falloff * rim_proximity(p, id, cell_px);
        col *= 1.0 - 0.75 * seam * sqrt(falloff);
        return vec4<f32>(col, 1.0);
    }

    var lit: vec3<f32>;
    if (u.render_mode == MODE_DOME) {
        let g = radial_gradient(p, id, r);
        let len = length(g);
        let dir = select(vec2<f32>(0.0), g / max(len, 1e-9), len > 1e-9);
        // Paraboloid dome: crisp glossy beads when sparse, polygonal domes when packed.
        let slope = 2.0 * r * u.splat_radius_cells;
        let n = normalize(vec3<f32>(dir * slope, 1.0));
        // Screen space (+y down): key light from the upper left, viewer along +z.
        let l = normalize(vec3<f32>(-0.50, -0.60, 0.72));
        let h = normalize(l + vec3<f32>(0.0, 0.0, 1.0));
        let diffuse = clamp(dot(n, l) * 0.85 + 0.15, 0.0, 1.0);
        let specular = pow(max(dot(n, h), 0.0), 64.0);
        let fresnel = pow(1.0 - n.z, 3.0);
        lit = color * (0.12 + 1.25 * diffuse) + color * fresnel * 0.45
            + vec3<f32>(0.92, 0.97, 1.0) * specular * 0.62;
        lit *= falloff;
    } else {
        lit = color * falloff * (1.0 + 0.30 * rim_proximity(p, id, cell_px));
    }
    return vec4<f32>(backdrop + lit * (1.0 - seam), 1.0);
}
