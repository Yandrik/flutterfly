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

    // Contact adhesion, for the stress view: `adhesion_base`, `adhesion_strength`, the reach in
    // cell diameters (`adhesion_range` clamped as in contact.wgsl) and how third adhesion values
    // combine: 1, or -1 with `adhesion_complement`.
    adhesion_base: f32,
    adhesion_strength: f32,
    adhesion_reach: f32,
    adhesion_third: f32,
    field_native: u32,
    field_polar: u32,
    field_cic: u32,
    contours_fixed: u32,
    flutter_optics: u32,
    edge_mode: u32,
    core_scale: f32,
    halo_radius: f32,
    edge_fade: f32,
    mean_spacing: f32,
    _pad_style0: u32,
    _pad_style1: u32,
};
// end FrameUniforms

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var voronoi_color_tex: texture_2d<f32>;
@group(0) @binding(2) var voronoi_id_tex: texture_2d<u32>;
// Same r_norm as rt0.a but in f32: at 200x neighbouring pixels differ by ~1e-3, which f16
// quantises visibly once differentiated for the dome normals.
@group(0) @binding(3) var voronoi_depth_tex: texture_depth_2d;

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

// Only read by the stress view.
@group(0) @binding(4) var<storage, read> cells: array<Cell>;
@group(0) @binding(5) var<storage, read> adhesion: array<u32>;

const MODE_DOME: u32 = 1u;
const MODE_BRIGHTFIELD: u32 = 2u;
const MODE_STRESS: u32 = 4u;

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

// Stress view: how squeezed (red) and how stretched by its bonds (blue) the cell `id` is,
// recomputed from the positions of its Voronoi neighbours, found by sampling the id buffer on two
// rings around the cell centre. Every pixel of a cell samples the same rings, so the cell is one
// colour. Squeeze and tension follow the pair rule of contact.wgsl without the polarity shaping
// (see examples/tissue_metrics.rs, whose stress pictures use the same colours).
const STRESS_DIRS: u32 = 12u;
const BOND_RAMP: f32 = 0.2;

fn stress_color(p: vec2<i32>, id: u32) -> vec3<f32> {
    let me = cells[id - 1u];
    let mine = unpack4x8snorm(adhesion[id - 1u]).xyz;
    let g = u.world_size;
    let dc = u.cell_diameter_texels;
    let ppw = min(u.viewport.x, u.viewport.y) / g * max(u.zoom, 1e-3);
    let here = u.cam + (vec2<f32>(p) + 0.5 - 0.5 * u.viewport) / ppw;
    let raw = me.pos - here;
    let centre = vec2<f32>(p) + 0.5 + (raw - g * round(raw / g)) * ppw;
    let reach = u.adhesion_reach;

    var seen: array<u32, 24>;
    var count = 0u;
    var squeeze = 0.0;
    var tension = 0.0;
    for (var ring = 0u; ring < 2u; ring++) {
        let radius = select(0.8, 1.25, ring == 1u) * dc * ppw;
        for (var k = 0u; k < STRESS_DIRS; k++) {
            let angle = (f32(k) + 0.5 * f32(ring)) * 6.2831853 / f32(STRESS_DIRS);
            let q = vec2<i32>(floor(centre + radius * vec2<f32>(cos(angle), sin(angle))));
            let other = load_id(q);
            if (other == 0u || other == id) { continue; }
            var known = false;
            for (var s = 0u; s < count; s++) {
                known = known || seen[s] == other;
            }
            if (known) { continue; }
            seen[count] = other;
            count++;

            let d = cells[other - 1u].pos - me.pos;
            let s = length(d - g * round(d / g)) / dc;
            if (s >= reach) { continue; }
            squeeze += max(1.0 - s, 0.0);
            let theirs = unpack4x8snorm(adhesion[other - 1u]).xyz;
            let like = vec3<f32>(1.0, 1.0, u.adhesion_third);
            let affinity = clamp(u.adhesion_base + dot(mine, theirs * like), -1.0, 1.0);
            if (affinity > 0.0 && s >= 1.0) {
                let t = clamp((s - 1.0) / (reach - 1.0), 0.0, 1.0);
                tension += u.adhesion_strength * affinity * min((s - 1.0) / BOND_RAMP, 1.0)
                    * (1.0 - smoothstep(0.75, 1.0, t));
            }
        }
    }
    let sq = clamp(squeeze / 0.6, 0.0, 1.0);
    let te = clamp(tension / max(2.0 * u.adhesion_strength, 1e-3), 0.0, 1.0);
    let srgb = vec3<f32>(0.12 + 0.88 * sq, 0.12 + 0.3 * min(sq, te), 0.12 + 0.88 * te);
    return pow(srgb, vec3<f32>(2.2));
}

// Finite optical seams between actual neighbouring sites, never against empty space.
// The depth-tested site buffer replaces the browser's nearest-two jump-flood approximation.
// Sample candidate neighbours and evaluate the actual perpendicular bisector in screen pixels.
fn flutter_seam(p: vec2<i32>, id: u32) -> vec4<f32> {
    if (id == 0u || id > u.max_cells || u.seam_strength <= 0.0) { return vec4<f32>(0.0); }
    let ppw = min(u.viewport.x, u.viewport.y) / u.world_size * max(u.zoom, 1e-3);
    let world = u.cam + (vec2<f32>(p) + 0.5 - 0.5 * u.viewport) / ppw;
    let ca = cells[id - 1u];
    var a = ca.pos - world;
    a -= u.world_size * round(a / u.world_size);
    let raw_a = unpack4x8unorm(ca.flags_color).rgb;
    let rgb_a = raw_a * min(u.exposure, 1.0 / max(max(raw_a.r, raw_a.g), max(raw_a.b, 1e-5)));
    let reach = i32(clamp(u.mean_spacing * ppw * 0.5 * u.edge_fade + 2.0 * u.px_scale,
        2.0 * u.px_scale, 64.0 * u.px_scale));
    var best = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k++) {
        let angle = f32(k) * 0.7853981634;
        let offset = vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * f32(reach)));
        let other = load_id(p + offset);
        if (other == 0u || other == id || other > u.max_cells) { continue; }
        let cb = cells[other - 1u];
        var b = cb.pos - world;
        b -= u.world_size * round(b / u.world_size);
        let delta = (b - a) * ppw;
        let separation = length(delta);
        if (separation < 0.001) { continue; }
        let axis = delta / separation;
        let distance = abs(dot((a + b) * (0.5 * ppw), axis));
        let raw_b = unpack4x8unorm(cb.flags_color).rgb;
        let rgb_b = raw_b * min(u.exposure, 1.0 / max(max(raw_b.r, raw_b.g), max(raw_b.b, 1e-5)));
        var response = 1.0;
        if (u.edge_mode == 1u) { response = select(1.25, 0.04, ca.lineage_id == cb.lineage_id); }
        if (u.edge_mode == 2u) {
            response = 0.04 + 1.16 * smoothstep(0.06, 0.5, abs(bitcast<f32>(ca.hidden_packed[0]) - bitcast<f32>(cb.hidden_packed[0])));
        }
        if (u.edge_mode == 3u) { response = 0.04 + 1.16 * smoothstep(0.12, 0.58, length(rgb_a - rgb_b) * 0.5773503); }
        let width = max(u.px_scale, separation * 0.5 * u.edge_fade * response);
        let aa = 0.75 * u.px_scale;
        let fade = smoothstep(max(0.0, width - aa), width + aa, distance);
        let alpha = clamp(u.seam_strength * response, 0.0, 1.0) * (1.0 - fade);
        let light = pow(max(0.0, dot(axis, vec2<f32>(-0.47885213, 0.8778956))), 8.0);
        let rim = pow(max(0.0, 1.0 - distance / max(u.px_scale, width * 0.24)), 2.0);
        let tint = min(vec3<f32>(1.0), mix((rgb_a + rgb_b) * 0.5, rgb_a, fade) + vec3<f32>(light * rim * response * 0.12));
        if (alpha > best.a) { best = vec4<f32>(tint * alpha, alpha); }
    }
    return best;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let id = textureLoad(voronoi_id_tex, p, 0).r;
    if (u.flutter_optics != 0u) { return flutter_seam(p, id); }
    let brightfield = u.render_mode == MODE_BRIGHTFIELD;
    let backdrop = select(OBSIDIAN, BRIGHTFIELD_BG, brightfield);
    if (id == 0u) {
        return vec4<f32>(backdrop, 1.0);
    }

    var color = textureLoad(voronoi_color_tex, p, 0).rgb;
    if (u.render_mode == MODE_STRESS) {
        color = stress_color(p, id);
    }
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
        // Paraboloid dome: slope grows linearly with distance from the cell centre.
        let slope = 1.7 * r * u.splat_radius_cells;
        let n = normalize(vec3<f32>(dir * slope, 1.0));
        // Screen space (+y down): key light from the upper left, viewer along +z.
        let l = normalize(vec3<f32>(-0.50, -0.60, 0.72));
        let h = normalize(l + vec3<f32>(0.0, 0.0, 1.0));
        let diffuse = clamp(dot(n, l) * 0.85 + 0.15, 0.0, 1.0);
        let specular = pow(max(dot(n, h), 0.0), 56.0);
        let fresnel = pow(1.0 - n.z, 3.0);
        lit = color * (0.10 + 1.25 * diffuse) + color * fresnel * 0.45
            + vec3<f32>(0.90, 0.96, 1.0) * specular * 0.55;
        lit *= falloff;
    } else {
        lit = color * falloff * (1.0 + 0.30 * rim_proximity(p, id, cell_px));
    }
    return vec4<f32>(backdrop + lit * (1.0 - seam), 1.0);
}
