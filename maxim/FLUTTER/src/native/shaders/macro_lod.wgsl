// Macro LOD (zoom < ~4x): additive, energy-conserving Gaussian splats into Rgba16Float.
// rgb = summed linear colour, a = summed weight (used as optical density in brightfield).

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

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
// Adhesion values and polarity bias every cell showed on the last tick (4 x snorm8).
@group(0) @binding(2) var<storage, read> adhesion: array<u32>;
@group(0) @binding(3) var<storage, read> visible_slots: array<u32>;

const ALIVE_BIT: u32 = 0x01000000u;
// Instance layout: instance = (image_y * IMAGE_STRIDE + image_x) * max_cells + slot.
const IMAGE_STRIDE: u32 = 8u;

fn pixels_per_world() -> f32 {
    return min(u.viewport.x, u.viewport.y) / u.world_size * max(u.zoom, 1e-3);
}

// Offset from the camera to the k-th nearest toroidal image along one axis (k = 0: nearest).
fn image_offset(delta: f32, k: u32) -> f32 {
    let g = u.world_size;
    let d = delta - g * round(delta / g);
    let away = select(-1.0, 1.0, d < 0.0);
    let side = select(-away, away, (k & 1u) == 1u);
    return d + side * f32((k + 1u) / 2u) * g;
}

fn quad_corner(vi: u32) -> vec2<f32> {
    // Four-vertex strip: same two triangles, no duplicate vertex invocations.
    return vec2<f32>(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
}

const MODE_ADHESION: u32 = 3u;
const MODE_STRESS: u32 = 4u;

// Live cell colour in linear light. The engine already encodes energy in the colour value, so
// this only adds a mild emphasis. The adhesion view maps the three adhesion values straight to
// red, green and blue, whatever the lineage and energy; the stress view is coloured in
// voronoi_shade.wgsl and shows plain grey until then.
fn cell_color(slot: u32) -> vec3<f32> {
    if (u.render_mode == MODE_ADHESION) {
        let a = unpack4x8snorm(adhesion[slot]).xyz;
        return pow(clamp(0.5 + 0.5 * a, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    }
    if (u.render_mode == MODE_STRESS) {
        return vec3<f32>(0.12);
    }
    let c = cells[slot];
    let srgb = unpack4x8unorm(c.flags_color).rgb;
    let brightness = mix(0.80, 1.15, clamp(c.energy * 0.5, 0.0, 1.0));
    return pow(srgb, vec3<f32>(2.2)) * brightness;
}

// Smallest 1/e^2 radius in output pixels. At sigma ~= 0.68 px the pixel-grid sum of a Gaussian
// is constant to ~0.03 %, so moving sub-pixel cells cannot shimmer.
const MIN_RADIUS_PX: f32 = 1.35;
const RADIUS_CELLS: f32 = 0.8;
// Quad half-size in units of the 1/e^2 radius (tail at the edge: exp(-2 * 1.6^2) = 0.6 %).
const EXTENT: f32 = 1.6;
// Brings the mean level in line with the Voronoi view so the 3x-6x crossfade is seamless.
const LEVEL: f32 = 0.62;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) shape: vec4<f32>,
};

fn cell_vertex(vi: u32, inst: u32, core_only: bool) -> VsOut {
    var out: VsOut;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    out.shape = vec4<f32>(0.0);

    var slot = inst % u.max_cells;
    var image = inst / u.max_cells;
    // Zero means direct draw. Compact instances preserve image and slot order.
    if (u._pad_style0 != 0u) {
        let count = max(1u,visible_slots[0]);
        slot = visible_slots[1u + inst % count];
        let tile = inst / count;
        image = (tile / u._pad_style0) * IMAGE_STRIDE + tile % u._pad_style0;
    }
    if ((cells[slot].flags_color & ALIVE_BIT) == 0u) {
        return out;
    }

    let ppw = pixels_per_world();
    let delta = cells[slot].pos - u.cam;
    let d_px = ppw * vec2<f32>(
        image_offset(delta.x, image % IMAGE_STRIDE),
        image_offset(delta.y, image / IMAGE_STRIDE),
    );
    // Original FLUTTER optical model: energy-scaled sharp core and finite, same-colour halo.
    // The legacy 640-unit logical microscope is scaled to the actual framebuffer height.
    if (u.flutter_optics != 0u) {
        let c = cells[slot];
        let e = clamp(c.energy * 0.5, 0.0, 1.0);
        let spacing = u.mean_spacing * ppw;
        let logical_scale = min(u.viewport.x, u.viewport.y) / 640.0;
        let core = max(0.32 * logical_scale, min(spacing * 0.42,
            spacing * (0.05 + 0.20 * sqrt(e)) * u.core_scale));
        let halo = max(core * 1.45, ppw * u.halo_radius * (0.55 + 0.45 * sqrt(e)));
        // At tiny projected radii use a flux-normalized Gaussian instead of
        // a hard subpixel disk. The peer macro renderer uses the same principle.
        let stable_radius = max(core, 1.35 * u.px_scale);
        let stable_mix = 1.0 - smoothstep(0.65, 1.6, core / u.px_scale);
        let extent = select(max(core, halo), max(core, stable_radius * 1.6), core_only) + u.px_scale;
        let half_vp = 0.5 * u.viewport;
        if (!all(abs(d_px) <= half_vp + extent)) { return out; }
        let rgb = unpack4x8unorm(c.flags_color).rgb;
        let gain = min(u.exposure, 1.0 / max(max(rgb.r, rgb.g), max(rgb.b, 1e-5)));
        let speed = clamp(length(c.vel) / 0.35, 0.0, 1.0);
        let core_alpha = min(1.0, 0.92 * u.exposure);
        let halo_alpha = min(1.0, u.bloom_strength * (0.28 + 0.42 * e + 0.30 * speed) * u.exposure);
        let corner = quad_corner(vi);
        let pos = (d_px + corner * extent) / half_vp;
        out.position = vec4<f32>(pos.x, -pos.y, 0.0, 1.0);
        out.uv = corner;
        out.color = vec4<f32>(rgb * gain, 1.0);
        out.shape = select(vec4<f32>(core / extent, halo / extent, core_alpha, halo_alpha),
            vec4<f32>(core / extent, stable_radius / extent, core_alpha, stable_mix), core_only);
        return out;
    }
    let radius = max(MIN_RADIUS_PX * u.px_scale, RADIUS_CELLS * u.cell_diameter_texels * ppw);
    let half_size = radius * EXTENT;
    let half_vp = 0.5 * u.viewport;
    if (!all(abs(d_px) <= half_vp + half_size)) {
        return out;
    }

    // Amplitude such that a uniform world at 80 % slot occupancy sums to LEVEL * macro_gain,
    // independent of zoom, resolution and cell count. Integral of exp(-2 r^2 / R^2) = pi R^2 / 2.
    let ref_density = 0.8 * f32(u.max_cells) / (u.world_size * u.world_size);
    let amplitude = LEVEL * u.macro_gain * ppw * ppw
        / (ref_density * 1.5707963 * radius * radius);

    let corner = quad_corner(vi) * EXTENT;
    let p = (d_px + corner * radius) / half_vp;
    out.position = vec4<f32>(p.x, -p.y, 0.0, 1.0);
    out.uv = corner;
    out.color = vec4<f32>(cell_color(slot), 1.0) * amplitude;
    return out;
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    return cell_vertex(vi, inst, false);
}

@vertex
fn vs_core(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    return cell_vertex(vi, inst, true);
}

// Original peer density splats remain additive. FLUTTER draws all finite halos first,
// then all opaque/antialiased cores, using premultiplied alpha blending in each pass.
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color * exp(-2.0 * dot(in.uv, in.uv));
}

@fragment
fn fs_halo(in: VsOut) -> @location(0) vec4<f32> {
    let d = length(in.uv) / max(in.shape.y, 1e-5);
    let a = exp(-3.7 * d * d) * pow(max(0.0, 1.0 - d), 1.25) * in.shape.w;
    return vec4<f32>(in.color.rgb * a, a);
}

@fragment
fn fs_core(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    let aa = max(0.5 * length(fwidth(in.uv)), 1e-5);
    let disk = 1.0 - smoothstep(max(0.0, in.shape.x - aa), in.shape.x + aa, r);
    let ratio = in.shape.x / max(in.shape.y, 1e-5);
    let d = r / max(in.shape.y, 1e-5);
    // Gaussian integral = pi*R^2/2; preserve approximate disk flux instead
    // of brightening every tiny cell to a full opaque minimum-size dot.
    let gaussian = min(1.0, 2.0 * ratio * ratio) * exp(-2.0 * d * d)
        * (1.0 - smoothstep(1.45, 1.6, d));
    let a = mix(disk, gaussian, in.shape.w) * in.shape.z;
    return vec4<f32>(in.color.rgb * a, a);
}
