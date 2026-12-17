// Depth-tested Voronoi splats: depth = normalised distance to the cell centre, so the nearest
// cell wins every pixel. rt0 = (linear rgb, r_norm), rt1 = slot_id + 1 (0 = background).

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

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec3<f32>,
    @location(2) @interpolate(flat) id: u32,
};

struct FsOut {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
    @location(1) id: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) inst: u32) -> VsOut {
    var out: VsOut;
    out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.id = 0u;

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
    // Flutter's overview fill needs the nearest-site map to cover whole cells,
    // not just the smaller optical border radius. All sites use one shared
    // radius, so the depth comparison remains a true nearest-centre comparison.
    let footprint = min(u.mean_spacing, 2.0 * u.splat_radius_cells * u.cell_diameter_texels)
        * ppw / u.px_scale;
    let fill_active = u.flutter_optics != 0u && 1.0 - smoothstep(6.0, 14.0, footprint) > 0.001;
    let site_radius = max(u.splat_radius_cells * u.cell_diameter_texels,
        select(0.0, 1.5 * u.mean_spacing, fill_active));
    let radius = site_radius * ppw;
    let half_vp = 0.5 * u.viewport;
    if (!all(abs(d_px) <= half_vp + radius)) {
        return out;
    }

    let corner = quad_corner(vi);
    let p = (d_px + corner * radius) / half_vp;
    out.position = vec4<f32>(p.x, -p.y, 0.0, 1.0);
    out.uv = corner;
    if (u.flutter_optics == 0u) { out.color = cell_color(slot); }
    out.id = slot + 1u;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let r_norm = length(in.uv);
    if (r_norm > 1.0) {
        discard;
    }
    var out: FsOut;
    out.depth = r_norm;
    out.color = vec4<f32>(in.color, r_norm);
    out.id = in.id;
    return out;
}

// FLUTTER edge seeds and picking only need the nearest site ID and depth.
struct IdOut {
    @builtin(frag_depth) depth: f32,
    @location(0) id: u32,
};

@fragment
fn fs_id(in: VsOut) -> IdOut {
    let r_norm = length(in.uv);
    if (r_norm > 1.0) { discard; }
    return IdOut(r_norm, in.id);
}
