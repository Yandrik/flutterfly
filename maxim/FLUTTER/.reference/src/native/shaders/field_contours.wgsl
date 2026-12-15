// World-field overlays.
//   fs_main  : anti-aliased isocontours of log(|field| + eps) for up to four channels.
//              Output: premultiplied linear line colour (rgb) and coverage (a).
//   fs_heat  : heatmap of the single field `u.field_view`. Output: display-linear colour.
//   fs_value : raw value of that field, read back on the CPU to pick the colour range.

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
struct Texel { v: array<i32, 16> };
@group(0) @binding(1) var<storage, read> fields: array<Texel>;

const LOG_EPS: f32 = 1e-3;
const LINE_WIDTH_PX: f32 = 1.2;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Single oversized triangle covering the viewport.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

struct FieldSample {
    value: f32,
    grad: vec2<f32>, // per world unit (fine texel)
};

fn field_stride(channel: u32) -> u32 {
    if u.field_native == 1u && channel >= 6u && channel <= 14u
        && !(u.field_polar == 1u && channel >= 13u) {
        return select(8u, 2u, channel <= 10u);
    }
    return 1u;
}

fn wrap(v: i32, dim: i32) -> u32 {
    return u32(((v % dim) + dim) % dim);
}

fn field_value(channel: u32, xy: vec2<i32>, dim: i32, stride: u32) -> f32 {
    let fine = u.grid_size * u.grid_size;
    let base = select(0u, fine, stride == 2u)
        + select(0u, fine + fine / 4u, stride == 8u);
    let index = base + wrap(xy.y, dim) * u32(dim) + wrap(xy.x, dim);
    let value = f32(fields[index].v[channel]) / f32(stride * stride);
    if channel == 1u && u.field_cic == 1u {
        return f32(fields[index].v[channel]) / 256.0;
    }
    return value;
}

// Uniform cubic B-spline (C2) value + analytic gradient over FLUTTER's toroidal field storage.
fn sample_bicubic(channel: u32, world: vec2<f32>) -> FieldSample {
    let stride = field_stride(channel);
    let dim = i32(u.grid_size / stride);
    let texels_per_world = vec2<f32>(f32(dim) / u.world_size);
    let p = world * texels_per_world - 0.5;
    let base = floor(p);
    let f = p - base;
    let g = 1.0 - f;

    var w = array<vec2<f32>, 4>(
        g * g * g / 6.0,
        (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0,
        (3.0 * g * g * g - 6.0 * g * g + 4.0) / 6.0,
        f * f * f / 6.0,
    );
    var dw = array<vec2<f32>, 4>(
        -0.5 * g * g,
        1.5 * f * f - 2.0 * f,
        2.0 * g - 1.5 * g * g,
        0.5 * f * f,
    );

    var s: FieldSample;
    s.value = 0.0;
    s.grad = vec2<f32>(0.0);
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let q = vec2<i32>(base) + vec2<i32>(i - 1, j - 1);
            let v = field_value(channel, q, dim, stride);
            s.value += w[i].x * w[j].y * v;
            s.grad += vec2<f32>(dw[i].x * w[j].y, w[i].x * dw[j].y) * v;
        }
    }
    s.grad *= texels_per_world;
    return s;
}

fn sample_channel(ch: u32, world: vec2<f32>) -> FieldSample {
    return sample_bicubic(ch, world);
}

fn line_alpha(s: FieldSample, world_per_px: f32) -> f32 {
    let grad_mag = length(s.grad);
    if (u.contours_fixed == 1u) {
        let value_per_px = grad_mag * world_per_px;
        if (value_per_px <= 1e-9) { return 0.0; }
        let ramp = 1.0 / u.px_scale;
        let lo = u.contour_grad_min;
        let plateau = smoothstep(lo, max(u.contour_grad_max, lo + 1e-6), grad_mag);
        var coverage = 0.0;
        for (var i = 0u; i < 4u; i++) {
            let level = 8.0 * pow(4.0, f32(i));
            let dist_px = abs(abs(s.value) - level) / value_per_px;
            coverage = max(coverage, clamp((0.5 * LINE_WIDTH_PX - dist_px) / ramp + 0.5, 0.0, 1.0));
        }
        return coverage * plateau;
    }
    let mag = abs(s.value) + LOG_EPS;
    let level = log(mag) * u.contour_freq;
    // |d level / d output pixel|, from the analytic gradient (no dFdx blockiness).
    let level_per_px = max(grad_mag / mag * u.contour_freq * world_per_px, 1e-9);
    let dist_px = abs(fract(level - 0.5) - 0.5) / level_per_px;
    // AA ramp is one internal pixel wide, i.e. 1 / px_scale output pixels.
    let ramp = 1.0 / u.px_scale;
    let coverage = clamp((0.5 * LINE_WIDTH_PX - dist_px) / ramp + 0.5, 0.0, 1.0);
    // Rings closer than ~3 px would merge into a solid fill or moire: fade them out.
    let crowding = 1.0 - smoothstep(0.20, 0.45, level_per_px);
    let lo = u.contour_grad_min;
    let plateau = smoothstep(lo, max(u.contour_grad_max, lo + 1e-6), grad_mag);
    return coverage * crowding * plateau;
}

fn world_per_pixel() -> f32 {
    return u.world_size / (min(u.viewport.x, u.viewport.y) * max(u.zoom, 1e-3));
}

fn world_at(frag: vec2<f32>) -> vec2<f32> {
    return u.cam + (frag - 0.5 * u.viewport) * world_per_pixel();
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    var palette = array<vec3<f32>, 4>(
        vec3<f32>(0.62, 0.72, 0.24), // olive-gold
        vec3<f32>(0.22, 0.56, 0.96), // cobalt-cerulean
        vec3<f32>(0.18, 0.90, 0.85), // cyan-teal
        vec3<f32>(0.86, 0.28, 0.92), // magenta-violet
    );
    let world_per_internal_px = world_per_pixel();
    let world = world_at(frag.xy);

    var acc = vec4<f32>(0.0);
    for (var slot = 0u; slot < 4u; slot++) {
        let ch = u.contour_channels[slot];
        if (ch > 15u) {
            continue; // out-of-range channel = slot disabled
        }
        let a = line_alpha(sample_channel(ch, world), world_per_internal_px * u.px_scale);
        let src = vec4<f32>(pow(palette[slot], vec3<f32>(2.2)), 1.0) * a;
        acc = src + acc * (1.0 - a);
    }
    return acc;
}

// --- Heatmap -------------------------------------------------------------------------------------

const MODE_BRIGHTFIELD: u32 = 2u;

// Colour stops in sRGB, interpolated in sRGB like the CSS gradient of the dashboard legend.
// Keep the stops and HEAT_CURVE in sync with dashboard/src/field.ts.
const DARK_ZERO: vec3<f32> = vec3<f32>(0.027, 0.035, 0.051);
const LIGHT_ZERO: vec3<f32> = vec3<f32>(0.941, 0.949, 0.929);
// Values are compressed as asinh(HEAT_CURVE * v / range) / asinh(HEAT_CURVE): typical field
// values are 10-20x below the peaks and would be invisible on a linear scale.
const HEAT_CURVE: f32 = 20.0;

fn ramp(zero: vec3<f32>, middle: vec3<f32>, end: vec3<f32>, t: f32) -> vec3<f32> {
    return select(mix(middle, end, 2.0 * t - 1.0), mix(zero, middle, 2.0 * t), t < 0.5);
}

fn heat_srgb(value: f32, is_signed: bool) -> vec3<f32> {
    let x = HEAT_CURVE * value / max(u.field_range, 1e-6);
    let t = clamp(asinh(x) / asinh(HEAT_CURVE), -1.0, 1.0);
    if (u.render_mode == MODE_BRIGHTFIELD) {
        if (!is_signed) {
            return ramp(LIGHT_ZERO, vec3<f32>(0.365, 0.710, 0.561), vec3<f32>(0.035, 0.278, 0.212), max(t, 0.0));
        } else if (t < 0.0) {
            return ramp(LIGHT_ZERO, vec3<f32>(0.451, 0.663, 0.902), vec3<f32>(0.055, 0.227, 0.541), -t);
        }
        return ramp(LIGHT_ZERO, vec3<f32>(0.929, 0.627, 0.384), vec3<f32>(0.557, 0.196, 0.016), t);
    }
    if (!is_signed) {
        return ramp(DARK_ZERO, vec3<f32>(0.106, 0.525, 0.400), vec3<f32>(0.914, 0.976, 0.678), max(t, 0.0));
    } else if (t < 0.0) {
        return ramp(DARK_ZERO, vec3<f32>(0.129, 0.420, 0.816), vec3<f32>(0.647, 0.863, 1.000), -t);
    }
    return ramp(DARK_ZERO, vec3<f32>(0.808, 0.365, 0.078), vec3<f32>(1.000, 0.851, 0.557), t);
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_heat(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let ch = u.field_view - 1u;
    let is_signed = ch >= 2u && ch <= 14u;
    let value = sample_channel(ch, world_at(frag.xy)).value;
    return vec4<f32>(srgb_decode(heat_srgb(value, is_signed)), 1.0);
}

@fragment
fn fs_value(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_channel(u.field_view - 1u, world_at(frag.xy)).value, 0.0, 0.0, 1.0);
}
