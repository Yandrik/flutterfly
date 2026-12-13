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
};
// end FrameUniforms

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var fine_a_tex: texture_2d<f32>; // E, D_fine, Px, Py
@group(0) @binding(2) var fine_b_tex: texture_2d<f32>; // M0, M1, M2, D_corpse
@group(0) @binding(3) var med_tex: texture_2d<f32>;    // D_med, M3, M4, M5
@group(0) @binding(4) var coarse_tex: texture_2d<f32>; // M6, M7, Pcx, Pcy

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

// Uniform cubic B-spline (C2) value + analytic gradient via 16 textureLoads on the torus.
fn sample_bicubic(tex: texture_2d<f32>, world: vec2<f32>, channel: u32) -> FieldSample {
    let dim = vec2<i32>(textureDimensions(tex));
    let texels_per_world = vec2<f32>(dim) / u.world_size;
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
            let v = textureLoad(tex, ((q % dim) + dim) % dim, 0)[channel];
            s.value += w[i].x * w[j].y * v;
            s.grad += vec2<f32>(dw[i].x * w[j].y, w[i].x * dw[j].y) * v;
        }
    }
    s.grad *= texels_per_world;
    return s;
}

// Channels 0..8 are E, M0..M7 (also used by `contour_channels`).
const CH_DENSITY: u32 = 9u;
const CH_CORPSE: u32 = 10u;

fn sample_channel(ch: u32, world: vec2<f32>) -> FieldSample {
    if (ch == 0u) {
        return sample_bicubic(fine_a_tex, world, 0u);
    } else if (ch <= 3u) {
        return sample_bicubic(fine_b_tex, world, ch - 1u);
    } else if (ch <= 6u) {
        return sample_bicubic(med_tex, world, ch - 3u);
    } else if (ch == CH_DENSITY) {
        return sample_bicubic(fine_a_tex, world, 1u);
    } else if (ch == CH_CORPSE) {
        return sample_bicubic(fine_b_tex, world, 3u);
    }
    return sample_bicubic(coarse_tex, world, min(ch - 7u, 1u));
}

fn line_alpha(s: FieldSample, world_per_px: f32) -> f32 {
    let mag = abs(s.value) + LOG_EPS;
    let grad_mag = length(s.grad);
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
        if (ch > 8u) {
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
    let is_signed = ch >= 1u && ch <= 8u; // only the morphogens M0..M7 can be negative
    let value = sample_channel(ch, world_at(frag.xy)).value;
    return vec4<f32>(srgb_decode(heat_srgb(value, is_signed)), 1.0);
}

@fragment
fn fs_value(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(sample_channel(u.field_view - 1u, world_at(frag.xy)).value, 0.0, 0.0, 1.0);
}
