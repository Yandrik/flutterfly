// Anti-aliased isocontours of log(|field| + eps) for up to four channels.
// Output: premultiplied linear line colour (rgb) and coverage (a).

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
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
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

fn sample_channel(ch: u32, world: vec2<f32>) -> FieldSample {
    if (ch == 0u) {
        return sample_bicubic(fine_a_tex, world, 0u);
    } else if (ch <= 3u) {
        return sample_bicubic(fine_b_tex, world, ch - 1u);
    } else if (ch <= 6u) {
        return sample_bicubic(med_tex, world, ch - 3u);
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

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    var palette = array<vec3<f32>, 4>(
        vec3<f32>(0.62, 0.72, 0.24), // olive-gold
        vec3<f32>(0.22, 0.56, 0.96), // cobalt-cerulean
        vec3<f32>(0.18, 0.90, 0.85), // cyan-teal
        vec3<f32>(0.86, 0.28, 0.92), // magenta-violet
    );
    let world_per_internal_px = u.world_size
        / (min(u.viewport.x, u.viewport.y) * max(u.zoom, 1e-3));
    let world = u.cam + (frag.xy - 0.5 * u.viewport) * world_per_internal_px;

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
