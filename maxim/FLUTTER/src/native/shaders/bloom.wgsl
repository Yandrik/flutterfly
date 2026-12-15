// Half-resolution separable bloom: bright_downsample -> blur_h -> blur_v.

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
@group(0) @binding(1) var linear_sampler: sampler;
// bright_downsample inputs
@group(0) @binding(2) var macro_hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var voronoi_hdr_tex: texture_2d<f32>;
// blur_h / blur_v input
@group(0) @binding(4) var blur_src_tex: texture_2d<f32>;

const BLEND_EPS: f32 = 0.001;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Single oversized triangle covering the viewport.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

// Macro splats -> radiance: mean colour x saturating coverage. Dense cores then converge to the
// level of the Voronoi view instead of adding up to white. Keep identical in bloom + composite.
fn macro_coverage(weight: f32) -> f32 {
    return (1.0 - exp(-1.6 * weight)) * (1.0 + 0.10 * log(1.0 + weight)) / max(weight, 1e-4);
}

// Scene radiance at full-resolution uv; inputs whose pass was skipped hold stale data.
fn scene(uv: vec2<f32>) -> vec3<f32> {
    var c = vec3<f32>(0.0);
    if (u.macro_blend > BLEND_EPS) {
        let m = textureSampleLevel(macro_hdr_tex, linear_sampler, uv, 0.0);
        c += m.rgb * macro_coverage(m.a) * u.macro_blend;
    }
    if (u.voronoi_blend > BLEND_EPS) {
        c += textureSampleLevel(voronoi_hdr_tex, linear_sampler, uv, 0.0).rgb * u.voronoi_blend;
    }
    return c;
}

@fragment
fn bright_downsample(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // Each half-res texel covers full-res pixels 2i and 2i+1; four bilinear taps = 4x4 box.
    let center = frag.xy * 2.0;
    var c = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let o = vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
        c += scene((center + o) / u.viewport);
    }
    c *= 0.25;

    // Soft-knee threshold on the brightest channel, preserving hue.
    let level = max(c.r, max(c.g, c.b));
    let knee = max(0.5 * u.bloom_threshold, 1e-4);
    let soft = clamp(level - u.bloom_threshold + knee, 0.0, 2.0 * knee);
    let pass_level = max(level - u.bloom_threshold, soft * soft / (4.0 * knee));
    return vec4<f32>(c * max(pass_level, 0.0) / max(level, 1e-4), 1.0);
}

fn blur(frag: vec2<f32>, dir: vec2<f32>) -> vec4<f32> {
    let inv_size = 1.0 / vec2<f32>(textureDimensions(blur_src_tex));
    // Constant fraction of the image so native and supersampled renders match.
    let sigma = clamp(min(u.viewport.x, u.viewport.y) / 1080.0 * 4.5, 1.0, 14.0);
    let pairs = i32(ceil(sigma * 1.25));
    var sum = textureSampleLevel(blur_src_tex, linear_sampler, frag * inv_size, 0.0).rgb;
    var total = 1.0;
    for (var i = 0; i < pairs; i++) {
        // Merge texels 2i+1 and 2i+2 into one bilinear fetch.
        let a = f32(2 * i + 1);
        let b = a + 1.0;
        let wa = exp(-0.5 * a * a / (sigma * sigma));
        let wb = exp(-0.5 * b * b / (sigma * sigma));
        let w = wa + wb;
        let offset = dir * (a + wb / w);
        sum += w * textureSampleLevel(blur_src_tex, linear_sampler, (frag + offset) * inv_size, 0.0).rgb;
        sum += w * textureSampleLevel(blur_src_tex, linear_sampler, (frag - offset) * inv_size, 0.0).rgb;
        total += 2.0 * w;
    }
    return vec4<f32>(sum / total, 1.0);
}

@fragment
fn blur_h(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return blur(frag.xy, vec2<f32>(1.0, 0.0));
}

@fragment
fn blur_v(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return blur(frag.xy, vec2<f32>(0.0, 1.0));
}
