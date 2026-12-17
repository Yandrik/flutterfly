// Final composite: LOD crossfade + bloom + contours -> exposure -> ACES -> field heatmap -> output
// encoding.
//   fs_linear      : *Srgb targets (hardware encodes)
//   fs_srgb        : non-sRGB targets (shader encodes)
//   fs_srgb_box2x  : fs_srgb at half the internal resolution with a linear-light 2x2 box filter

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
@group(0) @binding(2) var macro_hdr_tex: texture_2d<f32>;
@group(0) @binding(3) var voronoi_hdr_tex: texture_2d<f32>;
@group(0) @binding(4) var contour_tex: texture_2d<f32>; // holds the heatmap while it is on
@group(0) @binding(6) var<storage, read> food: array<u32>;
@group(0) @binding(5) var bloom_tex: texture_2d<f32>;

const MODE_BRIGHTFIELD: u32 = 2u;
// Passes at or below this weight are skipped on the CPU side; their textures are stale.
const BLEND_EPS: f32 = 0.001;

// Keep both in sync with voronoi_shade.wgsl.
const OBSIDIAN: vec3<f32> = vec3<f32>(0.0030, 0.0042, 0.0068);
// Linear-light value of the sRGB colour (0.94, 0.95, 0.93).
const BRIGHTFIELD_BG: vec3<f32> = vec3<f32>(0.86890, 0.89001, 0.84809);
// RenderConfig's default exposure leaves the brightfield background at its nominal value.
const BRIGHTFIELD_REF_EXPOSURE: f32 = 1.15;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Single oversized triangle covering the viewport.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let y = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14);
    return clamp(y, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow(max((c + 0.055) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4)),
        c / 12.92, c <= vec3<f32>(0.04045));
}

// Macro splats -> radiance: mean colour x saturating coverage. Dense cores then converge to the
// level of the Voronoi view instead of adding up to white. Keep identical in bloom + composite.
fn macro_coverage(weight: f32) -> f32 {
    return (1.0 - exp(-1.6 * weight)) * (1.0 + 0.10 * log(1.0 + weight)) / max(weight, 1e-4);
}

// Share of their saturation that cells keep under the field heatmap, so that both stay readable.
const FIELD_CELL_SATURATION: f32 = 0.35;

// Display-linear colour of one internal pixel.
fn shade(pixel: vec2<i32>) -> vec3<f32> {
    var picture = shade_cells(pixel);
    if (arrayLength(&food) > 1u) {
        let scale = u.world_size / (min(u.viewport.x, u.viewport.y) * max(u.zoom, 1e-3));
        let world = u.cam + (vec2<f32>(pixel) + 0.5 - 0.5 * u.viewport) * scale;
        // A pellet can straddle a texel edge. Check the nearest four centres, wrapping
        // their indices but measuring distance in the local, unwrapped coordinates.
        let base = vec2<i32>(floor(world - 0.5));
        let n = i32(u.grid_size);
        let edge = clamp(0.5 * scale * u.px_scale, 0.01, 0.26);
        var opacity = 0.0;
        for (var y = 0; y <= 1; y++) {
            for (var x = 0; x <= 1; x++) {
                let bin = base + vec2<i32>(x, y);
                let wrapped = ((bin % n) + n) % n;
                let word = food[u32(wrapped.y * n + wrapped.x)];
                if (word == 0u) { continue; }
                let offset = unpack4x8snorm(word).zw * (127.0 / 256.0);
                let r = length(world - vec2<f32>(bin) - 0.5 - offset);
                let disc = 1.0 - smoothstep(0.20 - edge, 0.20 + edge, r);
                let life = f32(word & 1023u) / 512.0;
                opacity = max(opacity, disc * (0.25 + 0.38 * life));
            }
        }
        let grey = select(0.115, 0.46, u.render_mode == MODE_BRIGHTFIELD);
        picture = mix(picture, vec3<f32>(grey), opacity);
    }
    if (u.field_view == 0u) {
        return picture;
    }
    // Blended after tone mapping, so the colours match the legend.
    let p = clamp(pixel, vec2<i32>(0), vec2<i32>(u.viewport) - 1);
    let heat = textureLoad(contour_tex, p, 0).rgb;
    let grey = vec3<f32>(dot(picture, vec3<f32>(0.2126, 0.7152, 0.0722)));
    let cells = mix(grey, picture, FIELD_CELL_SATURATION);
    return mix(cells, heat, clamp(u.field_opacity, 0.0, 1.0));
}

fn shade_cells(pixel: vec2<i32>) -> vec3<f32> {
    let p = clamp(pixel, vec2<i32>(0), vec2<i32>(u.viewport) - 1);
    let brightfield = u.render_mode == MODE_BRIGHTFIELD;

    if (u.flutter_optics != 0u) {
        // Composite in the original microscope's display colour space. No global bloom,
        // Gaussian density mapping or filmic curve: dark gaps remain genuinely dark.
        var picture = vec3<f32>(16.0, 24.0, 35.0) / 255.0;
        if (u.voronoi_blend > BLEND_EPS) {
            let seam = textureLoad(voronoi_hdr_tex, p, 0);
            picture = picture * (1.0 - seam.a * u.voronoi_blend) + seam.rgb * u.voronoi_blend;
        }
        let m = textureLoad(macro_hdr_tex, p, 0);
        picture = picture * (1.0 - clamp(m.a, 0.0, 1.0)) + m.rgb;
        var display_linear = srgb_decode(clamp(picture, vec3<f32>(0.0), vec3<f32>(1.0)));
        if (u.contours_enabled != 0u) {
            let line = textureLoad(contour_tex, p, 0);
            let opacity = clamp(u.contour_opacity, 0.0, 1.0);
            display_linear = display_linear * (1.0 - line.a * opacity) + line.rgb * opacity;
        }
        return clamp(display_linear, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    var hdr = vec3<f32>(0.0);
    if (u.macro_blend > BLEND_EPS) {
        let m = textureLoad(macro_hdr_tex, p, 0);
        if (brightfield) {
            // a - rgb = summed (1 - colour): per-channel optical density.
            let od = 1.7 * macro_coverage(m.a) * max(m.aaa * 1.06 - m.rgb, vec3<f32>(0.0));
            hdr += BRIGHTFIELD_BG * exp(-od) * u.macro_blend;
        } else {
            hdr += (OBSIDIAN + m.rgb * macro_coverage(m.a)) * u.macro_blend;
        }
    }
    if (u.voronoi_blend > BLEND_EPS) {
        hdr += textureLoad(voronoi_hdr_tex, p, 0).rgb * u.voronoi_blend;
    }
    if (!brightfield && u.bloom_strength > BLEND_EPS) {
        let uv = (vec2<f32>(p) + 0.5) / u.viewport;
        hdr += textureSampleLevel(bloom_tex, linear_sampler, uv, 0.0).rgb * u.bloom_strength;
    }
    if (u.contours_enabled != 0u) {
        let line = textureLoad(contour_tex, p, 0);
        let opacity = clamp(u.contour_opacity, 0.0, 1.0);
        let ink = select(1.0, 0.30, brightfield);
        hdr = hdr * (1.0 - line.a * opacity) + line.rgb * opacity * ink;
    }

    if (brightfield) {
        // Transmitted light is already display-referred; a filmic curve would grey the paper.
        return clamp(hdr * u.exposure / BRIGHTFIELD_REF_EXPOSURE, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return aces_filmic(hdr * u.exposure);
}

@fragment
fn fs_linear(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(shade(vec2<i32>(frag.xy)), 1.0);
}

@fragment
fn fs_srgb(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(srgb_encode(shade(vec2<i32>(frag.xy))), 1.0);
}

@fragment
fn fs_srgb_box2x(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy) * 2;
    let sum = shade(p) + shade(p + vec2<i32>(1, 0))
        + shade(p + vec2<i32>(0, 1)) + shade(p + vec2<i32>(1, 1));
    return vec4<f32>(srgb_encode(sum * 0.25), 1.0);
}
