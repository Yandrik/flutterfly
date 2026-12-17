// FLUTTER observation-only distance field over selected optical boundaries.
// Boundary seeds come from actual adjacent raster IDs, not hypothetical bisectors.
// Half-resolution RG32Uint envelope field + full-resolution analytic contact rims.
// Internal contact brightness is not determined by which raster seed won a tile.
// This is a bounded approximate unsigned distance field, not a physical membrane.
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
@group(0) @binding(1) var ids: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> cells: array<Cell>;
@group(0) @binding(3) var seeds: texture_2d<u32>;
@group(0) @binding(4) var<uniform> jump: vec4<u32>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // Single oversized triangle covering the viewport.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}


fn tint(c: Cell) -> vec3<f32> {
    let raw = unpack4x8unorm(c.flags_color).rgb;
    return raw * min(u.exposure, 1.0 / max(max(raw.r, raw.g), max(raw.b, 1e-5)));
}

// Same final-pixel footprint policy as NativeRenderer::frame_uniforms.
fn footprint() -> f32 {
    let ppw = min(u.viewport.x, u.viewport.y) / u.world_size * max(u.zoom, 1e-3);
    return min(u.mean_spacing, 2.0 * u.splat_radius_cells * u.cell_diameter_texels) * ppw / u.px_scale;
}
fn tissue_fill_lod() -> f32 { return 1.0 - smoothstep(6.0, 14.0, footprint()); }
fn contact_lod() -> f32 { return smoothstep(20.0, 32.0, footprint()); }
fn exterior_lod() -> f32 {
    // Group modes keep their outside envelope at all resolved scales. Soft glass
    // and colour affinity gain an exterior silhouette only at overview scales.
    return select(1.0 - contact_lod(), 1.0, u.edge_mode == 1u || u.edge_mode == 2u);
}

fn response(a: Cell, b: Cell) -> f32 {
    if (u.edge_mode == 1u) { return select(1.0, 0.0, a.lineage_id == b.lineage_id); }
    if (u.edge_mode == 2u) {
        // Signed eight-lane recurrent state signature, independent of display colour,
        // ancestry and mean activity. RMS difference is a phenotype proxy, not genome distance.
        let d0 = unpack4x8snorm(a.hidden_packed[1]) - unpack4x8snorm(b.hidden_packed[1]);
        let d1 = unpack4x8snorm(a.hidden_packed[2]) - unpack4x8snorm(b.hidden_packed[2]);
        return smoothstep(0.06, 0.40, sqrt((dot(d0, d0) + dot(d1, d1)) * 0.125));
    }
    if (u.edge_mode == 3u) {
        let d = unpack4x8unorm(a.flags_color).rgb - unpack4x8unorm(b.flags_color).rgb;
        return smoothstep(0.12, 0.58, length(d) * 0.5773503);
    }
    return 1.0;
}

fn valid_id(id: u32) -> bool { return id != 0u && id <= u.max_cells; }
fn valid_pixel(p: vec2<i32>, dims: vec2<i32>) -> bool {
    return all(p >= vec2<i32>(0)) && all(p < dims);
}

// Coordinates are doubled, to preserve exact half-pixel boundary positions.
// Internal dimensions <=8192. Zero word = no seed. Strength in top byte of word 1.
fn make_seed(p: vec2<i32>, dir: vec2<i32>, a: u32, b: u32) -> vec2<u32> {
    if (a == b || (!valid_id(a) && !valid_id(b))) { return vec2<u32>(0u); }
    var strength = 1.0;
    var rgb = vec3<f32>(0.0);
    if (valid_id(a) && valid_id(b)) {
        let lod = contact_lod();
        if (lod <= 0.0) { return vec2<u32>(0u); }
        let ca = cells[a - 1u];
        let cb = cells[b - 1u];
        strength = response(ca, cb) * lod;
        if (strength < 1.0 / 255.0) { return vec2<u32>(0u); }
        rgb = (tint(ca) + tint(cb)) * 0.5;
    } else {
        // No fabricated seam along the viewport boundary (caller checks bounds).
        strength = exterior_lod();
        if (strength <= 0.0) { return vec2<u32>(0u); }
        rgb = tint(cells[select(b, a, valid_id(a)) - 1u]);
    }
    if (strength < 1.0 / 255.0) { return vec2<u32>(0u); }
    let xy = vec2<u32>(2 * p + vec2<i32>(1) + dir);
    // The high bit is free at the supported internal dimensions (<=8192).
    // Distinguish mutual contacts from exposed silhouettes without another texture.
    let internal = select(0u, 0x80000000u, valid_id(a) && valid_id(b));
    return vec2<u32>(xy.x | (xy.y << 16u) | internal, pack4x8unorm(vec4<f32>(rgb, strength)));
}

fn seed_pos(s: vec2<u32>) -> vec2<f32> {
    return vec2<f32>(f32(s.x & 65535u), f32((s.x >> 16u) & 32767u)) * 0.5;
}
fn internal_seed(s: vec2<u32>) -> bool { return (s.x & 0x80000000u) != 0u; }
fn seed_strength(s: vec2<u32>) -> f32 { return f32(s.y >> 24u) / 255.0; }
fn distance_to(s: vec2<u32>, at: vec2<f32>) -> f32 {
    // Parity of the doubled x-coordinate distinguishes a vertical from a
    // horizontal raster edge. Extend each sample along its tangent by one pixel
    // to bridge the two-pixel seed lattice, avoiding dotted thin rims at distance.
    let delta = abs(seed_pos(s) - at);
    let vertical = (s.x & 1u) == 0u;
    let tangent = select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vertical);
    return length(max(delta - tangent, vec2<f32>(0.0)));
}
fn fade_width() -> f32 {
    // The user controls a screen-space fade, not a world-space thickness. Narrow
    // the support only when the footprint is too small to resolve the full fade.
    let fp = footprint();
    let relative = mix(0.075, 0.22, smoothstep(18.0, 64.0, fp));
    return min(2.25 + 20.0 * clamp(u.edge_fade, 0.0, 1.0), max(0.55, fp * relative)) * u.px_scale;
}

// Narrow luminous rim + broad soft falloff, both continuous and bounded. Using the
// max of overlapping profiles gives a smooth union without additive junction hotspots.
fn rim_width_for(width: f32) -> f32 {
    let detail = smoothstep(18.0, 36.0, footprint());
    return min(width, clamp(width * 0.28, u.px_scale * mix(0.55, 1.15, detail), u.px_scale * 1.85));
}
fn profile(d: f32, width: f32) -> f32 {
    let rim = 1.0 - smoothstep(0.0, rim_width_for(width), d);
    let halo = 1.0 - smoothstep(0.0, width, d);
    return 0.58 * rim + 0.42 * halo;
}
fn coverage(s: vec2<u32>, at: vec2<f32>, width: f32) -> f32 {
    if (s.x == 0u) { return 0.0; }
    return seed_strength(s) * profile(distance_to(s, at), width);
}

@fragment
fn fs_seed(@builtin(position) frag: vec4<f32>) -> @location(0) vec2<u32> {
    let base = vec2<i32>(frag.xy) * 2;
    let dims = vec2<i32>(textureDimensions(ids));
    let at = vec2<f32>(base) + 1.0;
    var best = vec2<u32>(0u);
    var priority = -1.0;
    // Examine every full-resolution pixel in this tile. Each right/down transition
    // is seeded once, including those crossing tile boundaries.
    for (var y = 0; y < 2; y++) {
        for (var x = 0; x < 2; x++) {
            let p = base + vec2<i32>(x, y);
            if (!valid_pixel(p, dims)) { continue; }
            let a = textureLoad(ids, p, 0).r;
            for (var axis = 0u; axis < 2u; axis++) {
                let dir = select(vec2<i32>(0, 1), vec2<i32>(1, 0), axis == 0u);
                let q = p + dir;
                if (!valid_pixel(q, dims)) { continue; }
                let b = textureLoad(ids, q, 0).r;
                let candidate = make_seed(p, dir, a, b);
                if (candidate.x == 0u) { continue; }
                let score = seed_strength(candidate) - 0.01 * distance_to(candidate, at);
                if (score > priority) { priority = score; best = candidate; }
            }
        }
    }
    return best;
}

@fragment
fn fs_jump(@builtin(position) frag: vec4<f32>) -> @location(0) vec2<u32> {
    let p = vec2<i32>(frag.xy);
    let at = vec2<f32>(p) * 2.0 + 1.0;
    let dims = vec2<i32>(textureDimensions(seeds));
    let width = fade_width();
    var best = vec2<u32>(0u);
    var score = -1.0;
    var distance = 1e20;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = p + vec2<i32>(x, y) * i32(jump.x);
            if (!valid_pixel(q, dims)) { continue; }
            let candidate = textureLoad(seeds, q, 0).rg;
            if (candidate.x == 0u) { continue; }
            let d = distance_to(candidate, at);
            // Rank by visible contribution rather than distance alone: a weak seam
            // must not erase a nearby strong rim. Keep nearer candidates on ties.
            let v = seed_strength(candidate) * profile(d, width);
            if (v > score || (v == score && d < distance)) {
                best = candidate; score = v; distance = d;
            }
        }
    }
    return best;
}

// Resolve the actual bisector rather than a quantized raster sample. All distances
// are in internal pixels, in the nearest toroidal image around this fragment.
fn relative_site(c: Cell, world: vec2<f32>, ppw: f32) -> vec2<f32> {
    let d = c.pos - world;
    return (d - u.world_size * round(d / u.world_size)) * ppw;
}

// In exterior-only LOD the finite, equal-radius cell envelopes form a union
// of discs. Near its exterior, the signed distance is radius minus the nearest
// centre distance. Inside, the ID map supplies that centre directly. Outside,
// a bounded nearby raster stencil is sufficient for the narrow overview rim.
// This skips ALL seed/JFA passes at medium distance; it never draws contacts.
fn analytic_exterior(at: vec2<f32>, width: f32) -> vec4<f32> {
    let p = vec2<i32>(at);
    let dims = vec2<i32>(textureDimensions(ids));
    let owner = textureLoad(ids, p, 0).r;
    let ppw = min(u.viewport.x, u.viewport.y) / u.world_size * max(u.zoom, 1e-3);
    let world = u.cam + (at - u.viewport * 0.5) / ppw;
    let radius = u.splat_radius_cells * u.cell_diameter_texels * ppw;
    var nearest = owner;
    var dist = 1e20;
    if (valid_id(owner)) {
        dist = length(relative_site(cells[owner - 1u], world, ppw));
    } else {
        // At the transition to full distance-field detail the analytic part is
        // faded out. Keep this short-range even with a large requested fade.
        let reach = max(1, i32(ceil(min(width, 2.5 * u.px_scale))));
        for (var ring = 0; ring < 2; ring++) {
            let step = select(max(1, i32(u.px_scale)), reach, ring == 1);
            if (ring == 1 && reach == max(1, i32(u.px_scale))) { continue; }
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    if (x == 0 && y == 0) { continue; }
                    let q = p + vec2<i32>(x, y) * step;
                    if (!valid_pixel(q, dims)) { continue; }
                    let id = textureLoad(ids, q, 0).r;
                    if (!valid_id(id) || id == nearest) { continue; }
                    let d = length(relative_site(cells[id - 1u], world, ppw));
                    if (d < dist) { dist = d; nearest = id; }
                }
            }
        }
    }
    if (!valid_id(nearest)) { return vec4<f32>(0.0); }
    let d = abs(radius - dist);
    let peak = exterior_lod() * profile(d, min(width, 2.5 * u.px_scale));
    return vec4<f32>(tint(cells[nearest - 1u]), peak);
}

@fragment
fn fs_exterior(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let rim_sample = analytic_exterior(frag.xy, fade_width());
    let a = clamp(u.seam_strength, 0.0, 1.0) * rim_sample.a;
    return vec4<f32>(mix(rim_sample.rgb, vec3<f32>(1.0), 0.12 * rim_sample.a * rim_sample.a) * a, a);
}

fn contact_rim(at: vec2<f32>, width: f32) -> vec4<f32> {
    let lod = contact_lod();
    if (lod <= 0.0) { return vec4<f32>(0.0); }
    let p = vec2<i32>(at);
    let dims = vec2<i32>(textureDimensions(ids));
    let owner = textureLoad(ids, p, 0).r;
    if (!valid_id(owner)) { return vec4<f32>(0.0); }
    // A tiny fixed stencil detects nearby actual raster neighbours. Most pixels
    // have the same owner throughout and never fetch any neighbour cell records.
    // Cardinal probes reach 2 output pixels; diagonals catch short junctions.
    let step = max(1, i32(u.px_scale));
    var seen: array<u32, 8>;
    var count = 0u;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            if (x == 0 && y == 0) { continue; }
            let reach = select(step, 2 * step, x == 0 || y == 0);
            let q = p + vec2<i32>(x, y) * reach;
            if (!valid_pixel(q, dims)) { continue; }
            let other = textureLoad(ids, q, 0).r;
            if (other == owner || !valid_id(other)) { continue; }
            var duplicate = false;
            for (var j = 0u; j < count; j++) { duplicate = duplicate || seen[j] == other; }
            if (duplicate) { continue; }
            seen[count] = other;
            count += 1u;
        }
    }
    if (count == 0u) { return vec4<f32>(0.0); }
    let ppw = min(u.viewport.x, u.viewport.y) / u.world_size * max(u.zoom, 1e-3);
    let world = u.cam + (at - u.viewport * 0.5) / ppw;
    let ca = cells[owner - 1u];
    let da = relative_site(ca, world, ppw);
    let radius = u.splat_radius_cells * u.cell_diameter_texels * ppw;
    let rim_width = min(width, clamp(width * 0.28, u.px_scale * mix(0.55, 1.45, lod), u.px_scale * 1.85));
    var peak = 0.0;
    var weight = 0.0;
    var rgb_sum = vec3<f32>(0.0);
    for (var j = 0u; j < count; j++) {
        let cb = cells[seen[j] - 1u];
        let db = relative_site(cb, world, ppw);
        let axis = db - da;
        let length_axis = length(axis);
        if (length_axis <= 1e-5) { continue; }
        // Don't extrapolate a mutual seam into empty space. The separate
        // envelope field already handles finite silhouette endpoints.
        let support = 1.0 - smoothstep(radius - u.px_scale, radius + u.px_scale, max(length(da), length(db)));
        let d = abs(dot(da + db, axis)) / (2.0 * length_axis);
        let v = lod * response(ca, cb) * support * (1.0 - smoothstep(0.0, rim_width, d));
        let w = v * v;
        peak = max(peak, v);
        rgb_sum += (tint(ca) + tint(cb)) * (0.5 * w);
        weight += w;
    }
    if (weight <= 1e-8) { return vec4<f32>(0.0); }
    return vec4<f32>(rgb_sum / weight, peak);
}

@fragment
fn fs_resolve(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = frag.xy;
    let coarse_at = (at - 1.0) * 0.5;
    let base = vec2<i32>(floor(coarse_at));
    let f = fract(coarse_at);
    let dims = vec2<i32>(textureDimensions(seeds));
    let width = fade_width();
    var outer_peak = 0.0;
    var outer_weight = 0.0;
    var outer_rgb = vec3<f32>(0.0);
    var halo = 0.0;
    var halo_rgb = vec3<f32>(0.0);
    // Keep the good exposed-envelope response. Mutual contacts use the coarse
    // candidates only for a broad, low-amplitude halo. Interpolate continuous
    // contributions, never integer IDs, across the two-pixel lattice.
    var seen: array<vec2<u32>, 4>;
    var count = 0u;
    for (var y = 0; y < 2; y++) {
        for (var x = 0; x < 2; x++) {
            let q = clamp(base + vec2<i32>(x, y), vec2<i32>(0), dims - 1);
            let candidate = textureLoad(seeds, q, 0).rg;
            if (candidate.x == 0u) { continue; }
            let rgb = unpack4x8unorm(candidate.y).rgb;
            if (internal_seed(candidate)) {
                let spatial = select(1.0 - f.x, f.x, x == 1) * select(1.0 - f.y, f.y, y == 1);
                let v = spatial * seed_strength(candidate) * (1.0 - smoothstep(0.0, width, distance_to(candidate, at)));
                halo += v;
                halo_rgb += rgb * v;
            } else {
                var duplicate = false;
                for (var j = 0u; j < count; j++) { duplicate = duplicate || all(seen[j] == candidate); }
                if (duplicate) { continue; }
                seen[count] = candidate;
                count += 1u;
                let v = coverage(candidate, at, width);
                let w = v * v;
                outer_rgb += rgb * w;
                outer_weight += w;
                outer_peak = max(outer_peak, v);
            }
        }
    }
    // Match the cheap exterior-only path at the LOD boundary, then fade to
    // the wider propagated silhouette while contacts appear.
    let detail = contact_lod();
    if (detail < 1.0) {
        let analytic = analytic_exterior(at, width);
        outer_rgb = mix(analytic.rgb * analytic.a * analytic.a, outer_rgb, detail);
        outer_weight = mix(analytic.a * analytic.a, outer_weight, detail);
        outer_peak = mix(analytic.a, outer_peak, detail);
    }
    let local = contact_rim(at, width);
    // The rim itself is geometric and independent of seed survival. The halo
    // cannot extinguish it even when a nearby stronger seed wins propagation.
    let inner_peak = 0.58 * local.a + 0.42 * max(halo, local.a);
    let peak = max(outer_peak, inner_peak);
    if (peak <= 1e-8) { return vec4<f32>(0.0); }
    let lw = local.a * local.a;
    let hw = 0.42 * halo * halo;
    let weight = outer_weight + lw + hw;
    let rgb = (outer_rgb + local.rgb * lw + halo_rgb * (0.42 * halo)) / max(weight, 1e-8);
    let a = clamp(u.seam_strength, 0.0, 1.0) * peak;
    return vec4<f32>(mix(rgb, vec3<f32>(1.0), 0.12 * peak * peak) * a, a);
}

// Core optical geometry is deliberately independent of edge classification,
// opacity and color. All visible Voronoi sites constrain it, including contacts
// hidden by the lineage/neural modes. No simulation state or extra texture is used.
// A circumscribed octagon is a conservative local approximation to a circular
// erosion of a convex finite Voronoi region. The extra 0.75 internal pixel covers
// nearest-texel rounding. At the viewport edge, clamp probes rather than inventing
// a boundary at the camera crop (offscreen clearance is therefore approximate).
fn core_ring_owned(at: vec2<f32>, owner: u32, inset: f32, dims: vec2<i32>) -> bool {
    if (inset <= 0.0) { return true; }
    let reach = (inset + 0.75) * 1.0823922;
    var directions = array<vec2<f32>, 8>(
        vec2<f32>(1.0, 0.0), vec2<f32>(0.70710678, 0.70710678),
        vec2<f32>(0.0, 1.0), vec2<f32>(-0.70710678, 0.70710678),
        vec2<f32>(-1.0, 0.0), vec2<f32>(-0.70710678, -0.70710678),
        vec2<f32>(0.0, -1.0), vec2<f32>(0.70710678, -0.70710678)
    );
    for (var i = 0u; i < 8u; i++) {
        let q = clamp(vec2<i32>(floor(at + directions[i] * reach)), vec2<i32>(0), dims - 1);
        if (textureLoad(ids, q, 0).r != owner) { return false; }
    }
    return true;
}

// Positive-inside smooth intersection. Never larger than either input shape;
// it rounds the corner where the circular core meets the inset cell envelope.
fn core_intersection(a: f32, b: f32, rounding: f32) -> f32 {
    let h = max(rounding - abs(a - b), 0.0) / rounding;
    return min(a, b) - 0.25 * rounding * h * h;
}

// Average across nearby cell owners in linear light. This softens only the overview fill;
// the independent contact and exterior edge passes retain their crisp microscope detail.
fn softened_tissue_tint(at: vec2<i32>, owner: u32, dims: vec2<i32>) -> vec3<f32> {
    let background = vec3<f32>(16.0, 24.0, 35.0) / 255.0;
    let radius = max(1, i32(round(u.px_scale)));
    let base = tint(cells[owner - 1u]);
    var sum = 2.0 * pow(base, vec3<f32>(2.2));
    var weight = 2.0;
    var dirs = array<vec2<f32>, 4>(
        vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
    );
    for (var i = 0u; i < 4u; i++) {
        let q = clamp(at + vec2<i32>(round(dirs[i] * f32(radius))), vec2<i32>(0), dims - 1);
        let adjacent = textureLoad(ids, q, 0).r;
        var color = background;
        if (valid_id(adjacent)) { color = tint(cells[adjacent - 1u]); }
        sum += 0.75 * pow(color, vec3<f32>(2.2));
        weight += 0.75;
    }
    return pow(sum / weight, vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_core_inset(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let at = frag.xy;
    let dims = vec2<i32>(textureDimensions(ids));
    let owner = textureLoad(ids, vec2<i32>(at), 0).r;
    if (!valid_id(owner)) { return vec4<f32>(0.0); }
    let c = cells[owner - 1u];
    let ppw = min(u.viewport.x, u.viewport.y) / u.world_size * max(u.zoom, 1e-3);
    let world = u.cam + (at - u.viewport * 0.5) / ppw;
    let dist = length(relative_site(c, world, ppw));
    let e = clamp(c.energy * 0.5, 0.0, 1.0);
    let spacing = u.mean_spacing * ppw;
    let fp = footprint();
    let core = max(0.32 * min(u.viewport.x, u.viewport.y) / 640.0,
        min(spacing * 0.42, spacing * (0.05 + 0.20 * sqrt(e)) * u.core_scale));

    let fill_lod = tissue_fill_lod();
    var result = vec4<f32>(0.0);
    if (fill_lod > 0.001) {
        let fill_alpha = 0.76 * fill_lod * smoothstep(0.75 * core, 1.25 * core, dist);
        let fill_color = softened_tissue_tint(vec2<i32>(at), owner, dims);
        result = vec4<f32>(fill_color * fill_alpha, fill_alpha);
    }

    // Keep the existing deformed core at resolved scales. The far-view tier only
    // fills and gently blends Voronoi owners; the independent macro pass supplies
    // its small, sharp cell centres until inset geometry takes over at 10 px.
    if (fp <= 10.0) { return result; }

    // Same energy-dependent target radius as macro_lod.wgsl. Only the visible
    // silhouette is changed: no radius, position or energy is written back.
    // Inset at microscope scales; a fixed pixel margin must not consume the
    // entire core at intermediate scales. The cap is relative to the *target*
    // radius, not surviving population. All distances here are internal pixels.
    let margin = min(1.5 * fade_width(), core * mix(0.16, 0.45, smoothstep(30.0, 90.0, fp)))
        * smoothstep(14.0, 36.0, fp);
    let aa = min(0.85 * u.px_scale, max(0.35 * u.px_scale, core * 0.18));
    let rounding = max(aa, min(2.0 * u.px_scale, core * 0.16));
    // The same signed intersection controls the solid body AND its halo.
    // Limit optical halo to a small shell around the deformed body, not an
    // independent, unbounded Gaussian centred on the original particle.
    let halo_width = select(0.0, min(ppw * u.halo_radius * (0.55 + 0.45 * sqrt(e)) * 0.15, core * 0.40), u.bloom_strength > 0.001);
    let disk = core - dist;
    let outer = u.splat_radius_cells * u.cell_diameter_texels * ppw - dist - margin;
    if (min(disk, outer) > -halo_width) {
        let reach = rounding + aa;
        var clearance = reach;
        // Cheap interior case; near a contact approximate signed distance to the
        // inset boundary. The zero-inset branch never rejects a valid owner pixel.
        // Restrict the negative search to the halo's useful range.
        if (!core_ring_owned(at, owner, margin + reach, dims)) {
            var lo = max(0.0, margin - halo_width);
            var hi = margin + reach;
            if (!core_ring_owned(at, owner, lo, dims)) { return result; }
            for (var j = 0u; j < 5u; j++) {
                let mid = (lo + hi) * 0.5;
                if (core_ring_owned(at, owner, mid, dims)) { lo = mid; }
                else { hi = mid; }
            }
            // The lower endpoint is always an accepted conservative clearance.
            clearance = lo - margin;
        }
        let d = core_intersection(disk, min(outer, clearance), rounding);
        let solid = smoothstep(0.0, aa, d) * min(1.0, 0.92 * u.exposure);
        let speed = clamp(length(c.vel) / 0.35, 0.0, 1.0);
        // Never spill into another owner's pixels. Fade into the actual cell wall
        // as well as away from the deformed silhouette; no detached bright disk.
        let wall = smoothstep(0.0, max(aa, min(halo_width, margin + aa)), clearance + margin)
            * smoothstep(0.0, max(aa, min(halo_width, margin + aa)), outer + margin);
        let glow = select(0.0, 0.24 * clamp(u.bloom_strength * u.exposure, 0.0, 1.0)
            * (0.45 + 0.35 * e + 0.20 * speed)
            * (1.0 - smoothstep(0.0, max(halo_width, 1e-4), max(0.0, -d))) * wall,
            halo_width > 0.0);
        let alpha = solid + (1.0 - solid) * glow;
        result = vec4<f32>(tint(c) * alpha + result.rgb * (1.0 - alpha),
            alpha + result.a * (1.0 - alpha));
    }
    return result;
}
