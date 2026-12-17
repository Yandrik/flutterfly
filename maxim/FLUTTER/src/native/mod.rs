//! Native GPU observation renderer for maxim/FLUTTER.
//!
//! The rendering passes, WGSL shaders, camera/wrapping and LOD crossfade are reused directly from
//! Yannik's `yannik_singlecell` implementation (MIT). The FLUTTER-specific adapter turns its
//! existing read-only `live` projection into the 64-byte renderer `Cell` ABI. It reads the
//! authoritative cell buffer only for output 17, which remains reserved in FLV. Simulation
//! buffers are never written or read back.
//!
//! Observation isolation: this module only reads `live`/`cells` buffers supplied by the caller and
//! produces presentation images. It holds no reference to simulation state and cannot change a
//! tick, genome, identity or field word.

pub mod jpeg;
mod nv12;
mod visibility;

use std::{
    borrow::Cow,
    collections::VecDeque,
    sync::{mpsc, Arc},
    thread::{self, JoinHandle},
    time::Instant,
};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const EDGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const EDGE_STEPS: usize = 8;
const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const IMAGE_STRIDE: u32 = 8;
const MACRO_MIN_HALF_PX: f32 = 1.35 * 1.6;
const MACRO_HALF_CELLS: f32 = 0.8 * 1.6;
const BLEND_EPS: f32 = 0.001;
const STAGING_DEPTH: usize = 3;
const RENDER_TIMESTAMP_BYTES: u64 = 16;
const MAX_READY_FRAMES: usize = 2;
const PICK_HISTORY_DEPTH: usize = 8;

const MACRO_LOD: usize = 0;
const VORONOI_SPLAT: usize = 1;
const VORONOI_SHADE: usize = 2;
const BLOOM: usize = 3;
const COMPOSITE: usize = 4;
const FIELD_CONTOURS: usize = 5;
const PROJECT: usize = 6;
const EDGE_DISTANCE: usize = 7;

/// Renderer passes are reused from Yannik's; field sampling and projection adapt FLUTTER storage.
const SHADERS: [(&str, &str); 8] = [
    ("macro_lod.wgsl", include_str!("shaders/macro_lod.wgsl")),
    ("voronoi_splat.wgsl", include_str!("shaders/voronoi_splat.wgsl")),
    ("voronoi_shade.wgsl", include_str!("shaders/voronoi_shade.wgsl")),
    ("bloom.wgsl", include_str!("shaders/bloom.wgsl")),
    ("composite.wgsl", include_str!("shaders/composite.wgsl")),
    ("field_contours.wgsl", include_str!("shaders/field_contours.wgsl")),
    ("project_live.wgsl", include_str!("shaders/project_live.wgsl")),
    ("edge_distance.wgsl", include_str!("shaders/edge_distance.wgsl")),
];

/// Mirrors `RenderUniforms` from Yannik's `layout.rs` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RenderUniforms {
    cam_cx: f32,
    cam_cy: f32,
    zoom: f32,
    world_size: f32,
    viewport_w: f32,
    viewport_h: f32,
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
    contour_ch0: u32,
    contour_ch1: u32,
    contour_ch2: u32,
    contour_ch3: u32,
    render_mode: u32,
    contours_enabled: u32,
    grid_size: u32,
    max_cells: u32,
}
const _: () = assert!(std::mem::size_of::<RenderUniforms>() == 7 * 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    base: RenderUniforms,
    px_scale: f32,
    field_view: u32,
    field_range: f32,
    field_opacity: f32,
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
}
const _: () = assert!(std::mem::size_of::<FrameUniforms>() == 12 * 16);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProjectParams {
    cap: u32,
    identity_offset: u32,
    color_mode: u32,
    neural_gain_bits: u32,
    grid: u32,
    cell_stride_words: u32,
    action_offset: u32,
    pad1: u32,
}

/// Camera over the toroidal world; independent of simulation state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeCamera {
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
}

#[derive(Clone, Copy)]
struct PickFrame {
    sequence: u32,
    tick: u32,
    camera: NativeCamera,
    id_geometry: [f32; 4],
}

impl PickFrame {
    fn can_resolve_against(self, tick: u32, camera: NativeCamera, id_geometry: [f32; 4]) -> bool {
        self.tick == tick && self.camera == camera && self.id_geometry == id_geometry
    }
}

impl NativeCamera {
    pub fn centered(grid: u32) -> Self {
        Self { cx: grid as f32 * 0.5, cy: grid as f32 * 0.5, zoom: 1.0 }
    }
    pub fn wrap(&mut self, grid: u32) {
        let g = grid as f32;
        self.cx = self.cx.rem_euclid(g);
        self.cy = self.cy.rem_euclid(g);
        self.zoom = self.zoom.clamp(0.5, 250.0);
    }
}

/// Presentation-only style controls. Color modes match FLUTTER's established modes:
/// 0 lineage/founder, 1 neural, 2 developmental identity, 3 energy, 4 generation, 5 direction.
#[derive(Clone, Copy, Debug)]
pub struct RenderStyle {
    pub color_mode: u32,
    pub neural_gain: f32,
    pub seam_strength: f32,
    pub exposure: f32,
    pub bloom_strength: f32,
    pub splat_radius_cells: f32,
    pub bokeh_gamma: f32,
    pub macro_gain: f32,
    pub contours: bool,
    pub contours_fixed: bool,
    pub contour_channels: [u32; 4],
    pub supersample: bool,
    pub flutter_optics: bool,
    pub edge_mode: u32,
    pub core_scale: f32,
    pub halo_radius: f32,
    pub edge_fade: f32,
    /// Starting population, fixed throughout the run (never a live population count).
    pub reference_population: u32,
    /// Maximum finite envelope radius, in world field units; excludes the soft fade.
    pub max_border_radius: f32,
}

impl Default for RenderStyle {
    fn default() -> Self {
        Self {
            color_mode: 2,
            neural_gain: 2.4,
            seam_strength: 0.68,
            exposure: 1.8,
            bloom_strength: 0.85,
            splat_radius_cells: 1.0,
            bokeh_gamma: 1.0,
            macro_gain: 1.0,
            contours: false,
            contours_fixed: false,
            contour_channels: [0, 1, 2, 15],
            supersample: false,
            flutter_optics: true,
            edge_mode: 1,
            core_scale: 2.0,
            halo_radius: 2.0,
            edge_fade: 0.18,
            reference_population: 0,
            max_border_radius: 2.5,
        }
    }
}

// Bound the optical scale for intentionally sparse initial configurations as well.
// The actual camera transform never depends on population or these optics.
fn optical_reference_spacing(grid: u32, initial: u32, capacity: u32) -> f32 {
    let population = if initial == 0 { capacity } else { initial };
    (grid as f32 / (population.max(1) as f32).sqrt()).clamp(0.25, 4.0)
}

fn optical_border_radius(spacing: f32, maximum: f32) -> f32 {
    (spacing * 1.6).max(0.5).min(maximum.clamp(0.5, 8.0))
}

#[test]
fn optical_scale_uses_reference_density_and_fixed_cap() {
    let spacing = optical_reference_spacing(128, 2813, 6250);
    assert!((spacing - 2.413).abs() < 0.01);
    assert_eq!(optical_border_radius(spacing, 2.5), 2.5);
    assert_eq!(optical_border_radius(spacing, 0.5), 0.5);
    assert!(optical_border_radius(0.5, 8.0) < 1.0);
    assert_eq!(optical_reference_spacing(1024, 1, 1000000), 4.0);
    assert_eq!(optical_reference_spacing(128, 0, 6250), optical_reference_spacing(128, 6250, 6250));
}

#[derive(Clone, Debug)]
pub struct NativeFrame {
    pub width: u32,
    pub height: u32,
    pub tick: u32,
    pub sequence: u32,
    pub committed_tick: u32,
    /// Exact camera used to produce these pixels (world units).
    pub camera: NativeCamera,
    /// Raw RGBA (0), complete JPEG (1), or packed NV12 (4, internal engine transport).
    pub rgba: Vec<u8>,
    pub format_code: u8,
    /// GPU timestamps are unavailable unless the device exposes and enables timestamp queries.
    pub render_ms: Option<f32>,
    /// Host time spent recording and submitting the render command buffer.
    pub host_submit_ms: f32,
    pub readback_ms: f32,
    pub encode_ms: f32,
    pub quality: u8,
    pub dropped: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePick {
    pub slot: u32,
    pub born: u32,
    pub founder: u32,
    pub generation: u32,
    pub frame_sequence: u32,
    pub frame_tick: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameFormat {
    Rgba,
    Nv12,
    Jpeg,
    /// Render into the offscreen target without image readback or encoding.
    Offscreen,
}

impl FrameFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => Ok(Self::Jpeg),
            "rgba" => Ok(Self::Rgba),
            "nv12" => Ok(Self::Nv12),
            "offscreen" => Ok(Self::Offscreen),
            _ => Err(format!("unsupported native frame format: {s}")),
        }
    }
}

struct Layouts {
    cells: wgpu::BindGroupLayout,
    shade: wgpu::BindGroupLayout,
    edge_seed: wgpu::BindGroupLayout,
    edge_jump: wgpu::BindGroupLayout,
    edge_resolve: wgpu::BindGroupLayout,
    bright: wgpu::BindGroupLayout,
    blur: wgpu::BindGroupLayout,
    composite: wgpu::BindGroupLayout,
    contours: wgpu::BindGroupLayout,
    project: wgpu::BindGroupLayout,
}

impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        use wgpu::ShaderStages as S;
        let uniform = |visibility| wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<FrameUniforms>() as u64),
            },
            count: None,
        };
        let texture = |binding, sample_type| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: S::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: S::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let storage = |binding, visibility, min_size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(min_size),
            },
            count: None,
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
        let filtered = wgpu::TextureSampleType::Float { filterable: true };
        Self {
            cells: layout("native cells", &[
                uniform(S::VERTEX_FRAGMENT),
                storage(1, S::VERTEX, 64),
                storage(2, S::VERTEX, 4),
                storage(3, S::VERTEX, 4),
            ]),
            shade: layout("native voronoi shade", &[
                uniform(S::FRAGMENT),
                texture(1, unfiltered),
                texture(2, wgpu::TextureSampleType::Uint),
                texture(3, wgpu::TextureSampleType::Depth),
                storage(4, S::FRAGMENT, 64),
                storage(5, S::FRAGMENT, 4),
            ]),
            edge_seed: layout("native edge seeds", &[
                uniform(S::FRAGMENT),
                texture(1, wgpu::TextureSampleType::Uint),
                storage(2, S::FRAGMENT, 64),
            ]),
            edge_jump: layout("native edge jump", &[
                uniform(S::FRAGMENT),
                texture(3, wgpu::TextureSampleType::Uint),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ]),
            edge_resolve: layout("native edge resolve", &[
                uniform(S::FRAGMENT), texture(1, wgpu::TextureSampleType::Uint),
                storage(2, S::FRAGMENT, 64), texture(3, wgpu::TextureSampleType::Uint),
            ]),
            bright: layout("native bloom bright", &[
                uniform(S::FRAGMENT), sampler, texture(2, filtered), texture(3, filtered),
            ]),
            blur: layout("native bloom blur", &[
                uniform(S::FRAGMENT), sampler, texture(4, filtered),
            ]),
            composite: layout("native composite", &[
                uniform(S::FRAGMENT),
                sampler,
                texture(2, unfiltered),
                texture(3, unfiltered),
                texture(4, unfiltered),
                texture(5, filtered),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: S::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(4),
                    },
                    count: None,
                },
            ]),
            contours: layout("native field contours", &[
                uniform(S::FRAGMENT),
                storage(1, S::FRAGMENT, 64),
            ]),
            project: layout("native project live", &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: S::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<ProjectParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: S::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: S::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ]),
        }
    }
}

struct Pipelines {
    macro_lod: wgpu::RenderPipeline,
    flutter_halo: wgpu::RenderPipeline,
    flutter_core: wgpu::RenderPipeline,
    flutter_core_inset: wgpu::RenderPipeline,
    voronoi_splat: wgpu::RenderPipeline,
    voronoi_id: wgpu::RenderPipeline,
    voronoi_shade: wgpu::RenderPipeline,
    edge_exterior: wgpu::RenderPipeline,
    edge_seed: wgpu::RenderPipeline,
    edge_jump: wgpu::RenderPipeline,
    edge_resolve: wgpu::RenderPipeline,
    bloom_bright: wgpu::RenderPipeline,
    bloom_blur_h: wgpu::RenderPipeline,
    bloom_blur_v: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    composite_box2x: wgpu::RenderPipeline,
    field_contours: wgpu::RenderPipeline,
    project: wgpu::ComputePipeline,
}

struct Targets {
    width: u32,
    height: u32,
    macro_hdr: wgpu::TextureView,
    voronoi_color: wgpu::TextureView,
    voronoi_id_texture: wgpu::Texture,
    voronoi_id: wgpu::TextureView,
    voronoi_depth: wgpu::TextureView,
    voronoi_hdr: wgpu::TextureView,
    edge: [wgpu::TextureView; 2],
    contour: wgpu::TextureView,
    bloom_a: wgpu::TextureView,
    bloom_b: wgpu::TextureView,
}

fn create_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    extra: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | extra,
        view_formats: &[],
    })
}

impl Targets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let view = |label: &str, w, h, fmt| {
            create_target(device, label, w, h, fmt, wgpu::TextureUsages::TEXTURE_BINDING)
                .create_view(&Default::default())
        };
        let (half_w, half_h) = (width.div_ceil(2), height.div_ceil(2));
        let id = create_target(
            device, "native voronoi id", width, height, ID_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
        );
        Self {
            width,
            height,
            macro_hdr: view("native macro hdr", width, height, HDR_FORMAT),
            voronoi_color: view("native voronoi color", width, height, HDR_FORMAT),
            voronoi_id: id.create_view(&Default::default()),
            voronoi_id_texture: id,
            voronoi_depth: view("native voronoi depth", width, height, DEPTH_FORMAT),
            voronoi_hdr: view("native voronoi hdr", width, height, HDR_FORMAT),
            edge: [view("native edge field A", half_w, half_h, EDGE_FORMAT),
                view("native edge field B", half_w, half_h, EDGE_FORMAT)],
            contour: view("native contour", width, height, HDR_FORMAT),
            bloom_a: view("native bloom a", half_w, half_h, HDR_FORMAT),
            bloom_b: view("native bloom b", half_w, half_h, HDR_FORMAT),
        }
    }
}

fn pixels_per_world(frame: &FrameUniforms) -> f32 {
    let u = &frame.base;
    u.viewport_w.min(u.viewport_h) / u.world_size * u.zoom.max(1e-3)
}

// All detail thresholds are in final image pixels, independent of supersampling,
// live population, and the arbitrary camera zoom number. Keep the corresponding
// footprint/contact/fade functions in edge_distance.wgsl in sync.
fn smooth_lod(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn edge_footprint(spacing: f32, radius: f32, output_ppw: f32) -> f32 {
    spacing.min(2.0 * radius) * output_ppw
}
fn inset_cores(frame: &FrameUniforms) -> bool {
    frame.flutter_optics != 0 && edge_footprint(frame.mean_spacing,
        frame.base.splat_radius_cells * frame.base.cell_diameter_texels,
        pixels_per_world(frame) / frame.px_scale) > 10.0
}
fn tissue_fill_lod(frame: &FrameUniforms) -> f32 {
    if frame.flutter_optics == 0 { return 0.0; }
    let footprint = edge_footprint(frame.mean_spacing,
        frame.base.splat_radius_cells * frame.base.cell_diameter_texels,
        pixels_per_world(frame) / frame.px_scale);
    1.0 - smooth_lod(6.0, 14.0, footprint)
}
fn frame_has_ids(frame: &FrameUniforms) -> bool {
    frame.base.voronoi_blend > BLEND_EPS || inset_cores(frame) || tissue_fill_lod(frame) > BLEND_EPS
}
fn id_geometry(frame: &FrameUniforms) -> [f32; 4] {
    [frame.base.viewport_w, frame.base.viewport_h,
        frame.base.splat_radius_cells * frame.base.cell_diameter_texels, frame.px_scale]
}
fn edge_fade_pixels(footprint: f32, fade: f32) -> f32 {
    let relative = 0.075 + (0.22 - 0.075) * smooth_lod(18.0, 64.0, footprint);
    (2.25 + 20.0 * fade.clamp(0.0, 1.0)).min((footprint * relative).max(0.55))
}
#[test]
fn optical_detail_is_screen_space_bounded() {
    assert_eq!(smooth_lod(8.0, 18.0, 4.0), 0.0);
    assert_eq!(smooth_lod(8.0, 18.0, 18.0), 1.0);
    assert_eq!(smooth_lod(20.0, 32.0, 12.0), 0.0);
    assert_eq!(smooth_lod(20.0, 32.0, 32.0), 1.0);
    assert_eq!(edge_fade_pixels(100.0, 0.18), edge_fade_pixels(200.0, 0.18));
    assert!(edge_fade_pixels(10.0, 0.18) < edge_fade_pixels(100.0, 0.18));
    assert_eq!(edge_footprint(4.0, 0.5, 10.0), 10.0);
}

fn edge_jump_level(frame: &FrameUniforms) -> usize {
    let footprint = edge_footprint(frame.mean_spacing,
        frame.base.splat_radius_cells * frame.base.cell_diameter_texels,
        pixels_per_world(frame) / frame.px_scale);
    let width = edge_fade_pixels(footprint, frame.edge_fade) * frame.px_scale;
    let reach = (width * 0.5).ceil() as u32 + 2;
    (reach.next_power_of_two().trailing_zeros().saturating_sub(1) as usize).min(EDGE_STEPS - 1)
}

fn images_along_axis(viewport_px: f32, splat_half_px: f32, period_px: f32) -> u32 {
    let reach = 0.5 * viewport_px + splat_half_px;
    ((reach / (0.5 * period_px)).ceil() as u32).clamp(1, IMAGE_STRIDE)
}

fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    colors: &[&'e wgpu::TextureView],
    depth: Option<&'e wgpu::TextureView>,
) -> wgpu::RenderPass<'e> {
    let attachments: Vec<_> = colors
        .iter()
        .map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        depth_stencil_attachment: depth.map(|view| wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
    })
}

fn fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
) {
    let mut pass = begin_pass(encoder, label, &[target], None);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

fn padded_row(width: u32) -> u32 {
    (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

struct StagingSlot {
    buffer: wgpu::Buffer,
    busy: bool,
}

struct Pending {
    slot: usize,
    receiver: mpsc::Receiver<(Result<(), wgpu::BufferAsyncError>, Instant)>,
    started: Instant,
    tick: u32,
    committed_tick: u32,
    seq: u32,
    format: FrameFormat,
    quality: u8,
    host_submit_ms: f32,
    timestamp_period_ns: Option<f32>,
    camera: NativeCamera,
}

struct EncodeJob {
    id: u64,
    rgba: Vec<u8>,
    width: u16,
    height: u16,
    format: FrameFormat,
    quality: u8,
}

struct EncodeResult {
    id: u64,
    data: Result<Vec<u8>, String>,
    recycled_rgba: Option<Vec<u8>>,
    format: FrameFormat,
    quality: u8,
    encode_ms: f32,
}

struct AwaitingEncode {
    id: u64,
    width: u32,
    height: u32,
    tick: u32,
    committed_tick: u32,
    seq: u32,
    format: FrameFormat,
    quality: u8,
    host_submit_ms: f32,
    readback_ms: f32,
    render_ms: Option<f32>,
    camera: NativeCamera,
}

/// Bounded, asynchronous frame pipeline. Stale frames are dropped rather than accumulated.
// A small process-wide pool for finished CPU image buffers. No GPU resource ownership.
static IMAGE_POOL: std::sync::Mutex<Vec<Vec<u8>>> = std::sync::Mutex::new(Vec::new());
fn take_image_buffer(size:usize)->Vec<u8>{
    let mut pool=IMAGE_POOL.lock().unwrap();
    if let Some(i)=pool.iter().position(|b|b.capacity()>=size && b.capacity()<=size.saturating_mul(2)) { return pool.swap_remove(i); }
    drop(pool); Vec::with_capacity(size)
}
pub(super) fn recycle_image(frame:NativeFrame){
    if !matches!(frame.format_code,0|4) {return;}
    let mut buf=frame.rgba;buf.clear();
    let mut pool=IMAGE_POOL.lock().unwrap();
    if pool.len()<3 && pool.iter().map(|b|b.capacity()).sum::<usize>()+buf.capacity()<=32*1024*1024 {pool.push(buf);}
}

struct FramePipeline {
    device: Arc<wgpu::Device>,
    slots: Vec<StagingSlot>,
    pending: VecDeque<Pending>,
    awaiting: VecDeque<AwaitingEncode>,
    ready: Option<NativeFrame>,
    recycled_rgba: Option<Vec<u8>>,
    seq: u32,
    last_published: Option<u32>,
    encode_id: u64,
    encode_tx: Option<mpsc::SyncSender<EncodeJob>>,
    encode_rx: Option<mpsc::Receiver<EncodeResult>>,
    encoder: Option<JoinHandle<()>>,
    worker_failed: bool,
    dropped: u32,
}

impl FramePipeline {
    fn new(device: Arc<wgpu::Device>, bytes: u64) -> Self {
        // Bounded job channel: a slow encoder applies backpressure instead of accumulating
        // unbounded RGBA buffers. Dropped jobs are counted.
        let (encode_tx, job_rx) = mpsc::sync_channel::<EncodeJob>(MAX_READY_FRAMES);
        let (result_tx, encode_rx) = mpsc::channel::<EncodeResult>();
        let encoder = thread::spawn(move || {
            while let Ok(job) = job_rx.recv() {
                let started = Instant::now();
                let (data, recycled_rgba) = match job.format {
                    FrameFormat::Jpeg => {
                        let data = jpeg::encode_rgba(&job.rgba, job.width, job.height, job.quality);
                        (data, Some(job.rgba))
                    }
                    FrameFormat::Rgba | FrameFormat::Nv12 => (Ok(job.rgba), None),
                    FrameFormat::Offscreen => (Err("offscreen frames cannot be encoded".into()), None),
                };
                let encode_ms = (started.elapsed().as_secs_f64() * 1000.0) as f32;
                if result_tx.send(EncodeResult {
                    id: job.id,
                    data,
                    recycled_rgba,
                    format: job.format,
                    quality: job.quality,
                    encode_ms,
                }).is_err() {
                    break;
                }
            }
        });
        let slots = (0..STAGING_DEPTH)
            .map(|i| StagingSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("native frame staging {i}")),
                    size: bytes + RENDER_TIMESTAMP_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                busy: false,
            })
            .collect();
        Self {
            device,
            slots,
            pending: VecDeque::new(),
            awaiting: VecDeque::new(),
            ready: None,
            recycled_rgba: None,
            seq: 0,
            last_published: None,
            encode_id: 0,
            encode_tx: Some(encode_tx),
            encode_rx: Some(encode_rx),
            encoder: Some(encoder),
            worker_failed: false,
            dropped: 0,
        }
    }

    fn offscreen(device: Arc<wgpu::Device>) -> Self {
        Self {
            device,
            slots: Vec::new(),
            pending: VecDeque::new(),
            awaiting: VecDeque::new(),
            ready: None,
            recycled_rgba: None,
            seq: 0,
            last_published: None,
            encode_id: 0,
            encode_tx: None,
            encode_rx: None,
            encoder: None,
            worker_failed: false,
            dropped: 0,
        }
    }

    fn free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| !s.busy)
    }

    fn submit(
        &mut self,
        slot: usize,
        tick: u32,
        committed_tick: u32,
        bytes: u64,
        format: FrameFormat,
        quality: u8,
        host_submit_ms: f32,
        timestamp_period_ns: Option<f32>,
        camera: NativeCamera,
    ) -> u32 {
        self.seq = self.seq.wrapping_add(1);
        let (tx, rx) = mpsc::channel();
        let started=Instant::now();
        self.slots[slot].buffer.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send((r,Instant::now()));
        });
        self.slots[slot].busy = true;
        self.pending.push_back(Pending {
            slot,
            receiver: rx,
            started,
            tick,
            committed_tick,
            seq: self.seq,
            format,
            quality,
            host_submit_ms,
            timestamp_period_ns,
            camera,
        });
        self.seq
    }

    fn note_offscreen_frame(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    /// Nonblocking retirement. Keeps only the newest completed frame.
    fn poll(&mut self, width: u32, height: u32) {
        self.device.poll(wgpu::Maintain::Poll);
        self.drain_encoded();
        let mut i = 0;
        while i < self.pending.len() {
            let (result, mapped_at) = match self.pending[i].receiver.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => { i += 1; continue; }
                Err(mpsc::TryRecvError::Disconnected) => (Err(wgpu::BufferAsyncError),Instant::now()),
            };
            if result.is_err() {
                let p = self.pending.remove(i).unwrap();
                self.slots[p.slot].busy = false;
                self.dropped += 1;
                continue;
            }
            let p = self.pending.remove(i).unwrap();
            let slot = &mut self.slots[p.slot];
            if p.format == FrameFormat::Jpeg && (self.worker_failed || self.awaiting.len() >= MAX_READY_FRAMES) {
                // The map callback has finished. Retire this frame without allocating RGBA.
                slot.buffer.unmap();
                slot.busy = false;
                self.dropped = self.dropped.saturating_add(1);
                continue;
            }
            let readback_ms = (mapped_at.saturating_duration_since(p.started).as_secs_f64() * 1000.0) as f32;
            let nv = p.format == FrameFormat::Nv12;
            let stride = if nv { nv12::row(width) } else { padded_row(width) };
            let row_bytes = if nv { width } else { width * 4 };
            let rows = if nv { height + height/2 } else { height };
            let padded = stride as usize * rows as usize;
            let trailer = if p.timestamp_period_ns.is_some() { RENDER_TIMESTAMP_BYTES as usize } else { 0 };
            let mapped = slot.buffer.slice(..(padded + trailer) as u64).get_mapped_range();
            let render_ms = p.timestamp_period_ns.and_then(|period| timestamp_ms(&mapped[padded..], period));
            let view = &mapped[..padded];
            let size = row_bytes as usize * rows as usize;
            let mut rgba = if p.format == FrameFormat::Jpeg {
                self.recycled_rgba.take().unwrap_or_else(|| Vec::with_capacity(size))
            } else { take_image_buffer(size) };
            rgba.clear();
            if stride == row_bytes {
                rgba.extend_from_slice(view);
            } else {
                for row in view.chunks_exact(stride as usize) {
                    rgba.extend_from_slice(&row[..row_bytes as usize]);
                }
            }
            drop(mapped);
            slot.buffer.unmap();
            slot.busy = false;

            // Hardware video consumes RGBA on the manager side. Do not send an
            // already complete raw frame through the CPU JPEG worker and back.
            if matches!(p.format, FrameFormat::Rgba | FrameFormat::Nv12) {
                self.offer_ready(NativeFrame {
                    width, height, tick: p.tick, sequence: p.seq,
                    committed_tick: p.committed_tick, camera: p.camera,
                    rgba, format_code: if nv { 4 } else { 0 }, render_ms, host_submit_ms: p.host_submit_ms,
                    readback_ms, encode_ms: 0.0, quality: p.quality, dropped: self.dropped,
                });
                continue;
            }
            // Checkpoint C: JPEG encoding runs on a dedicated worker, not the simulation thread.
            self.encode_id = self.encode_id.wrapping_add(1);
            let id = self.encode_id;
            self.awaiting.push_back(AwaitingEncode {
                id,
                width,
                height,
                tick: p.tick,
                committed_tick: p.committed_tick,
                seq: p.seq,
                format: p.format,
                quality: p.quality,
                host_submit_ms: p.host_submit_ms,
                readback_ms,
                render_ms,
                camera: p.camera,
            });
            let Some(encode_tx) = &self.encode_tx else {
                self.awaiting.pop_back();
                self.dropped += 1;
                continue;
            };
            if encode_tx.try_send(EncodeJob {
                id,
                rgba,
                width: width as u16,
                height: height as u16,
                format: p.format,
                quality: p.quality,
            }).is_err() {
                // Encoder saturated: drop the newest encoded frame rather than queueing memory.
                self.awaiting.pop_back();
                self.dropped += 1;
            }
        }
        self.drain_encoded();
        // Pending maps are bounded by the staging ring itself (one per busy slot). Never free a
        // slot before its map callback has fired: that would remap a buffer still in flight.
    }

    fn drain_encoded(&mut self) {
        loop {
            let Some(encode_rx) = &self.encode_rx else { return; };
            let done = match encode_rx.try_recv() {
                Ok(done) => done,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.worker_failed = true;
                    self.dropped += self.awaiting.len() as u32;
                    self.awaiting.clear();
                    break;
                }
            };
            // The CPU encoder no longer owns this input; retain at most one buffer.
            // Raw frames retain their owned payload and never share this scratch space.
            if let Some(mut rgba) = done.recycled_rgba {
                rgba.clear();
                self.recycled_rgba = Some(rgba);
            }
            let at = self.awaiting.iter().position(|a| a.id == done.id);
            let Some(at) = at else { continue; };
            let a = self.awaiting.remove(at).unwrap();
            if done.format != a.format || done.quality != a.quality {
                self.dropped += 1;
                continue;
            }
            let Ok(data) = done.data else {
                self.dropped += 1;
                continue;
            };
            self.offer_ready(NativeFrame {
                width: a.width,
                height: a.height,
                tick: a.tick,
                sequence: a.seq,
                committed_tick: a.committed_tick,
                camera: a.camera,
                rgba: data,
                format_code: if done.format == FrameFormat::Jpeg { 1 } else { 0 },
                render_ms: a.render_ms,
                host_submit_ms: a.host_submit_ms,
                readback_ms: a.readback_ms,
                encode_ms: done.encode_ms,
                quality: done.quality,
                dropped: self.dropped,
            });
        }
    }

    fn offer_ready(&mut self, frame: NativeFrame) {
        // Map and JPEG worker completion may be out of order, including on a
        // format switch. Both paths use the same run-scoped sequence gate.
        if self.last_published.is_some_and(|seq| !sequence_is_newer(frame.sequence, seq))
            || self.ready.as_ref().is_some_and(|f| !sequence_is_newer(frame.sequence, f.sequence)) {
            self.dropped = self.dropped.saturating_add(1);
            recycle_image(frame);
            return;
        }
        if let Some(old) = self.ready.replace(frame) {
            recycle_image(old);
            self.dropped = self.dropped.saturating_add(1);
        }
    }

    fn take_ready(&mut self) -> Option<NativeFrame> {
        let mut frame = self.ready.take()?;
        self.last_published = Some(frame.sequence);
        frame.dropped = self.dropped;
        Some(frame)
    }

    // Move run-scoped counters to a new size/format-specific pipeline. Queued frames
    // from the old pipeline are deliberately discarded at this presentation boundary.
    fn inherit_sequence(&mut self, previous: &Self) {
        self.seq = previous.seq;
        self.last_published = previous.last_published;
        self.dropped = previous.dropped.saturating_add(
            (previous.pending.len() + previous.awaiting.len() + previous.ready.is_some() as usize) as u32,
        );
    }

    fn shutdown(&mut self) {
        if !self.pending.is_empty() {
            self.device.poll(wgpu::Maintain::Wait);
            for pending in self.pending.drain(..) {
                if matches!(pending.receiver.recv(),Ok((Ok(()),_))) {
                    self.slots[pending.slot].buffer.unmap();
                }
            }
        }
        self.encode_tx.take();
        if let Some(worker) = self.encoder.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for FramePipeline {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn sequence_is_newer(a: u32, b: u32) -> bool {
    (a.wrapping_sub(b) as i32) > 0
}

// GPU span from the render-only projection pass to the final composite. Reuse
// query resources in queue order; copy each result into its own busy staging slot.
struct RenderTiming {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
}
impl RenderTiming {
    fn new(device: &wgpu::Device) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) { return None; }
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("native render timestamps"), ty: wgpu::QueryType::Timestamp, count: 2,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("native render timestamp resolve"), size: RENDER_TIMESTAMP_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        })
    }
}
fn timestamp_ms(bytes: &[u8], period_ns: f32) -> Option<f32> {
    let start = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
    let end = u64::from_le_bytes(bytes.get(8..16)?.try_into().ok()?);
    if !period_ns.is_finite() || period_ns <= 0.0 || end < start { return None; }
    let ms = ((end - start) as f64 * f64::from(period_ns) / 1e6) as f32;
    ms.is_finite().then_some(ms)
}
#[test]
fn render_timestamp_trailer_is_not_image_data() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&100u64.to_le_bytes());
    bytes.extend_from_slice(&2_000_100u64.to_le_bytes());
    assert_eq!(timestamp_ms(&bytes, 1.0), Some(2.0));
    assert_eq!(timestamp_ms(&bytes[..8], 1.0), None);
    assert_eq!(timestamp_ms(&bytes, 0.0), None);
}

/// Native observation backend. One instance per GPU device and world; it owns no simulation state.
pub struct NativeRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layouts: Layouts,
    // Retained for shader hot-reload and pipeline introspection in later checkpoints.
    #[allow(dead_code)]
    modules: [wgpu::ShaderModule; 8],
    pipelines: Pipelines,
    edge_steps: [wgpu::Buffer; EDGE_STEPS],
    sampler: wgpu::Sampler,
    targets: Targets,
    output: wgpu::Texture,
    pipeline: FramePipeline,
    timing: Option<RenderTiming>,
    projected: wgpu::Buffer,
    visibility: Option<visibility::Visibility>,
    proj_params: wgpu::Buffer,
    frame_uniform_buffer: wgpu::Buffer,
    output_view: wgpu::TextureView,
    nv12: Option<nv12::Converter>,
    nv12_failed: bool,
    adhesion: wgpu::Buffer,
    food: wgpu::Buffer,
    cap: u32,
    width: u32,
    height: u32,
    grid: u32,
    identity_offset: u32,
    cell_stride_words: u32,
    action_offset: u32,
    field_native: bool,
    field_polar: bool,
    field_cic: bool,
    camera: NativeCamera,
    reference_spacing: f32, // immutable for the lifetime of this run
    style: RenderStyle,
    format: FrameFormat,
    quality: u8,
    last_host_submit_ms: f32,
    last_id_tick: u32,
    last_render_uniforms: Option<FrameUniforms>,
    pick_history: VecDeque<PickFrame>,
}

impl NativeRenderer {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        cap: u32,
        grid: u32,
        identity_offset: u32,
        cell_stride_words: u32,
        action_offset: u32,
        field_native: bool,
        field_polar: bool,
        field_cic: bool,
        width: u32,
        height: u32,
        style: RenderStyle,
        format: FrameFormat,
        quality: u8,
    ) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        let layouts = Layouts::new(&device);
        let modules: [wgpu::ShaderModule; 8] = std::array::from_fn(|i| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(SHADERS[i].0),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADERS[i].1)),
            })
        });
        let pipelines = Self::build_pipelines(&device, &layouts, &modules)?;
        // Immutable jump distances: every pass in a submitted command buffer must
        // see its own step, not a uniform overwritten before queue submission.
        let edge_steps = std::array::from_fn(|i| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native edge jump step"),
            contents: bytemuck::cast_slice(&[1u32 << i, 0, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        }));
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("native linear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let internal_w = w * if style.supersample { 2 } else { 1 };
        let internal_h = h * if style.supersample { 2 } else { 1 };
        let targets = Targets::new(&device, internal_w, internal_h);
        let output = create_target(
            &device, "native output", w, h, OUT_FORMAT, wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let output_view = output.create_view(&Default::default());
        let frame_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("native frame uniforms"),
            size: std::mem::size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let projected = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("native projected cells"),
            size: u64::from(cap) * 64,
            // Picking copies the selected cell's stable identity back after resolving the
            // displayed frame. Keep COPY_SRC so that readback remains valid under wgpu.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let proj_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("native projection params"),
            size: std::mem::size_of::<ProjectParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let word = |label| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(&0u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let staging_bytes = u64::from(padded_row(w)) * u64::from(h);
        let pipeline = if format == FrameFormat::Offscreen {
            FramePipeline::offscreen(device.clone())
        } else {
            FramePipeline::new(device.clone(), staging_bytes)
        };
        let visibility = if std::env::var("FLUTTER_GPU_COMPACT").as_deref() == Ok("1") {
            match visibility::Visibility::new(&device, &projected, cap) {
                Ok(v) => { eprintln!("Native visibility: ordered indirect (capacity {cap})"); Some(v) }
                Err(e) => { eprintln!("Native visibility: direct fallback ({e})"); None }
            }
        } else { None };
        let adhesion = word("native adhesion stub");
        let food = word("native food stub");
        let timing = RenderTiming::new(&device);
        Ok(Self {
            device,
            queue,
            layouts,
            modules,
            pipelines,
            edge_steps,
            sampler,
            targets,
            output,
            pipeline,
            timing,
            projected,
            visibility,
            proj_params,
            frame_uniform_buffer,
            output_view,
            nv12: None,
            nv12_failed: false,
            adhesion,
            food,
            cap,
            width: w,
            height: h,
            grid,
            identity_offset,
            cell_stride_words,
            action_offset,
            field_native,
            field_polar,
            field_cic,
            camera: NativeCamera::centered(grid),
            reference_spacing: optical_reference_spacing(grid, style.reference_population, cap),
            style,
            format,
            quality,
            last_host_submit_ms: 0.0,
            last_id_tick: 0,
            last_render_uniforms: None,
            pick_history: VecDeque::with_capacity(PICK_HISTORY_DEPTH),
        })
    }

    fn build_pipelines(
        device: &wgpu::Device,
        l: &Layouts,
        m: &[wgpu::ShaderModule; 8],
    ) -> Result<Pipelines, String> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = |shader: usize,
                        entry: &str,
                        layout: &wgpu::BindGroupLayout,
                        targets: &[Option<wgpu::ColorTargetState>],
                        depth: Option<wgpu::DepthStencilState>| {
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{}:{entry}", SHADERS[shader].0)),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &m[shader],
                    entry_point: Some(if shader == MACRO_LOD && entry == "fs_core" { "vs_core" } else { "vs_main" }), compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: if shader == MACRO_LOD || shader == VORONOI_SPLAT {
                        wgpu::PrimitiveTopology::TriangleStrip
                    } else { wgpu::PrimitiveTopology::TriangleList },
                    ..Default::default()
                },
                depth_stencil: depth,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &m[shader],
                    entry_point: Some(entry), compilation_options: Default::default(),
                    targets,
                }),
                multiview: None,
                cache: None,
            })
        };
        let opaque = |format| Some(wgpu::ColorTargetState::from(format));
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let nearest = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: Default::default(),
            bias: Default::default(),
        };
        let project_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("native project"),
            bind_group_layouts: &[&l.project],
            push_constant_ranges: &[],
        });
        let optical_target = || Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let result = Pipelines {
            flutter_halo: pipeline(MACRO_LOD, "fs_halo", &l.cells, &[optical_target()], None),
            flutter_core: pipeline(MACRO_LOD, "fs_core", &l.cells, &[optical_target()], None),
            flutter_core_inset: pipeline(EDGE_DISTANCE, "fs_core_inset", &l.edge_seed, &[optical_target()], None),
            macro_lod: pipeline(MACRO_LOD, "fs_main", &l.cells, &[Some(wgpu::ColorTargetState {
                format: HDR_FORMAT,
                blend: Some(wgpu::BlendState { color: add, alpha: add }),
                write_mask: wgpu::ColorWrites::ALL,
            })], None),
            voronoi_splat: pipeline(
                VORONOI_SPLAT,
                "fs_main",
                &l.cells,
                &[opaque(HDR_FORMAT), opaque(ID_FORMAT)],
                Some(nearest.clone()),
            ),
            voronoi_id: pipeline(VORONOI_SPLAT, "fs_id", &l.cells, &[opaque(ID_FORMAT)], Some(nearest)),
            voronoi_shade: pipeline(VORONOI_SHADE, "fs_main", &l.shade, &[opaque(HDR_FORMAT)], None),
            edge_exterior: pipeline(EDGE_DISTANCE, "fs_exterior", &l.edge_seed, &[opaque(HDR_FORMAT)], None),
            edge_seed: pipeline(EDGE_DISTANCE, "fs_seed", &l.edge_seed, &[opaque(EDGE_FORMAT)], None),
            edge_jump: pipeline(EDGE_DISTANCE, "fs_jump", &l.edge_jump, &[opaque(EDGE_FORMAT)], None),
            edge_resolve: pipeline(EDGE_DISTANCE, "fs_resolve", &l.edge_resolve, &[opaque(HDR_FORMAT)], None),
            bloom_bright: pipeline(BLOOM, "bright_downsample", &l.bright, &[opaque(HDR_FORMAT)], None),
            bloom_blur_h: pipeline(BLOOM, "blur_h", &l.blur, &[opaque(HDR_FORMAT)], None),
            bloom_blur_v: pipeline(BLOOM, "blur_v", &l.blur, &[opaque(HDR_FORMAT)], None),
            composite: pipeline(COMPOSITE, "fs_srgb", &l.composite, &[opaque(OUT_FORMAT)], None),
            composite_box2x: pipeline(COMPOSITE, "fs_srgb_box2x", &l.composite, &[opaque(OUT_FORMAT)], None),
            field_contours: pipeline(FIELD_CONTOURS, "fs_main", &l.contours, &[opaque(HDR_FORMAT)], None),
            project: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("native project_live"),
                layout: Some(&project_layout),
                module: &m[PROJECT],
                entry_point: Some("project"), compilation_options: Default::default(), cache: None, }),
        };
        let err = pollster::block_on(device.pop_error_scope());
        match err {
            Some(e) => Err(format!("native WGSL validation: {e}")),
            None => Ok(result),
        }
    }

    pub fn uses_indirect(&self) -> bool { self.visibility.is_some() }
    pub fn camera_mut(&mut self) -> &mut NativeCamera { &mut self.camera }
    pub fn style_mut(&mut self) -> &mut RenderStyle { &mut self.style }
    pub fn set_format(&mut self, format: FrameFormat, quality: u8) {
        if (format == FrameFormat::Offscreen) != (self.format == FrameFormat::Offscreen) {
            let bytes = u64::from(padded_row(self.width)) * u64::from(self.height);
            let mut next = if format == FrameFormat::Offscreen {
                FramePipeline::offscreen(self.device.clone())
            } else {
                FramePipeline::new(self.device.clone(), bytes)
            };
            next.inherit_sequence(&self.pipeline);
            let previous = std::mem::replace(&mut self.pipeline, next);
            drop(previous);
        }
        self.format = format;
        self.quality = quality;
    }
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        if (width, height) == (self.width, self.height) { return Ok(()); }
        if !(1..=4096).contains(&width) || !(1..=4096).contains(&height) {
            return Err("native frame dimensions must be between 1 and 4096".into());
        }
        let scale = if self.style.supersample { 2 } else { 1 };
        let internal_width = width.checked_mul(scale).ok_or("native width overflow")?;
        let internal_height = height.checked_mul(scale).ok_or("native height overflow")?;
        let limit = self.device.limits().max_texture_dimension_2d;
        if internal_width > limit || internal_height > limit {
            return Err(format!("native render target exceeds adapter limit {limit}"));
        }
        let bytes = u64::from(padded_row(width)) * u64::from(height);
        if bytes > 128 * 1024 * 1024 {
            return Err("native staging allocation exceeds 128 MiB per frame".into());
        }
        let next_targets = Targets::new(&self.device, internal_width, internal_height);
        let next_output = create_target(
            &self.device, "native output", width, height, OUT_FORMAT, wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let mut next_pipeline = if self.format == FrameFormat::Offscreen {
            FramePipeline::offscreen(self.device.clone())
        } else {
            FramePipeline::new(self.device.clone(), bytes)
        };
        // Sequence identity belongs to the run, not to the resolution-specific staging ring.
        // Otherwise the browser rejects resized frames until their sequence catches up.
        next_pipeline.inherit_sequence(&self.pipeline);
        let previous_pipeline = std::mem::replace(&mut self.pipeline, next_pipeline);
        drop(previous_pipeline);
        self.targets = next_targets;
        self.output_view = next_output.create_view(&Default::default());
        self.output = next_output;
        self.nv12 = None;
        self.nv12_failed = false;
        self.width = width;
        self.height = height;
        self.last_id_tick = 0;
        self.last_render_uniforms = None;
        self.pick_history.clear();
        Ok(())
    }
    #[allow(dead_code)]
    pub fn dimensions(&self) -> (u32, u32) { (self.width, self.height) }

    fn frame_uniforms(&self, px_scale: u32) -> FrameUniforms {
        let s = &self.style;
        let t = ((self.camera.zoom - 3.0) / 3.0).clamp(0.0, 1.0);
        let spacing = self.reference_spacing;
        let screen_spacing = spacing * self.targets.width.min(self.targets.height) as f32
            / self.grid as f32 * self.camera.zoom / px_scale as f32;
        let radius = optical_border_radius(spacing, s.max_border_radius);
        let footprint = edge_footprint(spacing, radius, screen_spacing / spacing);
        // Distant view: points; intermediate: exterior envelopes; close: contacts.
        // The edge shader independently fades mutual contacts over 20–32 px.
        let voronoi = if s.flutter_optics {
            if s.seam_strength <= 0.0 { 0.0 } else { smooth_lod(8.0, 18.0, footprint) }
        } else { t * t * (3.0 - 2.0 * t) };
        let halo_gain = if s.flutter_optics { smooth_lod(10.0, 20.0, footprint) } else { 1.0 };
        FrameUniforms {
            base: RenderUniforms {
                cam_cx: self.camera.cx,
                cam_cy: self.camera.cy,
                zoom: self.camera.zoom,
                world_size: self.grid as f32,
                viewport_w: self.targets.width as f32,
                viewport_h: self.targets.height as f32,
                cell_diameter_texels: 1.0,
                splat_radius_cells: if s.flutter_optics { radius } else { s.splat_radius_cells },
                bokeh_gamma: s.bokeh_gamma,
                seam_strength: s.seam_strength,
                exposure: s.exposure,
                bloom_strength: s.bloom_strength * halo_gain,
                bloom_threshold: 0.85,
                macro_gain: s.macro_gain,
                voronoi_blend: voronoi,
                macro_blend: if s.flutter_optics { 1.0 } else { 1.0 - voronoi },
                contour_opacity: 0.18,
                contour_freq: 1.85,
                contour_grad_min: 0.05,
                contour_grad_max: 0.35,
                contour_ch0: s.contour_channels[0],
                contour_ch1: s.contour_channels[1],
                contour_ch2: s.contour_channels[2],
                contour_ch3: s.contour_channels[3],
                render_mode: 0,
                contours_enabled: u32::from(s.contours),
                grid_size: self.grid,
                max_cells: self.cap,
            },
            px_scale: px_scale as f32,
            field_view: 0,
            field_range: 1.0,
            field_opacity: 0.0,
            adhesion_base: 0.0,
            adhesion_strength: 0.0,
            adhesion_reach: 1.0,
            adhesion_third: 1.0,
            field_native: u32::from(self.field_native),
            field_polar: u32::from(self.field_polar),
            field_cic: u32::from(self.field_cic),
            contours_fixed: u32::from(s.contours_fixed),
            flutter_optics: u32::from(s.flutter_optics),
            edge_mode: s.edge_mode,
            core_scale: s.core_scale,
            halo_radius: s.halo_radius,
            edge_fade: s.edge_fade,
            mean_spacing: spacing,
            _pad_style0: 0,
            _pad_style1: 0,
        }
    }

    fn bind(
        &self,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        uniforms: &wgpu::Buffer,
        rest: &[(u32, wgpu::BindingResource<'_>)],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = std::iter::once((0, uniforms.as_entire_binding()))
            .chain(rest.iter().cloned())
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    fn cells_bind(&self, uniforms: &wgpu::Buffer) -> wgpu::BindGroup {
        self.bind("native cells", &self.layouts.cells, uniforms, &[
            (1, self.projected.as_entire_binding()),
            (2, self.adhesion.as_entire_binding()),
            (3, self.visibility.as_ref().map_or(&self.adhesion, |v| &v.ids).as_entire_binding()),
        ])
    }

    fn draw_cells(&self, pass: &mut wgpu::RenderPass<'_>, frame: &FrameUniforms, half_px: f32) {
        // The saved picking uniforms stay on the original direct path.
        if frame._pad_style0 != 0 {
            if let Some(v) = &self.visibility {
                pass.draw_indirect(&v.args, 0);
                return;
            }
        }
        let period = frame.base.world_size * pixels_per_world(frame);
        let nx = images_along_axis(frame.base.viewport_w, half_px, period);
        let ny = images_along_axis(frame.base.viewport_h, half_px, period);
        for y in 0..ny {
            // Adjacent periodic images are contiguous in instance-index space.
            // Keep the existing row-major order (premultiplied alpha is order-sensitive).
            let first = y * IMAGE_STRIDE * self.cap;
            pass.draw(0..4, first..first + nx * self.cap);
        }
    }

    fn encode_edges(&self, encoder: &mut wgpu::CommandEncoder, uniforms: &wgpu::Buffer, frame: &FrameUniforms) {
        let t = &self.targets;
        let seed = self.bind("native edge seed", &self.layouts.edge_seed, uniforms, &[
            (1, wgpu::BindingResource::TextureView(&t.voronoi_id)),
            (2, self.projected.as_entire_binding()),
        ]);
        let footprint = edge_footprint(frame.mean_spacing,
            frame.base.splat_radius_cells * frame.base.cell_diameter_texels,
            pixels_per_world(frame) / frame.px_scale);
        if footprint <= 20.0 {
            // Analytic, thin silhouette only. No JFA seed/propagation or contact stencil.
            fullscreen(encoder, "native exterior", &t.voronoi_hdr, &self.pipelines.edge_exterior, &seed);
            return;
        }
        fullscreen(encoder, "native edge seed", &t.edge[0], &self.pipelines.edge_seed, &seed);
        let mut source = 0usize;
        let level = edge_jump_level(frame);
        // Bounded JFA+1: descending powers of two followed by one refinement pass.
        // No cell readback, per-particle neighbour search, or simulation-state writes.
        for i in (0..=level).rev().chain(std::iter::once(0)) {
            let group = self.bind("native edge jump", &self.layouts.edge_jump, uniforms, &[
                (3, wgpu::BindingResource::TextureView(&t.edge[source])),
                (4, self.edge_steps[i].as_entire_binding()),
            ]);
            fullscreen(encoder, "native edge jump", &t.edge[1 - source], &self.pipelines.edge_jump, &group);
            source = 1 - source;
        }
        let resolve = self.bind("native edge resolve", &self.layouts.edge_resolve, uniforms, &[
            (1, wgpu::BindingResource::TextureView(&t.voronoi_id)),
            (2, self.projected.as_entire_binding()),
            (3, wgpu::BindingResource::TextureView(&t.edge[source])),
        ]);
        fullscreen(encoder, "native edge resolve", &t.voronoi_hdr, &self.pipelines.edge_resolve, &resolve);
    }

    fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        raw_cells: &wgpu::Buffer,
        field: &wgpu::Buffer,
        tick: u32,
        committed_tick: u32,
        slot: usize,
        mut frame: FrameUniforms,
    ) {
        let params = ProjectParams {
            cap: self.cap,
            identity_offset: self.identity_offset,
            color_mode: self.style.color_mode,
            neural_gain_bits: self.style.neural_gain.to_bits(),
            grid: self.grid,
            cell_stride_words: self.cell_stride_words,
            action_offset: self.action_offset,
            pad1: 0,
        };
        self.queue.write_buffer(&self.proj_params, 0, bytemuck::bytes_of(&params));

        // 1. GPU-resident projection from FLUTTER's authoritative cell buffer.
        {
            let group = self.bind("native project bind", &self.layouts.project, &self.proj_params, &[
                (1, raw_cells.as_entire_binding()),
                (2, self.projected.as_entire_binding()),
            ]);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("native project live"),
                timestamp_writes: self.timing.as_ref().filter(|_| self.format != FrameFormat::Offscreen).map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: &t.queries, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: None,
                }),
            });
            pass.set_pipeline(&self.pipelines.project);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.cap.div_ceil(64), 1, 1);
        }

        if let Some(v) = &self.visibility {
            frame._pad_style0 = v.encode(&self.queue, encoder, &frame);
        }
        // Each begin_frame submits immediately. Queue writes are ordered after prior
        // submissions and before this submission, so one persistent buffer is safe.
        let uniforms = &self.frame_uniform_buffer;
        self.queue.write_buffer(uniforms, 0, bytemuck::bytes_of(&frame));
        let cells = self.cells_bind(uniforms);
        let t = &self.targets;
        let inset = inset_cores(&frame);
        let tissue_fill = tissue_fill_lod(&frame) > BLEND_EPS;
        let edges = frame.base.voronoi_blend > BLEND_EPS;

        if frame.base.macro_blend > BLEND_EPS {
            let mut pass = begin_pass(encoder, "native macro", &[&t.macro_hdr], None);
            pass.set_bind_group(0, &cells, &[]);
            let ppw = pixels_per_world(&frame);
            let half = if frame.flutter_optics != 0 {
                (frame.halo_radius * ppw).max(frame.mean_spacing * 0.42 * 1.45 * ppw)
                    .max(1.5 * frame.px_scale) + frame.px_scale
            } else {
                (MACRO_MIN_HALF_PX * frame.px_scale)
                    .max(MACRO_HALF_CELLS * frame.base.cell_diameter_texels * ppw)
            };
            if frame.flutter_optics != 0 {
                if !inset && frame.base.bloom_strength > BLEND_EPS {
                    pass.set_pipeline(&self.pipelines.flutter_halo);
                    self.draw_cells(&mut pass, &frame, half);
                }
                if !inset {
                    pass.set_pipeline(&self.pipelines.flutter_core);
                    let core_half = (frame.mean_spacing * 0.42 * ppw)
                        .max(0.32 * frame.base.viewport_w.min(frame.base.viewport_h) / 640.0)
                        .max(1.6 * frame.px_scale) * 1.6 + frame.px_scale;
                    self.draw_cells(&mut pass, &frame, core_half);
                }
            } else {
                pass.set_pipeline(&self.pipelines.macro_lod);
                self.draw_cells(&mut pass, &frame, half);
            }
        }
        // Ownership is needed by inset cores even when visible seams are disabled.
        // Distant particles retain the original cheap instanced path.
        if frame_has_ids(&frame) {
            {
                let flutter = frame.flutter_optics != 0;
                let peer_targets = [&t.voronoi_color, &t.voronoi_id];
                let id_targets = [&t.voronoi_id];
                let mut pass = begin_pass(
                    encoder,
                    "native voronoi splat",
                    if flutter { &id_targets[..] } else { &peer_targets[..] },
                    Some(&t.voronoi_depth),
                );
                pass.set_pipeline(if flutter { &self.pipelines.voronoi_id } else { &self.pipelines.voronoi_splat });
                pass.set_bind_group(0, &cells, &[]);
                let site_radius = (frame.base.splat_radius_cells * frame.base.cell_diameter_texels)
                    .max(if tissue_fill { 1.5 * frame.mean_spacing } else { 0.0 });
                let half = site_radius * pixels_per_world(&frame);
                self.draw_cells(&mut pass, &frame, half);
            }
            if inset || tissue_fill {
                let group = self.bind("native inset cores", &self.layouts.edge_seed, &uniforms, &[
                    (1, wgpu::BindingResource::TextureView(&t.voronoi_id)),
                    (2, self.projected.as_entire_binding()),
                ]);
                // One owner-constrained pass shades both core and halo. No independent
                // halo splats at resolved scales, and no duplicate overlapping quads.
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("native inset cores"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &t.macro_hdr, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.pipelines.flutter_core_inset);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
            }
            if frame.flutter_optics != 0 {
                if edges { self.encode_edges(encoder, &uniforms, &frame); }
            } else {
                let shade = self.bind("native shade", &self.layouts.shade, &uniforms, &[
                    (1, wgpu::BindingResource::TextureView(&t.voronoi_color)),
                    (2, wgpu::BindingResource::TextureView(&t.voronoi_id)),
                    (3, wgpu::BindingResource::TextureView(&t.voronoi_depth)),
                    (4, self.projected.as_entire_binding()),
                    (5, self.adhesion.as_entire_binding()),
                ]);
                fullscreen(encoder, "native shade", &t.voronoi_hdr, &self.pipelines.voronoi_shade, &shade);
            }
        }
        if frame.flutter_optics == 0 && frame.base.bloom_strength > BLEND_EPS {
            use wgpu::BindingResource::Sampler;
            let s = (1, Sampler(&self.sampler));
            let bright = self.bind("native bloom bright", &self.layouts.bright, &uniforms, &[
                s.clone(),
                (2, wgpu::BindingResource::TextureView(&t.macro_hdr)),
                (3, wgpu::BindingResource::TextureView(&t.voronoi_hdr)),
            ]);
            let blur = |src: &wgpu::TextureView| {
                self.bind("native bloom blur", &self.layouts.blur, &uniforms, &[
                    s.clone(),
                    (4, wgpu::BindingResource::TextureView(src)),
                ])
            };
            fullscreen(encoder, "native bloom bright", &t.bloom_a, &self.pipelines.bloom_bright, &bright);
            fullscreen(encoder, "native bloom h", &t.bloom_b, &self.pipelines.bloom_blur_h, &blur(&t.bloom_a));
            fullscreen(encoder, "native bloom v", &t.bloom_a, &self.pipelines.bloom_blur_v, &blur(&t.bloom_b));
        }
        if self.style.contours {
            let contours = self.bind("native field contours", &self.layouts.contours, &uniforms, &[
                (1, field.as_entire_binding()),
            ]);
            fullscreen(encoder, "native field contours", &t.contour, &self.pipelines.field_contours, &contours);
        }
        let composite = self.bind("native composite", &self.layouts.composite, &uniforms, &[
            (1, wgpu::BindingResource::Sampler(&self.sampler)),
            (2, wgpu::BindingResource::TextureView(&t.macro_hdr)),
            (3, wgpu::BindingResource::TextureView(&t.voronoi_hdr)),
            (4, wgpu::BindingResource::TextureView(&t.contour)),
            (5, wgpu::BindingResource::TextureView(&t.bloom_a)),
            (6, self.food.as_entire_binding()),
        ]);
        let pipeline = if self.style.supersample {
            &self.pipelines.composite_box2x
        } else {
            &self.pipelines.composite
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("native composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.output_view, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.timing.as_ref().filter(|_| self.format != FrameFormat::Offscreen).map(|t| wgpu::RenderPassTimestampWrites {
                query_set: &t.queries, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(1),
            }),
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &composite, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        let _ = (tick, committed_tick, slot);
    }

    /// Cheap gate for the caller: do not dispatch a full render projection just to
    /// discover that no image can be accepted by the staging/encoding pipeline.
    pub fn can_begin_frame(&self) -> bool {
        self.format == FrameFormat::Offscreen || (self.pipeline.free_slot().is_some()
            && (matches!(self.format, FrameFormat::Rgba | FrameFormat::Nv12) || (!self.pipeline.worker_failed
                && self.pipeline.awaiting.len() < MAX_READY_FRAMES)))
    }

    /// Records and submits one frame. Returns `None` when presentation backpressure blocks.
    pub fn begin_frame(
        &mut self,
        raw_cells: &wgpu::Buffer,
        field: &wgpu::Buffer,
        tick: u32,
        committed_tick: u32,
    ) -> Option<u32> {
        if !self.can_begin_frame() {
            self.pipeline.dropped = self.pipeline.dropped.saturating_add(1);
            return None;
        }
        // Odd dimensions retain the previous RGBA staging path.
        let mut format = if self.format == FrameFormat::Nv12 && (self.nv12_failed || !nv12::supported(self.width,self.height)
            || nv12::size(self.width,self.height) > u64::from(self.device.limits().max_storage_buffer_binding_size)) { FrameFormat::Rgba } else { self.format };
        if format == FrameFormat::Nv12 && self.nv12.is_none() {
            match nv12::Converter::new(&self.device,&self.output_view,self.width,self.height) {
                Ok(converter)=>self.nv12=Some(converter),
                Err(error)=>{eprintln!("GPU NV12 staging unavailable, using RGBA: {error}");self.nv12_failed=true;format=FrameFormat::Rgba;}
            }
        }
        let offscreen = format == FrameFormat::Offscreen;
        let slot = if offscreen { 0 } else { self.pipeline.free_slot()? };
        let started = Instant::now();
        let px_scale = if self.style.supersample { 2 } else { 1 };
        let frame = self.frame_uniforms(px_scale);
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native frame"),
        });
        self.encode_frame(&mut encoder, raw_cells, field, tick, committed_tick, slot, frame);
        let bytes = if offscreen {
            0
        } else {
            let bytes = if format == FrameFormat::Nv12 {
                self.nv12.as_ref().unwrap().encode(&mut encoder,&self.pipeline.slots[slot].buffer,self.width,self.height);
                nv12::size(self.width,self.height)
            } else {
            let bytes = u64::from(padded_row(self.width)) * u64::from(self.height);
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.output,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.pipeline.slots[slot].buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row(self.width)),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            );
            bytes };
            if let Some(t) = &self.timing {
                encoder.resolve_query_set(&t.queries, 0..2, &t.resolve, 0);
                encoder.copy_buffer_to_buffer(&t.resolve, 0, &self.pipeline.slots[slot].buffer, bytes, RENDER_TIMESTAMP_BYTES);
                bytes + RENDER_TIMESTAMP_BYTES
            } else { bytes }
        };
        self.queue.submit(Some(encoder.finish()));
        self.last_host_submit_ms = (started.elapsed().as_secs_f64() * 1000.0) as f32;
        let sequence = if offscreen {
            Some(self.pipeline.note_offscreen_frame())
        } else {
            Some(self.pipeline.submit(
                slot, tick, committed_tick, bytes, format, self.quality,
                self.last_host_submit_ms,
                self.timing.as_ref().map(|_| self.queue.get_timestamp_period()),
                self.camera,
            ))
        }?;
        self.pick_history.push_back(PickFrame { sequence, tick, camera: self.camera, id_geometry: id_geometry(&frame) });
        if self.pick_history.len() > PICK_HISTORY_DEPTH {
            self.pick_history.pop_front();
        }
        self.last_id_tick = tick;
        self.last_render_uniforms = Some(frame);
        Some(sequence)
    }

    /// Nonblocking: returns a completed frame only when one is ready.
    pub fn poll_frame(&mut self) -> Option<NativeFrame> {
        self.pipeline.poll(self.width, self.height);
        self.pipeline.take_ready()
    }

    pub fn has_pending(&self) -> bool {
        !self.pipeline.pending.is_empty()
            || !self.pipeline.awaiting.is_empty()
            || self.pipeline.ready.is_some()
    }

    /// Pick from the displayed render sequence. A stale sequence is rejected instead of
    /// resolving the same pixel against a later simulation state.
    pub fn pick(&mut self, px: u32, py: u32, expected_sequence: u32) -> Result<NativePick, &'static str> {
        let Some(frame) = self.pick_history.iter().find(|frame| frame.sequence == expected_sequence) else {
            return Err("stale_frame");
        };
        let frame_uniforms = self.last_render_uniforms.ok_or("stale_frame")?;
        if !frame.can_resolve_against(self.last_id_tick, self.camera, id_geometry(&frame_uniforms)) {
            return Err("stale_frame");
        }
        // Use the rendered frame's supersampling factor, not pending style settings.
        let ss = frame_uniforms.px_scale as u32;
        let px = px.saturating_mul(ss);
        let py = py.saturating_mul(ss);
        if px >= self.targets.width || py >= self.targets.height { return Err("out_of_bounds"); }
        let id_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("native pick staging"),
            size: u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native pick"),
        });
        // Reuse the most recently rendered full ownership map whenever it exists.
        // At macro LOD only, recreate the requested pixel using the saved geometry.
        // A macro pick clears the map; the next full frame always rebuilds it.
        if !frame_has_ids(&frame_uniforms) {
            let uniforms = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("native pick uniforms"),
                contents: bytemuck::bytes_of(&frame_uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let cells = self.cells_bind(&uniforms);
            let mut pass = begin_pass(
                &mut encoder,
                "native pick splat",
                &[&self.targets.voronoi_id],
                Some(&self.targets.voronoi_depth),
            );
            pass.set_scissor_rect(px, py, 1, 1);
            pass.set_pipeline(&self.pipelines.voronoi_id);
            pass.set_bind_group(0, &cells, &[]);
            let half = frame_uniforms.base.splat_radius_cells * frame_uniforms.base.cell_diameter_texels
                * pixels_per_world(&frame_uniforms);
            self.draw_cells(&mut pass, &frame_uniforms, half);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.voronoi_id_texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &id_staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        id_staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        if !matches!(rx.recv(), Ok(Ok(()))) { return Err("gpu_readback_failed"); }
        let view = id_staging.slice(..4).get_mapped_range();
        let id = bytemuck::pod_read_unaligned::<u32>(&view[..4]);
        drop(view);
        id_staging.unmap();
        let Some(slot) = id.checked_sub(1) else { return Err("empty_pixel"); };
        if slot >= self.cap { return Err("invalid_cell_id"); }

        let identity_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("native pick identity staging"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native pick identity"),
        });
        encoder.copy_buffer_to_buffer(&self.projected, u64::from(slot) * 64 + 48, &identity_staging, 0, 16);
        self.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        identity_staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        if !matches!(rx.recv(), Ok(Ok(()))) { return Err("gpu_readback_failed"); }
        let view = identity_staging.slice(..).get_mapped_range();
        let words: [u32; 4] = bytemuck::pod_read_unaligned(&view[..16]);
        drop(view);
        identity_staging.unmap();
        Ok(NativePick {
            slot,
            born: words[0],
            generation: words[1],
            founder: words[2],
            frame_sequence: expected_sequence,
            frame_tick: frame.tick,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn native_shaders_parse_with_naga() {
        for (name, source) in SHADERS {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            validator.validate(&module).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        }
        let live = include_str!("../live.wgsl");
        let projection = SHADERS.iter().find(|(name, _)| *name == "project_live.wgsl").unwrap().1;
        assert!(live.contains("live_words[b+11u]=0u"), "legacy live word 11 remains reserved");
        assert!(projection.contains("cell_words[id * p.cell_stride_words + p.action_offset + 17u]"), "native reserve-exchange color must read output 17 directly");
        assert!(projection.contains("0.38196668"), "native founder hue must match FLUTTER's 137.508-degree palette");
    }

    #[test]
    fn frame_uniform_layout_is_stable() {
        assert_eq!(std::mem::size_of::<RenderUniforms>(), 112);
        assert_eq!(std::mem::size_of::<FrameUniforms>(), 192);
        assert_eq!(std::mem::size_of::<ProjectParams>(), 32);
    }

    #[test]
    #[ignore = "requires native GPU"]
    fn ordered_visibility_matches_direct_pixels() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("visibility test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            }, None)).expect("device");
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        // Cross a 128-block scan boundary, leave a partial final block, and
        // overlap differently coloured cells to make alpha order observable.
        let cap: u32 = 16_419;
        let mut r = NativeRenderer::new(device.clone(), queue.clone(), cap, 64, 0, 20, 0,
            false, false, false, 128, 96, RenderStyle { color_mode: 0, ..Default::default() },
            FrameFormat::Rgba, 95).expect("renderer");
        let indirect = visibility::Visibility::new(&device, &r.projected, cap).expect("visibility");
        r.visibility = None;
        let mut words = vec![0u32; cap as usize * 20];
        for id in [0, 1, 31, 32, 63, 64, 127, 128, 129, 7500, 16383, 16384, 16418] {
            let slot = &mut words[id*20..][..20];
            slot[0] = (if id == 7500 {32.0f32} else {(id%3) as f32 * 0.02}).to_bits();
            slot[1] = 63.95f32.to_bits();
            slot[4] = 2048;
            slot[5] = 1;
            slot[6] = id as u32;
        }
        let raw = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::STORAGE,
        });
        let field = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: &[0u8;64], usage: wgpu::BufferUsages::STORAGE,
        });
        let render = |r: &mut NativeRenderer| {
            let sequence = r.begin_frame(&raw,&field,1,1).unwrap();
            device.poll(wgpu::Maintain::Wait);
            let frame = r.poll_frame().expect("RGBA image");
            assert_eq!(frame.sequence,sequence);
            frame.rgba
        };
        let mut compact = Some(indirect);
        for flutter in [false,true] {
            r.style.flutter_optics=flutter;
            for (x,y,zoom) in [(0.0,0.0,0.5),(0.1,0.1,8.0),(16.0,16.0,20.0)] {
                r.camera = NativeCamera {cx:x,cy:y,zoom};
                let direct=render(&mut r);
                r.visibility=compact.take();
                let ordered=render(&mut r);
                compact=r.visibility.take();
                assert!(direct==ordered,"visibility changed pixels at zoom {zoom}, flutter={flutter}");
            }
        }
    }

    #[test]
    fn paused_pick_reuse_requires_the_same_tick_and_camera() {
        let camera = NativeCamera { cx: 4.0, cy: 5.0, zoom: 8.0 };
        let geometry = [128.0, 128.0, 2.5, 1.0];
        let frame = PickFrame { sequence: 12, tick: 31, camera, id_geometry: geometry };
        assert!(frame.can_resolve_against(31, camera, geometry));
        assert!(!frame.can_resolve_against(32, camera, geometry));
        assert!(!frame.can_resolve_against(31, NativeCamera { cx: 4.25, ..camera }, geometry));
        assert!(!frame.can_resolve_against(31, camera, [128.0, 128.0, 1.7, 1.0]));
    }

    #[test]
    #[ignore = "requires native GPU"]
    fn native_pick_returns_identity_from_the_displayed_frame() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .expect("native adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("native picker test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(), memory_hints: wgpu::MemoryHints::Performance, },
            None,
        ))
        .expect("native picker device");
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let mut renderer = NativeRenderer::new(
            device.clone(), queue.clone(), 1, 8, 0, 20, 0,
            false, false, false, 32, 32, RenderStyle::default(), FrameFormat::Rgba, 85,
        )
        .expect("native renderer");

        // One live cell centered on the camera. Its birth tick and founder exercise the
        // stable identity readback as well as the cell-index copy from the projection.
        let mut raw_cell_words = [0u32; 20];
        raw_cell_words[5] = 1;
        raw_cell_words[7] = 23;
        raw_cell_words[6] = 7;
        raw_cell_words[0] = 4.0f32.to_bits();
        raw_cell_words[1] = 4.0f32.to_bits();
        raw_cell_words[4] = 2048;
        let raw_cells = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native picker test source cells"),
            contents: bytemuck::cast_slice(&raw_cell_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let field_word = [0u32; 1];
        let field = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native picker test field"),
            contents: bytemuck::cast_slice(&field_word),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let displayed_sequence = renderer.begin_frame(&raw_cells, &field, 31, 31)
            .expect("native test frame");
        let deadline = Instant::now() + Duration::from_secs(5);
        let displayed = loop {
            device.poll(wgpu::Maintain::Wait);
            if let Some(frame) = renderer.poll_frame() {
                if frame.sequence == displayed_sequence { break frame; }
            }
            assert!(Instant::now() < deadline, "native test frame timed out");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(displayed.sequence, displayed_sequence);
        assert_eq!(displayed.format_code, 0);
        assert_eq!(displayed.rgba.len(), 32 * 32 * 4);
        assert_eq!(displayed.encode_ms, 0.0);
        assert!(renderer.pipeline.awaiting.is_empty(), "RGBA must bypass JPEG worker");
        assert!(renderer.begin_frame(&raw_cells, &field, 31, 31).is_some());
        let picked = renderer.pick(16, 16, displayed_sequence).expect("cell at camera center");
        assert_eq!(
            picked,
            NativePick {
                slot: 0,
                born: 23,
                founder: 7,
                generation: 0,
                frame_sequence: displayed_sequence,
                frame_tick: 31,
            }
        );
        // Replacing the staging ring for a different viewport cannot restart the
        // per-run sequence, even while the previous image is still in flight.
        renderer.resize(48, 24).expect("resize native renderer");
        let resized_seq = renderer.begin_frame(&raw_cells, &field, 32, 32)
            .expect("resized native test frame");
        assert!(sequence_is_newer(resized_seq, displayed_sequence));
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            device.poll(wgpu::Maintain::Wait);
            if let Some(frame) = renderer.poll_frame() {
                assert_eq!(frame.sequence, resized_seq);
                assert_eq!((frame.width, frame.height), (48, 24));
                break;
            }
            assert!(Instant::now() < deadline, "resized native frame timed out");
        }
    }

    #[test]
    #[ignore = "requires native GPU"]
    fn native_edge_distance_field_merges_neural_neighbors() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })).expect("native adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("native distance field test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(), memory_hints: wgpu::MemoryHints::Performance, }, None,
        )).expect("native device");
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let mut style = RenderStyle::default();
        style.color_mode = 0; // fixture uses founder colors, independent of application defaults
        style.edge_mode = 2;
        style.edge_fade = 0.45;
        style.seam_strength = 0.7;
        style.bloom_strength = 0.0;
        style.reference_population = 16;
        style.core_scale = 0.25;
        let mut renderer = NativeRenderer::new(
            device.clone(), queue.clone(), 2, 16, 0, 20, 0,
            false, false, false, 128, 128, style, FrameFormat::Rgba, 95,
        ).expect("native distance field renderer");
        let buffer = |label: &str, words: &[u32]| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label), contents: bytemuck::cast_slice(words), usage: wgpu::BufferUsages::STORAGE,
        });
        let field = buffer("field stub", &[0u32; 1]);
        let render = |renderer: &mut NativeRenderer, right: f32, mode: u32| {
            let mut words = [0u32; 40];
            for (i, x) in [6.8f32, 9.2f32].into_iter().enumerate() {
                let base = i * 20;
                words[base + 5] = 1;
                words[base + 6] = i as u32 + 1; // different founder IDs
                words[base + 0] = x.to_bits();
                words[base + 1] = 8.0f32.to_bits();
                words[base + 4] = 2048;
                for k in 0..8 { words[base + 12 + k] = if i == 0 { 0.7f32.to_bits() } else { right.to_bits() }; }
            }
            renderer.style_mut().edge_mode = mode;
            let raw = buffer("synthetic source cells", &words);
            let seq = renderer.begin_frame(&raw, &field, 0, 0).expect("render test frame");
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                device.poll(wgpu::Maintain::Wait);
                if let Some(frame) = renderer.poll_frame() {
                    assert_eq!(frame.sequence, seq);
                    break frame.rgba;
                }
                assert!(Instant::now() < deadline, "distance field test frame timed out");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        // A smaller output at identical camera/density uses the same physical
        // geometry but crosses the exterior-only and points-only LOD thresholds.
        renderer.resize(76, 76).expect("overview targets");
        let overview = renderer.frame_uniforms(1);
        assert_eq!(overview.base.voronoi_blend, 1.0);
        assert!(edge_footprint(overview.mean_spacing, overview.base.splat_radius_cells,
            pixels_per_world(&overview)) <= 20.0);
        let overview_lineage = render(&mut renderer, 0.7, 1);
        let overview_neural = render(&mut renderer, 0.7, 2);
        assert_eq!(overview_lineage, overview_neural, "overview must suppress mutual contacts");
        renderer.style_mut().seam_strength = 0.0;
        let overview_points = render(&mut renderer, 0.7, 1);
        assert_ne!(overview_lineage, overview_points, "overview exterior is missing");
        renderer.style_mut().seam_strength = 0.7;
        renderer.resize(28, 28).expect("distant targets");
        assert_eq!(renderer.frame_uniforms(1).base.voronoi_blend, 0.0);
        let distant = render(&mut renderer, 0.7, 1);
        renderer.style_mut().seam_strength = 0.0;
        assert_eq!(distant, render(&mut renderer, 0.7, 1), "distant edges must be disabled");
        renderer.style_mut().seam_strength = 0.7;
        renderer.resize(128, 128).expect("microscope targets");
        let similar = render(&mut renderer, 0.7, 2);
        let different = render(&mut renderer, -0.7, 2);
        let lineage = render(&mut renderer, 0.7, 1);
        let sum = |image: &[u8], x: usize, y: usize| -> u32 {
            let p = (y * 128 + x) * 4;
            image[p..p + 3].iter().map(|v| u32::from(*v)).sum()
        };
        let band_max = |image: &[u8], x0: usize, x1: usize| -> u32 {
            (x0..=x1).map(|x| sum(image, x, 64)).max().unwrap()
        };
        // Equal signed activation signatures, despite different founders, merge.
        // Opposite signatures have equal mean activity but must form a visible seam.
        assert!(band_max(&similar, 62, 65) < 70, "similar neural cells have an internal seam");
        assert!(band_max(&different, 62, 65) > 120, "opposite neural signatures did not form a seam");
        assert!(band_max(&lineage, 62, 65) > 120, "distinct lineages did not form a seam");
        assert!(band_max(&similar, 32, 36) > 120, "neural exterior envelope is missing");
        assert!(sum(&similar, 12, 64) < 70, "boundary fade extends beyond its support");
        // Move the camera by subpixel increments across the half-resolution seed
        // lattice. With fixed founders, a mutual rim must stay visible and retain
        // comparable integrated brightness rather than blink with raster ownership.
        let mut energies = Vec::new();
        for phase in 0..9 {
            renderer.camera_mut().cx = 8.0 + phase as f32 / 64.0;
            let image = render(&mut renderer, 0.7, 1);
            let energy: u32 = (59..=69).map(|x| sum(&image, x, 64).saturating_sub(40)).sum();
            assert!(band_max(&image, 61, 66) > 100, "mutual contact disappeared at phase {phase}");
            energies.push(energy);
        }
        let low = *energies.iter().min().unwrap();
        let high = *energies.iter().max().unwrap();
        assert!(low as f32 >= high as f32 * 0.65, "unstable mutual contact energy: {energies:?}");
    }
    #[test]
    #[ignore = "requires native GPU"]
    fn native_core_inset_preserves_margin_with_hidden_edges() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })).expect("native adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("native inset core test"),
                required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
                required_limits: wgpu::Limits::downlevel_defaults(), memory_hints: wgpu::MemoryHints::Performance, }, None,
        )).expect("native device");
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let mut style = RenderStyle::default();
        style.reference_population = 16;
        style.core_scale = 2.0;
        style.edge_fade = 0.05;
        style.seam_strength = 0.0;
        style.bloom_strength = 0.0;
        let mut renderer = NativeRenderer::new(
            device.clone(), queue.clone(), 2, 16, 0, 20, 0,
            false, false, false, 128, 128, style, FrameFormat::Rgba, 95,
        ).expect("inset renderer");
        let make_buffer = |label: &str, words: &[u32]| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label), contents: bytemuck::cast_slice(words), usage: wgpu::BufferUsages::STORAGE,
        });
        let field = make_buffer("field stub", &[0u32; 1]);
        let mut words = [0u32; 40];
        for (i, x) in [7.2f32, 8.8f32].into_iter().enumerate() {
            let base = i * 20;
            words[base + 5] = 1;
            words[base + 6] = 1; // same founder: hidden contact still constrains cores
            words[base + 0] = x.to_bits();
            words[base + 1] = 8.0f32.to_bits();
            words[base + 4] = 4096;
        }
        let raw = make_buffer("source cells", &words);
        let frame = renderer.frame_uniforms(1);
        assert!(inset_cores(&frame));
        assert!(frame_has_ids(&frame));
        assert_eq!(frame.base.voronoi_blend, 0.0);
        let seq = renderer.begin_frame(&raw, &field, 0, 0).expect("inset frame");
        let deadline = Instant::now() + Duration::from_secs(10);
        let image = loop {
            device.poll(wgpu::Maintain::Wait);
            if let Some(frame) = renderer.poll_frame() {
                assert_eq!(frame.sequence, seq);
                if device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                    assert!(frame.render_ms.is_some_and(|ms| ms.is_finite() && ms >= 0.0));
                }
                break frame.rgba;
            }
            assert!(Instant::now() < deadline, "inset test frame timed out");
            std::thread::sleep(Duration::from_millis(1));
        };
        let rgb_sum = |x: usize| -> u32 {
            let p = (64 * 128 + x) * 4;
            image[p..p+3].iter().map(|v| u32::from(*v)).sum()
        };
        assert!(rgb_sum(50) > 100 && rgb_sum(77) > 100, "inset removed both cores");
        for x in 62..66 {
            assert!(rgb_sum(x) < 70, "core entered the scale-capped contact at x={x}");
        }
        assert!(rgb_sum(59) > 100 && rgb_sum(68) > 100, "intermediate core gap is too wide");
        // Two successive picks must reuse the full map without clearing it.
        assert_eq!(renderer.pick(50, 64, seq).expect("left core pick").slot, 0);
        assert_eq!(renderer.pick(77, 64, seq).expect("right core pick").slot, 1);
    }

}
