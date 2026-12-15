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
const OUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const IMAGE_STRIDE: u32 = 8;
const MACRO_MIN_HALF_PX: f32 = 1.35 * 1.6;
const MACRO_HALF_CELLS: f32 = 0.8 * 1.6;
const BLEND_EPS: f32 = 0.001;
const STAGING_DEPTH: usize = 3;
const MAX_READY_FRAMES: usize = 2;
const PICK_HISTORY_DEPTH: usize = 8;

const MACRO_LOD: usize = 0;
const VORONOI_SPLAT: usize = 1;
const VORONOI_SHADE: usize = 2;
const BLOOM: usize = 3;
const COMPOSITE: usize = 4;
const FIELD_CONTOURS: usize = 5;
const PROJECT: usize = 6;

/// Renderer passes are reused from Yannik's; field sampling and projection adapt FLUTTER storage.
const SHADERS: [(&str, &str); 7] = [
    ("macro_lod.wgsl", include_str!("shaders/macro_lod.wgsl")),
    ("voronoi_splat.wgsl", include_str!("shaders/voronoi_splat.wgsl")),
    ("voronoi_shade.wgsl", include_str!("shaders/voronoi_shade.wgsl")),
    ("bloom.wgsl", include_str!("shaders/bloom.wgsl")),
    ("composite.wgsl", include_str!("shaders/composite.wgsl")),
    ("field_contours.wgsl", include_str!("shaders/field_contours.wgsl")),
    ("project_live.wgsl", include_str!("shaders/project_live.wgsl")),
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
    live_words: u32,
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
}

impl PickFrame {
    fn can_resolve_against(self, tick: u32, camera: NativeCamera) -> bool {
        self.tick == tick && self.camera == camera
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
    pub population_hint: u32,
}

impl Default for RenderStyle {
    fn default() -> Self {
        Self {
            color_mode: 0,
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
            edge_mode: 0,
            core_scale: 2.0,
            halo_radius: 2.0,
            edge_fade: 0.18,
            population_hint: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NativeFrame {
    pub width: u32,
    pub height: u32,
    pub tick: u32,
    pub sequence: u32,
    pub committed_tick: u32,
    /// Raw RGBA bytes, or a complete JPEG when `format_code == 1`.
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
    Jpeg,
    /// Render into the offscreen target without image readback or encoding.
    Offscreen,
}

impl FrameFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => Ok(Self::Jpeg),
            "rgba" => Ok(Self::Rgba),
            "offscreen" => Ok(Self::Offscreen),
            _ => Err(format!("unsupported native frame format: {s}")),
        }
    }
}

struct Layouts {
    cells: wgpu::BindGroupLayout,
    shade: wgpu::BindGroupLayout,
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
            ]),
            shade: layout("native voronoi shade", &[
                uniform(S::FRAGMENT),
                texture(1, unfiltered),
                texture(2, wgpu::TextureSampleType::Uint),
                texture(3, wgpu::TextureSampleType::Depth),
                storage(4, S::FRAGMENT, 64),
                storage(5, S::FRAGMENT, 4),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: S::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
    voronoi_splat: wgpu::RenderPipeline,
    voronoi_shade: wgpu::RenderPipeline,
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
    receiver: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    started: Instant,
    tick: u32,
    committed_tick: u32,
    seq: u32,
    format: FrameFormat,
    quality: u8,
    host_submit_ms: f32,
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
}

/// Bounded, asynchronous frame pipeline. Stale frames are dropped rather than accumulated.
struct FramePipeline {
    device: Arc<wgpu::Device>,
    slots: Vec<StagingSlot>,
    pending: VecDeque<Pending>,
    awaiting: VecDeque<AwaitingEncode>,
    ready: Option<NativeFrame>,
    seq: u32,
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
                let data = match job.format {
                    FrameFormat::Jpeg => jpeg::encode_rgba(
                        &job.rgba,
                        job.width,
                        job.height,
                        job.quality,
                    )
                    .map_err(|e| e.to_string()),
                    FrameFormat::Rgba => Ok(job.rgba),
                    FrameFormat::Offscreen => Err("offscreen frames cannot be encoded".into()),
                };
                let encode_ms = (started.elapsed().as_secs_f64() * 1000.0) as f32;
                if result_tx.send(EncodeResult {
                    id: job.id,
                    data,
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
                    size: bytes,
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
            seq: 0,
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
            seq: 0,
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
    ) -> u32 {
        self.seq = self.seq.wrapping_add(1);
        let (tx, rx) = mpsc::channel();
        self.slots[slot].buffer.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.slots[slot].busy = true;
        self.pending.push_back(Pending {
            slot,
            receiver: rx,
            started: Instant::now(),
            tick,
            committed_tick,
            seq: self.seq,
            format,
            quality,
            host_submit_ms,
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
        let mut i = 0;
        while i < self.pending.len() {
            let result = match self.pending[i].receiver.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => { i += 1; continue; }
                Err(mpsc::TryRecvError::Disconnected) => Err(wgpu::BufferAsyncError),
            };
            if result.is_err() {
                let p = self.pending.remove(i).unwrap();
                self.slots[p.slot].busy = false;
                self.dropped += 1;
                continue;
            }
            let p = self.pending.remove(i).unwrap();
            let slot = &mut self.slots[p.slot];
            let readback_ms = (p.started.elapsed().as_secs_f64() * 1000.0) as f32;
            let padded = padded_row(width) as usize * height as usize;
            let view = slot.buffer.slice(..padded as u64).get_mapped_range();
            let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
            for row in view.chunks_exact(padded_row(width) as usize) {
                rgba.extend_from_slice(&row[..width as usize * 4]);
            }
            drop(view);
            slot.buffer.unmap();
            slot.busy = false;

            // Checkpoint C: encoding runs on a dedicated worker, not the simulation thread.
            self.encode_id = self.encode_id.wrapping_add(1);
            let id = self.encode_id;
            if self.awaiting.len() >= MAX_READY_FRAMES {
                let old = self.awaiting.pop_front().unwrap();
                self.dropped += 1;
                let _ = old;
            }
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
        let Some(encode_rx) = &self.encode_rx else { return; };
        loop {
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
            if self.ready.is_some() {
                self.dropped += 1;
            }
            // Bounded latest-frame delivery: never accumulate stale encoded frames.
            if self.ready.is_none() || self.ready.as_ref().is_some_and(|f| sequence_is_newer(a.seq, f.sequence)) {
                self.ready = Some(NativeFrame {
                    width: a.width,
                    height: a.height,
                    tick: a.tick,
                    sequence: a.seq,
                    committed_tick: a.committed_tick,
                    rgba: data,
                    format_code: if done.format == FrameFormat::Jpeg { 1 } else { 0 },
                    render_ms: None,
                    host_submit_ms: a.host_submit_ms,
                    readback_ms: a.readback_ms,
                    encode_ms: done.encode_ms,
                    quality: done.quality,
                    dropped: self.dropped,
                });
            }
        }
        // Pending maps are bounded by the staging ring itself (one per busy slot). Never free a
        // slot before its map callback has fired: that would remap a buffer still in flight.
    }

    fn take_ready(&mut self) -> Option<NativeFrame> {
        self.ready.take()
    }

    fn shutdown(&mut self) {
        if !self.pending.is_empty() {
            self.device.poll(wgpu::Maintain::Wait);
            for pending in self.pending.drain(..) {
                if pending.receiver.recv().is_ok() {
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

/// Native observation backend. One instance per GPU device and world; it owns no simulation state.
pub struct NativeRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layouts: Layouts,
    // Retained for shader hot-reload and pipeline introspection in later checkpoints.
    #[allow(dead_code)]
    modules: [wgpu::ShaderModule; 7],
    pipelines: Pipelines,
    sampler: wgpu::Sampler,
    targets: Targets,
    output: wgpu::Texture,
    pipeline: FramePipeline,
    projected: wgpu::Buffer,
    proj_params: wgpu::Buffer,
    adhesion: wgpu::Buffer,
    food: wgpu::Buffer,
    cap: u32,
    width: u32,
    height: u32,
    grid: u32,
    live_words: u32,
    cell_stride_words: u32,
    action_offset: u32,
    field_native: bool,
    field_polar: bool,
    field_cic: bool,
    camera: NativeCamera,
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
        live_words: u32,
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
        let modules: [wgpu::ShaderModule; 7] = std::array::from_fn(|i| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(SHADERS[i].0),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(SHADERS[i].1)),
            })
        });
        let pipelines = Self::build_pipelines(&device, &layouts, &modules)?;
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
            &device, "native output", w, h, OUT_FORMAT, wgpu::TextureUsages::COPY_SRC,
        );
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
        let adhesion = word("native adhesion stub");
        let food = word("native food stub");
        Ok(Self {
            device,
            queue,
            layouts,
            modules,
            pipelines,
            sampler,
            targets,
            output,
            pipeline,
            projected,
            proj_params,
            adhesion,
            food,
            cap,
            width: w,
            height: h,
            grid,
            live_words,
            cell_stride_words,
            action_offset,
            field_native,
            field_polar,
            field_cic,
            camera: NativeCamera::centered(grid),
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
        m: &[wgpu::ShaderModule; 7],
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
                    entry_point: "vs_main",
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: depth,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &m[shader],
                    entry_point: entry,
                    targets,
                }),
                multiview: None,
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
                Some(nearest),
            ),
            voronoi_shade: pipeline(VORONOI_SHADE, "fs_main", &l.shade, &[opaque(HDR_FORMAT)], None),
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
                entry_point: "project",
            }),
        };
        let err = pollster::block_on(device.pop_error_scope());
        match err {
            Some(e) => Err(format!("native WGSL validation: {e}")),
            None => Ok(result),
        }
    }

    pub fn camera_mut(&mut self) -> &mut NativeCamera { &mut self.camera }
    pub fn style_mut(&mut self) -> &mut RenderStyle { &mut self.style }
    pub fn set_format(&mut self, format: FrameFormat, quality: u8) {
        if (format == FrameFormat::Offscreen) != (self.format == FrameFormat::Offscreen) {
            let bytes = u64::from(padded_row(self.width)) * u64::from(self.height);
            let next = if format == FrameFormat::Offscreen {
                FramePipeline::offscreen(self.device.clone())
            } else {
                FramePipeline::new(self.device.clone(), bytes)
            };
            let previous = std::mem::replace(&mut self.pipeline, next);
            drop(previous);
        }
        self.format = format;
        self.quality = quality;
    }
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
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
            &self.device, "native output", width, height, OUT_FORMAT, wgpu::TextureUsages::COPY_SRC,
        );
        let next_pipeline = if self.format == FrameFormat::Offscreen {
            FramePipeline::offscreen(self.device.clone())
        } else {
            FramePipeline::new(self.device.clone(), bytes)
        };
        let previous_pipeline = std::mem::replace(&mut self.pipeline, next_pipeline);
        drop(previous_pipeline);
        self.targets = next_targets;
        self.output = next_output;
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
        let population = if s.population_hint == 0 { self.cap } else { s.population_hint };
        let spacing = self.grid as f32 / (population.max(1) as f32).sqrt();
        let screen_spacing = spacing * self.targets.width.min(self.targets.height) as f32
            / self.grid as f32 * self.camera.zoom / px_scale as f32;
        // Glass boundaries only become resolvable when adjacent sites span several pixels.
        // Cores remain visible independently of this detail LOD.
        let detail = ((screen_spacing - 2.5) / 3.5).clamp(0.0, 1.0);
        let voronoi = if s.flutter_optics { detail * detail * (3.0 - 2.0 * detail) }
            else { t * t * (3.0 - 2.0 * t) };
        FrameUniforms {
            base: RenderUniforms {
                cam_cx: self.camera.cx,
                cam_cy: self.camera.cy,
                zoom: self.camera.zoom,
                world_size: self.grid as f32,
                viewport_w: self.targets.width as f32,
                viewport_h: self.targets.height as f32,
                cell_diameter_texels: 1.0,
                splat_radius_cells: if s.flutter_optics { (spacing * 1.6).max(1.0) } else { s.splat_radius_cells },
                bokeh_gamma: s.bokeh_gamma,
                seam_strength: s.seam_strength,
                exposure: s.exposure,
                bloom_strength: s.bloom_strength,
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
        ])
    }

    fn draw_cells(&self, pass: &mut wgpu::RenderPass<'_>, frame: &FrameUniforms, half_px: f32) {
        let period = frame.base.world_size * pixels_per_world(frame);
        let nx = images_along_axis(frame.base.viewport_w, half_px, period);
        let ny = images_along_axis(frame.base.viewport_h, half_px, period);
        for y in 0..ny {
            for x in 0..nx {
                let first = (y * IMAGE_STRIDE + x) * self.cap;
                pass.draw(0..6, first..first + self.cap);
            }
        }
    }

    fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        live: &wgpu::Buffer,
        raw_cells: &wgpu::Buffer,
        field: &wgpu::Buffer,
        tick: u32,
        committed_tick: u32,
        slot: usize,
        frame: FrameUniforms,
    ) {
        let params = ProjectParams {
            cap: self.cap,
            live_words: self.live_words,
            color_mode: self.style.color_mode,
            neural_gain_bits: self.style.neural_gain.to_bits(),
            grid: self.grid,
            cell_stride_words: self.cell_stride_words,
            action_offset: self.action_offset,
            pad1: 0,
        };
        self.queue.write_buffer(&self.proj_params, 0, bytemuck::bytes_of(&params));

        // 1. GPU-resident projection from FLUTTER's authoritative live cell buffer.
        {
            let group = self.bind("native project bind", &self.layouts.project, &self.proj_params, &[
                (1, live.as_entire_binding()),
                (2, self.projected.as_entire_binding()),
                (3, raw_cells.as_entire_binding()),
            ]);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("native project live"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.project);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.cap.div_ceil(64), 1, 1);
        }

        let uniforms = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native frame uniforms"),
            contents: bytemuck::bytes_of(&frame),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let cells = self.cells_bind(&uniforms);
        let t = &self.targets;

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
                if frame.base.bloom_strength > BLEND_EPS {
                    pass.set_pipeline(&self.pipelines.flutter_halo);
                    self.draw_cells(&mut pass, &frame, half);
                }
                pass.set_pipeline(&self.pipelines.flutter_core);
                self.draw_cells(&mut pass, &frame, half);
            } else {
                pass.set_pipeline(&self.pipelines.macro_lod);
                self.draw_cells(&mut pass, &frame, half);
            }
        }
        if frame.base.voronoi_blend > BLEND_EPS {
            {
                let mut pass = begin_pass(
                    encoder,
                    "native voronoi splat",
                    &[&t.voronoi_color, &t.voronoi_id],
                    Some(&t.voronoi_depth),
                );
                pass.set_pipeline(&self.pipelines.voronoi_splat);
                pass.set_bind_group(0, &cells, &[]);
                let half = frame.base.splat_radius_cells * frame.base.cell_diameter_texels
                    * pixels_per_world(&frame);
                self.draw_cells(&mut pass, &frame, half);
            }
            let shade = self.bind("native shade", &self.layouts.shade, &uniforms, &[
                (1, wgpu::BindingResource::TextureView(&t.voronoi_color)),
                (2, wgpu::BindingResource::TextureView(&t.voronoi_id)),
                (3, wgpu::BindingResource::TextureView(&t.voronoi_depth)),
                (4, self.projected.as_entire_binding()),
                (5, self.adhesion.as_entire_binding()),
            ]);
            fullscreen(encoder, "native shade", &t.voronoi_hdr, &self.pipelines.voronoi_shade, &shade);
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
        let view = self.output.create_view(&Default::default());
        let mut pass = begin_pass(encoder, "native composite", &[&view], None);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &composite, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        let _ = (tick, committed_tick, slot);
    }

    /// Records and submits one frame. Returns `None` when backpressure blocks (no free staging).
    pub fn begin_frame(
        &mut self,
        live: &wgpu::Buffer,
        raw_cells: &wgpu::Buffer,
        field: &wgpu::Buffer,
        tick: u32,
        committed_tick: u32,
    ) -> Option<u32> {
        let offscreen = self.format == FrameFormat::Offscreen;
        let slot = if offscreen { 0 } else { self.pipeline.free_slot()? };
        let started = Instant::now();
        let px_scale = if self.style.supersample { 2 } else { 1 };
        let frame = self.frame_uniforms(px_scale);
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native frame"),
        });
        self.encode_frame(&mut encoder, live, raw_cells, field, tick, committed_tick, slot, frame);
        let bytes = if offscreen {
            0
        } else {
            let bytes = u64::from(padded_row(self.width)) * u64::from(self.height);
            encoder.copy_texture_to_buffer(
                wgpu::ImageCopyTexture {
                    texture: &self.output,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::ImageCopyBuffer {
                    buffer: &self.pipeline.slots[slot].buffer,
                    layout: wgpu::ImageDataLayout {
                        offset: 0,
                        bytes_per_row: Some(padded_row(self.width)),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
            );
            bytes
        };
        self.queue.submit(Some(encoder.finish()));
        self.last_host_submit_ms = (started.elapsed().as_secs_f64() * 1000.0) as f32;
        let sequence = if offscreen {
            Some(self.pipeline.note_offscreen_frame())
        } else {
            Some(self.pipeline.submit(
                slot, tick, committed_tick, bytes, self.format, self.quality,
                self.last_host_submit_ms,
            ))
        }?;
        self.pick_history.push_back(PickFrame { sequence, tick, camera: self.camera });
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
        if !frame.can_resolve_against(self.last_id_tick, self.camera) {
            return Err("stale_frame");
        }
        // Picking coordinates arrive in output pixels; the ID target uses internal resolution.
        let ss = if self.style.supersample { 2 } else { 1 };
        let px = px.saturating_mul(ss);
        let py = py.saturating_mul(ss);
        if px >= self.targets.width || py >= self.targets.height { return Err("out_of_bounds"); }
        let frame_uniforms = self.last_render_uniforms.ok_or("stale_frame")?;
        let uniforms = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native pick uniforms"),
            contents: bytemuck::bytes_of(&frame_uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let id_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("native pick staging"),
            size: u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("native pick"),
        });
        // The native view can be in macro LOD, where the ID attachment was not drawn. Recreate
        // only the requested pixel using the saved camera and the same projected frame data.
        let cells = self.cells_bind(&uniforms);
        {
            let mut pass = begin_pass(
                &mut encoder,
                "native pick splat",
                &[&self.targets.voronoi_color, &self.targets.voronoi_id],
                Some(&self.targets.voronoi_depth),
            );
            pass.set_scissor_rect(px, py, 1, 1);
            pass.set_pipeline(&self.pipelines.voronoi_splat);
            pass.set_bind_group(0, &cells, &[]);
            let half = frame_uniforms.base.splat_radius_cells * frame_uniforms.base.cell_diameter_texels
                * pixels_per_world(&frame_uniforms);
            self.draw_cells(&mut pass, &frame_uniforms, half);
        }
        encoder.copy_texture_to_buffer(
            wgpu::ImageCopyTexture {
                texture: &self.targets.voronoi_id_texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &id_staging,
                layout: wgpu::ImageDataLayout {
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
    fn paused_pick_reuse_requires_the_same_tick_and_camera() {
        let camera = NativeCamera { cx: 4.0, cy: 5.0, zoom: 8.0 };
        let frame = PickFrame { sequence: 12, tick: 31, camera };
        assert!(frame.can_resolve_against(31, camera));
        assert!(!frame.can_resolve_against(32, camera));
        assert!(!frame.can_resolve_against(31, NativeCamera { cx: 4.25, ..camera }));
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
                required_limits: wgpu::Limits::downlevel_defaults(),
            },
            None,
        ))
        .expect("native picker device");
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let mut renderer = NativeRenderer::new(
            device.clone(), queue.clone(), 1, 8, 20, 20, 0,
            false, false, false, 32, 32, RenderStyle::default(), FrameFormat::Rgba, 85,
        )
        .expect("native renderer");

        // One live cell centered on the camera. Its birth tick and founder exercise the
        // stable identity readback as well as the cell-index copy from the projection.
        let mut live_words = [0u32; 20];
        live_words[0] = 1;
        live_words[1] = 23;
        live_words[2] = 7;
        live_words[3] = 4.0f32.to_bits();
        live_words[4] = 4.0f32.to_bits();
        live_words[7] = 2048;
        let live = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native picker test live words"),
            contents: bytemuck::cast_slice(&live_words),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let raw_cell_words = [0u32; 20];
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

        let displayed_sequence = renderer.begin_frame(&live, &raw_cells, &field, 31, 31)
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
        assert!(renderer.begin_frame(&live, &raw_cells, &field, 31, 31).is_some());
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
    }
}
