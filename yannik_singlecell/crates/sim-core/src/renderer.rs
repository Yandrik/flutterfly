//! Zero-copy WebGPU visualisation of `SimEngine` state (spec.md section 5).
//!
//! Pass order: macro splats and/or Voronoi G-buffer + shading -> bloom -> contours or field heatmap
//! -> composite.
//! Passes whose contribution is zero (LOD crossfade weight, disabled bloom/contours) are skipped.
//!
//! Screen convention: world +x is right, world +y is down, the camera sits at the viewport centre
//! and `min(width, height)` spans `grid_size / zoom` world units.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use web_time::Instant;
use wgpu::util::DeviceExt;

use crate::config::{CameraState, FieldView, RenderConfig, RenderMode};
use crate::engine::SimResources;
use crate::layout::{Cell, RenderUniforms};

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("WGSL validation error: {0}")]
    ShaderValidation(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("PNG encoding error: {0}")]
    Png(#[from] png::EncodingError),
    #[error("Render error: {0}")]
    Other(String),
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Samples per axis, spread over the whole world, behind `measure_field_range`.
const RANGE_SAMPLES: u32 = 128;
const RANGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Passes weighted at or below this are skipped (`BLEND_EPS` in bloom.wgsl / composite.wgsl).
const BLEND_EPS: f32 = 0.001;
/// Must match `IMAGE_STRIDE` in macro_lod.wgsl / voronoi_splat.wgsl.
const IMAGE_STRIDE: u32 = 8;
/// Half-size of the macro splat quad: max(1.35 px, 0.8 cells) * 1.6 (see macro_lod.wgsl).
const MACRO_MIN_HALF_PX: f32 = 1.35 * 1.6;
const MACRO_HALF_CELLS: f32 = 0.8 * 1.6;

const MACRO_LOD: usize = 0;
const VORONOI_SPLAT: usize = 1;
const VORONOI_SHADE: usize = 2;
const BLOOM: usize = 3;
const FIELD_CONTOURS: usize = 4;
const COMPOSITE: usize = 5;

/// `(file name, embedded source)`, indexed by the constants above.
const EMBEDDED_SHADERS: [(&str, &str); 6] = [
    ("macro_lod.wgsl", include_str!("../shaders/macro_lod.wgsl")),
    ("voronoi_splat.wgsl", include_str!("../shaders/voronoi_splat.wgsl")),
    ("voronoi_shade.wgsl", include_str!("../shaders/voronoi_shade.wgsl")),
    ("bloom.wgsl", include_str!("../shaders/bloom.wgsl")),
    ("field_contours.wgsl", include_str!("../shaders/field_contours.wgsl")),
    ("composite.wgsl", include_str!("../shaders/composite.wgsl")),
];

type ShaderSources = [String; EMBEDDED_SHADERS.len()];

fn hash_shaders<'a>(sources: impl Iterator<Item = &'a str>) -> String {
    let mut hasher = blake3::Hasher::new();
    for ((name, _), source) in EMBEDDED_SHADERS.iter().zip(sources) {
        for part in [name.as_bytes(), source.as_bytes()] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part);
        }
    }
    hasher.finalize().to_hex().to_string()
}

/// `RenderUniforms` plus a renderer-private tail (`FrameUniforms` in WGSL).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniforms {
    base: RenderUniforms,
    /// Internal pixels per output pixel (2 when supersampling).
    px_scale: f32,
    field_view: u32,
    field_range: f32,
    field_opacity: f32,
    /// Contact adhesion parameters for the stress view.
    adhesion_base: f32,
    adhesion_strength: f32,
    adhesion_reach: f32,
    /// How third adhesion values combine: 1, or -1 with `adhesion_complement`.
    adhesion_third: f32,
}

const _: () = assert!(std::mem::size_of::<FrameUniforms>() == 9 * 16);

struct Layouts {
    cells: wgpu::BindGroupLayout,
    shade: wgpu::BindGroupLayout,
    bright: wgpu::BindGroupLayout,
    blur: wgpu::BindGroupLayout,
    contours: wgpu::BindGroupLayout,
    composite: wgpu::BindGroupLayout,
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
                min_binding_size: wgpu::BufferSize::new(size_of::<FrameUniforms>() as u64),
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
        let storage = |binding, visibility, min_size: usize| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(min_size as u64),
            },
            count: None,
        };
        let cells = storage(1, S::VERTEX, size_of::<Cell>());
        let adhesion = storage(2, S::VERTEX, 4);
        // Rgba32Float is only guaranteed as unfilterable: always textureLoad'ed.
        let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
        let filtered = wgpu::TextureSampleType::Float { filterable: true };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };

        Self {
            cells: layout("render cells", &[uniform(S::VERTEX_FRAGMENT), cells, adhesion]),
            shade: layout(
                "voronoi shade",
                &[
                    uniform(S::FRAGMENT),
                    texture(1, unfiltered),
                    texture(2, wgpu::TextureSampleType::Uint),
                    texture(3, wgpu::TextureSampleType::Depth),
                    storage(4, S::FRAGMENT, size_of::<Cell>()),
                    storage(5, S::FRAGMENT, 4),
                ],
            ),
            bright: layout(
                "bloom bright",
                &[uniform(S::FRAGMENT), sampler, texture(2, filtered), texture(3, filtered)],
            ),
            blur: layout("bloom blur", &[uniform(S::FRAGMENT), sampler, texture(4, filtered)]),
            contours: layout(
                "field contours",
                &[
                    uniform(S::FRAGMENT),
                    texture(1, unfiltered),
                    texture(2, unfiltered),
                    texture(3, unfiltered),
                    texture(4, unfiltered),
                ],
            ),
            composite: layout(
                "composite",
                &[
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
                ],
            ),
        }
    }
}

struct Pipelines {
    macro_lod: wgpu::RenderPipeline,
    voronoi_splat: wgpu::RenderPipeline,
    voronoi_shade: wgpu::RenderPipeline,
    bloom_bright: wgpu::RenderPipeline,
    bloom_blur_h: wgpu::RenderPipeline,
    bloom_blur_v: wgpu::RenderPipeline,
    contours: wgpu::RenderPipeline,
    field_heat: wgpu::RenderPipeline,
    field_value: wgpu::RenderPipeline,
    /// Writes the caller's `target_format`.
    composite_target: wgpu::RenderPipeline,
    /// Writes `OFFSCREEN_FORMAT` at internal resolution.
    composite_offscreen: wgpu::RenderPipeline,
    /// Writes `OFFSCREEN_FORMAT` at half the internal resolution (2x2 box filter).
    composite_offscreen_box2x: wgpu::RenderPipeline,
}

impl Pipelines {
    /// Compiles everything inside error scopes, so bad WGSL is an `Err`, never a device panic.
    fn build(
        device: &wgpu::Device,
        layouts: &Layouts,
        sources: &ShaderSources,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self, RenderError> {
        let build = || Self::build_unchecked(device, layouts, sources, target_format);
        match crate::gpu::scoped(device, wgpu::ErrorFilter::Internal, build) {
            (_, Some(err)) => Err(RenderError::ShaderValidation(err.to_string())),
            (pipelines, None) => Ok(pipelines),
        }
    }

    fn build_unchecked(
        device: &wgpu::Device,
        layouts: &Layouts,
        sources: &ShaderSources,
        target_format: wgpu::TextureFormat,
    ) -> Self {
        let modules: [wgpu::ShaderModule; EMBEDDED_SHADERS.len()] = std::array::from_fn(|i| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(EMBEDDED_SHADERS[i].0),
                source: wgpu::ShaderSource::Wgsl(sources[i].as_str().into()),
            })
        });
        let pipeline = |shader: usize,
                        entry: &str,
                        layout: &wgpu::BindGroupLayout,
                        targets: &[Option<wgpu::ColorTargetState>],
                        depth_stencil: Option<wgpu::DepthStencilState>| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[layout],
                push_constant_ranges: &[],
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{}:{entry}", EMBEDDED_SHADERS[shader].0)),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &modules[shader],
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &modules[shader],
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets,
                }),
                multiview: None,
                cache: None,
            })
        };
        let opaque = |format: wgpu::TextureFormat| Some(wgpu::ColorTargetState::from(format));
        let hdr = [opaque(HDR_FORMAT)];
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let additive = [Some(wgpu::ColorTargetState {
            format: HDR_FORMAT,
            blend: Some(wgpu::BlendState { color: add, alpha: add }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let nearest_wins = wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: Default::default(),
            bias: Default::default(),
        };
        // *Srgb attachments encode in hardware; everything else is encoded in the shader.
        let target_entry = if target_format.is_srgb() { "fs_linear" } else { "fs_srgb" };
        let offscreen = [opaque(OFFSCREEN_FORMAT)];

        Self {
            macro_lod: pipeline(MACRO_LOD, "fs_main", &layouts.cells, &additive, None),
            voronoi_splat: pipeline(
                VORONOI_SPLAT,
                "fs_main",
                &layouts.cells,
                &[opaque(HDR_FORMAT), opaque(ID_FORMAT)],
                Some(nearest_wins),
            ),
            voronoi_shade: pipeline(VORONOI_SHADE, "fs_main", &layouts.shade, &hdr, None),
            bloom_bright: pipeline(BLOOM, "bright_downsample", &layouts.bright, &hdr, None),
            bloom_blur_h: pipeline(BLOOM, "blur_h", &layouts.blur, &hdr, None),
            bloom_blur_v: pipeline(BLOOM, "blur_v", &layouts.blur, &hdr, None),
            contours: pipeline(FIELD_CONTOURS, "fs_main", &layouts.contours, &hdr, None),
            field_heat: pipeline(FIELD_CONTOURS, "fs_heat", &layouts.contours, &hdr, None),
            field_value: pipeline(
                FIELD_CONTOURS,
                "fs_value",
                &layouts.contours,
                &[opaque(RANGE_FORMAT)],
                None,
            ),
            composite_target: pipeline(
                COMPOSITE,
                target_entry,
                &layouts.composite,
                &[opaque(target_format)],
                None,
            ),
            composite_offscreen: pipeline(
                COMPOSITE,
                "fs_srgb",
                &layouts.composite,
                &offscreen,
                None,
            ),
            composite_offscreen_box2x: pipeline(
                COMPOSITE,
                "fs_srgb_box2x",
                &layouts.composite,
                &offscreen,
                None,
            ),
        }
    }
}

/// Internal render targets for one resolution.
struct Targets {
    width: u32,
    height: u32,
    macro_hdr: wgpu::TextureView,
    voronoi_color: wgpu::TextureView,
    voronoi_id_texture: wgpu::Texture,
    voronoi_id: wgpu::TextureView,
    voronoi_depth: wgpu::TextureView,
    voronoi_hdr: wgpu::TextureView,
    /// Contour lines, or the heatmap while a field is shown.
    contour: wgpu::TextureView,
    bloom_a: wgpu::TextureView,
    bloom_b: wgpu::TextureView,
}

impl Targets {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let texture = |label, w, h, format, extra| {
            create_target(device, label, w, h, format, wgpu::TextureUsages::TEXTURE_BINDING | extra)
        };
        let view = |label, w, h, format| {
            texture(label, w, h, format, wgpu::TextureUsages::empty())
                .create_view(&Default::default())
        };
        let (half_w, half_h) = (width.div_ceil(2), height.div_ceil(2));
        let voronoi_id_texture =
            texture("voronoi_id", width, height, ID_FORMAT, wgpu::TextureUsages::COPY_SRC);
        Self {
            width,
            height,
            macro_hdr: view("macro_hdr", width, height, HDR_FORMAT),
            voronoi_color: view("voronoi_color", width, height, HDR_FORMAT),
            voronoi_id: voronoi_id_texture.create_view(&Default::default()),
            voronoi_id_texture,
            voronoi_depth: view("voronoi_depth", width, height, DEPTH_FORMAT),
            voronoi_hdr: view("voronoi_hdr", width, height, HDR_FORMAT),
            contour: view("contour", width, height, HDR_FORMAT),
            bloom_a: view("bloom_a", half_w, half_h, HDR_FORMAT),
            bloom_b: view("bloom_b", half_w, half_h, HDR_FORMAT),
        }
    }
}

/// Cached readback path. Kept apart from the window targets, so screenshots and video export
/// never disturb the size used by `render_to_view` / `pick_slot_at_pixel`.
struct Offscreen {
    targets: Targets,
    supersample: u32,
    output: wgpu::Texture,
    staging: wgpu::Buffer,
}

/// A rendered picture on its way back from the GPU; see [`SimRenderer::snapshot`].
pub struct Snapshot {
    readback: crate::gpu::Readback,
    width: u32,
    padded_row: u32,
}

impl Snapshot {
    /// Tightly packed, sRGB-encoded RGBA8 rows (top row first), once the GPU has drawn them.
    pub async fn rgba(self) -> anyhow::Result<Vec<u8>> {
        let bytes = self.readback.bytes().await?;
        Ok(tight_rows(&bytes, self.width, self.padded_row))
    }
}

/// Drops the copy padding at the end of every row.
fn tight_rows(bytes: &[u8], width: u32, padded_row: u32) -> Vec<u8> {
    let row = width as usize * 4;
    let mut tight = Vec::with_capacity(bytes.len() / padded_row as usize * row);
    for line in bytes.chunks_exact(padded_row as usize) {
        tight.extend_from_slice(&line[..row]);
    }
    tight
}

#[derive(Clone, Copy)]
enum Output {
    Target,
    Offscreen,
    OffscreenBox2x,
}

pub struct SimRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    target_format: wgpu::TextureFormat,
    layouts: Layouts,
    sampler: wgpu::Sampler,
    sources: ShaderSources,
    pipelines: Pipelines,
    targets: Targets,
    offscreen: Option<Offscreen>,
}

impl SimRenderer {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let layouts = Layouts::new(&device);
        let sources = EMBEDDED_SHADERS.map(|(_, source)| source.to_owned());
        let pipelines = Pipelines::build(&device, &layouts, &sources, target_format)?;
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom linear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let targets = Targets::new(&device, width.max(1), height.max(1));
        Ok(Self {
            device,
            queue,
            target_format,
            layouts,
            sampler,
            sources,
            pipelines,
            targets,
            offscreen: None,
        })
    }

    /// Resize the internal targets used by `render_to_view` and `pick_slot_at_pixel`.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (width, height) = (width.max(1), height.max(1));
        if (width, height) != (self.targets.width, self.targets.height) {
            self.targets = Targets::new(&self.device, width, height);
        }
    }

    /// Record a full frame into `target_view`, which must have the `target_format` given to `new`
    /// and the size last passed to `new` / `resize`.
    pub fn render_to_view(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
    ) {
        self.encode_frame(
            encoder,
            &self.targets,
            target_view,
            Output::Target,
            resources,
            camera,
            render_cfg,
        );
    }

    /// Render offscreen and return tightly packed, sRGB-encoded RGBA8 rows (top row first).
    pub fn render_to_rgba8(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        self.render_offscreen(resources, camera, render_cfg, width, height, 1)
    }

    /// Like `render_to_rgba8`, but renders at twice the resolution and box-filters 2x2 on the GPU
    /// in linear light, so only `width * height` pixels are read back.
    pub fn render_to_rgba8_supersampled(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        self.render_offscreen(resources, camera, render_cfg, width, height, 2)
    }

    /// Slot of the cell whose Voronoi region covers viewport pixel `(px, py)`, at any zoom.
    pub fn pick_slot_at_pixel(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        px: u32,
        py: u32,
    ) -> Option<u32> {
        let targets = &self.targets;
        if px >= targets.width || py >= targets.height {
            return None;
        }
        let size = (targets.width, targets.height);
        let frame = frame_uniforms(resources, camera, render_cfg, size, 1);
        let uniforms = self.upload_uniforms(&frame);
        let cells = self.cells_bind_group(&uniforms, resources);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pick staging"),
            size: u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.create_encoder("pick");
        // The ID texture may be stale or never drawn (macro LOD), so redraw it, but only the
        // one pixel that is read.
        self.encode_voronoi_splat(
            &mut encoder,
            targets,
            &cells,
            resources,
            &frame,
            Some((px, py)),
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.voronoi_id_texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        self.queue.submit([encoder.finish()]);

        let id = self
            .read_buffer(&staging, |bytes| bytemuck::pod_read_unaligned::<u32>(&bytes[..4]))
            .inspect_err(|err| tracing::warn!("cell pick readback failed: {err}"))
            .ok()?;
        id.checked_sub(1)
    }

    /// Magnitude of `field` that suits the end of the colour scale: its 99th percentile over the
    /// whole world, but at least a tenth of the peak, for worlds that are mostly empty.
    /// `None` if the field is zero everywhere (or `Off`).
    pub fn measure_field_range(
        &self,
        resources: &SimResources<'_>,
        field: FieldView,
    ) -> Result<Option<f32>> {
        if field == FieldView::Off {
            return Ok(None);
        }
        let n = RANGE_SAMPLES;
        let camera = CameraState::centered(resources.config.grid_size);
        let cfg = RenderConfig { field_view: field, ..RenderConfig::default() };
        let uniforms = self.upload_uniforms(&frame_uniforms(resources, &camera, &cfg, (n, n), 1));
        let usage = wgpu::TextureUsages::COPY_SRC;
        let target = create_target(&self.device, "field range", n, n, RANGE_FORMAT, usage);
        let bytes_per_row = padded_bytes_per_row(n); // R32Float and RGBA8 texels are both 4 bytes
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("field range staging"),
            size: u64::from(bytes_per_row) * u64::from(n),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.create_encoder("field range");
        fullscreen(
            &mut encoder,
            "field_value",
            &target.create_view(&Default::default()),
            &self.pipelines.field_value,
            &self.fields_bind_group(&uniforms, resources),
        );
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        self.queue.submit([encoder.finish()]);

        let mut magnitudes: Vec<f32> = self.read_buffer(&staging, |bytes| {
            bytes
                .chunks_exact(bytes_per_row as usize)
                .flat_map(|row| row[..n as usize * 4].chunks_exact(4))
                .map(|texel| bytemuck::pod_read_unaligned::<f32>(texel).abs())
                .filter(|v| v.is_finite())
                .collect()
        })?;
        if magnitudes.is_empty() {
            return Ok(None);
        }
        magnitudes.sort_unstable_by(f32::total_cmp);
        let peak = magnitudes[magnitudes.len() - 1];
        let p99 = magnitudes[(magnitudes.len() - 1) * 99 / 100];
        Ok(Some(p99.max(0.1 * peak)).filter(|range| *range > 1e-6))
    }

    /// Render at `width * height` and write an sRGB PNG.
    pub fn save_png(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        width: u32,
        height: u32,
        path: &Path,
    ) -> Result<()> {
        let pixels = self.render_to_rgba8(resources, camera, render_cfg, width, height)?;
        write_png(path, width, height, &pixels)
            .with_context(|| format!("Failed to write {}", path.display()))
    }

    /// Recompile all render shaders from `dir`. On any error the active pipelines stay in use.
    pub fn reload_shaders_from_dir(&mut self, dir: &Path) -> Result<()> {
        let mut sources = ShaderSources::default();
        for (source, (name, _)) in sources.iter_mut().zip(EMBEDDED_SHADERS) {
            let path = dir.join(name);
            *source = std::fs::read_to_string(&path)
                .map_err(RenderError::from)
                .with_context(|| format!("Failed to read {}", path.display()))?;
        }
        self.pipelines =
            Pipelines::build(&self.device, &self.layouts, &sources, self.target_format)?;
        self.sources = sources;
        Ok(())
    }

    /// BLAKE3 hex digest of the active render WGSL sources.
    pub fn shader_hash(&self) -> String {
        hash_shaders(self.sources.iter().map(String::as_str))
    }

    /// [`Self::shader_hash`] of a renderer using the built-in shaders, without a GPU.
    pub fn embedded_shader_hash() -> String {
        hash_shaders(EMBEDDED_SHADERS.iter().map(|(_, source)| *source))
    }

    fn render_offscreen(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        width: u32,
        height: u32,
        supersample: u32,
    ) -> Result<Vec<u8>> {
        let (offscreen, padded_row) =
            self.draw_offscreen(resources, camera, render_cfg, width, height, supersample, None)?;
        let pixels = self
            .read_buffer(&offscreen.staging, |bytes| tight_rows(bytes, width, padded_row))?;
        self.offscreen = Some(offscreen);
        Ok(pixels)
    }

    /// Renders offscreen like `render_to_rgba8`, without waiting for the GPU: the pixels come
    /// from [`Snapshot::rgba`]. The way to take pictures in a browser.
    pub fn snapshot(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        width: u32,
        height: u32,
    ) -> Result<Snapshot> {
        let padded_row = padded_bytes_per_row(width);
        let size = u64::from(padded_row) * u64::from(height);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snapshot staging"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (offscreen, _) =
            self.draw_offscreen(resources, camera, render_cfg, width, height, 1, Some(&staging))?;
        self.offscreen = Some(offscreen);
        let readback = crate::gpu::Readback::of(self.device.clone(), staging, size);
        Ok(Snapshot { readback, width, padded_row })
    }

    /// Draws a frame into the offscreen targets, copies it into `into` (or the offscreen's own
    /// staging buffer) and submits. Returns the targets to keep and the padded row length.
    #[allow(clippy::too_many_arguments)]
    fn draw_offscreen(
        &mut self,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
        width: u32,
        height: u32,
        supersample: u32,
        into: Option<&wgpu::Buffer>,
    ) -> Result<(Offscreen, u32)> {
        let max_dim = self.device.limits().max_texture_dimension_2d / supersample;
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(RenderError::Other(format!(
                "offscreen size {width}x{height} must be within 1..={max_dim} \
                 ({supersample}x supersampling)"
            ))
            .into());
        }

        let offscreen = match self.offscreen.take() {
            Some(o)
                if (o.output.width(), o.output.height(), o.supersample)
                    == (width, height, supersample) =>
            {
                o
            }
            _ => self.create_offscreen(width, height, supersample),
        };
        let mut encoder = self.create_encoder("render_to_rgba8");
        self.encode_frame(
            &mut encoder,
            &offscreen.targets,
            &offscreen.output.create_view(&Default::default()),
            if supersample == 2 { Output::OffscreenBox2x } else { Output::Offscreen },
            resources,
            camera,
            render_cfg,
        );
        let padded_row = padded_bytes_per_row(width);
        encoder.copy_texture_to_buffer(
            offscreen.output.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: into.unwrap_or(&offscreen.staging),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: None,
                },
            },
            offscreen.output.size(),
        );
        self.queue.submit([encoder.finish()]);
        Ok((offscreen, padded_row))
    }

    fn create_offscreen(&self, width: u32, height: u32, supersample: u32) -> Offscreen {
        Offscreen {
            targets: Targets::new(&self.device, width * supersample, height * supersample),
            supersample,
            output: create_target(
                &self.device,
                "offscreen output",
                width,
                height,
                OFFSCREEN_FORMAT,
                wgpu::TextureUsages::COPY_SRC,
            ),
            staging: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("offscreen staging"),
                size: u64::from(padded_bytes_per_row(width)) * u64::from(height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }
    }

    fn create_encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    /// Block until submitted work is done, then pass the mapped contents to `read`.
    fn read_buffer<T>(
        &self,
        buffer: &wgpu::Buffer,
        read: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, RenderError> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|err| RenderError::Other(format!("buffer map callback lost: {err}")))?
            .map_err(|err| RenderError::Other(format!("buffer map failed: {err}")))?;
        let value = read(&buffer.slice(..).get_mapped_range());
        buffer.unmap();
        Ok(value)
    }

    /// A fresh buffer per frame: several frames/picks can be recorded before any is submitted
    /// without overwriting each other's uniforms.
    fn upload_uniforms(&self, frame: &FrameUniforms) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("frame uniforms"),
            contents: bytemuck::bytes_of(frame),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    fn bind_group(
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

    fn cells_bind_group(
        &self,
        uniforms: &wgpu::Buffer,
        resources: &SimResources<'_>,
    ) -> wgpu::BindGroup {
        let cells = resources.cells_buffer.as_entire_binding();
        let adhesion = resources.adhesion_buffer.as_entire_binding();
        self.bind_group("cells", &self.layouts.cells, uniforms, &[(1, cells), (2, adhesion)])
    }

    fn fields_bind_group(
        &self,
        uniforms: &wgpu::Buffer,
        resources: &SimResources<'_>,
    ) -> wgpu::BindGroup {
        use wgpu::BindingResource::TextureView;
        self.bind_group(
            "world fields",
            &self.layouts.contours,
            uniforms,
            &[
                (1, TextureView(resources.fine_a_view)),
                (2, TextureView(resources.fine_b_view)),
                (3, TextureView(resources.med_view)),
                (4, TextureView(resources.coarse_view)),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_frame(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        output_view: &wgpu::TextureView,
        output: Output,
        resources: &SimResources<'_>,
        camera: &CameraState,
        render_cfg: &RenderConfig,
    ) {
        use wgpu::BindingResource::{Sampler, TextureView};

        let px_scale = if matches!(output, Output::OffscreenBox2x) { 2 } else { 1 };
        let size = (targets.width, targets.height);
        let frame = frame_uniforms(resources, camera, render_cfg, size, px_scale);
        let uniforms = self.upload_uniforms(&frame);
        let cells = self.cells_bind_group(&uniforms, resources);

        if frame.base.macro_blend > BLEND_EPS {
            let mut pass = begin_pass(encoder, "macro_lod", &[&targets.macro_hdr], None);
            pass.set_pipeline(&self.pipelines.macro_lod);
            pass.set_bind_group(0, &cells, &[]);
            let half_px = (MACRO_MIN_HALF_PX * px_scale as f32)
                .max(MACRO_HALF_CELLS * frame.base.cell_diameter_texels * pixels_per_world(&frame));
            draw_cells(&mut pass, resources, &frame, half_px);
        }

        if frame.base.voronoi_blend > BLEND_EPS {
            self.encode_voronoi_splat(encoder, targets, &cells, resources, &frame, None);
            let group = self.bind_group(
                "voronoi_shade",
                &self.layouts.shade,
                &uniforms,
                &[
                    (1, TextureView(&targets.voronoi_color)),
                    (2, TextureView(&targets.voronoi_id)),
                    (3, TextureView(&targets.voronoi_depth)),
                    (4, resources.cells_buffer.as_entire_binding()),
                    (5, resources.adhesion_buffer.as_entire_binding()),
                ],
            );
            let view = &targets.voronoi_hdr;
            fullscreen(encoder, "voronoi_shade", view, &self.pipelines.voronoi_shade, &group);
        }

        if render_cfg.mode != RenderMode::Brightfield && render_cfg.bloom_strength > BLEND_EPS {
            let sampler = (1, Sampler(&self.sampler));
            let bright = self.bind_group(
                "bloom_bright",
                &self.layouts.bright,
                &uniforms,
                &[
                    sampler.clone(),
                    (2, TextureView(&targets.macro_hdr)),
                    (3, TextureView(&targets.voronoi_hdr)),
                ],
            );
            let blur = |source| {
                let rest = [sampler.clone(), (4, TextureView(source))];
                self.bind_group("bloom_blur", &self.layouts.blur, &uniforms, &rest)
            };
            let (a, b) = (&targets.bloom_a, &targets.bloom_b);
            let p = &self.pipelines;
            fullscreen(encoder, "bloom_bright", a, &p.bloom_bright, &bright);
            fullscreen(encoder, "bloom_blur_h", b, &p.bloom_blur_h, &blur(a));
            fullscreen(encoder, "bloom_blur_v", a, &p.bloom_blur_v, &blur(b));
        }

        let overlay = if frame.field_view != 0 {
            Some(("field_heat", &self.pipelines.field_heat))
        } else if render_cfg.contours_enabled {
            Some(("field_contours", &self.pipelines.contours))
        } else {
            None
        };
        if let Some((label, pipeline)) = overlay {
            let group = self.fields_bind_group(&uniforms, resources);
            fullscreen(encoder, label, &targets.contour, pipeline, &group);
        }

        let group = self.bind_group(
            "composite",
            &self.layouts.composite,
            &uniforms,
            &[
                (1, Sampler(&self.sampler)),
                (2, TextureView(&targets.macro_hdr)),
                (3, TextureView(&targets.voronoi_hdr)),
                (4, TextureView(&targets.contour)),
                (5, TextureView(&targets.bloom_a)),
                // A single word tells composite to skip pellet sampling in baseline worlds.
                (6, wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: resources.food_buffer,
                    offset: 0,
                    size: if resources.config.food_particles { None } else { wgpu::BufferSize::new(4) },
                })),
            ],
        );
        let pipeline = match output {
            Output::Target => &self.pipelines.composite_target,
            Output::Offscreen => &self.pipelines.composite_offscreen,
            Output::OffscreenBox2x => &self.pipelines.composite_offscreen_box2x,
        };
        fullscreen(encoder, "composite", output_view, pipeline, &group);
    }

    /// Draw the Voronoi G-buffer, optionally restricted to a single pixel.
    fn encode_voronoi_splat(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        cells: &wgpu::BindGroup,
        resources: &SimResources<'_>,
        frame: &FrameUniforms,
        only_pixel: Option<(u32, u32)>,
    ) {
        let mut pass = begin_pass(
            encoder,
            "voronoi_splat",
            &[&targets.voronoi_color, &targets.voronoi_id],
            Some(&targets.voronoi_depth),
        );
        if let Some((x, y)) = only_pixel {
            pass.set_scissor_rect(x, y, 1, 1);
        }
        pass.set_pipeline(&self.pipelines.voronoi_splat);
        pass.set_bind_group(0, cells, &[]);
        let half_px = frame.base.splat_radius_cells
            * frame.base.cell_diameter_texels
            * pixels_per_world(frame);
        draw_cells(&mut pass, resources, frame, half_px);
    }
}

fn frame_uniforms(
    resources: &SimResources<'_>,
    camera: &CameraState,
    render_cfg: &RenderConfig,
    (width, height): (u32, u32),
    px_scale: u32,
) -> FrameUniforms {
    let mut base = RenderUniforms::from_state(resources.config, camera, render_cfg, width, height);
    if render_cfg.field_view != FieldView::Off {
        base.contours_enabled = 0; // the heatmap takes their place
    }
    FrameUniforms {
        base,
        px_scale: px_scale as f32,
        field_view: render_cfg.field_view.as_u32(),
        field_range: render_cfg.field_range,
        field_opacity: render_cfg.field_opacity,
        adhesion_base: resources.config.adhesion_base,
        adhesion_strength: resources.config.adhesion_strength,
        adhesion_reach: resources.config.adhesion_range.clamp(1.1, 2.0),
        adhesion_third: if resources.config.adhesion_complement { -1.0 } else { 1.0 },
    }
}

/// Keeps `RenderConfig::field_range` at the level of the shown field while `field_auto_range` is on.
#[derive(Default)]
pub struct FieldAutoRange {
    last: Option<(FieldView, Instant)>,
}

impl FieldAutoRange {
    const PERIOD: Duration = Duration::from_millis(500);
    /// Share of the (logarithmic) distance to a new measurement covered per period.
    const SMOOTHING: f32 = 0.35;

    /// Call before rendering a frame; measures at most twice a second.
    pub fn update(
        &mut self,
        renderer: &SimRenderer,
        resources: &SimResources<'_>,
        render_cfg: &mut RenderConfig,
    ) -> Result<()> {
        self.update_at(Instant::now(), renderer, resources, render_cfg)
    }

    /// Like `update` with the frame's own time, for videos that are not rendered in real time.
    pub fn update_at(
        &mut self,
        now: Instant,
        renderer: &SimRenderer,
        resources: &SimResources<'_>,
        render_cfg: &mut RenderConfig,
    ) -> Result<()> {
        let field = render_cfg.field_view;
        if field == FieldView::Off || !render_cfg.field_auto_range {
            self.last = None;
            return Ok(());
        }
        let following = match self.last {
            Some((last_field, at)) if last_field == field => {
                if now.duration_since(at) < Self::PERIOD {
                    return Ok(());
                }
                true
            }
            _ => false,
        };
        self.last = Some((field, now));
        if let Some(measured) = renderer.measure_field_range(resources, field)? {
            let current = render_cfg.field_range.max(1e-6);
            render_cfg.field_range = if following {
                current * (measured / current).powf(Self::SMOOTHING)
            } else {
                measured
            };
        }
        Ok(())
    }
}

fn pixels_per_world(frame: &FrameUniforms) -> f32 {
    let u = &frame.base;
    u.viewport_w.min(u.viewport_h) / u.world_size * u.zoom.max(1e-3)
}

/// How many toroidal images per axis (nearest first) can touch the viewport. The k-th nearest
/// image of any cell is at least `k * period / 2` from the camera, so this is 1 as soon as the
/// view plus one splat radius fits inside a single world period.
fn images_along_axis(viewport_px: f32, splat_half_px: f32, period_px: f32) -> u32 {
    let reach = 0.5 * viewport_px + splat_half_px;
    ((reach / (0.5 * period_px)).ceil() as u32).clamp(1, IMAGE_STRIDE)
}

/// Instanced quads for every slot, once per visible toroidal image.
fn draw_cells(
    pass: &mut wgpu::RenderPass<'_>,
    resources: &SimResources<'_>,
    frame: &FrameUniforms,
    splat_half_px: f32,
) {
    let u = &frame.base;
    let period_px = u.world_size * pixels_per_world(frame);
    let images_x = images_along_axis(u.viewport_w, splat_half_px, period_px);
    let images_y = images_along_axis(u.viewport_h, splat_half_px, period_px);
    let slots = u.max_cells.min((resources.cells_buffer.size() / size_of::<Cell>() as u64) as u32);
    for y in 0..images_y {
        for x in 0..images_x {
            let first = (y * IMAGE_STRIDE + x) * u.max_cells;
            pass.draw(0..6, first..first + slots);
        }
    }
}

/// Begin a pass that clears its attachments to zero (depth to 1).
fn begin_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    colors: &[&wgpu::TextureView],
    depth: Option<&wgpu::TextureView>,
) -> wgpu::RenderPass<'e> {
    let color_attachments: Vec<_> = colors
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
        color_attachments: &color_attachments,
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
    bind_group: &wgpu::BindGroup,
) {
    let mut pass = begin_pass(encoder, label, &[target], None);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

fn create_target(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    extra_usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | extra_usage,
        view_formats: &[],
    })
}

/// RGBA8 row size rounded up to the 256-byte copy alignment (1080 px -> 4352 B).
fn padded_bytes_per_row(width: u32) -> u32 {
    (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}

fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), RenderError> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgba)?;
    writer.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SimConfig;
    use crate::gpu::GpuContext;
    use crate::layout::pack_flags_color;

    const G: u32 = 64;

    /// One red cell near the world corner, one green cell in the middle, zeroed fields.
    struct World {
        gpu: GpuContext,
        config: SimConfig,
        cells: wgpu::Buffer,
        adhesion: wgpu::Buffer,
        food: wgpu::Buffer,
        fields: [wgpu::Texture; 4],
        views: [wgpu::TextureView; 4],
    }

    const CORNER_SLOT: usize = 5;
    const CENTER_SLOT: usize = 700;

    impl World {
        /// `None` (test skipped) on machines without any Vulkan/Metal/DX12 adapter.
        fn new() -> Option<Self> {
            let gpu = GpuContext::new_headless(0)
                .inspect_err(|err| eprintln!("skipping GPU test: {err}"))
                .ok()?;
            let config = SimConfig {
                grid_size: G,
                max_cells: 1024,
                target_pop: 2,
                initial_pop: 2,
                ..SimConfig::search_default()
            };
            let mut cells = vec![Cell::default(); 1024];
            let cell = |pos, r, g| Cell {
                pos,
                energy: 2.0,
                flags_color: pack_flags_color(r, g, 0.0, true),
                ..Cell::default()
            };
            cells[CORNER_SLOT] = cell([0.5, 0.5], 1.0, 0.0);
            cells[CENTER_SLOT] = cell([32.0, 32.0], 0.0, 1.0);
            // Dead cells must be ignored even when they sit on top of a live one.
            cells[CENTER_SLOT + 1].pos = [32.0, 32.0];
            let cells = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&cells),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            // The centre cell shows (-1, 1, -1): green in the adhesion view, like its colour.
            let mut adhesion = vec![0u32; 1024];
            adhesion[CENTER_SLOT] = crate::layout::pack4xi8([-127, 127, -127, 0]);
            let adhesion = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&adhesion),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
            let fields = [G, G, G / 2, G / 8].map(|n| {
                create_target(
                    &gpu.device,
                    "field",
                    n,
                    n,
                    wgpu::TextureFormat::Rgba32Float,
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                )
            });
            let views = fields.each_ref().map(|t| t.create_view(&Default::default()));
            let food = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test food"),
                size: u64::from(G * G) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            Some(Self { gpu, config, cells, adhesion, food, fields, views })
        }

        fn resources(&self) -> SimResources<'_> {
            SimResources {
                config: &self.config,
                food_buffer: &self.food,
                cells_buffer: &self.cells,
                adhesion_buffer: &self.adhesion,
                fine_a_view: &self.views[0],
                fine_b_view: &self.views[1],
                med_view: &self.views[2],
                coarse_view: &self.views[3],
                fine_a_texture: &self.fields[0],
                fine_b_texture: &self.fields[1],
                med_texture: &self.fields[2],
                coarse_texture: &self.fields[3],
            }
        }

        /// Overwrites field texture `index` with `texel(x, y)`.
        fn fill(&self, index: usize, texel: impl Fn(u32, u32) -> [f32; 4]) {
            let texture = &self.fields[index];
            let n = texture.width();
            let data: Vec<[f32; 4]> = (0..n * n).map(|i| texel(i % n, i / n)).collect();
            self.gpu.queue.write_texture(
                texture.as_image_copy(),
                bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(n * 16),
                    rows_per_image: None,
                },
                texture.size(),
            );
        }

        fn renderer(&self, format: wgpu::TextureFormat, w: u32, h: u32) -> SimRenderer {
            SimRenderer::new(self.gpu.device.clone(), self.gpu.queue.clone(), format, w, h).unwrap()
        }
    }

    fn pixel(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * width + x) * 4) as usize;
        rgba[i..i + 4].try_into().unwrap()
    }

    #[test]
    fn shared_wgsl_blocks_are_identical() {
        let block = |shader: usize, start: &str, end: &str| {
            let source = EMBEDDED_SHADERS[shader].1;
            let from = source.find(start).expect(start);
            &source[from..from + source[from..].find(end).expect(end)]
        };
        let uniforms = |s| block(s, "struct FrameUniforms", "// end FrameUniforms");
        for (shader, (name, _)) in EMBEDDED_SHADERS.iter().enumerate() {
            assert_eq!(uniforms(MACRO_LOD), uniforms(shader), "{name}");
        }
        let coverage = |s| block(s, "fn macro_coverage", "\n}\n");
        assert_eq!(coverage(BLOOM), coverage(COMPOSITE));
        let camera = |s| block(s, "struct Cell {", "\nstruct VsOut");
        assert_eq!(
            camera(VORONOI_SPLAT).trim_end(),
            camera(MACRO_LOD).split("// Smallest 1/e^2").next().unwrap().trim_end()
        );
    }

    #[test]
    fn row_padding_and_image_counts() {
        assert_eq!(padded_bytes_per_row(1080), 4352);
        assert_eq!(padded_bytes_per_row(64), 256);
        // Zoomed in: one image. Square full world: one extra for border-straddling splats.
        assert_eq!(images_along_axis(800.0, 10.0, 1600.0), 1);
        assert_eq!(images_along_axis(800.0, 10.0, 800.0), 2);
        assert_eq!(images_along_axis(1440.0, 10.0, 960.0), 2);
        assert_eq!(images_along_axis(1600.0, 10.0, 800.0), 3);
    }

    #[test]
    fn picks_cells_across_the_torus_and_survives_offscreen_renders() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let cfg = RenderConfig::default();
        // Wide window, 10 px per world unit at zoom 1: shows 1.5 world periods.
        let mut renderer = world.renderer(wgpu::TextureFormat::Bgra8UnormSrgb, 960, 640);
        let camera = CameraState::centered(G);
        // Force a different internal size in between.
        renderer.render_to_rgba8(&res, &camera, &cfg, 50, 70).unwrap();
        let mut pick = |x, y| renderer.pick_slot_at_pixel(&res, &camera, &cfg, x, y);

        assert_eq!(pick(480, 320), Some(CENTER_SLOT as u32));
        assert_eq!(pick(300, 320), None);
        assert_eq!(pick(960, 320), None, "outside the viewport");
        // Corner cell (0.5, 0.5): nearest image at x = 165, next period at x = 805, and its
        // splat wraps around the bottom edge.
        for (x, y) in [(165, 5), (805, 5), (165, 635), (150, 5)] {
            assert_eq!(pick(x, y), Some(CORNER_SLOT as u32), "pixel {x},{y}");
        }
    }

    #[test]
    fn feeding_pellets_are_dim_grey_and_cross_texel_edges() {
        let Some(mut world) = World::new() else { return };
        world.config.food_particles = true;
        // Position the pellet just left of x=11. It must remain visible on both sides.
        let word = 512u32 | (15 << 10) | (127 << 16);
        world.gpu.queue.write_buffer(&world.food, 4 * (10 * 64 + 10), &word.to_le_bytes());
        let mut renderer = world.renderer(wgpu::TextureFormat::Rgba8Unorm, 640, 640);
        let image = renderer.render_to_rgba8(
            &world.resources(), &CameraState::centered(G), &RenderConfig::default(), 640, 640,
        ).unwrap();
        for x in [109, 110] {
            let p = (105 * 640 + x) * 4;
            let rgb = &image[p..p + 3];
            assert!(rgb.iter().all(|v| (55..=100).contains(v)), "{rgb:?}");
            assert!(rgb.iter().max().unwrap() - rgb.iter().min().unwrap() < 8, "{rgb:?}");
        }
        let old_centre = (105 * 640 + 105) * 4;
        assert!(image[old_centre] < 40);
    }

    /// The stress view: a squeezed pair is red, a pair held apart by a stretched bond is blue.
    #[test]
    fn stress_view_shows_squeeze_and_tension() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let mut renderer = world.renderer(wgpu::TextureFormat::Rgba8Unorm, 64, 64);
        let cfg = RenderConfig {
            mode: RenderMode::Stress,
            contours_enabled: false,
            bloom_strength: 0.0,
            ..RenderConfig::default()
        };
        let camera = CameraState { cx: 32.0, cy: 32.0, zoom: 12.0 };
        let colour_at = |renderer: &mut SimRenderer, gap: f32, shows: i8| {
            let partner = Cell {
                pos: [32.0 + gap, 32.0],
                energy: 2.0,
                flags_color: pack_flags_color(0.0, 1.0, 0.0, true),
                ..Cell::default()
            };
            let slot = CENTER_SLOT + 2;
            let offset = (slot * size_of::<Cell>()) as u64;
            world.gpu.queue.write_buffer(&world.cells, offset, bytemuck::bytes_of(&partner));
            // The centre cell shows +1, its partner `shows`.
            for (s, value) in [(CENTER_SLOT, 127), (slot, shows)] {
                let packed = crate::layout::pack4xi8([value, 0, 0, 0]);
                world.gpu.queue.write_buffer(&world.adhesion, (s * 4) as u64, bytemuck::bytes_of(&packed));
            }
            let image = renderer.render_to_rgba8(&res, &camera, &cfg, 128, 128).unwrap();
            // The centre cell, a quarter diameter left of its centre (one diameter = 24 px).
            pixel(&image, 128, 58, 64)
        };
        let [r, _, b, _] = colour_at(&mut renderer, 0.6, 127);
        assert!(r > 150 && b < 80, "squeezed: {r} {b}");
        let [r, _, b, _] = colour_at(&mut renderer, 1.25, 127);
        assert!(b > 150 && r < 80, "stretched: {r} {b}");
        // Cells showing opposite values repel: at the same distance nothing is stretched.
        let [r, _, b, _] = colour_at(&mut renderer, 1.25, -127);
        assert!(b < 80 && r < 80, "unbonded: {r} {b}");
    }

    #[test]
    fn readback_is_tight_in_every_mode_and_lod() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let mut renderer = world.renderer(wgpu::TextureFormat::Rgba8Unorm, 64, 64);
        // 100 px rows are 400 B tight but 512 B padded.
        let (w, h) = (100, 60);
        for mode in [
            RenderMode::StainedGlass,
            RenderMode::VoronoiDome,
            RenderMode::Brightfield,
            RenderMode::Adhesion,
        ] {
            for zoom in [1.0, 4.5, 8.0] {
                let cfg = RenderConfig { mode, ..RenderConfig::default() };
                let camera = CameraState { zoom, ..CameraState::centered(G) };
                for supersampled in [false, true] {
                    let image = if supersampled {
                        renderer.render_to_rgba8_supersampled(&res, &camera, &cfg, w, h)
                    } else {
                        renderer.render_to_rgba8(&res, &camera, &cfg, w, h)
                    }
                    .unwrap();
                    let context = format!("{mode:?} zoom {zoom} ss {supersampled}");
                    assert_eq!(image.len(), (w * h * 4) as usize, "{context}");
                    let [r, g, b, a] = pixel(&image, w, 50, 30);
                    assert!(g > r && g > b && a == 255, "{context}: centre {:?}", [r, g, b, a]);
                    let background = pixel(&image, w, 50, 8);
                    if mode == RenderMode::Brightfield {
                        assert_eq!(background, [240, 242, 237, 255], "{context}");
                    } else {
                        assert!(background[..3].iter().all(|&c| c < 40), "{context}");
                    }
                }
            }
        }
        assert!(renderer.render_to_rgba8(&res, &CameraState::default(), &RenderConfig::default(), 0, 8).is_err());
    }

    #[test]
    fn field_range_reads_the_right_channel() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let renderer = world.renderer(wgpu::TextureFormat::Rgba8Unorm, 64, 64);
        for field in FieldView::ALL {
            assert_eq!(renderer.measure_field_range(&res, field).unwrap(), None, "{field:?}");
        }
        world.fill(0, |_, _| [1.0, 2.0, 91.0, 92.0]); // E, D_fine, momentum
        world.fill(1, |_, _| [3.0, -4.0, 5.0, 6.0]); // M0, M1, M2, corpses
        world.fill(2, |_, _| [93.0, 7.0, -8.0, 9.0]); // D_med, M3, M4, M5
        world.fill(3, |_, _| [10.0, -11.0, 94.0, 95.0]); // M6, M7, momentum
        use FieldView::*;
        for (field, expected) in [
            (Energy, 1.0), (Density, 2.0), (M0, 3.0), (M1, 4.0), (M2, 5.0), (Corpse, 6.0),
            (M3, 7.0), (M4, 8.0), (M5, 9.0), (M6, 10.0), (M7, 11.0),
        ] {
            let range = renderer.measure_field_range(&res, field).unwrap().unwrap();
            assert!((range - expected).abs() < 1e-4, "{field:?}: {range}");
        }
        assert_eq!(renderer.measure_field_range(&res, Off).unwrap(), None);

        // A lone spot covering under 1 % of the world still sets the scale.
        world.fill(1, |x, y| [if x < 5 && y < 5 { 10.0 } else { 0.0 }, 0.0, 0.0, 0.0]);
        let range = renderer.measure_field_range(&res, M0).unwrap().unwrap();
        assert!((0.9..1.1).contains(&range), "{range}");
    }

    #[test]
    fn heatmap_shows_sign_wraps_and_mutes_the_cells() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let mut renderer = world.renderer(wgpu::TextureFormat::Rgba8Unorm, 64, 64);
        let camera = CameraState::centered(G);
        let off = renderer
            .render_to_rgba8(&res, &camera, &RenderConfig::default(), 64, 64)
            .unwrap();

        // M0: positive in the left half, negative in the right half.
        world.fill(1, |x, _| [if x < G / 2 { 2.0 } else { -2.0 }, 0.0, 0.0, 0.0]);
        let cfg = |field_view, field_opacity| RenderConfig {
            field_view,
            field_opacity,
            field_range: 2.0,
            contours_enabled: false,
            ..RenderConfig::default()
        };
        let mut render = |cfg: &RenderConfig, camera: &CameraState| {
            renderer.render_to_rgba8(&res, camera, cfg, 64, 64).unwrap()
        };
        let image = render(&cfg(FieldView::M0, 1.0), &camera);
        assert_eq!(pixel(&image, 64, 16, 8), [255, 217, 142, 255]);
        assert_eq!(pixel(&image, 64, 48, 8), [165, 220, 255, 255]);
        // Centred on the seam, the halves swap sides.
        let seam = CameraState { cx: 0.0, cy: 32.0, zoom: 1.0 };
        let wrapped = render(&cfg(FieldView::M0, 1.0), &seam);
        assert_eq!(pixel(&wrapped, 64, 16, 8), [165, 220, 255, 255]);
        assert_eq!(pixel(&wrapped, 64, 48, 8), [255, 217, 142, 255]);
        // Contour settings do not matter while a field is shown.
        let with_contours = RenderConfig { contours_enabled: true, ..cfg(FieldView::M0, 1.0) };
        assert_eq!(render(&with_contours, &camera), image);

        // At zero opacity only the desaturated green cell is left.
        let [r0, g0, b0, _] = pixel(&off, 64, 32, 32);
        let [r, g, b, _] = pixel(&render(&cfg(FieldView::M0, 0.0), &camera), 64, 32, 32);
        assert!(g > r && g > b, "keeps its hue: {:?}", [r, g, b]);
        assert!(g - r.max(b) < g0 - r0.max(b0), "{:?} vs {:?}", [r, g, b], [r0, g0, b0]);
    }

    #[test]
    fn srgb_and_unorm_targets_store_the_same_bytes() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let camera = CameraState { zoom: 8.0, ..CameraState::centered(G) };
        let images = [wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rgba8Unorm].map(
            |format| {
                let mut renderer = world.renderer(format, 64, 64);
                let device = &world.gpu.device;
                let usage = wgpu::TextureUsages::COPY_SRC;
                let target = create_target(device, "target", 64, 64, format, usage);
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 256 * 64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut encoder = renderer.create_encoder("test");
                let view = target.create_view(&Default::default());
                let cfg = RenderConfig::default();
                renderer.render_to_view(&mut encoder, &view, &res, &camera, &cfg);
                encoder.copy_texture_to_buffer(
                    target.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(256),
                            rows_per_image: None,
                        },
                    },
                    target.size(),
                );
                renderer.queue.submit([encoder.finish()]);
                renderer.read_buffer(&staging, |bytes| bytes.to_vec()).unwrap()
            },
        );
        let max_diff = images[0].iter().zip(&images[1]).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(max_diff.unwrap() <= 1, "max difference {max_diff:?}");
    }

    #[test]
    fn broken_hot_reload_keeps_the_previous_pipelines() {
        let Some(world) = World::new() else { return };
        let res = world.resources();
        let mut renderer = world.renderer(wgpu::TextureFormat::Bgra8Unorm, 64, 64);
        let camera = CameraState::centered(G);
        let cfg = RenderConfig::default();
        let hash = renderer.shader_hash();
        let before = renderer.render_to_rgba8(&res, &camera, &cfg, 64, 64).unwrap();

        let dir = std::env::temp_dir().join(format!("sim-renderer-reload-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, source) in EMBEDDED_SHADERS {
            std::fs::write(dir.join(name), source).unwrap();
        }
        let composite = EMBEDDED_SHADERS[COMPOSITE].1;
        let broken = [
            "fn oops( {".to_owned(),                             // parse error
            composite.replace("fs_srgb_box2x", "renamed_entry"), // pipeline error
        ];
        for source in broken {
            std::fs::write(dir.join("composite.wgsl"), source).unwrap();
            let err = renderer.reload_shaders_from_dir(&dir).unwrap_err();
            assert!(matches!(err.downcast_ref(), Some(RenderError::ShaderValidation(_))), "{err}");
            assert_eq!(renderer.shader_hash(), hash);
            assert_eq!(renderer.render_to_rgba8(&res, &camera, &cfg, 64, 64).unwrap(), before);
        }

        std::fs::write(dir.join("composite.wgsl"), format!("{composite}\n// edited\n")).unwrap();
        renderer.reload_shaders_from_dir(&dir).unwrap();
        assert_ne!(renderer.shader_hash(), hash);
        assert_eq!(renderer.render_to_rgba8(&res, &camera, &cfg, 64, 64).unwrap(), before);

        std::fs::remove_file(dir.join("bloom.wgsl")).unwrap();
        assert!(renderer.reload_shaders_from_dir(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
