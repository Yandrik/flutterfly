//! `SimEngine`: the WebGPU compute simulation (spec sections 3 and 4).
//!
//! One tick is recorded as a single compute pass:
//!
//! 1. `field_step`          grids `[0]` -> `[1]` (blur, decay, oases)
//! 2. `cell_uptake_demand`  cells -> fixed-point demand / density / momentum
//! 3. `cell_sense_rnn`      sense, metabolise, think, move, emit, flag deaths and births
//! 4. `field_resolve`       grids `[1]` + accumulators -> `[0]`, then the thermostat
//! 5. `lifecycle_scan`      prefix sums -> free list, birth list, exact counts, indirect args
//! 6. `lifecycle_apply`     daughters only, dispatched indirectly
//!
//! Grid side `[0]` is therefore always the authoritative post-tick state, and the complete
//! simulation state is `{tick, cells, weights, grids[0], stats}`.

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;

use crate::config::{InitMode, SimConfig};
use crate::layout::{
    ALIVE_BIT, COARSE_ACCUM_PLANES, Cell, DispatchIndirectArgs, FINE_ACCUM_PLANES,
    MED_ACCUM_PLANES, SCAN_BLOCK_SIZE, SCAN_THREADS, SimStats, SimUniforms, WEIGHT_WORDS,
    hsv_to_rgb, pack_flags_color, pack2x16snorm, pack4xi8, pcg4d, unpack2x16snorm,
};

const UNIFORM_SIZE: u64 = std::mem::size_of::<SimUniforms>() as u64;
const STATS_SIZE: u64 = std::mem::size_of::<SimStats>() as u64;
const CELL_SIZE: u64 = std::mem::size_of::<Cell>() as u64;
/// Bytes per `rgba32float` texel.
const TEXEL_SIZE: u32 = 16;

/// Workgroup widths declared in the WGSL entry points.
const FIELD_WORKGROUP: u32 = 8;
const DEMAND_WORKGROUP: u32 = 128;
const SENSE_WORKGROUP: u32 = 64;

/// Largest single staging copy used for uploads and readbacks.
const STAGING_CHUNK: u64 = 64 * 1024 * 1024;
/// Submissions `step` lets the GPU fall behind before it blocks the CPU.
const MAX_IN_FLIGHT: usize = 3;

/// `seed_hi` tweak separating initialization randomness from the per-tick streams.
const INIT_SALT: u32 = 0x5EED_1A17;
/// Cells per founder cluster in `InitMode::Clonal`.
const CLONAL_CLUSTER: u32 = 12;
/// Founder energy multiplier in `InitMode::Clonal`.
const CLONAL_ENERGY_BOOST: f32 = 1.25;
/// Mean nutrient `E` seeded in every fine texel (about 3x the default uptake half-saturation).
const INITIAL_NUTRIENT: f32 = 1.0;
/// Initial bias (fraction of the i8 range) of the division readout `y[15]`; without it half of
/// all random genomes could never divide.
const INIT_DIVIDE_BIAS: f32 = 0.3;

/// Zero-copy GPU buffer & texture handles owned by `SimEngine` and read by `SimRenderer` / checkpoints.
pub struct SimResources<'a> {
    pub config: &'a SimConfig,
    pub cells_buffer: &'a wgpu::Buffer,
    pub fine_a_view: &'a wgpu::TextureView,
    pub fine_b_view: &'a wgpu::TextureView,
    pub med_view: &'a wgpu::TextureView,
    pub coarse_view: &'a wgpu::TextureView,
    pub fine_a_texture: &'a wgpu::Texture,
    pub fine_b_texture: &'a wgpu::Texture,
    pub med_texture: &'a wgpu::Texture,
    pub coarse_texture: &'a wgpu::Texture,
}

/// Decoded single-cell telemetry for click-to-inspect in `sim-viewer`.
#[derive(Clone, Debug)]
pub struct CellInspectInfo {
    pub slot_id: u32,
    pub cell: Cell,
    pub hidden: [f32; 8],
    pub affinity: [f32; 3],
    pub target_density: f32,
    pub alive: bool,
}

/// Complete CPU copy of the simulation state, in GPU memory layout.
///
/// Weights are structure-of-arrays per shard: `weights_lo[word * lo_slots + slot]` and
/// `weights_hi[word * hi_slots + (slot - lo_slots)]`. Grids are row-major RGBA32F texels.
#[derive(Clone, Debug, Default)]
pub struct EngineState {
    pub tick: u32,
    pub stats: SimStats,
    pub cells: Vec<Cell>,
    pub weights_lo: Vec<u32>,
    pub weights_hi: Vec<u32>,
    pub fine_a: Vec<[f32; 4]>,
    pub fine_b: Vec<[f32; 4]>,
    pub med: Vec<[f32; 4]>,
    pub coarse: Vec<[f32; 4]>,
}

// ================================================================================================
// Shaders & pipelines
// ================================================================================================

const SHADER_COUNT: usize = 6;

/// File name and embedded default source of every compute shader, in pass order.
const SHADERS: [(&str, &str); SHADER_COUNT] = [
    (
        "field_step.wgsl",
        include_str!("../shaders/field_step.wgsl"),
    ),
    (
        "cell_uptake_demand.wgsl",
        include_str!("../shaders/cell_uptake_demand.wgsl"),
    ),
    (
        "cell_sense_rnn.wgsl",
        include_str!("../shaders/cell_sense_rnn.wgsl"),
    ),
    (
        "field_resolve.wgsl",
        include_str!("../shaders/field_resolve.wgsl"),
    ),
    (
        "lifecycle_scan.wgsl",
        include_str!("../shaders/lifecycle_scan.wgsl"),
    ),
    (
        "lifecycle_apply.wgsl",
        include_str!("../shaders/lifecycle_apply.wgsl"),
    ),
];

type ShaderSources = [String; SHADER_COUNT];

struct Layouts {
    field: wgpu::BindGroupLayout,
    demand: wgpu::BindGroupLayout,
    sense: wgpu::BindGroupLayout,
    resolve: wgpu::BindGroupLayout,
    scan: wgpu::BindGroupLayout,
    apply: wgpu::BindGroupLayout,
}

#[derive(Clone, Copy)]
enum Slot {
    Uniform,
    /// Read-only storage buffer.
    Ro,
    /// Read-write storage buffer.
    Rw,
    /// Unfilterable 2D texture, sampled with `textureLoad` only.
    Tex,
    /// Write-only `rgba32float` storage texture.
    Out,
}

impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        use Slot::{Out, Ro, Rw, Tex, Uniform};
        let make = |label: &str, slots: &[Slot]| {
            let entries: Vec<_> = (0u32..)
                .zip(slots)
                .map(|(binding, slot)| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: slot.binding_type(),
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        };
        Self {
            field: make(
                "field_step",
                &[Uniform, Tex, Tex, Tex, Tex, Out, Out, Out, Out, Ro],
            ),
            demand: make("cell_uptake_demand", &[Uniform, Ro, Tex, Rw, Rw, Rw]),
            sense: make(
                "cell_sense_rnn",
                &[
                    Uniform, Uniform, Rw, Ro, Tex, Tex, Tex, Tex, Rw, Rw, Rw, Rw, Rw, Rw,
                ],
            ),
            resolve: make(
                "field_resolve",
                &[
                    Uniform, Tex, Tex, Tex, Tex, Out, Out, Out, Out, Ro, Ro, Ro, Rw,
                ],
            ),
            scan: make(
                "lifecycle_scan",
                &[Uniform, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw, Rw],
            ),
            apply: make("lifecycle_apply", &[Uniform, Rw, Rw, Rw, Ro, Ro, Ro]),
        }
    }
}

impl Slot {
    fn binding_type(self) -> wgpu::BindingType {
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        match self {
            Self::Uniform => buffer(wgpu::BufferBindingType::Uniform),
            Self::Ro => buffer(wgpu::BufferBindingType::Storage { read_only: true }),
            Self::Rw => buffer(wgpu::BufferBindingType::Storage { read_only: false }),
            Self::Tex => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            Self::Out => wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
        }
    }
}

struct Pipelines {
    step_fine: wgpu::ComputePipeline,
    step_med: wgpu::ComputePipeline,
    step_coarse: wgpu::ComputePipeline,
    demand: wgpu::ComputePipeline,
    sense: wgpu::ComputePipeline,
    resolve_fine: wgpu::ComputePipeline,
    resolve_med: wgpu::ComputePipeline,
    resolve_coarse: wgpu::ComputePipeline,
    thermostat: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_block_sums: wgpu::ComputePipeline,
    scan_super_sums: wgpu::ComputePipeline,
    scatter_lists: wgpu::ComputePipeline,
    apply: wgpu::ComputePipeline,
}

impl Pipelines {
    /// Compiles all shaders. Any WGSL or pipeline validation error is returned, not panicked.
    fn build(device: &wgpu::Device, layouts: &Layouts, sources: &ShaderSources) -> Result<Self> {
        let mut modules = Vec::with_capacity(SHADER_COUNT);
        for ((name, _), source) in SHADERS.iter().zip(sources) {
            modules.push(
                with_error_scope(device, || compile_shader(device, name, source))
                    .with_context(|| format!("{name} failed to compile"))?,
            );
        }
        let [field, demand, sense, resolve, scan, apply] = &modules[..] else {
            unreachable!("one module per shader")
        };

        with_error_scope(device, || {
            let make = |layout: &wgpu::BindGroupLayout, module, entry: &str| {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(entry),
                    bind_group_layouts: &[layout],
                    push_constant_ranges: &[],
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            };
            Self {
                step_fine: make(&layouts.field, field, "step_fine"),
                step_med: make(&layouts.field, field, "step_med"),
                step_coarse: make(&layouts.field, field, "step_coarse"),
                demand: make(&layouts.demand, demand, "main"),
                sense: make(&layouts.sense, sense, "main"),
                resolve_fine: make(&layouts.resolve, resolve, "resolve_fine"),
                resolve_med: make(&layouts.resolve, resolve, "resolve_med"),
                resolve_coarse: make(&layouts.resolve, resolve, "resolve_coarse"),
                thermostat: make(&layouts.resolve, resolve, "update_thermostat"),
                scan_blocks: make(&layouts.scan, scan, "scan_blocks"),
                scan_block_sums: make(&layouts.scan, scan, "scan_block_sums"),
                scan_super_sums: make(&layouts.scan, scan, "scan_super_sums"),
                scatter_lists: make(&layouts.scan, scan, "scatter_lists"),
                apply: make(&layouts.apply, apply, "main"),
            }
        })
        .context("compute pipeline creation failed")
    }
}

fn compile_shader(device: &wgpu::Device, name: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// Runs `f`, turning validation and out-of-memory errors it raises into an `Err`.
fn with_error_scope<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> Result<T> {
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    // Always pop both scopes before returning.
    let validation = pollster::block_on(device.pop_error_scope());
    let out_of_memory = pollster::block_on(device.pop_error_scope());
    match validation.or(out_of_memory) {
        Some(error) => Err(anyhow::anyhow!("{error}")),
        None => Ok(value),
    }
}

fn hash_sources(sources: &ShaderSources) -> String {
    let mut hasher = blake3::Hasher::new();
    for ((name, _), source) in SHADERS.iter().zip(sources) {
        hasher.update(name.as_bytes());
        hasher.update(&(source.len() as u64).to_le_bytes());
        hasher.update(source.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

// ================================================================================================
// GPU resources (sized by `grid_size` and `max_cells`)
// ================================================================================================

struct Grid {
    size: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl Grid {
    fn new(device: &wgpu::Device, label: &str, size: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: extent(size),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            size,
            texture,
            view,
        }
    }

    fn texel_count(&self) -> usize {
        self.size as usize * self.size as usize
    }
}

fn extent(size: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: size,
        height: size,
        depth_or_array_layers: 1,
    }
}

/// One ping-pong side of the three persistent grids.
struct GridSet {
    fine_a: Grid,
    fine_b: Grid,
    med: Grid,
    coarse: Grid,
}

impl GridSet {
    fn new(device: &wgpu::Device, side: u32, g: u32) -> Self {
        Self {
            fine_a: Grid::new(device, &format!("fine_a[{side}]"), g),
            fine_b: Grid::new(device, &format!("fine_b[{side}]"), g),
            med: Grid::new(device, &format!("med[{side}]"), g / 2),
            coarse: Grid::new(device, &format!("coarse[{side}]"), g / 8),
        }
    }

    fn all(&self) -> [&Grid; 4] {
        [&self.fine_a, &self.fine_b, &self.med, &self.coarse]
    }
}

struct BindGroups {
    field: wgpu::BindGroup,
    demand: wgpu::BindGroup,
    /// One per weight shard (`lo`, `hi`).
    sense: [wgpu::BindGroup; 2],
    resolve: wgpu::BindGroup,
    scan: wgpu::BindGroup,
    apply: wgpu::BindGroup,
}

struct GpuState {
    uniforms: wgpu::Buffer,
    cells: wgpu::Buffer,
    weights_lo: wgpu::Buffer,
    weights_hi: wgpu::Buffer,
    stats: wgpu::Buffer,
    indirect: wgpu::Buffer,
    accum: [wgpu::Buffer; 3],
    /// `[0]` is the authoritative post-tick side; `[1]` only lives within a tick.
    grids: [GridSet; 2],
    bind_groups: BindGroups,
}

impl GpuState {
    fn new(device: &wgpu::Device, layouts: &Layouts, cfg: &SimConfig) -> Result<Self> {
        let binding_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        let largest = (u64::from(lo_slots(cfg)) * u64::from(WEIGHT_WORDS) * 4)
            .max(u64::from(cfg.max_cells) * CELL_SIZE)
            .max(texels(cfg.grid_size) * u64::from(FINE_ACCUM_PLANES) * 4);
        ensure!(
            largest <= binding_limit,
            "max_cells {} / grid_size {} need a {largest}-byte storage binding, but this device \
             allows {binding_limit}",
            cfg.max_cells,
            cfg.grid_size
        );
        with_error_scope(device, || Self::allocate(device, layouts, cfg))
            .context("failed to allocate simulation buffers")
    }

    fn allocate(device: &wgpu::Device, layouts: &Layouts, cfg: &SimConfig) -> Self {
        use wgpu::BufferUsages as Usage;
        let g = cfg.grid_size;
        let slots = u64::from(cfg.max_cells);
        let lo = u64::from(lo_slots(cfg));
        let blocks = u64::from(cfg.max_cells.div_ceil(SCAN_BLOCK_SIZE));
        let supers = blocks.div_ceil(u64::from(SCAN_BLOCK_SIZE));

        let buffer = |label: &str, size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let scratch = Usage::STORAGE | Usage::COPY_DST;
        let state = scratch | Usage::COPY_SRC;

        let uniforms = buffer(
            "sim uniforms",
            UNIFORM_SIZE,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let shards = [
            [0, lo_slots(cfg)],
            [lo_slots(cfg), cfg.max_cells - lo_slots(cfg)],
        ]
        .map(|[base, count]| {
            let shard = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("weight shard"),
                size: 16,
                usage: Usage::UNIFORM,
                mapped_at_creation: true,
            });
            shard
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytemuck::bytes_of(&[base, count, 0, 0]));
            shard.unmap();
            shard
        });
        let cells = buffer("cells", slots * CELL_SIZE, state);
        let genome = u64::from(WEIGHT_WORDS) * 4;
        let weights_lo = buffer("weights_lo", lo * genome, state);
        let weights_hi = buffer("weights_hi", (slots - lo) * genome, state);
        let stats = buffer("stats", STATS_SIZE, state);
        let indirect = buffer(
            "birth dispatch",
            std::mem::size_of::<DispatchIndirectArgs>() as u64,
            scratch | Usage::INDIRECT,
        );
        let accum = [
            ("accum_fine", g, FINE_ACCUM_PLANES),
            ("accum_med", g / 2, MED_ACCUM_PLANES),
            ("accum_coarse", g / 8, COARSE_ACCUM_PLANES),
        ]
        .map(|(label, n, planes)| buffer(label, texels(n) * u64::from(planes) * 4, scratch));
        let free_flag = buffer("free_flag", slots * 4, scratch);
        let birth_flag = buffer("birth_flag", slots * 4, scratch);
        let free_list = buffer("free_list", slots * 4, scratch);
        let birth_list = buffer("birth_list", slots * 4, scratch);
        let elem_prefix = buffer("scan elem_prefix", slots * 8, scratch);
        let block_sums = buffer("scan block_sums", blocks * 8, scratch);
        let super_sums = buffer("scan super_sums", supers * 8, scratch);
        let grids = [GridSet::new(device, 0, g), GridSet::new(device, 1, g)];

        let bind = |label: &str,
                    layout: &wgpu::BindGroupLayout,
                    resources: &[wgpu::BindingResource<'_>]| {
            let entries: Vec<_> = (0u32..)
                .zip(resources)
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding,
                    resource: resource.clone(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let buf = wgpu::Buffer::as_entire_binding;
        let [t0, t1] = grids
            .each_ref()
            .map(|set| set.all().map(|grid| tex(&grid.view)));
        let [accum_fine, accum_med, accum_coarse] = accum.each_ref().map(buf);

        let sense =
            [(&shards[0], &weights_lo), (&shards[1], &weights_hi)].map(|(shard, weights)| {
                bind(
                    "cell_sense_rnn",
                    &layouts.sense,
                    &[
                        buf(&uniforms),
                        buf(shard),
                        buf(&cells),
                        buf(weights),
                        t1[0].clone(),
                        t1[1].clone(),
                        t1[2].clone(),
                        t1[3].clone(),
                        accum_fine.clone(),
                        accum_med.clone(),
                        accum_coarse.clone(),
                        buf(&free_flag),
                        buf(&birth_flag),
                        buf(&stats),
                    ],
                )
            });
        let bind_groups = BindGroups {
            field: bind(
                "field_step",
                &layouts.field,
                &[&[buf(&uniforms)], &t0[..], &t1[..], &[buf(&stats)]].concat(),
            ),
            demand: bind(
                "cell_uptake_demand",
                &layouts.demand,
                &[
                    buf(&uniforms),
                    buf(&cells),
                    t1[0].clone(),
                    accum_fine.clone(),
                    accum_med.clone(),
                    accum_coarse.clone(),
                ],
            ),
            sense,
            resolve: bind(
                "field_resolve",
                &layouts.resolve,
                &[
                    &[buf(&uniforms)],
                    &t1[..],
                    &t0[..],
                    &[accum_fine, accum_med, accum_coarse, buf(&stats)],
                ]
                .concat(),
            ),
            scan: bind(
                "lifecycle_scan",
                &layouts.scan,
                &[
                    &uniforms,
                    &free_flag,
                    &birth_flag,
                    &elem_prefix,
                    &block_sums,
                    &super_sums,
                    &free_list,
                    &birth_list,
                    &stats,
                    &indirect,
                ]
                .map(buf),
            ),
            apply: bind(
                "lifecycle_apply",
                &layouts.apply,
                &[
                    &uniforms,
                    &cells,
                    &weights_lo,
                    &weights_hi,
                    &stats,
                    &free_list,
                    &birth_list,
                ]
                .map(buf),
            ),
        };

        Self {
            uniforms,
            cells,
            weights_lo,
            weights_hi,
            stats,
            indirect,
            accum,
            grids,
            bind_groups,
        }
    }
}

fn tex(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

/// Slots stored in the first weight shard (`SimUniforms::weights_half_slots`).
fn lo_slots(cfg: &SimConfig) -> u32 {
    cfg.max_cells.div_ceil(2)
}

fn texels(n: u32) -> u64 {
    u64::from(n) * u64::from(n)
}

// ================================================================================================
// SimEngine
// ================================================================================================

pub struct SimEngine {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    config: SimConfig,
    tick: u32,
    layouts: Layouts,
    pipelines: Pipelines,
    shader_hash: String,
    gpu: GpuState,
    in_flight: VecDeque<wgpu::SubmissionIndex>,
}

impl SimEngine {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: SimConfig,
    ) -> Result<Self> {
        config.validate()?;
        let sources = SHADERS.map(|(_, source)| source.to_owned());
        let layouts = with_error_scope(&device, || Layouts::new(&device))
            .context("device cannot bind the simulation resources")?;
        let pipelines = Pipelines::build(&device, &layouts, &sources)?;
        let gpu = GpuState::new(&device, &layouts, &config)?;
        let engine = Self {
            device,
            queue,
            config,
            tick: 0,
            layouts,
            pipelines,
            shader_hash: hash_sources(&sources),
            gpu,
            in_flight: VecDeque::new(),
        };
        engine.initialize();
        Ok(engine)
    }

    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// Number of completed (recorded) ticks.
    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// Overrides the tick counter (checkpoint restore). Does not touch GPU state.
    pub fn set_tick(&mut self, tick: u32) {
        self.tick = tick;
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    pub fn cells_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.cells
    }

    pub fn weights_lo_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.weights_lo
    }

    pub fn weights_hi_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.weights_hi
    }

    pub fn stats_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.stats
    }

    /// Slots held by `weights_lo`; the remaining `max_cells - weights_half_slots` are in `weights_hi`.
    pub fn weights_half_slots(&self) -> u32 {
        lo_slots(&self.config)
    }

    pub fn resources(&self) -> SimResources<'_> {
        let GridSet {
            fine_a,
            fine_b,
            med,
            coarse,
        } = &self.gpu.grids[0];
        SimResources {
            config: &self.config,
            cells_buffer: &self.gpu.cells,
            fine_a_view: &fine_a.view,
            fine_b_view: &fine_b.view,
            med_view: &med.view,
            coarse_view: &coarse.view,
            fine_a_texture: &fine_a.texture,
            fine_b_texture: &fine_b.texture,
            med_texture: &med.texture,
            coarse_texture: &coarse.texture,
        }
    }

    /// Applies live parameter changes from the next tick on.
    ///
    /// `grid_size` and `max_cells` size GPU memory and only change through [`Self::reset`]; a new
    /// value here is ignored with a warning, as is a config that fails validation.
    pub fn update_config(&mut self, mut config: SimConfig) {
        if let Err(error) = config.validate() {
            tracing::warn!(%error, "ignoring invalid config update");
            return;
        }
        if (config.grid_size, config.max_cells) != (self.config.grid_size, self.config.max_cells) {
            tracing::warn!(
                "grid_size / max_cells changes need SimEngine::reset; keeping old values"
            );
            config.grid_size = self.config.grid_size;
            config.max_cells = self.config.max_cells;
        }
        self.config = config;
    }

    /// Restarts from tick 0 with `config`, reallocating GPU memory only if its size changed.
    /// On error the engine keeps its current world.
    pub fn reset(&mut self, config: SimConfig) -> Result<()> {
        config.validate()?;
        if (config.grid_size, config.max_cells) != (self.config.grid_size, self.config.max_cells) {
            self.gpu = GpuState::new(&self.device, &self.layouts, &config)?;
        }
        self.config = config;
        self.tick = 0;
        self.initialize();
        Ok(())
    }

    /// Submits `steps` ticks. Returns without waiting for them, except that the CPU is throttled
    /// once the GPU is more than a few submissions behind.
    pub fn step(&mut self, steps: u32) {
        // Short command buffers keep the desktop responsive at multi-million cell counts.
        let batch = (4_000_000 / self.config.max_cells).clamp(1, 16);
        let mut remaining = steps;
        while remaining > 0 {
            let n = remaining.min(batch);
            remaining -= n;
            let mut encoder = self.encoder("sim step");
            self.encode_ticks(&mut encoder, n);
            self.in_flight
                .push_back(self.queue.submit([encoder.finish()]));
            if self.in_flight.len() > MAX_IN_FLIGHT
                && let Some(index) = self.in_flight.pop_front()
            {
                self.device
                    .poll(wgpu::Maintain::WaitForSubmissionIndex(index));
            }
        }
    }

    /// Records one tick. May be called repeatedly on the same encoder.
    pub fn step_into_encoder(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.encode_ticks(encoder, 1);
    }

    fn encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    fn encode_ticks(&mut self, encoder: &mut wgpu::CommandEncoder, n: u32) {
        // Uniforms travel inside the command stream: `queue.write_buffer` would collapse several
        // ticks recorded into one submission onto the last tick's values.
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tick uniforms"),
            size: UNIFORM_SIZE * u64::from(n),
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let uniforms: Vec<_> = (0..n)
            .map(|i| SimUniforms::from_config(&self.config, self.tick.wrapping_add(i)))
            .collect();
        staging
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::cast_slice(&uniforms));
        staging.unmap();

        for (i, u) in (0u64..).zip(&uniforms) {
            encoder.copy_buffer_to_buffer(
                &staging,
                i * UNIFORM_SIZE,
                &self.gpu.uniforms,
                0,
                UNIFORM_SIZE,
            );
            self.encode_tick(encoder, u);
        }
        self.tick = self.tick.wrapping_add(n);
    }

    fn encode_tick(&self, encoder: &mut wgpu::CommandEncoder, u: &SimUniforms) {
        let GpuState {
            stats,
            accum,
            indirect,
            bind_groups: groups,
            ..
        } = &self.gpu;
        let pipes = &self.pipelines;

        // Begin tick: zero the accumulators and per-tick counters. Counts, the cumulative
        // non-finite counter and the thermostat state persist, so stats read after the tick
        // describe exactly that tick.
        for buffer in accum {
            encoder.clear_buffer(buffer, 0, None);
        }
        let deaths = std::mem::offset_of!(SimStats, deaths_this_tick) as u64;
        let sums = std::mem::offset_of!(SimStats, speed_sum_fixed) as u64;
        encoder.clear_buffer(stats, deaths, Some(4));
        encoder.clear_buffer(stats, sums, Some(8)); // speed_sum_fixed, energy_sum_fixed

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sim tick"),
            timestamp_writes: None,
        });
        let grids = [u.grid_size, u.med_size, u.coarse_size].map(|n| n.div_ceil(FIELD_WORKGROUP));

        pass.set_bind_group(0, &groups.field, &[]);
        for (pipeline, n) in [&pipes.step_fine, &pipes.step_med, &pipes.step_coarse]
            .into_iter()
            .zip(grids)
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n, n, 1);
        }

        pass.set_pipeline(&pipes.demand);
        pass.set_bind_group(0, &groups.demand, &[]);
        pass.dispatch_workgroups(u.max_cells.div_ceil(DEMAND_WORKGROUP), 1, 1);

        pass.set_pipeline(&pipes.sense);
        let shard_slots = [u.weights_half_slots, u.max_cells - u.weights_half_slots];
        for (group, slots) in groups.sense.iter().zip(shard_slots) {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(slots.div_ceil(SENSE_WORKGROUP), 1, 1);
        }

        pass.set_bind_group(0, &groups.resolve, &[]);
        for (pipeline, n) in [
            &pipes.resolve_fine,
            &pipes.resolve_med,
            &pipes.resolve_coarse,
        ]
        .into_iter()
        .zip(grids)
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n, n, 1);
        }
        pass.set_pipeline(&pipes.thermostat);
        pass.dispatch_workgroups(1, 1, 1);

        pass.set_bind_group(0, &groups.scan, &[]);
        for (pipeline, workgroups) in [
            (&pipes.scan_blocks, u.num_scan_blocks),
            (&pipes.scan_block_sums, u.num_super_blocks),
            (&pipes.scan_super_sums, 1),
            (&pipes.scatter_lists, u.max_cells.div_ceil(SCAN_THREADS)),
        ] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }

        pass.set_pipeline(&pipes.apply);
        pass.set_bind_group(0, &groups.apply, &[]);
        pass.dispatch_workgroups_indirect(indirect, 0);
    }

    // --------------------------------------------------------------------------------------------
    // Readback (blocking: waits for every submitted tick)
    // --------------------------------------------------------------------------------------------

    /// Telemetry of the last submitted tick. Blocks until the GPU has finished it.
    pub fn read_stats(&self) -> SimStats {
        let mut stats = SimStats::zeroed();
        self.read_buffer(&self.gpu.stats, 0, STATS_SIZE, |bytes| {
            bytemuck::bytes_of_mut(&mut stats).copy_from_slice(bytes);
        });
        stats
    }

    /// Decodes one slot, dead or alive; `None` if `slot_id` is out of range.
    pub fn inspect_cell(&self, slot_id: u32) -> Option<CellInspectInfo> {
        if slot_id >= self.config.max_cells {
            return None;
        }
        let mut cell = Cell::zeroed();
        self.read_buffer(
            &self.gpu.cells,
            u64::from(slot_id) * CELL_SIZE,
            CELL_SIZE,
            |bytes| {
                bytemuck::bytes_of_mut(&mut cell).copy_from_slice(bytes);
            },
        );
        let pairs = cell.hidden_packed.map(unpack2x16snorm);
        let hidden = std::array::from_fn(|i| pairs[i / 2][i % 2]);
        let [ax, ay] = unpack2x16snorm(cell.traits_packed[0]);
        let [az, target_density] = unpack2x16snorm(cell.traits_packed[1]);
        Some(CellInspectInfo {
            slot_id,
            cell,
            hidden,
            affinity: [ax, ay, az],
            target_density,
            alive: cell.flags_color & ALIVE_BIT != 0,
        })
    }

    /// BLAKE3 over the complete state (see [`EngineState`]) for bit-exact replay checks.
    pub fn compute_state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.tick.to_le_bytes());
        for buffer in [
            &self.gpu.stats,
            &self.gpu.cells,
            &self.gpu.weights_lo,
            &self.gpu.weights_hi,
        ] {
            self.read_buffer(buffer, 0, buffer.size(), |bytes| {
                hasher.update(bytes);
            });
        }
        for grid in self.gpu.grids[0].all() {
            self.read_grid(grid, |row| {
                hasher.update(row);
            });
        }
        *hasher.finalize().as_bytes()
    }

    /// Copies the complete simulation state to the CPU (checkpoint save).
    pub fn download_state(&self) -> EngineState {
        let grid = |grid: &Grid| {
            let mut out = Vec::with_capacity(grid.texel_count());
            self.read_grid(grid, |row| out.extend_from_slice(bytemuck::cast_slice(row)));
            out
        };
        let [fine_a, fine_b, med, coarse] = self.gpu.grids[0].all().map(grid);
        EngineState {
            tick: self.tick,
            stats: self.read_stats(),
            cells: self.read_vec(&self.gpu.cells),
            weights_lo: self.read_vec(&self.gpu.weights_lo),
            weights_hi: self.read_vec(&self.gpu.weights_hi),
            fine_a,
            fine_b,
            med,
            coarse,
        }
    }

    /// Replaces the complete simulation state (checkpoint restore). `state` must come from an
    /// engine with the same `grid_size` and `max_cells`; nothing is written otherwise.
    pub fn upload_state(&mut self, state: &EngineState) -> Result<()> {
        let slots = self.config.max_cells as usize;
        let lo = self.weights_half_slots() as usize;
        let words = WEIGHT_WORDS as usize;
        let [fine_a, fine_b, med, coarse] = self.gpu.grids[0].all();
        for (name, got, want) in [
            ("cells", state.cells.len(), slots),
            ("weights_lo", state.weights_lo.len(), lo * words),
            ("weights_hi", state.weights_hi.len(), (slots - lo) * words),
            ("fine_a", state.fine_a.len(), fine_a.texel_count()),
            ("fine_b", state.fine_b.len(), fine_b.texel_count()),
            ("med", state.med.len(), med.texel_count()),
            ("coarse", state.coarse.len(), coarse.texel_count()),
        ] {
            ensure!(
                got == want,
                "state.{name} has {got} elements, engine expects {want}"
            );
        }
        self.queue
            .write_buffer(&self.gpu.stats, 0, bytemuck::bytes_of(&state.stats));
        self.write_buffer(&self.gpu.cells, 0, bytemuck::cast_slice(&state.cells));
        self.write_buffer(
            &self.gpu.weights_lo,
            0,
            bytemuck::cast_slice(&state.weights_lo),
        );
        self.write_buffer(
            &self.gpu.weights_hi,
            0,
            bytemuck::cast_slice(&state.weights_hi),
        );
        self.write_grid(fine_a, &state.fine_a);
        self.write_grid(fine_b, &state.fine_b);
        self.write_grid(med, &state.med);
        self.write_grid(coarse, &state.coarse);
        self.flush();
        self.tick = state.tick;
        Ok(())
    }

    fn read_vec<T: bytemuck::AnyBitPattern + bytemuck::NoUninit>(
        &self,
        buffer: &wgpu::Buffer,
    ) -> Vec<T> {
        let mut out = Vec::with_capacity(buffer.size() as usize / std::mem::size_of::<T>());
        self.read_buffer(buffer, 0, buffer.size(), |bytes| {
            out.extend_from_slice(bytemuck::cast_slice(bytes));
        });
        out
    }

    /// Streams `size` bytes of `buffer` through a bounded staging buffer.
    fn read_buffer(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        size: u64,
        mut visit: impl FnMut(&[u8]),
    ) {
        let staging = self.readback_buffer(size.min(STAGING_CHUNK));
        let mut done = 0;
        while done < size {
            let n = (size - done).min(STAGING_CHUNK);
            let mut encoder = self.encoder("buffer readback");
            encoder.copy_buffer_to_buffer(buffer, offset + done, &staging, 0, n);
            self.queue.submit([encoder.finish()]);
            self.visit_mapped(&staging, n, &mut visit);
            done += n;
        }
    }

    /// Visits a grid row by row without the 256-byte copy padding.
    fn read_grid(&self, grid: &Grid, mut visit: impl FnMut(&[u8])) {
        let row = grid.size * TEXEL_SIZE;
        let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(padded) * u64::from(grid.size);
        let staging = self.readback_buffer(size);
        let mut encoder = self.encoder("grid readback");
        encoder.copy_texture_to_buffer(
            grid.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: None,
                },
            },
            extent(grid.size),
        );
        self.queue.submit([encoder.finish()]);
        self.visit_mapped(&staging, size, &mut |bytes| {
            for line in bytes.chunks_exact(padded as usize) {
                visit(&line[..row as usize]);
            }
        });
    }

    fn readback_buffer(&self, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn visit_mapped(&self, staging: &wgpu::Buffer, size: u64, visit: &mut impl FnMut(&[u8])) {
        let slice = staging.slice(..size);
        slice.map_async(wgpu::MapMode::Read, |result| {
            result.expect("mapping a readback buffer only fails if the GPU device was lost");
        });
        self.device.poll(wgpu::Maintain::Wait);
        visit(&slice.get_mapped_range());
        staging.unmap();
    }

    // --------------------------------------------------------------------------------------------
    // Upload & initialization
    // --------------------------------------------------------------------------------------------

    /// Uploads in chunks, releasing staging memory between them.
    fn write_buffer(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        for (i, chunk) in (0u64..).zip(bytes.chunks(STAGING_CHUNK as usize)) {
            self.queue
                .write_buffer(buffer, offset + i * STAGING_CHUNK, chunk);
            if bytes.len() as u64 > STAGING_CHUNK {
                self.flush();
            }
        }
    }

    fn write_grid(&self, grid: &Grid, texels: &[[f32; 4]]) {
        self.queue.write_texture(
            grid.texture.as_image_copy(),
            bytemuck::cast_slice(texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(grid.size * TEXEL_SIZE),
                rows_per_image: None,
            },
            extent(grid.size),
        );
    }

    /// Submits pending queue writes and waits until their staging memory is free again.
    fn flush(&self) {
        self.queue.submit([]);
        self.device.poll(wgpu::Maintain::Wait);
    }

    /// Writes the deterministic tick-0 state for the current config.
    fn initialize(&self) {
        let cfg = &self.config;
        if cfg.init_mode == InitMode::GenomeBank {
            tracing::warn!(
                "GenomeBank init has no genomes of its own: starting from clonal founders; load a \
                 population with SimEngine::upload_state"
            );
        }

        self.write_buffer(
            &self.gpu.cells,
            0,
            bytemuck::cast_slice(&initial_cells(cfg)),
        );
        let lo = lo_slots(cfg);
        for (buffer, slots) in [
            (&self.gpu.weights_lo, 0..lo),
            (&self.gpu.weights_hi, lo..cfg.max_cells),
        ] {
            let row_bytes = u64::from(slots.end - slots.start) * 4;
            // Whole SoA rows per batch, generated in parallel (each word is a pure hash).
            let batch = (STAGING_CHUNK / row_bytes).clamp(1, u64::from(WEIGHT_WORDS)) as u32;
            let mut word = 0;
            while word < WEIGHT_WORDS {
                let words = word..(word + batch).min(WEIGHT_WORDS);
                let rows = initial_weight_rows(cfg, words.clone(), slots.clone());
                self.write_buffer(
                    buffer,
                    u64::from(word) * row_bytes,
                    bytemuck::cast_slice(&rows),
                );
                self.flush();
                word = words.end;
            }
        }

        let [fine_a, fine_b, med, coarse] = self.gpu.grids[0].all();
        self.write_grid(fine_a, &initial_fine_a(cfg));
        for grid in [fine_b, med, coarse] {
            self.write_grid(grid, &vec![[0.0; 4]; grid.texel_count()]);
        }

        let stats = SimStats {
            live_count: cfg.initial_pop,
            free_count: cfg.max_cells - cfg.initial_pop,
            pop_ema: cfg.initial_pop as f32,
            oasis_power_eff: cfg.oasis_power,
            ..SimStats::zeroed()
        };
        self.queue
            .write_buffer(&self.gpu.stats, 0, bytemuck::bytes_of(&stats));
        self.flush();
    }

    // --------------------------------------------------------------------------------------------
    // Shader identity & hot reload
    // --------------------------------------------------------------------------------------------

    /// Hex BLAKE3 of the compute shader sources currently running.
    pub fn shader_hash(&self) -> String {
        self.shader_hash.clone()
    }

    /// Recompiles the six compute shaders from `dir`. The swap is all-or-nothing: on any read,
    /// parse or validation error the running pipelines stay active and the error is returned.
    pub fn reload_shaders_from_dir(&mut self, dir: &Path) -> Result<()> {
        let mut sources: ShaderSources = Default::default();
        for ((name, _), source) in SHADERS.iter().zip(&mut sources) {
            let path = dir.join(name);
            *source = std::fs::read_to_string(&path)
                .with_context(|| format!("cannot read {}", path.display()))?;
        }
        let hash = hash_sources(&sources);
        if hash == self.shader_hash {
            return Ok(());
        }
        self.pipelines = Pipelines::build(&self.device, &self.layouts, &sources)?;
        self.shader_hash = hash;
        tracing::info!(hash = %self.shader_hash, "compute shaders reloaded");
        Ok(())
    }
}

// ================================================================================================
// Deterministic initial state (CPU, pure functions of the config)
// ================================================================================================

/// Hash streams used while initializing; weight rows use the word index `0..WEIGHT_WORDS`.
const STREAM_POSITION: u32 = 0x2000;
const STREAM_BODY: u32 = 0x2001;
const STREAM_TRAITS: u32 = 0x2002;
const STREAM_HIDDEN: u32 = 0x2003;
const STREAM_CLUSTER: u32 = 0x2005;
const STREAM_NUTRIENT: u32 = 0x2006;

fn init_rand(cfg: &SimConfig, id: u32, stream: u32) -> [u32; 4] {
    pcg4d([
        cfg.seed as u32,
        (cfg.seed >> 32) as u32 ^ INIT_SALT,
        id,
        stream,
    ])
}

/// Four uniforms in `[0, 1)`.
fn init_unit(cfg: &SimConfig, id: u32, stream: u32) -> [f32; 4] {
    init_rand(cfg, id, stream).map(|r| (r >> 8) as f32 / 16_777_216.0)
}

/// Zero-mean, unit-variance triangular deviate.
fn triangular(r: u32) -> f32 {
    (((r & 0xFFFF) + (r >> 16)) as f32 / 65535.0 - 1.0) * 2.449_489_7
}

/// Founder genome carried by initial slot `slot`.
fn founder_of(cfg: &SimConfig, slot: u32) -> u32 {
    match cfg.init_mode {
        InitMode::Uniform => slot,
        InitMode::Clonal | InitMode::GenomeBank => slot / CLONAL_CLUSTER,
    }
}

/// Golden-ratio multiples are unique and spread founder hues (`id / 2^32`) evenly.
fn lineage_id(founder: u32) -> u32 {
    founder.wrapping_add(1).wrapping_mul(0x9E37_79B1)
}

fn initial_cells(cfg: &SimConfig) -> Vec<Cell> {
    let g = cfg.grid_size as f32;
    let clonal = cfg.init_mode != InitMode::Uniform;
    // Founder disc at roughly unit density: cluster cells touch but do not overlap.
    let cluster_radius =
        (CLONAL_CLUSTER as f32 / std::f32::consts::PI).sqrt() * cfg.cell_diameter_texels;

    let mut cells = vec![Cell::zeroed(); cfg.max_cells as usize];
    for (slot, cell) in (0u32..).zip(&mut cells[..cfg.initial_pop as usize]) {
        let founder = founder_of(cfg, slot);
        let position = init_unit(cfg, slot, STREAM_POSITION);
        let body = init_unit(cfg, founder, STREAM_BODY);

        let mut pos = [position[0] * g, position[1] * g];
        if clonal {
            let centre = init_unit(cfg, founder, STREAM_CLUSTER);
            let radius = cluster_radius * position[0].sqrt();
            let (sin, cos) = (TAU * position[1]).sin_cos();
            pos = [centre[0] * g + radius * cos, centre[1] * g + radius * sin];
        }
        // rem_euclid can round up to exactly `g` for tiny negative inputs.
        cell.pos = pos.map(|v| Some(v.rem_euclid(g)).filter(|v| *v < g).unwrap_or(0.0));

        // Cluster mates share a heading up to +-0.3 rad, so clones start out cohesive.
        let (sin, cos) = (TAU * body[0] + 0.6 * (position[2] - 0.5)).sin_cos();
        cell.polarity = [cos, sin];
        // +-20% energy and staggered ages de-synchronize the first divisions and deaths.
        let boost = if clonal { CLONAL_ENERGY_BOOST } else { 1.0 };
        cell.energy =
            (cfg.initial_energy * boost * (0.8 + 0.4 * position[3])).min(cfg.max_cell_energy);
        cell.age = 100.0 * position[2];

        let traits = init_unit(cfg, founder, STREAM_TRAITS);
        let signed = |x: f32| 2.0 * x - 1.0;
        cell.traits_packed = [
            pack2x16snorm(signed(traits[0]), signed(traits[1])),
            pack2x16snorm(signed(traits[2]), 0.1 + 0.8 * traits[3]),
        ];
        for (pair, packed) in (0u32..).zip(&mut cell.hidden_packed) {
            let r = init_rand(cfg, slot, STREAM_HIDDEN + ((pair / 2) << 16));
            let i = (pair % 2) as usize * 2;
            *packed = pack2x16snorm(0.15 * triangular(r[i]), 0.15 * triangular(r[i + 1]));
        }
        cell.lineage_id = lineage_id(founder);
        let hue = cell.lineage_id as f32 / 4_294_967_296.0;
        let [r, g, b] = hsv_to_rgb(hue, 0.85, 0.8);
        cell.flags_color = pack_flags_color(r, g, b, true);
    }
    cells
}

/// One packed weight word of founder genome `founder`.
fn initial_weight_word(cfg: &SimConfig, founder: u32, word: u32) -> u32 {
    let mut w = init_rand(cfg, founder, word).map(|r| triangular(r) * cfg.init_weight_std);
    if word == WEIGHT_WORDS - 1 {
        w[3] += INIT_DIVIDE_BIAS;
    }
    pack4xi8(w.map(|v| (v * 127.0).round().clamp(-127.0, 127.0) as i8))
}

/// SoA rows `words` for `slots`; slots without an initial cell are zero.
fn initial_weight_rows(
    cfg: &SimConfig,
    words: std::ops::Range<u32>,
    slots: std::ops::Range<u32>,
) -> Vec<u32> {
    let row_len = (slots.end - slots.start) as usize;
    let mut rows = vec![0u32; words.len() * row_len];
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(words.len());
    let rows_per_thread = words.len().div_ceil(threads.max(1));
    let live = slots.start..slots.end.min(cfg.initial_pop);
    std::thread::scope(|scope| {
        for (chunk, first) in rows
            .chunks_mut(rows_per_thread * row_len)
            .zip(words.clone().step_by(rows_per_thread))
        {
            let live = live.clone();
            scope.spawn(move || {
                for (row, word) in chunk.chunks_mut(row_len).zip(first..) {
                    for (out, slot) in row.iter_mut().zip(live.clone()) {
                        *out = initial_weight_word(cfg, founder_of(cfg, slot), word);
                    }
                }
            });
        }
    });
    rows
}

/// `(E, D_fine, P_x, P_y)`: a gently rolling nutrient landscape, everything else empty.
fn initial_fine_a(cfg: &SimConfig) -> Vec<[f32; 4]> {
    let n = cfg.grid_size;
    let phase = init_unit(cfg, 0, STREAM_NUTRIENT);
    let wave =
        |i: u32, cycles: f32, phase: f32| (TAU * (cycles * i as f32 / n as f32 + phase)).sin();
    (0..n)
        .flat_map(|y| (0..n).map(move |x| (x, y)))
        .map(|(x, y)| {
            // Integer cycle counts keep the pattern seamless on the torus.
            let ripple = wave(x, 3.0, phase[0]) * wave(y, 2.0, phase[1])
                + wave(x, 5.0, phase[2]) * wave(y, 7.0, phase[3]);
            [INITIAL_NUTRIENT * (1.0 + 0.2 * ripple), 0.0, 0.0, 0.0]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuContext;
    use wgpu::naga;

    fn block<'a>(source: &'a str, name: &str) -> Option<&'a str> {
        let start = source.find(&format!("// BEGIN {name}"))?;
        let end = source.find(&format!("// END {name}"))?;
        Some(&source[start..end])
    }

    #[test]
    fn shared_wgsl_blocks_are_identical() {
        for (name, source) in SHADERS {
            assert_eq!(
                block(source, "COMMON"),
                block(SHADERS[0].1, "COMMON"),
                "{name}"
            );
        }
        let bilinear = block(SHADERS[1].1, "BILINEAR");
        assert!(bilinear.is_some());
        assert_eq!(bilinear, block(SHADERS[2].1, "BILINEAR"));
    }

    #[test]
    fn wgsl_struct_layouts_match_rust() {
        for (name, source) in SHADERS {
            let module = naga::front::wgsl::parse_str(source).unwrap();
            for (_, ty) in module.types.iter() {
                let naga::TypeInner::Struct { span, .. } = ty.inner else {
                    continue;
                };
                let expected = match ty.name.as_deref() {
                    Some("SimUniforms") => UNIFORM_SIZE,
                    Some("Cell") => CELL_SIZE,
                    Some("Stats" | "StatsRO" | "StatsAtomic") => STATS_SIZE,
                    _ => continue,
                };
                assert_eq!(u64::from(span), expected, "{name}: {:?}", ty.name);
            }
        }
    }

    /// Every hardware GPU of this machine (empty on GPU-less CI, where GPU tests pass vacuously).
    fn gpus() -> Vec<GpuContext> {
        (0..GpuContext::list_adapters().len())
            .filter_map(|i| GpuContext::new_headless(i).ok())
            .collect()
    }

    fn engine(gpu: &GpuContext, cfg: &SimConfig) -> SimEngine {
        SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone()).unwrap()
    }

    fn small() -> SimConfig {
        SimConfig {
            grid_size: 136, // coarse/medium rows need 256-byte copy padding
            max_cells: 20_001,
            target_pop: 15_000,
            initial_pop: 9_000,
            oasis_radius: 14.0,
            chirality_scale: 0.5,
            ..SimConfig::search_default()
        }
    }

    fn alive(state: &EngineState) -> impl Iterator<Item = &Cell> {
        state
            .cells
            .iter()
            .filter(|c| c.flags_color & ALIVE_BIT != 0)
    }

    #[test]
    fn replay_is_bit_exact_and_independent_of_submission_batching() {
        for gpu in gpus() {
            let mut a = engine(&gpu, &small());
            let initial = a.compute_state_hash();
            a.step(40);
            let reference = a.compute_state_hash();
            assert_ne!(initial, reference);

            let mut b = engine(&gpu, &small());
            let mut encoder = b.encoder("test");
            for _ in 0..20 {
                b.step_into_encoder(&mut encoder);
            }
            gpu.queue.submit([encoder.finish()]);
            // Checkpoint round trip through a different world halfway.
            let checkpoint = b.download_state();
            let mut c = engine(
                &gpu,
                &SimConfig {
                    seed: 42,
                    init_mode: InitMode::Clonal,
                    ..small()
                },
            );
            c.step(3);
            c.upload_state(&checkpoint).unwrap();
            c.update_config(small());
            c.step(20);
            assert_eq!(c.tick(), 40);
            assert_eq!(c.compute_state_hash(), reference, "{}", gpu.info.name);

            a.reset(small()).unwrap();
            assert_eq!(a.compute_state_hash(), initial, "{}", gpu.info.name);
        }
    }

    #[test]
    fn lifecycle_counts_match_the_cells() {
        // The second profile needs two super blocks in the scan and hits the slot cap.
        let crowded = SimConfig {
            grid_size: 512,
            max_cells: 270_001,
            initial_pop: 269_000,
            divide_threshold: 1.0,
            ..SimConfig::search_default()
        };
        for gpu in gpus() {
            for cfg in [small(), crowded.clone()] {
                let mut sim = engine(&gpu, &cfg);
                let (mut births, mut deaths) = (0, 0);
                let mut live = cfg.initial_pop;
                for _ in 0..60 {
                    sim.step(1);
                    let s = sim.read_stats();
                    assert_eq!(s.births_accepted, s.birth_requests.min(s.free_count));
                    assert_eq!(s.live_count, live - s.deaths_this_tick + s.births_accepted);
                    live = s.live_count;
                    births += s.births_accepted;
                    deaths += s.deaths_this_tick;
                }
                assert!(births > 0 && deaths > 0, "births {births} deaths {deaths}");
                let state = sim.download_state();
                assert_eq!(alive(&state).count(), state.stats.live_count as usize);
                assert_eq!(state.stats.non_finite_count, 0);
                let g = cfg.grid_size as f32;
                for c in alive(&state) {
                    assert!(c.pos.iter().all(|v| (0.0..g).contains(v)), "{:?}", c.pos);
                    assert!((c.polarity[0].hypot(c.polarity[1]) - 1.0).abs() < 1e-3);
                    assert!(c.energy > 0.0 && c.energy <= cfg.max_cell_energy);
                }
            }
        }
    }

    #[test]
    fn uptake_conserves_energy() {
        // No sources, sinks or costs and a conversion efficiency of 1: field + cell energy may
        // only shrink, and only by the sub-unit flooring of each credit.
        let cfg = SimConfig {
            oasis_power: 0.0,
            ambient_energy: 0.0,
            decay_energy: 0.0,
            affinity_eta_max: 1.0,
            affinity_bias: -100.0,
            cost_basal: 0.0,
            cost_move: 0.0,
            cost_emit: 0.0,
            divide_cost: 0.0,
            max_cell_energy: 1e6,
            ..small()
        };
        let total = |state: &EngineState| {
            state.fine_a.iter().map(|t| f64::from(t[0])).sum::<f64>()
                + alive(state).map(|c| f64::from(c.energy)).sum::<f64>()
        };
        for gpu in gpus() {
            let mut sim = engine(&gpu, &cfg);
            let before = sim.download_state();
            sim.step(30);
            let after = sim.download_state();
            assert!(after.stats.live_count > cfg.initial_pop);
            let (e0, e1) = (total(&before), total(&after));
            let floor_loss = 30.0 * f64::from(after.stats.live_count) / f64::from(1024);
            assert!(e1 <= e0 * (1.0 + 1e-6), "energy created: {e0} -> {e1}");
            assert!(
                e1 >= e0 - floor_loss,
                "energy lost: {e0} -> {e1}, allowed {floor_loss}"
            );
        }
    }

    #[test]
    fn daughters_inherit_almost_unmutated_genomes() {
        let cfg = SimConfig {
            mutations_per_genome: 1.0,
            lineage_drift_prob: 0.0,
            ..small()
        };
        for gpu in gpus() {
            let mut sim = engine(&gpu, &cfg);
            let before = sim.download_state();
            sim.step(40);
            let after = sim.download_state();
            let lo = sim.weights_half_slots() as usize;
            let word = |s: &EngineState, slot: usize, w: usize| {
                if slot < lo {
                    s.weights_lo[w * lo + slot]
                } else {
                    s.weights_hi[w * (s.cells.len() - lo) + slot - lo]
                }
            };
            // In `Uniform` mode slot i starts as founder i, so lineage ids lead back to genomes.
            let founders: std::collections::HashMap<u32, usize> = (0..cfg.initial_pop as usize)
                .map(|i| (before.cells[i].lineage_id, i))
                .collect();
            let (mut daughters, mut changed) = (0usize, 0usize);
            for slot in cfg.initial_pop as usize..cfg.max_cells as usize {
                let cell = &after.cells[slot];
                if cell.flags_color & ALIVE_BIT == 0 {
                    continue;
                }
                let founder = founders[&cell.lineage_id];
                daughters += 1;
                changed += (0..WEIGHT_WORDS as usize)
                    .filter(|&w| word(&after, slot, w) != word(&before, founder, w))
                    .count();
            }
            let per_genome = changed as f64 / daughters as f64;
            // One expected mutation per division, over one to a few generations.
            assert!(
                daughters > 500 && (0.8..6.0).contains(&per_genome),
                "{daughters} {per_genome}"
            );
        }
    }

    #[test]
    fn broken_shader_reload_keeps_the_engine_running() {
        let dir = std::env::temp_dir().join(format!("flutterfly-reload-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, source) in SHADERS {
            std::fs::write(dir.join(name), source).unwrap();
        }
        for gpu in gpus() {
            let mut sim = engine(&gpu, &small());
            let hash = sim.shader_hash();
            let path = dir.join("field_step.wgsl");
            let good = SHADERS[0].1;
            for bad in [
                "not wgsl".to_owned(),
                good.replace("fn step_med", "fn renamed"),
            ] {
                std::fs::write(&path, bad).unwrap();
                assert!(sim.reload_shaders_from_dir(&dir).is_err());
                assert_eq!(sim.shader_hash(), hash);
                sim.step(2);
            }
            std::fs::write(&path, format!("{good}// edited\n")).unwrap();
            sim.reload_shaders_from_dir(&dir).unwrap();
            assert_ne!(sim.shader_hash(), hash);
            sim.step(2);
            assert!(sim.read_stats().live_count > 0);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// First GPU only: `cargo test --release -p sim-core -- --ignored --nocapture throughput`
    #[test]
    #[ignore = "benchmark"]
    fn throughput() {
        for gpu in gpus().into_iter().take(1) {
            for cfg in [
                SimConfig::search_default(),
                SimConfig::clonal_butterfly_512(),
                SimConfig::hero_1m(),
            ] {
                let mut sim = engine(&gpu, &cfg);
                println!("{} | {}", gpu.info.name, cfg.preset_name);
                for _ in 0..8 {
                    let start = std::time::Instant::now();
                    sim.step(250);
                    let s = sim.read_stats();
                    let n = s.live_count.max(1) as f32;
                    println!(
                        "  tick {:5} {:7.1} steps/s  pop {:8} births {:5} deaths {:5} speed {:.3} \
                         energy {:.2} oasis {:.2} nonfinite {}",
                        sim.tick(),
                        250.0 / start.elapsed().as_secs_f32(),
                        s.live_count,
                        s.births_accepted,
                        s.deaths_this_tick,
                        s.speed_sum_fixed as f32 / 1024.0 / n,
                        s.energy_sum_fixed as f32 / 256.0 / n,
                        s.oasis_power_eff,
                        s.non_finite_count,
                    );
                }
            }
        }
    }
}
