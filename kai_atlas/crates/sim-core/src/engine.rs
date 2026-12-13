//! `SimEngine`: the WebGPU compute simulation (spec sections 3 and 4).
//!
//! One tick is recorded as a single compute pass:
//!
//! 1. `field_step`          separable 5x5 blur, decay, thermostat-scaled ambient & oases (`[0]->[1]->[0]`, coarse `[0]->[1]`)
//! 2. `cell_uptake_demand`  cells -> fixed-point demand / density / momentum (reads `E` from `[0]`)
//! 3. `prepare_fine/med`    zero-lag instantaneous `D_fine` & `D_med` + extra med blur (`[0] + accum -> [1]`)
//! 4. `cell_sense_rnn`      sense (`[1]`), quorum-metabolise, think, move, emit, flag deaths & births
//! 5. `field_resolve`       grids `[1]` + accumulators -> `[0]`, then the thermostat (oases + ambient)
//! 6. `lifecycle_scan`      prefix sums -> free list, birth list, exact counts, indirect args
//! 7. `lifecycle_apply`     daughters only, dispatched indirectly
//!
//! Grid side `[0]` is therefore always the authoritative post-tick state, and the complete
//! simulation state is `{tick, cells, genome, hidden_ext, grids[0], stats, cell_ids}`.

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;

use crate::config::{InitMode, SimConfig};
use crate::genome::WorldGenome;
use crate::layout::{
    ALIVE_BIT, CELL_HIDDEN, COARSE_ACCUM_PLANES, Cell, DispatchIndirectArgs, FINE_ACCUM_PLANES,
    IDENTITY_DIM, IDENTITY_WORDS,
    MED_ACCUM_PLANES, SCAN_BLOCK_SIZE, SCAN_THREADS, SimStats, SimUniforms, fresh_cell_id,
    hsv_to_rgb, pack_flags_color, pack2x16snorm, pcg4d, unpack2x16snorm,
};
use crate::layout::{GENOME_MASK, GENOME_SHIFT, MAX_GENOMES, cell_genome};
use crate::rnn::{self, HIDDEN_CHUNKS, RnnShape};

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
    /// All `rnn_hidden` activations.
    pub hidden: Vec<f32>,
    /// The `IDENTITY_DIM` persistent identity values.
    pub identity: Vec<f32>,
    pub affinity: [f32; 3],
    pub target_density: f32,
    pub alive: bool,
}

/// Complete CPU copy of the simulation state, in GPU memory layout.
///
/// Every cell runs one of `genomes` (`WorldGenome` full-`f32` weights), named by the genome bits
/// of its `flags_color`. `hidden_ext[word * slots + slot]`
/// holds the activations that do not fit into `Cell` and is empty for 8 neurons. Grids are row-major
/// RGBA32F texels.
#[derive(Clone, Debug, Default)]
pub struct EngineState {
    /// Network shape that gives `genomes` and `hidden_ext` their dimensions.
    pub shape: RnnShape,
    pub tick: u32,
    pub stats: SimStats,
    pub cells: Vec<Cell>,
    /// The world's genomes, `config.num_genomes` of them.
    pub genomes: Vec<WorldGenome>,
    pub hidden_ext: Vec<u32>,
    /// Persistent identity, `identity[slot * IDENTITY_WORDS + word]` (snorm16 pairs).
    pub identity: Vec<u32>,
    pub fine_a: Vec<[f32; 4]>,
    pub fine_b: Vec<[f32; 4]>,
    pub med: Vec<[f32; 4]>,
    pub coarse: Vec<[f32; 4]>,
    /// Stable random identity per slot, see [`fresh_cell_id`].
    pub cell_ids: Vec<u32>,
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
            demand: make("cell_uptake_demand", &[Uniform, Ro, Tex, Rw, Rw, Rw, Ro, Rw]),
            sense: make(
                "cell_sense_rnn",
                &[
                    Uniform, Ro, Rw, Tex, Tex, Tex, Tex, Rw, Rw, Rw, Rw, Rw, Rw, Rw, Ro, Ro,
                    // hidden_ext1..7, hidden_prev1..7
                    Rw, Rw, Rw, Rw, Rw, Rw, Rw, Ro, Ro, Ro, Ro, Ro, Ro, Ro,
                    // identity, identity fields
                    Rw, Tex,
                ],
            ),
            resolve: make(
                "field_resolve",
                &[
                    Uniform, Tex, Tex, Tex, Tex, Out, Out, Out, Out, Ro, Ro, Ro, Rw, Out,
                ],
            ),
            scan: make(
                "lifecycle_scan",
                &[Uniform, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw, Rw],
            ),
            apply: make(
                "lifecycle_apply",
                &[Uniform, Rw, Ro, Ro, Ro, Rw, Rw, Rw, Rw, Rw, Rw, Rw, Rw, Rw, Rw],
            ),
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
    step_fine_x: wgpu::ComputePipeline,
    step_fine: wgpu::ComputePipeline,
    step_med_x: wgpu::ComputePipeline,
    step_med: wgpu::ComputePipeline,
    step_coarse_x: wgpu::ComputePipeline,
    step_coarse_y: wgpu::ComputePipeline,
    demand: wgpu::ComputePipeline,
    prepare_fine: wgpu::ComputePipeline,
    prepare_med: wgpu::ComputePipeline,
    prepare_coarse: wgpu::ComputePipeline,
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
    /// Compiles all shaders, as returned by [`specialize`]. Any WGSL or pipeline validation error is
    /// returned, not panicked.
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
                step_fine_x: make(&layouts.field, field, "step_fine_x"),
                step_fine: make(&layouts.field, field, "step_fine"),
                step_med_x: make(&layouts.field, field, "step_med_x"),
                step_med: make(&layouts.field, field, "step_med"),
                step_coarse_x: make(&layouts.field, field, "step_coarse_x"),
                step_coarse_y: make(&layouts.field, field, "step_coarse_y"),
                demand: make(&layouts.demand, demand, "main"),
                prepare_fine: make(&layouts.resolve, resolve, "prepare_fine"),
                prepare_med: make(&layouts.resolve, resolve, "prepare_med"),
                prepare_coarse: make(&layouts.resolve, resolve, "prepare_coarse"),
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

/// The sources that are actually compiled for `shape`.
fn specialize(sources: &ShaderSources, shape: RnnShape) -> Result<ShaderSources> {
    let mut specialized = sources.clone();
    for ((name, _), source) in SHADERS.iter().zip(&mut specialized) {
        *source = rnn::specialize(name, source, shape)?;
    }
    Ok(specialized)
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
// GPU resources (sized by `grid_size`, `max_cells` and the network shape)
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
    field_01: wgpu::BindGroup,
    field_10: wgpu::BindGroup,
    demand: wgpu::BindGroup,
    prepare_01: wgpu::BindGroup,
    sense: wgpu::BindGroup,
    resolve_10: wgpu::BindGroup,
    scan: wgpu::BindGroup,
    apply: wgpu::BindGroup,
}

struct GpuState {
    uniforms: wgpu::Buffer,
    world_weights: wgpu::Buffer,
    cells: wgpu::Buffer,
    /// Activations beyond the eight in `Cell`; a placeholder for the smallest network.
    /// Overflow activations, split into chunks of `shape.chunk_words()` words per cell.
    hidden_ext: [wgpu::Buffer; HIDDEN_CHUNKS],
    /// Start-of-tick snapshot of `hidden_ext`, read by looped (large) networks only.
    hidden_prev: [wgpu::Buffer; HIDDEN_CHUNKS],
    /// Stable identity of the cell in each slot; only births read or write it.
    cell_ids: wgpu::Buffer,
    stats: wgpu::Buffer,
    indirect: wgpu::Buffer,
    accum: [wgpu::Buffer; 3],
    /// Persistent identity, `IDENTITY_WORDS` words per cell.
    identity: wgpu::Buffer,
    /// Live cells per genome, counted every tick (not part of the state).
    genome_counts: wgpu::Buffer,
    /// Identity fields Z0..Z3, rebuilt from the cells every tick (not part of the state).
    #[allow(dead_code)] // owned here, used through the bind groups
    ident_field: Grid,
    /// `[0]` is the authoritative post-tick side; `[1]` only lives within a tick.
    grids: [GridSet; 2],
    bind_groups: BindGroups,
}

impl GpuState {
    fn new(device: &wgpu::Device, layouts: &Layouts, cfg: &SimConfig) -> Result<Self> {
        let binding_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        let shape = cfg.rnn_shape()?;
        let weight_bytes = u64::from(shape.weight_vec4s()) * 16;
        let largest = (u64::from(cfg.max_cells) * CELL_SIZE)
            .max(weight_bytes)
            .max(u64::from(cfg.max_cells) * u64::from(shape.chunk_words()) * 4)
            .max(texels(cfg.grid_size) * u64::from(FINE_ACCUM_PLANES) * 4);
        ensure!(
            largest <= binding_limit,
            "max_cells {} / grid_size {} with {shape} need a {largest}-byte storage binding, but \
             this device allows {binding_limit}",
            cfg.max_cells,
            cfg.grid_size
        );
        with_error_scope(device, || Self::allocate(device, layouts, cfg, shape))
            .context("failed to allocate simulation buffers")
    }

    fn allocate(
        device: &wgpu::Device,
        layouts: &Layouts,
        cfg: &SimConfig,
        shape: RnnShape,
    ) -> Self {
        use wgpu::BufferUsages as Usage;
        let g = cfg.grid_size;
        let slots = u64::from(cfg.max_cells);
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
        // Room for every genome slot, so the number of genomes never reallocates.
        let world_weights = buffer(
            "world weights",
            u64::from(shape.weight_vec4s()) * 16 * u64::from(MAX_GENOMES),
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let cells = buffer("cells", slots * CELL_SIZE, state);
        // Bindings cannot be empty.
        let chunk_size =
            |chunk: usize| (slots * u64::from(shape.chunk_len(chunk as u32)) * 4).max(4);
        let hidden_ext: [wgpu::Buffer; HIDDEN_CHUNKS] =
            std::array::from_fn(|chunk| buffer("hidden_ext", chunk_size(chunk), state));
        let hidden_prev: [wgpu::Buffer; HIDDEN_CHUNKS] = std::array::from_fn(|chunk| {
            let size = if shape.looped() { chunk_size(chunk) } else { 4 };
            buffer("hidden_prev", size, scratch)
        });
        let cell_ids = buffer("cell_ids", slots * 4, state);
        let identity = buffer("identity", slots * u64::from(IDENTITY_WORDS) * 4, state);
        let ident_field = Grid::new(device, "ident_field", g);
        let genome_counts = buffer("genome_counts", u64::from(MAX_GENOMES) * 4, state);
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

        let sense = bind(
            "cell_sense_rnn",
            &layouts.sense,
            &[
                &[
                    buf(&uniforms),
                    buf(&world_weights),
                    buf(&cells),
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
                    buf(&hidden_ext[0]),
                    buf(&cell_ids),
                    buf(&hidden_prev[0]),
                ][..],
                &hidden_ext[1..].iter().map(buf).collect::<Vec<_>>(),
                &hidden_prev[1..].iter().map(buf).collect::<Vec<_>>(),
                &[buf(&identity), tex(&ident_field.view)],
            ]
            .concat(),
        );
        let bind_groups = BindGroups {
            field_01: bind(
                "field_step_01",
                &layouts.field,
                &[&[buf(&uniforms)], &t0[..], &t1[..], &[buf(&stats)]].concat(),
            ),
            field_10: bind(
                "field_step_10",
                &layouts.field,
                &[&[buf(&uniforms)], &t1[..], &t0[..], &[buf(&stats)]].concat(),
            ),
            demand: bind(
                "cell_uptake_demand",
                &layouts.demand,
                &[
                    buf(&uniforms),
                    buf(&cells),
                    t0[0].clone(),
                    accum_fine.clone(),
                    accum_med.clone(),
                    accum_coarse.clone(),
                    buf(&identity),
                    buf(&genome_counts),
                ],
            ),
            prepare_01: bind(
                "field_prepare_01",
                &layouts.resolve,
                &[
                    &[buf(&uniforms)],
                    &t0[..],
                    &t1[..],
                    &[
                        accum_fine.clone(),
                        accum_med.clone(),
                        accum_coarse.clone(),
                        buf(&stats),
                        tex(&ident_field.view),
                    ],
                ]
                .concat(),
            ),
            sense,
            resolve_10: bind(
                "field_resolve_10",
                &layouts.resolve,
                &[
                    &[buf(&uniforms)],
                    &t1[..],
                    &t0[..],
                    &[
                        accum_fine,
                        accum_med,
                        accum_coarse,
                        buf(&stats),
                        tex(&ident_field.view),
                    ],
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
                    &[
                        &uniforms,
                        &cells,
                        &stats,
                        &free_list,
                        &birth_list,
                        &hidden_ext[0],
                        &cell_ids,
                    ]
                    .map(buf)[..],
                    &hidden_ext[1..].iter().map(buf).collect::<Vec<_>>(),
                    &[buf(&identity)],
                ]
                .concat(),
            ),
        };

        Self {
            uniforms,
            world_weights,
            cells,
            hidden_ext,
            hidden_prev,
            identity,
            genome_counts,
            ident_field,
            cell_ids,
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
    /// Resolved from `config`; only [`Self::reset`] changes it.
    shape: RnnShape,
    /// The world's genomes as active on the GPU, `config.num_genomes` of them.
    genomes: Vec<WorldGenome>,
    /// `WorldGenome::hash` of each genome, kept so telemetry need not rehash every weight.
    genome_hashes: Vec<String>,
    tick: u32,
    layouts: Layouts,
    /// As written or hot-reloaded, i.e. not yet specialized for `shape`.
    sources: ShaderSources,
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
        let genomes = WorldGenome::set_from_seed(&config)?;
        Self::new_with_genomes(device, queue, config, genomes)
    }

    /// A world whose first genome is `genome`; any further ones are seeded from `config`.
    pub fn new_with_genome(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: SimConfig,
        genome: WorldGenome,
    ) -> Result<Self> {
        let genomes = genomes_led_by(&config, genome)?;
        Self::new_with_genomes(device, queue, config, genomes)
    }

    /// A world running exactly `genomes`, one per genome slot of `config`.
    pub fn new_with_genomes(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        config: SimConfig,
        genomes: Vec<WorldGenome>,
    ) -> Result<Self> {
        config.validate()?;
        let shape = config.rnn_shape()?;
        validate_genomes(&config, shape, &genomes)?;
        let sources = SHADERS.map(|(_, source)| source.to_owned());
        let layouts = with_error_scope(&device, || Layouts::new(&device))
            .context("device cannot bind the simulation resources")?;
        let specialized = specialize(&sources, shape)?;
        let pipelines = Pipelines::build(&device, &layouts, &specialized)?;
        let gpu = GpuState::new(&device, &layouts, &config)?;
        let engine = Self {
            device,
            queue,
            config,
            shape,
            genome_hashes: genomes.iter().map(WorldGenome::hash).collect(),
            genomes,
            tick: 0,
            layouts,
            shader_hash: hash_sources(&specialized),
            sources,
            pipelines,
            gpu,
            in_flight: VecDeque::new(),
        };
        engine.initialize();
        Ok(engine)
    }

    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// Network shape of the running world.
    pub fn rnn_shape(&self) -> RnnShape {
        self.shape
    }

    /// The world's first genome (its only one unless `num_genomes > 1`).
    pub fn genome(&self) -> &WorldGenome {
        &self.genomes[0]
    }

    /// Every genome of the world, by genome number.
    pub fn genomes(&self) -> &[WorldGenome] {
        &self.genomes
    }

    /// [`WorldGenome::hash`] of every genome, by genome number.
    pub fn genome_hashes(&self) -> &[String] {
        &self.genome_hashes
    }

    /// Hot-swaps genome number `slot` on the next tick without restarting the world. The cells
    /// that run it keep their state.
    pub fn set_genome(&mut self, slot: u32, genome: WorldGenome) -> Result<()> {
        ensure!(
            (slot as usize) < self.genomes.len(),
            "genome {slot} does not exist; this world has {}",
            self.genomes.len()
        );
        genome.validate(self.shape)?;
        self.queue.write_buffer(
            &self.gpu.world_weights,
            u64::from(slot) * self.genome_bytes(),
            genome.as_bytes(),
        );
        self.flush();
        self.genome_hashes[slot as usize] = genome.hash();
        self.genomes[slot as usize] = genome;
        Ok(())
    }

    /// Bytes one genome takes in `world_weights`.
    fn genome_bytes(&self) -> u64 {
        u64::from(self.shape.weight_vec4s()) * 16
    }

    /// Live cells per genome as of the last completed tick (all zero before the first).
    pub fn read_genome_counts(&self) -> Vec<u32> {
        let mut counts: Vec<u32> = self.read_vec(&self.gpu.genome_counts);
        counts.truncate(self.genomes.len());
        counts
    }

    /// Hands the `count` live cells nearest to a randomly picked live cell over to genome
    /// `slot`, as undifferentiated cells (identity and the activations kept in `Cell` cleared),
    /// and returns how many were converted. This is how a genome that died out, or one that was
    /// just imported, gets a colony to grow from.
    pub fn inject_genome(&mut self, slot: u32, count: u32, seed: u64) -> Result<u32> {
        ensure!(
            (slot as usize) < self.genomes.len(),
            "genome {slot} does not exist; this world has {}",
            self.genomes.len()
        );
        let cells: Vec<Cell> = self.read_vec(&self.gpu.cells);
        let mut live: Vec<usize> = (0..cells.len())
            .filter(|&i| cells[i].flags_color & ALIVE_BIT != 0)
            .collect();
        ensure!(!live.is_empty(), "the world has no live cells to convert");
        let pick = pcg4d([seed as u32, (seed >> 32) as u32, self.tick, 0x494E_4A45]);
        let centre = cells[live[pick[0] as usize % live.len()]].pos;
        let g = self.config.grid_size as f32;
        let distance = |i: usize| -> f32 {
            let d: [f32; 2] = std::array::from_fn(|axis| {
                let d = (cells[i].pos[axis] - centre[axis]).abs();
                d.min(g - d)
            });
            d[0] * d[0] + d[1] * d[1]
        };
        let count = (count as usize).clamp(1, live.len());
        if count < live.len() {
            live.select_nth_unstable_by(count - 1, |&a, &b| {
                distance(a).total_cmp(&distance(b)).then(a.cmp(&b))
            });
            live.truncate(count);
        }
        let blank = [0u32; IDENTITY_WORDS as usize];
        for &i in &live {
            let cell = Cell {
                flags_color: (cells[i].flags_color & !GENOME_MASK) | (slot << GENOME_SHIFT),
                hidden_packed: [0; 4],
                ..cells[i]
            };
            self.queue.write_buffer(
                &self.gpu.cells,
                i as u64 * CELL_SIZE,
                bytemuck::bytes_of(&cell),
            );
            self.queue.write_buffer(
                &self.gpu.identity,
                i as u64 * u64::from(IDENTITY_WORDS) * 4,
                bytemuck::cast_slice(&blank),
            );
        }
        self.flush();
        Ok(live.len() as u32)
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

    pub fn stats_buffer(&self) -> &wgpu::Buffer {
        &self.gpu.stats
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
    /// `grid_size`, `max_cells` and the network shape size GPU memory and only change through
    /// [`Self::reset`]; a new value here is ignored with a warning, as is a config that fails
    /// validation.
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
        if config.rnn_shape().ok() != Some(self.shape) {
            tracing::warn!(
                "network size changes need SimEngine::reset; keeping {}",
                self.shape
            );
            config.rnn_hidden = self.config.rnn_hidden;
            config.rnn_fan_in = self.config.rnn_fan_in;
        }
        self.config = config;
    }

    /// Holds the food supply at its current level from the next tick on, i.e. switches the
    /// population thermostat off without a jump. Blocks until all submitted ticks are done.
    ///
    /// The thermostat feeds the live count back into every oasis at once. Worlds that are forked to
    /// compare a small local change must call this at the fork, on the shared state; otherwise one
    /// cell more or less reaches the whole world within a tick. Without the thermostat the
    /// population slowly drifts, and once it hits `max_cells` births compete world-wide for slots
    /// (`SimStats::births_refused`), which couples distant regions as well.
    pub fn freeze_supply(&mut self) {
        let stats = self.read_stats();
        self.config.oasis_power = stats.oasis_power_eff;
        self.config.ambient_energy = stats.ambient_energy_eff;
        self.config.thermostat_gamma = 0.0;
    }

    /// Freezes both the nutrient thermostat and the PI homeostatic threshold `life_mu` so forked
    /// worlds can be compared for strict causal locality without global feedback.
    pub fn freeze_homeostasis(&mut self) {
        self.freeze_supply();
        self.config.homeo_kp = 0.0;
        self.config.homeo_ki = 0.0;
    }

    /// Restarts from tick 0 with `config`, sampling fresh deterministic genomes from `config.seed`.
    pub fn reset(&mut self, config: SimConfig) -> Result<()> {
        let genomes = WorldGenome::set_from_seed(&config)?;
        self.reset_with_genomes(config, genomes)
    }

    /// Restarts from tick 0 with `genome` as the first genome; any further ones are seeded
    /// from `config`.
    pub fn reset_with_genome(&mut self, config: SimConfig, genome: WorldGenome) -> Result<()> {
        let genomes = genomes_led_by(&config, genome)?;
        self.reset_with_genomes(config, genomes)
    }

    /// Restarts from tick 0 with `config` and explicit genomes, reallocating GPU memory only if
    /// its size changed and recompiling shaders only if the network shape did.
    /// On error the engine keeps its current world.
    pub fn reset_with_genomes(
        &mut self,
        config: SimConfig,
        genomes: Vec<WorldGenome>,
    ) -> Result<()> {
        config.validate()?;
        let shape = config.rnn_shape()?;
        validate_genomes(&config, shape, &genomes)?;
        let specialized = (shape != self.shape)
            .then(|| -> Result<_> {
                let sources = specialize(&self.sources, shape)?;
                let pipelines = Pipelines::build(&self.device, &self.layouts, &sources)?;
                Ok((pipelines, hash_sources(&sources)))
            })
            .transpose()?;
        if specialized.is_some()
            || (config.grid_size, config.max_cells)
                != (self.config.grid_size, self.config.max_cells)
        {
            self.gpu = GpuState::new(&self.device, &self.layouts, &config)?;
        }
        if let Some((pipelines, shader_hash)) = specialized {
            self.pipelines = pipelines;
            self.shader_hash = shader_hash;
            self.shape = shape;
        }
        self.config = config;
        self.genome_hashes = genomes.iter().map(WorldGenome::hash).collect();
        self.genomes = genomes;
        self.tick = 0;
        self.initialize();
        Ok(())
    }

    /// Submits `steps` ticks. Returns without waiting for them, except that the CPU is throttled
    /// once the GPU is more than a few submissions behind.
    pub fn step(&mut self, steps: u32) {
        // Short command buffers keep the desktop responsive with millions of cells or large networks.
        // With shared uniform weights, cost is dominated by cell state + ALU rather than weight VRAM.
        let cost = |vec4s: u32| 300 + u64::from(vec4s) / 2;
        let load = u64::from(self.config.max_cells) * cost(self.shape.weight_vec4s());
        let budget = 4_000_000 * cost(RnnShape::default().weight_vec4s());
        let batch = (budget / load).clamp(1, 16) as u32;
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
        encoder.clear_buffer(&self.gpu.genome_counts, 0, None);
        let deaths = std::mem::offset_of!(SimStats, deaths_this_tick) as u64;
        let sums = std::mem::offset_of!(SimStats, speed_sum_fixed) as u64;
        encoder.clear_buffer(stats, deaths, Some(4));
        encoder.clear_buffer(stats, sums, Some(8)); // speed_sum_fixed, energy_sum_fixed
        // Looped networks update `hidden_ext` in place while reading last tick's activations.
        if self.shape.looped() {
            for (ext, prev) in self.hidden_ext().iter().zip(&self.gpu.hidden_prev) {
                encoder.copy_buffer_to_buffer(ext, 0, prev, 0, ext.size());
            }
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sim tick"),
            timestamp_writes: None,
        });
        let grids = [u.grid_size, u.med_size, u.coarse_size].map(|n| n.div_ceil(FIELD_WORKGROUP));

        // 1a: Horizontal 5-tap blur on fine, med & coarse pass 0 ([0] -> [1]).
        pass.set_bind_group(0, &groups.field_01, &[]);
        for (pipeline, n) in [&pipes.step_fine_x, &pipes.step_med_x, &pipes.step_coarse_x]
            .into_iter()
            .zip(grids)
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n, n, 1);
        }

        // 1b: Vertical 5-tap blur (+ decay/oases on fine & med; pure blur on coarse pass 0) ([1] -> [0]).
        pass.set_bind_group(0, &groups.field_10, &[]);
        for (pipeline, n) in [&pipes.step_fine, &pipes.step_med, &pipes.step_coarse_y]
            .into_iter()
            .zip(grids)
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n, n, 1);
        }

        // 1c: Extra separable coarse diffusion pairs (each pair [0]->[1]->[0], pure blur, no decay).
        let coarse_wg = grids[2];
        for _ in 1..u.coarse_diff_passes.max(1) {
            pass.set_bind_group(0, &groups.field_01, &[]);
            pass.set_pipeline(&pipes.step_coarse_x);
            pass.dispatch_workgroups(coarse_wg, coarse_wg, 1);
            pass.set_bind_group(0, &groups.field_10, &[]);
            pass.set_pipeline(&pipes.step_coarse_y);
            pass.dispatch_workgroups(coarse_wg, coarse_wg, 1);
        }

        // 2: Cells scatter exact demand, density & momentum into fixed-point accumulators.
        pass.set_pipeline(&pipes.demand);
        pass.set_bind_group(0, &groups.demand, &[]);
        pass.dispatch_workgroups(u.max_cells.div_ceil(DEMAND_WORKGROUP), 1, 1);

        // 2.5: Inject instantaneous D_fine & D_med + finish M3..M5 blur + apply single-tick coarse decay ([0] -> [1]).
        pass.set_bind_group(0, &groups.prepare_01, &[]);
        for (pipeline, n) in [
            &pipes.prepare_fine,
            &pipes.prepare_med,
            &pipes.prepare_coarse,
        ]
        .into_iter()
        .zip(grids)
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n, n, 1);
        }

        // 3: Sense [1], quorum-metabolise, think (shared uniform DNA), move, emit, flag deaths & births.
        pass.set_pipeline(&pipes.sense);
        pass.set_bind_group(0, &groups.sense, &[]);
        pass.dispatch_workgroups(u.max_cells.div_ceil(SENSE_WORKGROUP), 1, 1);

        // 4: Merge uptake/lysis/emissions into authoritative [0] and update thermostat.
        pass.set_bind_group(0, &groups.resolve_10, &[]);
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
        let mut hidden: Vec<f32> = cell.hidden_packed.map(unpack2x16snorm).concat();
        for word in 0..self.shape.hidden_ext_words() {
            let (chunk, row) = (
                word / self.shape.chunk_words(),
                word % self.shape.chunk_words(),
            );
            let index = u64::from(row) * u64::from(self.config.max_cells) + u64::from(slot_id);
            self.read_buffer(
                &self.gpu.hidden_ext[chunk as usize],
                index * 4,
                4,
                |bytes| {
                    hidden.extend(unpack2x16snorm(bytemuck::pod_read_unaligned(bytes)));
                },
            );
        }
        let mut identity = Vec::with_capacity(IDENTITY_DIM as usize);
        let row = u64::from(slot_id) * u64::from(IDENTITY_WORDS) * 4;
        self.read_buffer(&self.gpu.identity, row, u64::from(IDENTITY_WORDS) * 4, |bytes| {
            for word in bytemuck::cast_slice::<u8, u32>(bytes) {
                identity.extend(unpack2x16snorm(*word));
            }
        });
        let [ax, ay] = unpack2x16snorm(cell.traits_packed[0]);
        let [az, raw_mu] = unpack2x16snorm(cell.traits_packed[1]);
        let target_density = 0.15 + 0.85 * (0.5 * raw_mu + 0.5);
        Some(CellInspectInfo {
            slot_id,
            cell,
            hidden,
            identity,
            affinity: [ax, ay, az],
            target_density,
            alive: cell.flags_color & ALIVE_BIT != 0,
        })
    }

    /// BLAKE3 over the complete state (see [`EngineState`]) for bit-exact replay checks.
    pub fn compute_state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.tick.to_le_bytes());
        let weights = self.genome_bytes() * self.genomes.len() as u64;
        for (buffer, size) in [
            (&self.gpu.stats, None),
            (&self.gpu.cells, None),
            (&self.gpu.world_weights, Some(weights)),
            (&self.gpu.identity, None),
        ]
        .into_iter()
        .chain(self.hidden_ext().iter().map(|buffer| (buffer, None)))
        {
            self.read_buffer(buffer, 0, size.unwrap_or(buffer.size()), |bytes| {
                hasher.update(bytes);
            });
        }
        for grid in self.gpu.grids[0].all() {
            self.read_grid(grid, |row| {
                hasher.update(row);
            });
        }
        let ids = &self.gpu.cell_ids;
        self.read_buffer(ids, 0, ids.size(), |bytes| {
            hasher.update(bytes);
        });
        *hasher.finalize().as_bytes()
    }

    /// The buffers that hold overflow activations; none if the network is small enough.
    fn hidden_ext(&self) -> &[wgpu::Buffer] {
        &self.gpu.hidden_ext[..self.shape.chunk_count() as usize]
    }

    /// Writes `hidden_ext[word * slots + slot]` (all chunks back to back) to the GPU.
    fn write_hidden_ext(&self, ext: &[u32]) {
        let per_chunk = self.config.max_cells as usize * self.shape.chunk_words() as usize;
        for (buffer, words) in self.hidden_ext().iter().zip(ext.chunks(per_chunk.max(1))) {
            self.write_buffer(buffer, 0, bytemuck::cast_slice(words));
        }
    }

    /// Copies the complete simulation state to the CPU (checkpoint save).
    pub fn download_state(&self) -> EngineState {
        let grid = |grid: &Grid| {
            let mut out = Vec::with_capacity(grid.texel_count());
            self.read_grid(grid, |row| out.extend_from_slice(bytemuck::cast_slice(row)));
            out
        };
        let [fine_a, fine_b, med, coarse] = self.gpu.grids[0].all().map(grid);
        let weights: Vec<f32> = self.read_vec(&self.gpu.world_weights);
        let floats = self.shape.weight_vec4s() as usize * 4;
        let genomes = weights
            .chunks_exact(floats)
            .take(self.genomes.len())
            .map(|weights| WorldGenome {
                format_version: crate::genome::GENOME_FORMAT_VERSION,
                rnn_hidden: self.shape.hidden(),
                rnn_fan_in: self.shape.fan_in(),
                weights: weights.to_vec(),
            })
            .collect();
        EngineState {
            shape: self.shape,
            tick: self.tick,
            stats: self.read_stats(),
            cells: self.read_vec(&self.gpu.cells),
            genomes,
            hidden_ext: self
                .hidden_ext()
                .iter()
                .flat_map(|buffer| self.read_vec::<u32>(buffer))
                .collect(),
            identity: self.read_vec(&self.gpu.identity),
            fine_a,
            fine_b,
            med,
            coarse,
            cell_ids: self.read_vec(&self.gpu.cell_ids),
        }
    }

    /// Replaces the complete simulation state (checkpoint restore). `state` must come from an
    /// engine with the same `grid_size`, `max_cells`, network shape and number of genomes;
    /// nothing is written otherwise.
    pub fn upload_state(&mut self, state: &EngineState) -> Result<()> {
        let slots = self.config.max_cells as usize;
        ensure!(
            state.shape == self.shape,
            "state has {}, engine has {}",
            state.shape,
            self.shape
        );
        validate_genomes(&self.config, self.shape, &state.genomes)?;
        let strays = state.cells.iter().filter(|cell| {
            cell.flags_color & ALIVE_BIT != 0
                && cell_genome(cell.flags_color) as usize >= state.genomes.len()
        });
        ensure!(
            strays.count() == 0,
            "state has cells of a genome beyond its {} genome(s)",
            state.genomes.len()
        );
        let ext = self.shape.hidden_ext_words() as usize;
        let [fine_a, fine_b, med, coarse] = self.gpu.grids[0].all();
        for (name, got, want) in [
            ("cells", state.cells.len(), slots),
            ("hidden_ext", state.hidden_ext.len(), slots * ext),
            ("identity", state.identity.len(), slots * IDENTITY_WORDS as usize),
            ("fine_a", state.fine_a.len(), fine_a.texel_count()),
            ("fine_b", state.fine_b.len(), fine_b.texel_count()),
            ("med", state.med.len(), med.texel_count()),
            ("coarse", state.coarse.len(), coarse.texel_count()),
            ("cell_ids", state.cell_ids.len(), slots),
        ] {
            ensure!(
                got == want,
                "state.{name} has {got} elements, engine expects {want}"
            );
        }
        self.queue
            .write_buffer(&self.gpu.stats, 0, bytemuck::bytes_of(&state.stats));
        self.write_buffer(&self.gpu.cells, 0, bytemuck::cast_slice(&state.cells));
        self.write_genomes(&state.genomes);
        self.write_hidden_ext(&state.hidden_ext);
        self.write_buffer(&self.gpu.identity, 0, bytemuck::cast_slice(&state.identity));
        self.write_grid(fine_a, &state.fine_a);
        self.write_grid(fine_b, &state.fine_b);
        self.write_grid(med, &state.med);
        self.write_grid(coarse, &state.coarse);
        self.write_buffer(&self.gpu.cell_ids, 0, bytemuck::cast_slice(&state.cell_ids));
        self.flush();
        self.genomes = state.genomes.clone();
        self.genome_hashes = self.genomes.iter().map(WorldGenome::hash).collect();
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

    /// Writes `genomes` back to back into `world_weights`.
    fn write_genomes(&self, genomes: &[WorldGenome]) {
        for (slot, genome) in (0u64..).zip(genomes) {
            self.queue.write_buffer(
                &self.gpu.world_weights,
                slot * self.genome_bytes(),
                genome.as_bytes(),
            );
        }
    }

    /// Writes the deterministic tick-0 state for the current config and genomes.
    fn initialize(&self) {
        let cfg = &self.config;
        self.write_buffer(
            &self.gpu.cells,
            0,
            bytemuck::cast_slice(&initial_cells(cfg)),
        );
        self.write_hidden_ext(&initial_hidden_ext(cfg, self.shape));
        self.write_buffer(
            &self.gpu.identity,
            0,
            bytemuck::cast_slice(&initial_identity(cfg)),
        );
        let ids: Vec<u32> = (0..cfg.max_cells)
            .map(|slot| fresh_cell_id(0, slot))
            .collect();
        self.write_buffer(&self.gpu.cell_ids, 0, bytemuck::cast_slice(&ids));
        self.write_genomes(&self.genomes);
        self.queue.write_buffer(
            &self.gpu.genome_counts,
            0,
            bytemuck::cast_slice(&[0u32; MAX_GENOMES as usize]),
        );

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
            ambient_energy_eff: cfg.ambient_energy,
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
        let specialized = specialize(&sources, self.shape)?;
        let hash = hash_sources(&specialized);
        if hash == self.shader_hash {
            return Ok(());
        }
        self.pipelines = Pipelines::build(&self.device, &self.layouts, &specialized)?;
        self.sources = sources;
        self.shader_hash = hash;
        tracing::info!(hash = %self.shader_hash, "compute shaders reloaded");
        Ok(())
    }
}

// ================================================================================================
// Deterministic initial state (CPU, pure functions of the config)
// ================================================================================================

/// Hash streams used while initializing; weight rows use the word index, which stays below
/// 0x1000 for every supported network.
const STREAM_POSITION: u32 = 0x2000;
const STREAM_BODY: u32 = 0x2001;
const STREAM_TRAITS: u32 = 0x2002;
const STREAM_HIDDEN: u32 = 0x2003;
const STREAM_IDENTITY: u32 = 0x2004;
const STREAM_CLUSTER: u32 = 0x2005;
const STREAM_NUTRIENT: u32 = 0x2006;
const STREAM_GENOME: u32 = 0x2007;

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

/// Founder cluster carried by initial slot `slot`.
/// `genome` followed by seeded genomes for the remaining slots of `config`.
fn genomes_led_by(config: &SimConfig, genome: WorldGenome) -> Result<Vec<WorldGenome>> {
    let mut genomes = WorldGenome::set_from_seed(config)?;
    genomes[0] = genome;
    Ok(genomes)
}

fn validate_genomes(config: &SimConfig, shape: RnnShape, genomes: &[WorldGenome]) -> Result<()> {
    ensure!(
        genomes.len() == config.num_genomes as usize,
        "{} genome(s) given, but the world has {}",
        genomes.len(),
        config.num_genomes
    );
    genomes.iter().try_for_each(|genome| genome.validate(shape))
}

/// Genome of initial cell `slot`: one per founder colony in clonal worlds (in turn, so every
/// genome gets colonies), a random one per cell otherwise.
fn initial_genome(cfg: &SimConfig, slot: u32) -> u32 {
    match cfg.init_mode {
        // The top bits of the hash; its lowest bits are not evenly spread.
        InitMode::Uniform => {
            let unit = init_unit(cfg, slot, STREAM_GENOME)[0];
            ((unit * cfg.num_genomes as f32) as u32).min(cfg.num_genomes - 1)
        }
        InitMode::Clonal => founder_of(cfg, slot) % cfg.num_genomes,
    }
}

fn founder_of(cfg: &SimConfig, slot: u32) -> u32 {
    match cfg.init_mode {
        InitMode::Uniform => slot,
        InitMode::Clonal => slot / CLONAL_CLUSTER,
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

        if cfg.turnover_rate > 0.0 {
            // Shared-DNA developmental mode: neutral starting chroma and shared lineage_id = 1;
            // all colour emerges purely from epigenetic hidden-state differentiation.
            cell.traits_packed = [pack2x16snorm(0.0, 0.0), pack2x16snorm(0.0, 0.0)];
            cell.lineage_id = 1;
            cell.flags_color = pack_flags_color(0.45, 0.48, 0.52, true);
        } else {
            let traits = init_unit(cfg, founder, STREAM_TRAITS);
            let signed = |x: f32| 2.0 * x - 1.0;
            cell.traits_packed = [
                pack2x16snorm(signed(traits[0]), signed(traits[1])),
                // Raw trait in [-0.5, +0.7] maps to physical preferred density mu in [0.36, 0.87].
                pack2x16snorm(signed(traits[2]), -0.5 + 1.2 * traits[3]),
            ];
            cell.lineage_id = lineage_id(founder);
            let hue = cell.lineage_id as f32 / 4_294_967_296.0;
            let [r, g, b] = hsv_to_rgb(hue, 0.85, 0.8);
            cell.flags_color = pack_flags_color(r, g, b, true);
        }
        cell.flags_color |= initial_genome(cfg, slot) << GENOME_SHIFT;
        for (pair, packed) in (0u32..).zip(&mut cell.hidden_packed) {
            *packed = initial_hidden_pair(cfg, slot, pair);
        }
    }
    cells
}

/// Activations `2 * pair` and `2 * pair + 1` of initial cell `slot`.
fn initial_hidden_pair(cfg: &SimConfig, slot: u32, pair: u32) -> u32 {
    let r = init_rand(cfg, slot, STREAM_HIDDEN + ((pair / 2) << 16));
    let i = (pair % 2) as usize * 2;
    pack2x16snorm(0.15 * triangular(r[i]), 0.15 * triangular(r[i + 1]))
}

fn initial_hidden_ext(cfg: &SimConfig, shape: RnnShape) -> Vec<u32> {
    let slots = cfg.max_cells as usize;
    let mut ext = vec![0u32; slots * shape.hidden_ext_words() as usize];
    for (row, pair) in ext.chunks_mut(slots).zip(CELL_HIDDEN / 2..) {
        for (slot, packed) in (0..cfg.initial_pop).zip(row) {
            *packed = initial_hidden_pair(cfg, slot, pair);
        }
    }
    ext
}

/// Identity of every slot: zero (undifferentiated) unless `identity_init_sigma` spreads the
/// initial cells out.
fn initial_identity(cfg: &SimConfig) -> Vec<u32> {
    let mut identity = vec![0u32; cfg.max_cells as usize * IDENTITY_WORDS as usize];
    if cfg.identity_init_sigma > 0.0 {
        let rows = identity.chunks_exact_mut(IDENTITY_WORDS as usize);
        for (slot, row) in (0..cfg.initial_pop).zip(rows) {
            for (word, packed) in (0u32..).zip(row) {
                let r = init_rand(cfg, slot, STREAM_IDENTITY + ((word / 2) << 16));
                let i = (word % 2) as usize * 2;
                let value = |lane: usize| {
                    let dim = word * 2 + lane as u32;
                    if dim < cfg.identity_init_dims {
                        cfg.identity_init_sigma * triangular(r[i + lane])
                    } else {
                        0.0
                    }
                };
                *packed = pack2x16snorm(value(0), value(1));
            }
        }
    }
    identity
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
    use crate::config::SensorFrame;
    use crate::gpu::GpuContext;
    use crate::layout::GROWTH_OUTPUT;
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

    /// State hashes of the 8-neuron engine after 150 ticks of `small()` and 60 ticks of the clonal
    /// preset, so that unintended changes to the dynamics do not go unnoticed. Floating-point results are only comparable on the same GPU and driver,
    /// so other machines skip this; after a driver update, regenerate them from a known-good commit.
    #[test]
    fn default_network_reproduces_the_reference_worlds() {
        for gpu in gpus() {
            let run = |cfg: SimConfig, ticks| {
                let mut sim = engine(&gpu, &cfg);
                sim.step(ticks);
                blake3::Hash::from_bytes(sim.compute_state_hash())
                    .to_hex()
                    .to_string()
            };
            let got = [
                run(small(), 150),
                run(SimConfig::clonal_butterfly_512(), 60),
            ];
            let expected = if gpu.info.driver_info == "580.178.04" {
                [
                    "1a90b8a5296e24a7dd980c42f596065b244967dca064fdc8d928670608ab2bf1",
                    "870f33378a9d0d79c74b64440f9479e35695b2491abe120f3c7bb8af7ccdef21",
                ]
            } else if gpu.info.name.contains("RAPHAEL")
                && gpu.info.driver_info.starts_with("Mesa 26.1.6")
            {
                [
                    "4d00cf90faef834f306b72cb29c0f017e64bfb9fb47b1a76c17ad45900250480",
                    "c9258ca3f11f53757649cd8dfc8541cb8761e1b6fb4c8c0d8c55c97281deeed2",
                ]
            } else {
                eprintln!(
                    "no reference for {} / {}",
                    gpu.info.name, gpu.info.driver_info
                );
                continue;
            };
            assert_eq!(got, expected, "{}", gpu.info.name);
        }
    }

    /// `small()` with a larger network: dense, and sparse with a group count that is no power of 2.
    fn larger_networks() -> [SimConfig; 6] {
        [
            (64, 64),
            (40, 16),
            (72, 16),
            (128, 128),
            (264, 32),
            (1024, 32),
        ]
        .map(|(rnn_hidden, rnn_fan_in)| SimConfig {
            rnn_hidden,
            rnn_fan_in,
            ..small()
        })
    }

    /// Runs one tick on a hand-made shared `WorldGenome` without input weights, so that the next
    /// hidden state and division readout follow from the uploaded state alone, and recomputes both on CPU.
    #[test]
    fn networks_match_a_cpu_reference() {
        for gpu in gpus() {
            for cfg in larger_networks().into_iter().chain([small()]) {
                let cfg = SimConfig {
                    divide_threshold: 0.01,
                    turnover_rate: 0.0,
                    ..cfg
                };
                let shape = cfg.rnn_shape().unwrap();
                let mut sim = engine(&gpu, &cfg);
                let mut state = sim.download_state();
                let at = shape.offsets();
                let in_floats = at.w_rec as usize * 4;
                state.genomes[0].weights[..in_floats].fill(0.0);
                // Center the division readout bias so ~half of cells divide deterministically.
                *state.genomes[0].growth_bias_mut() = 0.0;
                sim.upload_state(&state).unwrap();
                sim.step(1);
                let after = sim.download_state();

                let hidden = |s: &EngineState, slot: usize| -> Vec<f32> {
                    let rows = s.hidden_ext.chunks_exact(s.cells.len());
                    let words = s.cells[slot].hidden_packed.into_iter();
                    words
                        .chain(rows.map(|row| row[slot]))
                        .flat_map(unpack2x16snorm)
                        .collect()
                };
                let (n, k) = (shape.hidden() as usize, shape.fan_in() as usize);
                let (gain_rec, gain_out) = ((8.0 / k as f32).sqrt(), (8.0 / n as f32).sqrt());
                let w = &state.genomes[0].weights;
                let w_rec = &w[at.w_rec as usize * 4..at.b_h as usize * 4];
                let b_h = &w[at.b_h as usize * 4..at.b_leak as usize * 4];
                let b_leak = &w[at.b_leak as usize * 4..at.w_out as usize * 4];
                let w_out = &w[at.w_out as usize * 4..at.b_out as usize * 4];
                let b_out = &w[at.b_out as usize * 4..at.id_gain as usize * 4];
                let id_gain = &w[at.id_gain as usize * 4..at.id_bias as usize * 4];
                let id_bias = &w[at.id_bias as usize * 4..at.adhesion as usize * 4];

                let mut dividing = 0;
                for slot in 0..cfg.initial_pop as usize {
                    if state.cells[slot].flags_color & ALIVE_BIT == 0 {
                        continue;
                    }
                    let before = hidden(&state, slot);
                    let next: Vec<f32> = (0..n)
                        .map(|i| {
                            let heard = shape
                                .sources(i as u32 / 4)
                                .into_iter()
                                .flat_map(|g| before[g as usize * 4..][..4].to_vec());
                            let drive: f32 = heard
                                .zip(&w_rec[i * k..])
                                .map(|(h, wt)| h * wt)
                                .sum::<f32>();
                            let z = (b_h[i] + drive * gain_rec).clamp(-10.0, 10.0).tanh();
                            before[i] + (z - before[i]) / (1.0 + (-b_leak[i]).exp())
                        })
                        .collect();
                    // Survivors only; daughters are born into other slots.
                    if after.cells[slot].age == 0.0 || after.cells[slot].energy <= 0.0 {
                        continue;
                    }
                    for (i, (a, b)) in hidden(&after, slot).iter().zip(&next).enumerate() {
                        assert!((a - b).abs() < 2e-4, "{shape}: cell {slot} h{i} {a} != {b}");
                    }
                    let out_idx = GROWTH_OUTPUT as usize;
                    let readout: f32 = next
                        .iter()
                        .zip(&w_out[out_idx * n..])
                        .map(|(h, wt)| h * wt)
                        .sum();
                    // The cell's identity scales and shifts the output.
                    let words = &state.identity[slot * IDENTITY_WORDS as usize..];
                    let z = words[..IDENTITY_WORDS as usize]
                        .iter()
                        .flat_map(|&word| unpack2x16snorm(word));
                    let dim = IDENTITY_DIM as usize;
                    let (gain, bias) = z
                        .zip(id_gain[out_idx * dim..].iter().zip(&id_bias[out_idx * dim..]))
                        .fold((1.0, 0.0), |(g, b), (z, (wg, wb))| (g + z * wg, b + z * wb));
                    let growth = gain * (b_out[out_idx] + readout * gain_out) + bias;
                    dividing += u32::from(growth > 0.0);
                }
                let requests = after.stats.birth_requests;
                assert!(
                    dividing > 1000 && dividing.abs_diff(requests) <= 3,
                    "{shape}: {dividing} cells should divide, {requests} did"
                );
            }

            // Verify non-zero input weights reach the last sense inputs (the vec4 `x.h`, lanes
            // 28..31, catching any silent input truncation).
            let tail_cfg = SimConfig {
                grid_size: 64,
                max_cells: 1024,
                target_pop: 256,
                initial_pop: 64,
                sensor_frame: SensorFrame::Cartesian,
                turnover_rate: 0.0,
                drag: 0.0,
                motor_strength: 0.0,
                crowd_repulsion: 0.0,
                lenia_strength: 0.0,
                ..small()
            };
            let shape = tail_cfg.rnn_shape().unwrap();
            let at = shape.offsets();
            let mut g_zero = WorldGenome::zero(shape);
            // Set b_leak = +10 so leak factor sigma(10) ~ 1.0, revealing full input drive in 1 tick.
            for idx in at.b_leak as usize * 4..at.w_out as usize * 4 {
                g_zero.weights[idx] = 10.0;
            }
            let mut g_tail = g_zero.clone();
            // Neuron 0's W_in starts with the vec4s for `x.a..x.h`; lane 30 is `x.h.z` = flow_vec.x.
            g_tail.weights[7 * 4 + 2] = 4.0;
            let mut sim0 = SimEngine::new_with_genome(
                gpu.device.clone(),
                gpu.queue.clone(),
                tail_cfg.clone(),
                g_zero,
            )
            .unwrap();
            let mut sim1 =
                SimEngine::new_with_genome(gpu.device.clone(), gpu.queue.clone(), tail_cfg, g_tail)
                    .unwrap();
            let mut st = sim0.download_state();
            // Uniform flow across the whole grid (`fine_a.z = 1.0`) so `x.h.z = flow_vec.x > 0`.
            for texel in &mut st.fine_a {
                texel[2] = 1.0;
            }
            sim0.upload_state(&st).unwrap();
            let mut st1 = st.clone();
            st1.genomes = sim1.genomes().to_vec();
            sim1.upload_state(&st1).unwrap();
            sim0.step(1);
            sim1.step(1);
            let h0 = unpack2x16snorm(sim0.download_state().cells[0].hidden_packed[0])[0];
            let h1 = unpack2x16snorm(sim1.download_state().cells[0].hidden_packed[0])[0];
            assert!(
                (h1 - h0).abs() > 0.5,
                "tail input x.h.z did not drive neuron 0: h0={h0} h1={h1}"
            );
        }
    }

    #[test]
    fn network_size_changes_only_through_reset() {
        for gpu in gpus() {
            let networks = larger_networks();
            let dense = networks[0].clone();
            let mut sim = engine(&gpu, &small());
            let (hash, initial) = (sim.shader_hash(), sim.compute_state_hash());
            sim.step(5);
            sim.update_config(dense.clone());
            assert_eq!(sim.rnn_shape(), RnnShape::default());
            assert_eq!(sim.config().rnn_hidden, 16);

            for cfg in networks {
                sim.reset(cfg.clone()).unwrap();
                assert_eq!(sim.rnn_shape(), cfg.rnn_shape().unwrap());
                assert_ne!(sim.shader_hash(), hash);
                assert_eq!(
                    sim.inspect_cell(17).unwrap().hidden.len(),
                    cfg.rnn_hidden as usize
                );
                sim.step(40);
                // Switching sizes leaves nothing behind, and larger networks replay exactly too.
                let mut fresh = engine(&gpu, &cfg);
                fresh.step(40);
                assert_eq!(sim.compute_state_hash(), fresh.compute_state_hash());
                assert_eq!(sim.shader_hash(), fresh.shader_hash());
                let stats = sim.read_stats();
                assert!(
                    stats.live_count > 2_000 && stats.non_finite_count == 0,
                    "{stats:?}"
                );
            }
            let bad = SimConfig {
                rnn_hidden: 12,
                ..small()
            };
            assert!(sim.reset(bad).is_err());
            sim.reset(small()).unwrap();
            assert_eq!(sim.shader_hash(), hash);
            assert_eq!(sim.compute_state_hash(), initial);
        }
    }

    /// Id, cell and remaining per-cell hidden and identity words of everything alive, in a
    /// slot-independent order.
    fn inhabitants(state: &EngineState) -> Vec<(u32, Cell, Vec<u32>)> {
        let slots = state.cells.len();
        let mut all: Vec<_> = (0..slots)
            .filter(|&slot| state.cells[slot].flags_color & ALIVE_BIT != 0)
            .map(|slot| {
                let ext = state.hidden_ext[slot.min(state.hidden_ext.len())..]
                    .iter()
                    .step_by(slots);
                let identity = &state.identity[slot * IDENTITY_WORDS as usize..];
                (
                    state.cell_ids[slot],
                    state.cells[slot],
                    ext.chain(&identity[..IDENTITY_WORDS as usize]).copied().collect(),
                )
            })
            .collect();
        all.sort_by_key(|(id, cell, _)| (*id, bytemuck::cast::<Cell, [u32; 16]>(*cell)));
        all
    }

    #[test]
    fn the_world_does_not_depend_on_which_slots_cells_use() {
        for gpu in gpus() {
            for rnn_hidden in [8, 16] {
                let cfg = SimConfig {
                    rnn_hidden,
                    ..small()
                };
                let mut a = engine(&gpu, &cfg);
                a.step(20);
                let state = a.download_state();

                // The same world with every cell moved to the mirrored slot.
                let mut mirrored = state.clone();
                let slots = state.cells.len();
                mirrored.cells.reverse();
                mirrored.cell_ids.reverse();
                mirrored
                    .hidden_ext
                    .chunks_exact_mut(slots)
                    .for_each(<[u32]>::reverse);
                mirrored.identity = (state.identity.chunks_exact(IDENTITY_WORDS as usize).rev())
                    .flatten()
                    .copied()
                    .collect();
                let mut b = engine(&gpu, &cfg);
                b.upload_state(&mirrored).unwrap();

                let mut births = 0;
                for _ in 0..60 {
                    a.step(1);
                    b.step(1);
                    let stats = a.read_stats();
                    assert_eq!(
                        stats.births_refused(),
                        0,
                        "a full world has to pick by slot"
                    );
                    births += stats.births_accepted;
                }
                assert!(births > 1_000, "{births}");
                let (a, b) = (a.download_state(), b.download_state());
                assert!(
                    a.fine_a == b.fine_a && a.fine_b == b.fine_b,
                    "{}",
                    gpu.info.name
                );
                let (a, b) = (inhabitants(&a), inhabitants(&b));
                assert_eq!(a.len(), b.len());
                for ((id_a, cell_a, words_a), (id_b, cell_b, words_b)) in a.iter().zip(&b) {
                    assert_eq!(id_a, id_b);
                    assert_eq!(bytemuck::bytes_of(cell_a), bytemuck::bytes_of(cell_b));
                    assert_eq!(words_a, words_b);
                }
            }
        }
    }

    #[test]
    fn killing_one_cell_changes_nothing_far_away_at_first() {
        // One GPU is enough: the slot test above covers the arithmetic on each of them.
        for gpu in gpus().into_iter().take(1) {
            let mut control = engine(&gpu, &SimConfig::search_default());
            control.step(400);
            let before = control.read_stats();
            control.freeze_homeostasis();
            let state = control.download_state();

            // Births fill the lowest free slots first, so a death down there shifts all of them.
            let victim = state
                .cells
                .iter()
                .position(|c| c.flags_color & ALIVE_BIT != 0)
                .unwrap();
            let g = state.fine_a.len().isqrt() as f32;
            let distance = |cell: &Cell| {
                let [x, y] = [0, 1].map(|axis| {
                    let d = (cell.pos[axis] - state.cells[victim].pos[axis]).abs();
                    d.min(g - d)
                });
                x.hypot(y)
            };
            let mut changed = state.clone();
            changed.cells[victim].flags_color &= !ALIVE_BIT;
            changed.cells[victim].energy = 0.0;
            let mut fork = engine(&gpu, control.config());
            fork.upload_state(&changed).unwrap();

            let mut births = 0;
            // First 3 ticks stay strictly outside the 2-pass coarse light cone (3 * 32 = 96 < g/4 = 128),
            // so every single distant cell must match with zero discrepancies.
            for tick_i in 0..20 {
                control.step(1);
                fork.step(1);
                let stats = [control.read_stats(), fork.read_stats()];
                births += stats[0].births_accepted;
                for s in stats {
                    assert_eq!(s.births_refused(), 0);
                    assert_eq!(s.oasis_power_eff, before.oasis_power_eff);
                    assert_eq!(s.ambient_energy_eff, before.ambient_energy_eff);
                    assert_eq!(s.life_mu, before.life_mu);
                    assert_eq!(s.life_mu_int, before.life_mu_int);
                }
                if tick_i == 2 {
                    assert!(births > 500, "too few births by tick 3: {births}");
                    let [ctrl3, fork3] =
                        [&control, &fork].map(|sim| inhabitants(&sim.download_state()));
                    let mut forked3 = std::collections::HashMap::<u32, Vec<_>>::new();
                    for (id, cell, words) in &fork3 {
                        forked3.entry(*id).or_default().push((cell, words));
                    }
                    let far3: Vec<_> = ctrl3
                        .iter()
                        .filter(|(_, c, _)| distance(c) > g / 4.0)
                        .collect();
                    assert!(far3.len() > 10_000, "{}", far3.len());
                    for (id, cell, words) in far3 {
                        let same = forked3.get(id).is_some_and(|candidates| {
                            candidates.iter().any(|(other, other_words)| {
                                cell.pos == other.pos && words == *other_words
                            })
                        });
                        assert!(same, "outside light cone at tick 3: {id} at {:?}", cell.pos);
                    }
                }
            }
            assert!(births > 1_000, "{births}");
            let [control, fork] = [&control, &fork].map(|sim| inhabitants(&sim.download_state()));
            let mut forked = std::collections::HashMap::<u32, Vec<_>>::new();
            for (id, cell, words) in &fork {
                forked.entry(*id).or_default().push((cell, words));
            }
            let far: Vec<_> = control
                .iter()
                .filter(|(_, c, _)| distance(c) > g / 4.0)
                .collect();
            assert!(far.len() > 10_000, "{}", far.len());
            let mut mismatches = 0usize;
            for (id, cell, _) in &far {
                // Once the multi-pass coarse wave crosses g/4 (after tick 4), faint M6/M7 ripples
                // can nudge snorm16 hidden LSBs by 1e-4 or flip a rare life roll, while cell
                // identities and positions across the torus must remain nearly untouched.
                let same = forked.get(id).is_some_and(|candidates| {
                    candidates.iter().any(|(other, _)| {
                        let [dx, dy] = [0, 1].map(|axis| (cell.pos[axis] - other.pos[axis]).abs());
                        dx < 0.01 && dy < 0.01
                    })
                });
                if !same {
                    mismatches += 1;
                }
            }
            assert!(
                mismatches * 1000 <= far.len(),
                "{mismatches} / {} far cells diverged on {}",
                far.len(),
                gpu.info.name
            );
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
                    assert!(c.energy >= 0.0 && c.energy <= cfg.max_cell_energy);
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
            lysis_energy_fraction: 1.0,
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
    fn shared_genome_swaps_live_and_resets_cleanly() {
        for gpu in gpus().into_iter().take(1) {
            let cfg = small();
            let mut a = engine(&gpu, &cfg);
            let mut b = engine(&gpu, &cfg);
            let mutated = a.genome().mutate(777, 0.25, 0.5);
            b.set_genome(0, mutated.clone()).unwrap();
            assert_eq!(b.genome(), &mutated);
            a.step(20);
            b.step(20);
            assert_ne!(a.compute_state_hash(), b.compute_state_hash());

            // Starting fresh with the same mutated genome replays identically.
            let mut c = SimEngine::new_with_genome(
                gpu.device.clone(),
                gpu.queue.clone(),
                cfg.clone(),
                mutated.clone(),
            )
            .unwrap();
            c.step(20);
            assert_eq!(c.compute_state_hash(), b.compute_state_hash());
            assert_eq!(c.download_state().genomes, [mutated]);
        }
    }

    #[test]
    fn several_genomes_share_one_world() {
        use crate::layout::cell_genome;
        for gpu in gpus() {
            let cfg = SimConfig {
                num_genomes: 4,
                ..small()
            };
            // The first genome of a set is the genome a single-genome world would get.
            let seeded = WorldGenome::set_from_seed(&cfg).unwrap();
            assert_eq!(seeded[0], WorldGenome::from_seed(&small()).unwrap());
            assert!(seeded[1..].iter().all(|g| g != &seeded[0]) && seeded[1] != seeded[2]);

            let mut sim = engine(&gpu, &cfg);
            assert_eq!(sim.genomes(), &seeded[..]);
            sim.step(1);
            // Counts are taken at the start of the tick: the initial cells, every genome present.
            let counts = sim.read_genome_counts();
            assert_eq!(counts.len(), 4);
            assert_eq!(counts.iter().sum::<u32>(), cfg.initial_pop);
            assert!(counts.iter().all(|&c| c > cfg.initial_pop / 8), "{counts:?}");

            // Daughters inherit: after many births no cell names a genome that does not exist,
            // and the per-genome counts still add up to the population.
            sim.step(80);
            let before = sim.read_stats().live_count;
            sim.step(1);
            assert_eq!(sim.read_genome_counts().iter().sum::<u32>(), before);
            let state = sim.download_state();
            assert!(alive(&state).all(|c| cell_genome(c.flags_color) < 4));
            assert!(state.stats.births_accepted > 0 && state.genomes == seeded);

            // A genome's weights only steer its own cells. Two null genomes that differ in the
            // growth bias alone: whichever slot holds the reluctant one loses the world.
            let pair = SimConfig {
                num_genomes: 2,
                ..small()
            };
            let shape = pair.rnn_shape().unwrap();
            let biased = |bias: f32| {
                let mut genome = WorldGenome::zero(shape);
                *genome.growth_bias_mut() = bias;
                genome
            };
            let mut contest = engine(&gpu, &pair);
            for (eager, shy) in [(0, 1), (1, 0)] {
                contest.reset(pair.clone()).unwrap();
                contest.set_genome(eager, biased(1.0)).unwrap();
                contest.set_genome(shy, biased(-1.0)).unwrap();
                contest.step(300);
                let counts = contest.read_genome_counts();
                assert!(
                    counts[shy as usize] * 4 < counts[eager as usize],
                    "{}: genome {shy} refuses to grow but kept {} of {} cells",
                    gpu.info.name,
                    counts[shy as usize],
                    counts[0] + counts[1]
                );
            }
            assert!(contest.set_genome(2, biased(0.0)).is_err());

            // Injecting plants a colony of blank cells of the chosen genome.
            let planted = contest.inject_genome(1, 150, 9).unwrap();
            assert_eq!(planted, 150);
            let state = contest.download_state();
            let planted_hash = contest.compute_state_hash();
            let blank = alive(&state)
                .filter(|c| cell_genome(c.flags_color) == 1 && c.hidden_packed == [0; 4])
                .count();
            assert!(blank >= 150, "{blank}");
            assert!(contest.inject_genome(2, 10, 9).is_err());
            contest.step(1);
            assert!(contest.read_genome_counts()[1] >= 150);

            // The number of genomes belongs to the world: a state does not fit another count.
            let mut single = engine(&gpu, &small());
            assert!(single.upload_state(&state).is_err());
            single.reset(pair.clone()).unwrap();
            single.upload_state(&state).unwrap();
            assert_eq!(single.compute_state_hash(), planted_hash);
        }
    }

    #[test]
    fn thermostat_regulates_homogeneous_world_and_quorum_starves_lone_cells() {
        for gpu in gpus().into_iter().take(1) {
            // 1. Even with 8x excessive ambient_energy and num_oases = 0, the thermostat scales
            //    ambient_energy_eff down and keeps population regulated well below max_cells.
            let hot = SimConfig {
                grid_size: 128,
                max_cells: 16_000,
                target_pop: 5_000,
                initial_pop: 4_000,
                num_oases: 0,
                ambient_energy: 0.04,
                affinity_bias: -0.20,
                quorum_km: 0.0,
                turnover_rate: 0.0,
                ..SimConfig::search_default()
            };
            let mut sim = engine(&gpu, &hot);
            let mut hot_genome = sim.genome().clone();
            *hot_genome.growth_bias_mut() = 1.2;
            sim.set_genome(0, hot_genome).unwrap();
            sim.step(700);
            let s = sim.read_stats();
            assert_eq!(s.non_finite_count, 0);
            assert!(
                s.ambient_energy_eff < hot.ambient_energy * 0.6,
                "thermostat failed to throttle ambient_energy_eff: {}",
                s.ambient_energy_eff
            );
            assert!(
                s.live_count < hot.max_cells - 4_000,
                "homogeneous world pinned near max_cells: {}",
                s.live_count
            );

            // 2. With a strict quorum gate (quorum_km > 0, positive affinity_bias), a handful of
            //    widely spaced lone cells in rich nutrient void cannot metabolize and starve out.
            let lonely = SimConfig {
                grid_size: 128,
                max_cells: 2_048,
                target_pop: 1_000,
                initial_pop: 32,
                init_mode: InitMode::Uniform,
                num_oases: 0,
                ambient_energy: 0.02,
                quorum_km: 0.80,
                affinity_bias: 0.55,
                initial_energy: 0.8,
                turnover_rate: 0.0,
                ..SimConfig::search_default()
            };
            let mut void_sim = engine(&gpu, &lonely);
            void_sim.step(200);
            let vs = void_sim.read_stats();
            assert_eq!(vs.non_finite_count, 0);
            assert_eq!(
                vs.live_count, 0,
                "lone cells in void should starve under strict quorum, got {}",
                vs.live_count
            );
        }
    }

    #[test]
    fn homeostatic_turnover_regulates_population_under_adversarial_drives() {
        let base = SimConfig {
            grid_size: 128,
            max_cells: 18_000,
            target_pop: 12_000,
            initial_pop: 8_000,
            turnover_rate: 0.02,
            homeo_beta: 2.5,
            homeo_kp: 0.40,
            homeo_ki: 0.05,
            crowd_birth_inhibit: 0.5,
            energy_birth_weight: 0.0,
            ..SimConfig::search_default()
        };
        let shape = base.rnn_shape().unwrap();

        let mut all_pos = WorldGenome::zero(shape);
        *all_pos.growth_bias_mut() = 3.0;

        let mut all_neg = WorldGenome::zero(shape);
        *all_neg.growth_bias_mut() = -3.0;

        let random_bimodal = WorldGenome::from_seed(&base).unwrap();
        let null_genome = WorldGenome::zero(shape);

        for gpu in gpus().into_iter().take(1) {
            for (label, genome) in [
                ("all_pos", all_pos.clone()),
                ("all_neg", all_neg.clone()),
                ("random", random_bimodal.clone()),
                ("null", null_genome.clone()),
            ] {
                let mut sim = SimEngine::new_with_genome(
                    gpu.device.clone(),
                    gpu.queue.clone(),
                    base.clone(),
                    genome,
                )
                .unwrap();
                sim.step(250);
                let mut samples = Vec::with_capacity(50);
                let mut max_step = 0.0f64;
                let mut prev = sim.read_stats().live_count as f64;
                for _ in 0..50 {
                    sim.step(1);
                    let s = sim.read_stats();
                    assert_eq!(s.non_finite_count, 0, "{label}");
                    assert_eq!(s.births_refused(), 0, "{label}");
                    let n = s.live_count as f64;
                    max_step = max_step.max((n - prev).abs());
                    prev = n;
                    samples.push(n);
                }
                let mean = samples.iter().sum::<f64>() / samples.len() as f64;
                let var =
                    samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
                let std = var.sqrt();
                let target = f64::from(base.target_pop);
                assert!(
                    (mean - target).abs() < 0.02 * target,
                    "{label}: mean live_count {mean:.1} drifted from target {target}"
                );
                // No 2-tick PI limit-cycle: std stays tight and single-tick jumps stay small.
                assert!(
                    std < 0.02 * target && max_step < 0.015 * target,
                    "{label}: excessive population oscillation std={std:.1} max_step={max_step:.1}"
                );

                // Freezing homeostasis must keep life_mu and life_mu_int bit-identical.
                let frozen_before = sim.read_stats();
                sim.freeze_homeostasis();
                sim.step(10);
                let frozen_after = sim.read_stats();
                assert_eq!(frozen_after.life_mu, frozen_before.life_mu, "{label}");
                assert_eq!(
                    frozen_after.life_mu_int, frozen_before.life_mu_int,
                    "{label}"
                );
            }

            // Invalid unstable PI gain must be rejected by validate().
            let unstable = SimConfig {
                homeo_kp: 0.9,
                homeo_beta: 4.0,
                ..base.clone()
            };
            assert!(unstable.validate().is_err());
        }
    }

    #[test]
    fn bilateral_frame_preserves_exact_mirror_symmetry() {
        let cfg = SimConfig {
            grid_size: 64,
            max_cells: 1024,
            target_pop: 512,
            initial_pop: 512,
            sensor_frame: SensorFrame::Bilateral,
            chirality_scale: 0.0,
            turnover_rate: 0.0,
            num_oases: 0,
            ambient_energy: 0.01,
            swirl_strength: 0.60,
            polarity_vel_align: 0.20,
            polarity_turn_rate: 0.35,
            motor_strength: 0.35,
            cost_basal: 0.0,
            cost_move: 0.0,
            cost_emit: 0.0,
            divide_threshold: 1e6,
            adhesion_strength: 0.8,
            ..SimConfig::search_default()
        };
        let g = cfg.grid_size as f32;
        const TOLERANCE: f32 = 1e-2;
        for gpu in gpus().into_iter().take(1) {
            let mut bi = engine(&gpu, &cfg);
            let mut state = bi.download_state();
            // Build 256 exact mirror pairs across x = G/2 on a uniform nutrient grid.
            for texel in &mut state.fine_a {
                *texel = [1.0, 0.0, 0.0, 0.0];
            }
            for cell in &mut state.cells {
                cell.flags_color = 0;
            }
            let pairs = 256usize;
            for i in 0..pairs {
                let r = pcg4d([0xBEEF, i as u32, 1, 2]).map(|v| (v >> 8) as f32 / 16_777_216.0);
                // Keep cells away from x = 0 and x = G/2 seams so wrap stays symmetric.
                let x = 6.0 + r[0] * (g * 0.5 - 12.0);
                let y = 6.0 + r[1] * (g - 12.0);
                let ang = TAU * r[2];
                let pol = [ang.cos(), ang.sin()];
                let vel = [0.2 * (r[3] - 0.5), 0.2 * (r[0] - 0.5)];
                let h_pack = [
                    pack2x16snorm(0.25 * (r[0] - 0.5), 0.25 * (r[1] - 0.5)),
                    pack2x16snorm(0.25 * (r[2] - 0.5), 0.25 * (r[3] - 0.5)),
                    pack2x16snorm(-0.2 * (r[0] - 0.5), 0.2 * (r[2] - 0.5)),
                    pack2x16snorm(0.2 * (r[1] - 0.5), -0.2 * (r[3] - 0.5)),
                ];
                let left = Cell {
                    pos: [x, y],
                    vel,
                    polarity: pol,
                    energy: 2.0,
                    age: 20.0 + 10.0 * r[1],
                    hidden_packed: h_pack,
                    traits_packed: [pack2x16snorm(0.3, -0.2), pack2x16snorm(0.1, 0.4)],
                    lineage_id: 1,
                    flags_color: ALIVE_BIT | 0x0080_A0C0,
                };
                let right = Cell {
                    pos: [g - x, y],
                    vel: [-vel[0], vel[1]],
                    polarity: [-pol[0], pol[1]],
                    ..left
                };
                state.cells[2 * i] = left;
                state.cells[2 * i + 1] = right;
                // Both cells of a pair are the same tissue, so adhesion is exercised too.
                for word in 0..IDENTITY_WORDS as usize {
                    let z = pcg4d([0xF00D, i as u32, word as u32, 3])
                        .map(|v| (v >> 8) as f32 / 8_388_608.0 - 1.0);
                    let packed = pack2x16snorm(z[0], z[1]);
                    state.identity[2 * i * IDENTITY_WORDS as usize + word] = packed;
                    state.identity[(2 * i + 1) * IDENTITY_WORDS as usize + word] = packed;
                }
                for row in 0..state.shape.hidden_ext_words() as usize {
                    let base = row * state.cells.len();
                    state.hidden_ext[base + 2 * i] = h_pack[row % 4];
                    state.hidden_ext[base + 2 * i + 1] = h_pack[row % 4];
                }
            }
            bi.upload_state(&state).unwrap();
            let before_x0 = state.cells[0].pos[0];
            bi.step(10);
            let after_bi = bi.download_state();
            assert_eq!(after_bi.stats.non_finite_count, 0);

            let mut max_disp = 0.0f32;
            for i in 0..pairs {
                let l = &after_bi.cells[2 * i];
                let r = &after_bi.cells[2 * i + 1];
                max_disp = max_disp.max((l.pos[0] - state.cells[2 * i].pos[0]).abs());
                let dx_sym = ((l.pos[0] + r.pos[0]) - g).rem_euclid(g);
                let dx_err = dx_sym.min(g - dx_sym);
                let dy_err = (l.pos[1] - r.pos[1]).abs();
                let dy_err = dy_err.min(g - dy_err);
                // Mirrored cells differ in the last float bit; fixed-point deposits and the
                // dynamics amplify that within a few ticks. The budget is far above that noise
                // and far below what an asymmetric force would give.
                assert!(
                    dx_err < TOLERANCE && dy_err < TOLERANCE,
                    "pair {i} broke bilateral pos symmetry: L={:?} R={:?}",
                    l.pos,
                    r.pos
                );
                assert!(
                    (l.vel[0] + r.vel[0]).abs() < TOLERANCE
                        && (l.vel[1] - r.vel[1]).abs() < TOLERANCE,
                    "pair {i} broke bilateral vel symmetry: L={:?} R={:?}",
                    l.vel,
                    r.vel
                );
                assert!(
                    (l.polarity[0] + r.polarity[0]).abs() < TOLERANCE
                        && (l.polarity[1] - r.polarity[1]).abs() < TOLERANCE,
                    "pair {i} broke bilateral polarity symmetry: L={:?} R={:?}",
                    l.polarity,
                    r.polarity
                );
            }
            assert!(
                max_disp > 0.05 && (after_bi.cells[0].pos[0] - before_x0).abs() > 1e-4,
                "cells barely moved ({max_disp}); symmetry test would be vacuous"
            );

            // Contrast: Polar frame MUST break mirror symmetry on the exact same initial world.
            let polar_cfg = SimConfig {
                sensor_frame: SensorFrame::Polar,
                ..cfg.clone()
            };
            let mut po = SimEngine::new_with_genome(
                gpu.device.clone(),
                gpu.queue.clone(),
                polar_cfg,
                state.genomes[0].clone(),
            )
            .unwrap();
            po.upload_state(&state).unwrap();
            po.step(30);
            let after_po = po.download_state();
            let max_asym = (0..pairs)
                .map(|i| {
                    let l = &after_po.cells[2 * i];
                    let r = &after_po.cells[2 * i + 1];
                    let dx_sym = ((l.pos[0] + r.pos[0]) - g).rem_euclid(g);
                    dx_sym.min(g - dx_sym).max((l.pos[1] - r.pos[1]).abs())
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_asym > 0.05,
                "Polar frame failed to break mirror symmetry (max_asym={max_asym})"
            );
        }
    }

    #[test]
    fn coarse_multipass_diffusion_preserves_mass_and_scales_range() {
        let base = SimConfig {
            grid_size: 256, // coarse grid is 32x32
            max_cells: 1024,
            target_pop: 0,
            initial_pop: 0,
            diff_coarse: 0.90,
            decay_morphogens: [0.0; 8],
            ..SimConfig::search_default()
        };
        let csize = (base.grid_size / 8) as usize;
        let cx = csize / 2;
        let cy = csize / 2;

        let run_impulse = |gpu: &GpuContext, passes: u32, decay_m6: f32| -> (f64, f64) {
            let mut cfg = base.clone();
            cfg.coarse_diff_passes = passes;
            cfg.decay_morphogens[6] = decay_m6;
            let mut sim = engine(gpu, &cfg);
            let mut state = sim.download_state();
            state.coarse[cy * csize + cx][0] = 10.0;
            sim.upload_state(&state).unwrap();
            sim.step(8);
            let after = sim.download_state();
            let mut mass = 0.0f64;
            let mut var = 0.0f64;
            for y in 0..csize {
                for x in 0..csize {
                    let v = f64::from(after.coarse[y * csize + x][0]);
                    let mut dx = x as f64 - cx as f64;
                    let mut dy = y as f64 - cy as f64;
                    if dx > csize as f64 * 0.5 {
                        dx -= csize as f64;
                    }
                    if dx < -(csize as f64) * 0.5 {
                        dx += csize as f64;
                    }
                    if dy > csize as f64 * 0.5 {
                        dy -= csize as f64;
                    }
                    if dy < -(csize as f64) * 0.5 {
                        dy += csize as f64;
                    }
                    mass += v;
                    var += v * (dx * dx + dy * dy);
                }
            }
            (mass, var / mass.max(1e-12))
        };

        for gpu in gpus().into_iter().take(1) {
            let (m1, v1) = run_impulse(&gpu, 1, 0.0);
            let (m3, v3) = run_impulse(&gpu, 3, 0.0);
            assert!((m1 - 10.0).abs() < 1e-4, "passes=1 lost mass: {m1}");
            assert!((m3 - 10.0).abs() < 1e-4, "passes=3 lost mass: {m3}");
            // 3 passes should produce ~3x the spatial variance of 1 pass.
            let ratio = v3 / v1;
            assert!(
                (ratio - 3.0).abs() < 0.25,
                "expected ~3x variance ratio, got {ratio:.3} (v1={v1:.2}, v3={v3:.2})"
            );

            // Decay must apply EXACTLY ONCE per tick regardless of coarse_diff_passes.
            let want_decayed = 10.0 * (-0.05f64 * 8.0).exp();
            let (d1, _) = run_impulse(&gpu, 1, 0.05);
            let (d3, _) = run_impulse(&gpu, 3, 0.05);
            assert!(
                (d1 - want_decayed).abs() < 1e-4 && (d3 - want_decayed).abs() < 1e-4,
                "decay depended on pass count: want={want_decayed:.5}, d1={d1:.5}, d3={d3:.5}"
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
