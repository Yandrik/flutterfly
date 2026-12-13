//! `SimEngine`: the WebGPU compute simulation (spec sections 3 and 4).
//!
//! One tick is recorded as a single compute pass:
//!
//! 1. `field_step`          separable 5x5 blur, decay, thermostat-scaled ambient & oases (`[0]->[1]->[0]`, coarse `[0]->[1]`)
//!    Optional feeding resolves contact and energy transfers before nutrient demand.
//!    Optional `contact` gathers the pull and the senses between touching cells (adhesion).
//! 2. `cell_uptake_demand`  cells -> fixed-point demand / density / momentum (reads `E` from `[0]`)
//! 3. `prepare_fine/med`    zero-lag instantaneous `D_fine` & `D_med` + extra med blur (`[0] + accum -> [1]`)
//! 4. `cell_sense_rnn`      sense (`[1]`), quorum-metabolise, think, move, emit, flag deaths & births
//! 5. `field_resolve`       grids `[1]` + accumulators -> `[0]`, then the thermostat (oases + ambient)
//! 6. `lifecycle_scan`      prefix sums -> free list, birth list, exact counts, indirect args
//! 7. `lifecycle_apply`     daughters only, dispatched indirectly
//!
//! Grid side `[0]` is therefore always the authoritative post-tick state, and the complete
//! simulation state is `{tick, cells, weights, hidden_ext, grids[0], stats, cell_ids, adhesion,
//! food}`, plus `{cell_items, ground items, material stats}` in worlds with materials (whose
//! passes run after the meals and after `cell_sense_rnn`, see `materials.wgsl`).

mod materials;
mod rewind;

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bytemuck::Zeroable;

use crate::config::{InitMode, SimConfig};
use crate::crafting::{CraftingTree, MaterialCounter, MaterialStats};
use crate::layout::{
    ALIVE_BIT, CELL_HIDDEN, COARSE_ACCUM_PLANES, Cell, DispatchIndirectArgs, FINE_ACCUM_PLANES,
    MED_ACCUM_PLANES, SCAN_BLOCK_SIZE, SCAN_THREADS, SimStats, SimUniforms, fresh_cell_id,
    hsv_to_rgb, pack_flags_color, pack2x16snorm, pack4xi8, pcg4d, unpack2x16snorm,
};
use crate::rnn::{self, RnnShape};

const UNIFORM_SIZE: u64 = std::mem::size_of::<SimUniforms>() as u64;
const STATS_SIZE: u64 = std::mem::size_of::<SimStats>() as u64;
const CELL_SIZE: u64 = std::mem::size_of::<Cell>() as u64;
/// Bytes of `Contact` in contact.wgsl.
const CONTACT_SIZE: u64 = 32;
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
    pub food_buffer: &'a wgpu::Buffer,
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
    pub affinity: [f32; 3],
    pub target_density: f32,
    pub alive: bool,
    /// Worlds with materials only.
    pub materials: Option<CellMaterials>,
}

/// Inventory, genes and item decision of one cell (worlds with materials).
#[derive(Clone, Debug)]
pub struct CellMaterials {
    /// Slot words: id (bits 0..5, 63 = empty) | amount << 8 (Q12.12 units).
    pub slots: [u32; 4],
    /// The enzyme word of the genome.
    pub enzymes: u32,
    /// Exchange value of the last tick's decision (> 0.25 accept, < -0.25 offer).
    pub exchange: f32,
    /// Slot that offering acts on.
    pub selected_slot: u32,
}

/// Complete CPU copy of the simulation state, in GPU memory layout.
///
/// Weights are structure-of-arrays per shard: `weights_lo[word * lo_slots + slot]` and
/// `weights_hi[word * hi_slots + (slot - lo_slots)]`. `hidden_ext[word * slots + slot]` holds the
/// activations that do not fit into `Cell` and is empty for 8 neurons. Grids are row-major RGBA32F
/// texels.
#[derive(Clone, Debug, Default)]
pub struct EngineState {
    /// Network shape that gives `weights_*` and `hidden_ext` their dimensions.
    pub shape: RnnShape,
    pub tick: u32,
    pub stats: SimStats,
    pub cells: Vec<Cell>,
    pub weights_lo: Vec<u32>,
    pub weights_hi: Vec<u32>,
    pub hidden_ext: Vec<u32>,
    pub fine_a: Vec<[f32; 4]>,
    pub fine_b: Vec<[f32; 4]>,
    pub med: Vec<[f32; 4]>,
    pub coarse: Vec<[f32; 4]>,
    /// Stable random identity per slot, see [`fresh_cell_id`].
    pub cell_ids: Vec<u32>,
    /// Packed pellet lifetime, nutrition and sub-texel position (see feeding.wgsl).
    pub food: Vec<u32>,
    /// Adhesion values and polarity bias every cell showed on the last tick (see contact.wgsl).
    pub adhesion: Vec<u32>,
    /// Worlds with materials only (empty otherwise): four inventory slots per cell, the item on
    /// every texel, the previous RNN action word per cell, and material stats/counters.
    pub cell_items: Vec<[u32; 4]>,
    pub items: Vec<u32>,
    pub material_outputs: Vec<u32>,
    pub material_stats: MaterialStats,
    pub material_counters: Vec<MaterialCounter>,
}

// ================================================================================================
// Shaders & pipelines
// ================================================================================================

const SHADER_COUNT: usize = 9;

/// File name and embedded default source of every compute shader.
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
    ("feeding.wgsl", include_str!("../shaders/feeding.wgsl")),
    ("contact.wgsl", include_str!("../shaders/contact.wgsl")),
    ("materials.wgsl", include_str!("../shaders/materials.wgsl")),
];

type ShaderSources = [String; SHADER_COUNT];

struct Layouts {
    field: wgpu::BindGroupLayout,
    feeding: wgpu::BindGroupLayout,
    contact: wgpu::BindGroupLayout,
    demand: wgpu::BindGroupLayout,
    sense: wgpu::BindGroupLayout,
    resolve: wgpu::BindGroupLayout,
    scan: wgpu::BindGroupLayout,
    apply: wgpu::BindGroupLayout,
    /// Group 1 of every pipeline in a world with materials.
    materials: wgpu::BindGroupLayout,
    /// Restricted resources used while writing the raw item field.
    item_field_scatter: wgpu::BindGroupLayout,
    /// Only the raw sampled and blurred writable textures used by `step_items`.
    item_field_blur: wgpu::BindGroupLayout,
    /// Group 0 of the material passes.
    material_passes: wgpu::BindGroupLayout,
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
            feeding: make("feeding", &[Uniform, Rw, Ro, Rw, Rw, Rw, Rw, Rw, Rw]),
            contact: make("contact", &[Uniform, Ro, Ro, Ro, Ro, Rw]),
            demand: make("cell_uptake_demand", &[Uniform, Ro, Tex, Rw, Rw, Rw]),
            sense: make(
                "cell_sense_rnn",
                &[
                    Uniform, Uniform, Rw, Ro, Tex, Tex, Tex, Tex, Rw, Rw, Rw, Rw, Rw, Rw, Rw, Ro,
                    Rw,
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
            apply: make(
                "lifecycle_apply",
                &[Uniform, Rw, Rw, Rw, Ro, Ro, Ro, Rw, Rw, Rw],
            ),
            materials: materials::group_layout(device),
            item_field_scatter: materials::item_field_scatter_layout(device),
            item_field_blur: materials::item_field_blur_layout(device),
            material_passes: materials::passes_layout(device),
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
    /// Materials-only blur of the item sensing field after its ground scatter pass.
    step_items: Option<wgpu::ComputePipeline>,
    step_coarse: wgpu::ComputePipeline,
    feeding: [wgpu::ComputePipeline; 6],
    contact: wgpu::ComputePipeline,
    demand: wgpu::ComputePipeline,
    prepare_fine: wgpu::ComputePipeline,
    prepare_med: wgpu::ComputePipeline,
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
    /// Worlds with materials only.
    materials: Option<materials::MaterialPipelines>,
}

impl Pipelines {
    /// Compiles all shaders, as returned by [`specialize`]. Any WGSL or pipeline validation error is
    /// returned, not panicked. With `materials`, every pipeline also gets the material group 1 and
    /// materials.wgsl is compiled; otherwise that shader is not even compiled.
    fn build(
        device: &wgpu::Device,
        layouts: &Layouts,
        sources: &ShaderSources,
        materials: bool,
    ) -> Result<Self> {
        let mut modules = Vec::with_capacity(SHADER_COUNT);
        for ((name, _), source) in SHADERS.iter().zip(sources).take(SHADER_COUNT - 1) {
            modules.push(
                with_error_scope(device, || compile_shader(device, name, source))
                    .with_context(|| format!("{name} failed to compile"))?,
            );
        }
        let [field, demand, sense, resolve, scan, apply, feeding, contact] = &modules[..] else {
            unreachable!("one module per shader")
        };
        let material_pipelines = materials
            .then(|| {
                materials::MaterialPipelines::build(
                    device,
                    &layouts.material_passes,
                    &layouts.materials,
                    &layouts.item_field_scatter,
                    &sources[SHADER_COUNT - 1],
                )
            })
            .transpose()?;

        with_error_scope(device, || {
            let make = |layout: &wgpu::BindGroupLayout, module, entry: &str| {
                let groups = [layout, &layouts.materials];
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(entry),
                    bind_group_layouts: &groups[..if materials { 2 } else { 1 }],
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
                step_items: materials.then(|| {
                    let groups = [&layouts.field, &layouts.item_field_blur];
                    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("step_items"),
                        bind_group_layouts: &groups,
                        push_constant_ranges: &[],
                    });
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("step_items"),
                        layout: Some(&layout),
                        module: field,
                        entry_point: Some("step_items"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
                }),
                step_coarse: make(&layouts.field, field, "step_coarse"),
                feeding: [
                    "index_cells",
                    "hunt",
                    "graze",
                    "move_food",
                    "settle",
                    "apply_meals",
                ]
                .map(|entry| make(&layouts.feeding, feeding, entry)),
                contact: make(&layouts.contact, contact, "main"),
                demand: make(&layouts.demand, demand, "main"),
                prepare_fine: make(&layouts.resolve, resolve, "prepare_fine"),
                prepare_med: make(&layouts.resolve, resolve, "prepare_med"),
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
                materials: material_pipelines,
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
    feeding: wgpu::BindGroup,
    contact: wgpu::BindGroup,
    demand: wgpu::BindGroup,
    prepare_01: wgpu::BindGroup,
    /// One per weight shard (`lo`, `hi`).
    sense: [wgpu::BindGroup; 2],
    resolve_10: wgpu::BindGroup,
    scan: wgpu::BindGroup,
    apply: wgpu::BindGroup,
}

struct GpuState {
    uniforms: wgpu::Buffer,
    cells: wgpu::Buffer,
    weights_lo: wgpu::Buffer,
    weights_hi: wgpu::Buffer,
    /// Activations beyond the eight in `Cell`; a placeholder for the smallest network.
    hidden_ext: wgpu::Buffer,
    /// Stable identity of the cell in each slot; also breaks ties during feeding.
    cell_ids: wgpu::Buffer,
    /// What every cell showed its neighbours on the last tick; read by the next contact pass.
    adhesion: wgpu::Buffer,
    food: wgpu::Buffer,
    heads: wgpu::Buffer,
    food_motion: wgpu::Buffer,
    stats: wgpu::Buffer,
    indirect: wgpu::Buffer,
    accum: [wgpu::Buffer; 3],
    /// `[0]` is the authoritative post-tick side; `[1]` only lives within a tick.
    grids: [GridSet; 2],
    bind_groups: BindGroups,
    /// Worlds with materials only.
    materials: Option<materials::MaterialGpu>,
}

impl GpuState {
    fn new(device: &wgpu::Device, layouts: &Layouts, cfg: &SimConfig) -> Result<Self> {
        let binding_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        let shape = cfg.rnn_shape()?;
        let largest = (u64::from(lo_slots(cfg)) * u64::from(shape.weight_words()) * 4)
            .max(u64::from(cfg.max_cells) * CELL_SIZE)
            .max(u64::from(cfg.max_cells) * u64::from(shape.hidden_ext_words()) * 4)
            .max(texels(cfg.grid_size) * u64::from(FINE_ACCUM_PLANES) * 4)
            .max(u64::from(cfg.max_cells) * 36 + texels(cfg.grid_size) * 8);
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
        let genome = u64::from(shape.weight_words()) * 4;
        let weights_lo = buffer("weights_lo", lo * genome, state);
        let weights_hi = buffer("weights_hi", (slots - lo) * genome, state);
        // Bindings cannot be empty.
        let hidden_ext_size = (slots * u64::from(shape.hidden_ext_words()) * 4).max(4);
        let hidden_ext = buffer("hidden_ext", hidden_ext_size, state);
        let food = buffer("food", texels(g) * 4, state);
        let food_motion = buffer("pellet moves and claims", texels(g) * 12, scratch);
        let heads = buffer("contact grid", texels(g) * 4, scratch);
        let meals = buffer("contact links and meals", slots * 20, scratch);
        let cell_ids = buffer("cell_ids", slots * 4, state);
        let adhesion = buffer("adhesion", slots * 4, state);
        let contacts = buffer("contacts", slots * CONTACT_SIZE, scratch);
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
                        buf(&hidden_ext),
                        buf(&contacts),
                        buf(&adhesion),
                    ],
                )
            });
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
            feeding: bind(
                "feeding",
                &layouts.feeding,
                &[
                    buf(&uniforms),
                    buf(&cells),
                    buf(&cell_ids),
                    buf(&heads),
                    buf(&meals),
                    buf(&food),
                    accum_fine.clone(),
                    buf(&stats),
                    buf(&food_motion),
                ],
            ),
            contact: bind(
                "contact",
                &layouts.contact,
                &[&uniforms, &cells, &heads, &meals, &adhesion, &contacts].map(buf),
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
                    &hidden_ext,
                    &cell_ids,
                    &adhesion,
                ]
                .map(buf),
            ),
        };

        let materials = cfg.materials.enabled.then(|| {
            materials::MaterialGpu::allocate(
                device,
                &layouts.materials,
                &layouts.item_field_scatter,
                &layouts.item_field_blur,
                &layouts.material_passes,
                cfg,
                &uniforms,
                &cells,
                &cell_ids,
                &heads,
                &meals,
                [&weights_lo, &weights_hi],
            )
        });

        Self {
            uniforms,
            cells,
            weights_lo,
            weights_hi,
            hidden_ext,
            cell_ids,
            adhesion,
            food,
            heads,
            food_motion,
            stats,
            indirect,
            accum,
            grids,
            bind_groups,
            materials,
        }
    }
}

fn tex(view: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(view)
}

/// Whether `a` and `b` describe the same crafting tree and genome: everything but the live settings.
pub(crate) fn same_materials_world(
    a: &crate::config::MaterialsConfig,
    b: &crate::config::MaterialsConfig,
) -> bool {
    let mut a = a.clone();
    keep_materials_world(&mut a, b);
    a == *b
}

/// Copies the restart settings of `from` into `to`, keeping the live ones of `to`.
fn keep_materials_world(
    to: &mut crate::config::MaterialsConfig,
    from: &crate::config::MaterialsConfig,
) {
    let live = to.clone();
    *to = crate::config::MaterialsConfig {
        mineral_spawn_rate: live.mineral_spawn_rate,
        deposit_count: live.deposit_count,
        deposit_radius: live.deposit_radius,
        craft_cost_base: live.craft_cost_base,
        energy_per_unit: live.energy_per_unit,
        max_stack: live.max_stack,
        share_enabled: live.share_enabled,
        material_offset: live.material_offset,
        offset_floor: live.offset_floor,
        enzyme_mutation_rate: live.enzyme_mutation_rate,
        enzyme_cost: live.enzyme_cost,
        ..from.clone()
    };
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
    /// Resolved from `config`; only [`Self::reset`] changes it.
    shape: RnnShape,
    tick: u32,
    layouts: Layouts,
    /// As written or hot-reloaded, i.e. not yet specialized for `shape`.
    sources: ShaderSources,
    pipelines: Pipelines,
    shader_hash: String,
    gpu: GpuState,
    in_flight: VecDeque<wgpu::SubmissionIndex>,
    rewind: rewind::Rewind,
    /// Crafting tree of a world with materials, generated by [`Self::initialize`].
    tree: Option<CraftingTree>,
    /// [`Self::freeze_supply`] pins the material supply factor too.
    supply_frozen: bool,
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
        let shape = config.rnn_shape()?;
        let specialized = specialize(&sources, shape)?;
        let pipelines = Pipelines::build(&device, &layouts, &specialized, shape.materials_io())?;
        let gpu = GpuState::new(&device, &layouts, &config)?;
        let mut engine = Self {
            device,
            queue,
            config,
            shape,
            tick: 0,
            layouts,
            shader_hash: hash_sources(&specialized),
            sources,
            pipelines,
            gpu,
            in_flight: VecDeque::new(),
            rewind: Default::default(),
            tree: None,
            supply_frozen: false,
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

    /// Number of completed (recorded) ticks.
    pub fn tick(&self) -> u32 {
        self.tick
    }

    /// Overrides the tick counter (checkpoint restore). Does not touch GPU state.
    pub fn set_tick(&mut self, tick: u32) {
        self.rewind = Default::default();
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
            food_buffer: &self.gpu.food,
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
        if !same_materials_world(&config.materials, &self.config.materials) {
            tracing::warn!(
                "materials restart settings (enabled, tree, founder genes) need SimEngine::reset; \
                 keeping the old ones"
            );
            keep_materials_world(&mut config.materials, &self.config.materials);
        }
        if config.rnn_shape().ok() != Some(self.shape) {
            tracing::warn!(
                "network size changes need SimEngine::reset; keeping {}",
                self.shape
            );
            config.rnn_hidden = self.config.rnn_hidden;
            config.rnn_fan_in = self.config.rnn_fan_in;
        }
        if self.config.food_particles && !config.food_particles {
            self.clear_food();
        }
        self.config = config;
        // A new world seed is a new tree unless `recipe_seed` pins it (checkpoint restore loads
        // another world into this one through here).
        if let Some(tree) = &self.tree
            && tree.recipe_seed != self.config.materials.resolved_seed(self.config.seed)
        {
            self.tree = Some(CraftingTree::for_world(&self.config));
        }
        self.write_material_uniforms();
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
        if self.gpu.materials.is_some() {
            self.supply_frozen = true;
            self.write_material_uniforms();
        }
        if self.config.replace_energy {
            return;
        }
        let stats = self.read_stats();
        self.config.oasis_power = stats.oasis_power_eff;
        self.config.ambient_energy = stats.ambient_energy_eff;
        self.config.thermostat_gamma = 0.0;
    }

    /// Restarts from tick 0 with `config`, reallocating GPU memory only if its size changed and
    /// recompiling the shaders only if the network shape did.
    /// On error the engine keeps its current world.
    pub fn reset(&mut self, config: SimConfig) -> Result<()> {
        config.validate()?;
        let shape = config.rnn_shape()?;
        let specialized = (shape != self.shape)
            .then(|| -> Result<_> {
                let sources = specialize(&self.sources, shape)?;
                let pipelines =
                    Pipelines::build(&self.device, &self.layouts, &sources, shape.materials_io())?;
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
        self.rewind = Default::default();
        self.tick = 0;
        self.supply_frozen = false;
        self.initialize();
        Ok(())
    }

    /// Submits `steps` ticks. Returns without waiting for them, except that the CPU is throttled
    /// once the GPU is more than a few submissions behind.
    pub fn step(&mut self, steps: u32) {
        // Short command buffers keep the desktop responsive with millions of cells or large networks.
        // A tick costs about as much as 400 weight words per cell plus the weights themselves.
        let cost = |words: u32| 400 + u64::from(words);
        let load = u64::from(self.config.max_cells) * cost(self.shape.weight_words());
        let budget = 4_000_000 * cost(RnnShape::default().weight_words());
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
        let feeding = u.food_spawn_rate >= 0.0 || u.predation_ratio > 0.0;
        let adhesion = u.adhesion != 0;
        // Hand-over and pickup need the contact grid too.
        let contacts = feeding || adhesion || self.gpu.materials.is_some();
        if contacts {
            encoder.clear_buffer(&self.gpu.heads, 0, None);
        }
        if u.food_spawn_rate >= 0.0 {
            encoder.clear_buffer(&self.gpu.food_motion, 0, None);
        }
        encoder.clear_buffer(
            stats,
            std::mem::offset_of!(SimStats, kills_this_tick) as u64,
            Some(8),
        );
        let deaths = std::mem::offset_of!(SimStats, deaths_this_tick) as u64;
        let sums = std::mem::offset_of!(SimStats, speed_sum_fixed) as u64;
        encoder.clear_buffer(stats, deaths, Some(4));
        encoder.clear_buffer(stats, sums, Some(8)); // speed_sum_fixed, energy_sum_fixed
        let materials = self
            .gpu
            .materials
            .as_ref()
            .zip(self.pipelines.materials.as_ref());
        if let Some((gpu, _)) = materials {
            gpu.begin_tick(encoder);
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sim tick"),
            timestamp_writes: None,
        });
        let grids = [u.grid_size, u.med_size, u.coarse_size].map(|n| n.div_ceil(FIELD_WORKGROUP));
        if let Some((gpu, _)) = materials {
            // Group 1 stays bound across all pipelines of the tick.
            pass.set_bind_group(1, &gpu.group, &[]);
        }

        // 1a: Horizontal 5-tap blur on fine & med ([0] -> [1]), plus single-pass coarse ([0] -> [1]).
        pass.set_bind_group(0, &groups.field_01, &[]);
        for (pipeline, n) in [&pipes.step_fine_x, &pipes.step_med_x, &pipes.step_coarse]
            .into_iter()
            .zip(grids)
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n, n, 1);
        }

        // 1b: Vertical 5-tap blur + decay + ambient/oases on fine & med ([1] -> [0]).
        pass.set_bind_group(0, &groups.field_10, &[]);
        for (pipeline, n) in [&pipes.step_fine, &pipes.step_med]
            .into_iter()
            .zip(&grids[..2])
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(*n, *n, 1);
        }

        // Resolve contacts against one snapshot before dead cells can request nutrients.
        if contacts {
            let [index, hunt, graze, move_food, settle, apply] = &pipes.feeding;
            let slots = u.max_cells.div_ceil(DEMAND_WORKGROUP);
            pass.set_bind_group(0, &groups.feeding, &[]);
            pass.set_pipeline(index);
            pass.dispatch_workgroups(slots, 1, 1);
            if u.predation_ratio > 0.0 {
                pass.set_pipeline(hunt);
                pass.dispatch_workgroups(slots, 1, 1);
            }
            if u.food_spawn_rate >= 0.0 {
                pass.set_pipeline(graze);
                let side = u.grid_size.div_ceil(8);
                pass.dispatch_workgroups(side, side, 1);
                pass.set_pipeline(move_food);
                pass.dispatch_workgroups(side, side, 1);
            }
            if u.predation_ratio > 0.0 {
                pass.set_pipeline(settle);
                pass.dispatch_workgroups(slots, 1, 1);
            }
            if feeding {
                pass.set_pipeline(apply);
                pass.dispatch_workgroups(slots, 1, 1);
            }
            if let Some((gpu, material_pipes)) = materials {
                gpu.encode_exchange(&mut pass, material_pipes, &self.config);
            }
            // After the meals, so that nobody is pulled by a cell that was just eaten.
            if adhesion {
                pass.set_bind_group(0, &groups.contact, &[]);
                pass.set_pipeline(&pipes.contact);
                pass.dispatch_workgroups(slots, 1, 1);
            }
        }

        // The raw and blurred item textures use storage and sampled views of the same texture.
        // Put their write and read in separate passes so WebGPU can transition the texture.
        drop(pass);
        if let Some((gpu, material_pipes)) = materials {
            let medium_side = u.grid_size.div_ceil(16);
            let mut scatter_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("material item-field scatter"),
                timestamp_writes: None,
            });
            gpu.encode_item_field_scatter(&mut scatter_pass, material_pipes, &self.config);
            drop(scatter_pass);

            let mut blur_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("material item-field blur"),
                timestamp_writes: None,
            });
            blur_pass.set_bind_group(0, &groups.field_01, &[]);
            gpu.bind_item_field_blur_group(&mut blur_pass);
            blur_pass.set_pipeline(
                pipes
                    .step_items
                    .as_ref()
                    .expect("materials item-field pipeline"),
            );
            blur_pass.dispatch_workgroups(medium_side, medium_side, 1);
            drop(blur_pass);
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sim tick continuation"),
            timestamp_writes: None,
        });
        if let Some((gpu, _)) = materials {
            pass.set_bind_group(1, &gpu.group, &[]);
        }

        // 2: Cells scatter exact demand, density & momentum into fixed-point accumulators.
        pass.set_pipeline(&pipes.demand);
        pass.set_bind_group(0, &groups.demand, &[]);
        pass.dispatch_workgroups(u.max_cells.div_ceil(DEMAND_WORKGROUP), 1, 1);

        // 2.5: Inject zero-lag instantaneous D_fine & smoothed D_med + finish M3..M5 blur ([0] -> [1]).
        pass.set_bind_group(0, &groups.prepare_01, &[]);
        for (pipeline, n) in [&pipes.prepare_fine, &pipes.prepare_med]
            .into_iter()
            .zip(&grids[..2])
        {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(*n, *n, 1);
        }

        // 3: Sense [1], quorum-metabolise, think, move, emit, flag deaths & divisions.
        pass.set_pipeline(&pipes.sense);
        let shard_slots = [u.weights_half_slots, u.max_cells - u.weights_half_slots];
        for (group, slots) in groups.sense.iter().zip(shard_slots) {
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(slots.div_ceil(SENSE_WORKGROUP), 1, 1);
        }
        if let Some((gpu, material_pipes)) = materials {
            gpu.encode_deaths(&mut pass, material_pipes, &self.config);
        }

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
            let index = u64::from(word) * u64::from(self.config.max_cells) + u64::from(slot_id);
            self.read_buffer(&self.gpu.hidden_ext, index * 4, 4, |bytes| {
                hidden.extend(unpack2x16snorm(bytemuck::pod_read_unaligned(bytes)));
            });
        }
        let [ax, ay] = unpack2x16snorm(cell.traits_packed[0]);
        let [az, raw_mu] = unpack2x16snorm(cell.traits_packed[1]);
        let target_density = 0.15 + 0.85 * (0.5 * raw_mu + 0.5);
        Some(CellInspectInfo {
            slot_id,
            cell,
            hidden,
            affinity: [ax, ay, az],
            target_density,
            alive: cell.flags_color & ALIVE_BIT != 0,
            materials: self.inspect_materials(slot_id),
        })
    }

    /// BLAKE3 over the complete state (see [`EngineState`]) for bit-exact replay checks.
    pub fn compute_state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.tick.to_le_bytes());
        let stats = self.read_stats();
        hasher.update(stats.checkpoint_bytes(self.config.food_particles));
        for buffer in [&self.gpu.cells, &self.gpu.weights_lo, &self.gpu.weights_hi]
            .into_iter()
            .chain(self.hidden_ext())
        {
            self.read_buffer(buffer, 0, buffer.size(), |bytes| {
                hasher.update(bytes);
            });
        }
        for grid in self.gpu.grids[0].all() {
            self.read_grid(grid, |row| {
                hasher.update(row);
            });
        }
        for buffer in [&self.gpu.cell_ids, &self.gpu.adhesion] {
            self.read_buffer(buffer, 0, buffer.size(), |bytes| {
                hasher.update(bytes);
            });
        }
        if self.config.food_particles {
            let food = &self.gpu.food;
            self.read_buffer(food, 0, food.size(), |bytes| {
                hasher.update(bytes);
            });
        }
        if let Some(gpu) = &self.gpu.materials {
            let [cell_items, ground, outputs, stats] = gpu.state_buffers();
            for buffer in [cell_items, ground, outputs] {
                self.read_buffer(buffer, 0, buffer.size(), |bytes| {
                    hasher.update(bytes);
                });
            }
            hasher.update(&materials::hashed_stats(&self.read_vec::<u8>(stats)));
            if let Some(tree) = &self.tree {
                hasher.update(&serde_json::to_vec(tree).expect("crafting tree serializes"));
            }
        }
        *hasher.finalize().as_bytes()
    }

    /// [`Self::compute_state_hash`] as it was before contact adhesion: the same state without the
    /// contact and adhesion weights and the adhesion values. While adhesion is off none of those can
    /// reach it, so worlds from before must still hash to what they always did.
    #[cfg(test)]
    pub(crate) fn core_state_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.tick.to_le_bytes());
        let stats = self.read_stats();
        hasher.update(stats.checkpoint_bytes(self.config.food_particles));
        let core = u64::from(self.shape.core_weight_words()) * 4;
        let lo = u64::from(lo_slots(&self.config));
        let hi = u64::from(self.config.max_cells) - lo;
        for (buffer, size) in [
            (&self.gpu.cells, self.gpu.cells.size()),
            (&self.gpu.weights_lo, lo * core),
            (&self.gpu.weights_hi, hi * core),
        ]
        .into_iter()
        .chain(self.hidden_ext().map(|buffer| (buffer, buffer.size())))
        {
            self.read_buffer(buffer, 0, size, |bytes| {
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
        if self.config.food_particles {
            let food = &self.gpu.food;
            self.read_buffer(food, 0, food.size(), |bytes| {
                hasher.update(bytes);
            });
        }
        *hasher.finalize().as_bytes()
    }

    fn clear_food(&self) {
        self.clear(&self.gpu.food);
    }

    fn clear(&self, buffer: &wgpu::Buffer) {
        let mut encoder = self.encoder("clear");
        encoder.clear_buffer(buffer, 0, None);
        self.queue.submit([encoder.finish()]);
    }

    /// The overflow activations, unless the network is small enough not to have any.
    fn hidden_ext(&self) -> Option<&wgpu::Buffer> {
        (self.shape.hidden_ext_words() > 0).then_some(&self.gpu.hidden_ext)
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
            shape: self.shape,
            tick: self.tick,
            stats: self.read_stats(),
            cells: self.read_vec(&self.gpu.cells),
            weights_lo: self.read_vec(&self.gpu.weights_lo),
            weights_hi: self.read_vec(&self.gpu.weights_hi),
            hidden_ext: self
                .hidden_ext()
                .map_or_else(Vec::new, |buffer| self.read_vec(buffer)),
            fine_a,
            fine_b,
            med,
            coarse,
            food: self.read_vec(&self.gpu.food),
            cell_ids: self.read_vec(&self.gpu.cell_ids),
            adhesion: self.read_vec(&self.gpu.adhesion),
            ..self.download_materials()
        }
    }

    /// The material part of [`EngineState`]; empty without materials.
    fn download_materials(&self) -> EngineState {
        let Some(gpu) = &self.gpu.materials else {
            return EngineState::default();
        };
        let [cell_items, ground, outputs, stats] = gpu.state_buffers();
        let bytes: Vec<u8> = self.read_vec(stats);
        let size = std::mem::size_of::<MaterialStats>();
        EngineState {
            cell_items: self.read_vec(cell_items),
            items: self.read_vec(ground),
            material_outputs: self.read_vec(outputs),
            material_stats: bytemuck::pod_read_unaligned(&bytes[..size]),
            material_counters: bytes[size..]
                .chunks_exact(std::mem::size_of::<MaterialCounter>())
                .map(bytemuck::pod_read_unaligned)
                .collect(),
            ..EngineState::default()
        }
    }

    /// Replaces the complete simulation state (checkpoint restore). `state` must come from an
    /// engine with the same `grid_size`, `max_cells` and network shape; nothing is written
    /// otherwise.
    pub fn upload_state(&mut self, state: &EngineState) -> Result<()> {
        let slots = self.config.max_cells as usize;
        let lo = self.weights_half_slots() as usize;
        ensure!(
            state.shape == self.shape,
            "state has {}, engine has {}",
            state.shape,
            self.shape
        );
        let words = self.shape.weight_words() as usize;
        let ext = self.shape.hidden_ext_words() as usize;
        let [fine_a, fine_b, med, coarse] = self.gpu.grids[0].all();
        for (name, got, want) in [
            ("cells", state.cells.len(), slots),
            ("weights_lo", state.weights_lo.len(), lo * words),
            ("weights_hi", state.weights_hi.len(), (slots - lo) * words),
            ("hidden_ext", state.hidden_ext.len(), slots * ext),
            ("fine_a", state.fine_a.len(), fine_a.texel_count()),
            ("fine_b", state.fine_b.len(), fine_b.texel_count()),
            ("med", state.med.len(), med.texel_count()),
            ("coarse", state.coarse.len(), coarse.texel_count()),
            ("food", state.food.len(), fine_a.texel_count()),
            ("cell_ids", state.cell_ids.len(), slots),
            ("adhesion", state.adhesion.len(), slots),
        ] {
            ensure!(
                got == want,
                "state.{name} has {got} elements, engine expects {want}"
            );
        }
        // A state without the material part (say, from before materials) starts with empty
        // inventories and an empty ground.
        let materials = self.gpu.materials.is_some() && !state.cell_items.is_empty();
        for (name, got, want) in [
            (
                "cell_items",
                state.cell_items.len(),
                if materials { slots } else { 0 },
            ),
            (
                "items",
                state.items.len(),
                if materials { fine_a.texel_count() } else { 0 },
            ),
            (
                "material_outputs",
                state.material_outputs.len(),
                if materials { slots } else { 0 },
            ),
            (
                "material_counters",
                state.material_counters.len(),
                if materials {
                    crate::crafting::MAX_ITEMS as usize
                } else {
                    0
                },
            ),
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
        self.write_buffer(
            &self.gpu.hidden_ext,
            0,
            bytemuck::cast_slice(&state.hidden_ext),
        );
        self.write_grid(fine_a, &state.fine_a);
        self.write_grid(fine_b, &state.fine_b);
        self.write_grid(med, &state.med);
        self.write_grid(coarse, &state.coarse);
        self.write_buffer(&self.gpu.food, 0, bytemuck::cast_slice(&state.food));
        self.write_buffer(&self.gpu.cell_ids, 0, bytemuck::cast_slice(&state.cell_ids));
        self.write_buffer(&self.gpu.adhesion, 0, bytemuck::cast_slice(&state.adhesion));
        if let Some(gpu) = &self.gpu.materials {
            let [cell_items, ground, outputs, stats] = gpu.state_buffers();
            if materials {
                self.write_buffer(cell_items, 0, bytemuck::cast_slice(&state.cell_items));
                self.write_buffer(ground, 0, bytemuck::cast_slice(&state.items));
                self.write_buffer(outputs, 0, bytemuck::cast_slice(&state.material_outputs));
                let mut bytes = bytemuck::bytes_of(&state.material_stats).to_vec();
                bytes.extend_from_slice(bytemuck::cast_slice(&state.material_counters));
                self.write_buffer(stats, 0, &bytes);
            } else {
                self.initialize_materials();
            }
        }
        self.flush();
        self.rewind = Default::default();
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
    fn initialize(&mut self) {
        self.tree = self
            .config
            .materials
            .enabled
            .then(|| CraftingTree::for_world(&self.config));
        self.initialize_population();
        self.initialize_materials();
        self.flush();
    }

    /// Empty inventories and ground, fresh counters and material uniforms.
    fn initialize_materials(&self) {
        let Some(gpu) = &self.gpu.materials else {
            return;
        };
        let [cell_items, ground, outputs, stats] = gpu.state_buffers();
        let slots = vec![materials::EMPTY_SLOTS; self.config.max_cells as usize];
        self.write_buffer(cell_items, 0, bytemuck::cast_slice(&slots));
        self.clear(ground);
        self.clear(outputs);
        let (initial, counters) = materials::initial_stats();
        let mut bytes = bytemuck::bytes_of(&initial).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(&counters));
        self.write_buffer(stats, 0, &bytes);
        self.write_material_uniforms();
    }

    fn initialize_population(&self) {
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
        self.write_buffer(
            &self.gpu.hidden_ext,
            0,
            bytemuck::cast_slice(&initial_hidden_ext(cfg, self.shape)),
        );
        self.clear_food();
        self.clear(&self.gpu.adhesion);
        let ids: Vec<u32> = (0..cfg.max_cells)
            .map(|slot| fresh_cell_id(0, slot))
            .collect();
        self.write_buffer(&self.gpu.cell_ids, 0, bytemuck::cast_slice(&ids));
        let weight_words = self.shape.weight_words();
        let lo = lo_slots(cfg);
        for (buffer, slots) in [
            (&self.gpu.weights_lo, 0..lo),
            (&self.gpu.weights_hi, lo..cfg.max_cells),
        ] {
            let row_bytes = u64::from(slots.end - slots.start) * 4;
            // Whole SoA rows per batch, generated in parallel (each word is a pure hash).
            let batch = (STAGING_CHUNK / row_bytes).clamp(1, u64::from(weight_words)) as u32;
            let mut word = 0;
            while word < weight_words {
                let words = word..(word + batch).min(weight_words);
                let rows = initial_weight_rows(cfg, self.shape, words.clone(), slots.clone());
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
            oasis_power_eff: if cfg.replace_energy {
                0.0
            } else {
                cfg.oasis_power
            },
            ambient_energy_eff: if cfg.replace_energy {
                0.0
            } else {
                cfg.ambient_energy
            },
            ..SimStats::zeroed()
        };
        self.queue
            .write_buffer(&self.gpu.stats, 0, bytemuck::bytes_of(&stats));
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
        self.pipelines = Pipelines::build(
            &self.device,
            &self.layouts,
            &specialized,
            self.shape.materials_io(),
        )?;
        self.sources = sources;
        self.rewind = Default::default();
        self.shader_hash = hash;
        tracing::info!(hash = %self.shader_hash, "compute shaders reloaded");
        Ok(())
    }
}

// ================================================================================================
// Deterministic initial state (CPU, pure functions of the config)
// ================================================================================================

/// Hash streams used while initializing; weight rows use `weight_stream(word)`, which never
/// reaches these.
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
            // Raw trait in [-0.5, +0.7] maps to physical preferred density mu in [0.36, 0.87].
            pack2x16snorm(signed(traits[2]), -0.5 + 1.2 * traits[3]),
        ];
        for (pair, packed) in (0u32..).zip(&mut cell.hidden_packed) {
            *packed = initial_hidden_pair(cfg, slot, pair);
        }
        cell.lineage_id = lineage_id(founder);
        let hue = cell.lineage_id as f32 / 4_294_967_296.0;
        let [r, g, b] = hsv_to_rgb(hue, 0.85, 0.8);
        cell.flags_color = pack_flags_color(r, g, b, true);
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

/// One packed weight word of founder genome `founder`, whose core network has `core_words`; the
/// division readout is the last of those. The enzyme word of worlds with materials holds genes.
fn initial_weight_word(
    cfg: &SimConfig,
    core_words: u32,
    enzyme_word: Option<u32>,
    founder: u32,
    word: u32,
) -> u32 {
    if enzyme_word == Some(word) {
        return materials::founder_enzymes(cfg, founder);
    }
    let mut w = init_rand(cfg, founder, rnn::weight_stream(word))
        .map(|r| triangular(r) * cfg.init_weight_std);
    if word == core_words - 1 {
        w[3] += INIT_DIVIDE_BIAS;
    }
    pack4xi8(w.map(|v| (v * 127.0).round().clamp(-127.0, 127.0) as i8))
}

/// SoA rows `words` for `slots`; slots without an initial cell are zero.
fn initial_weight_rows(
    cfg: &SimConfig,
    shape: RnnShape,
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
    let (core, enzymes) = (shape.core_weight_words(), shape.enzyme_word());
    std::thread::scope(|scope| {
        for (chunk, first) in rows
            .chunks_mut(rows_per_thread * row_len)
            .zip(words.clone().step_by(rows_per_thread))
        {
            let live = live.clone();
            scope.spawn(move || {
                for (row, word) in chunk.chunks_mut(row_len).zip(first..) {
                    for (out, slot) in row.iter_mut().zip(live.clone()) {
                        *out = initial_weight_word(cfg, core, enzymes, founder_of(cfg, slot), word);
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
    if cfg.replace_energy {
        return vec![[0.0; 4]; texels(n) as usize];
    }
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
        let contact = block(SHADERS[7].1, "CONTACT");
        assert!(contact.is_some());
        assert_eq!(contact, block(SHADERS[2].1, "CONTACT"));
        let materials = block(SHADERS[8].1, "MATBIND");
        assert!(materials.is_some());
        for (name, source) in SHADERS {
            if let Some(found) = block(source, "MATBIND") {
                assert_eq!(Some(found), materials, "{name}");
            }
        }
    }

    #[test]
    fn wgsl_struct_layouts_match_rust() {
        let variants = [
            RnnShape::default(),
            RnnShape::default().with_materials(true),
        ];
        for ((name, source), shape) in SHADERS.iter().flat_map(|s| variants.map(|v| (s, v))) {
            let source = rnn::specialize(name, source, shape).unwrap();
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{name} {shape}: {}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} {shape}: {e:?}"));
            for (_, ty) in module.types.iter() {
                let naga::TypeInner::Struct { span, .. } = ty.inner else {
                    continue;
                };
                let expected = match ty.name.as_deref() {
                    Some("SimUniforms") => UNIFORM_SIZE,
                    Some("Cell") => CELL_SIZE,
                    Some("Contact") => CONTACT_SIZE,
                    Some("Meal" | "Link") => 20,
                    Some("Stats" | "StatsRO" | "StatsAtomic") => STATS_SIZE,
                    Some("MatUniforms") => {
                        std::mem::size_of::<materials::MaterialUniforms>() as u64
                    }
                    Some("Recipe") => std::mem::size_of::<crate::crafting::Recipe>() as u64,
                    Some("MatCounter") => std::mem::size_of::<MaterialCounter>() as u64,
                    Some("MatStats") => {
                        (std::mem::size_of::<MaterialStats>()
                            + 64 * std::mem::size_of::<MaterialCounter>())
                            as u64
                    }
                    _ => continue,
                };
                assert_eq!(u64::from(span), expected, "{name} {shape}: {:?}", ty.name);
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
    fn adhesion_replay_is_bit_exact() {
        let cfg = SimConfig {
            adhesion: true,
            ..small()
        };
        for gpu in gpus() {
            let mut a = engine(&gpu, &cfg);
            a.step(40);
            let reference = a.compute_state_hash();
            assert_eq!(a.read_stats().non_finite_count, 0);
            assert!(a.download_state().adhesion.iter().any(|&v| v != 0));

            let mut plain = engine(&gpu, &small());
            plain.step(40);
            assert_ne!(plain.core_state_hash(), a.core_state_hash());

            // The contacts of a tick are scratch: nothing of them may be needed to continue.
            let mut b = engine(&gpu, &cfg);
            b.step(20);
            let halfway = b.download_state();
            let mut c = engine(&gpu, &small());
            c.step(3);
            c.upload_state(&halfway).unwrap();
            c.update_config(cfg.clone());
            c.step(20);
            assert_eq!(c.compute_state_hash(), reference, "{}", gpu.info.name);
        }
    }

    /// Pairs of cells that do nothing by themselves, each pair far from the others, `gap` cell
    /// diameters apart and showing the given first adhesion value. Returns the gaps after `ticks`
    /// and how far the middle of each pair has moved.
    fn pair_gaps(gpu: &GpuContext, pairs: &[(f32, [f32; 2])], ticks: u32) -> Vec<(f32, f32)> {
        let cfg = SimConfig {
            adhesion: true,
            adhesion_base: 0.5,
            cost_basal: 0.0,
            cost_age_factor: 0.0,
            cost_adhesion: 0.0,
            thermostat_gamma: 0.0,
            ..small()
        };
        let mut sim = engine(gpu, &cfg);
        let shape = sim.rnn_shape();
        let mut state = sim.download_state();
        let slots = state.cells.len();
        let lo = slots.div_ceil(2);
        state.cells.fill(Cell::default());
        state.weights_lo.fill(0);
        state.weights_hi.fill(0);
        state.hidden_ext.fill(0);
        state.adhesion.fill(0);
        let dc = cfg.cell_diameter_texels;
        let middle = |pair: usize| [20.0 + 12.0 * pair as f32, 30.25];
        for (pair, &(gap, shown)) in pairs.iter().enumerate() {
            for side in 0..2 {
                let slot = pair * 2 + side;
                let x = middle(pair)[0] + (side as f32 - 0.5) * gap * dc;
                state.cells[slot] = Cell {
                    pos: [x, middle(pair)[1]],
                    polarity: [1.0, 0.0],
                    energy: 1.0,
                    flags_color: pack_flags_color(0.5, 0.5, 0.5, true),
                    traits_packed: [pack2x16snorm(0.0, 0.0), pack2x16snorm(1.0, 0.0)],
                    ..Cell::default()
                };
                // The readout is tanh(4 w / 127).
                let value = shown[side];
                let weight = (value.atanh() / 4.0 * 127.0).round() as i8;
                let word = shape.weight_words() as usize - 1;
                state.weights_lo[word * lo + slot] = pack4xi8([weight, 0, 0, 0]);
                state.adhesion[slot] = pack4xi8([(value * 127.0).round() as i8, 0, 0, 0]);
            }
        }
        state.stats.live_count = 2 * pairs.len() as u32;
        state.stats.free_count = (slots - 2 * pairs.len()) as u32;
        sim.upload_state(&state).unwrap();
        sim.step(ticks);
        let state = sim.download_state();
        assert_eq!(sim.read_stats().live_count, 2 * pairs.len() as u32);
        (0..pairs.len())
            .map(|pair| {
                let (a, b) = (state.cells[pair * 2].pos, state.cells[pair * 2 + 1].pos);
                let gap = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt() / dc;
                let drift = (0.5 * (a[0] + b[0]) - middle(pair)[0])
                    .abs()
                    .max((0.5 * (a[1] + b[1]) - middle(pair)[1]).abs());
                (gap, drift / dc)
            })
            .collect()
    }

    #[test]
    fn touching_cells_bond_and_keep_their_distance() {
        let alike = [0.0, 0.0];
        let unlike = [0.9, -0.9]; // affinity 0.5 - 0.81
        let pairs = [
            (1.25, alike),  // within reach: pulled together
            (0.55, alike),  // overlapping: pushed apart
            (1.80, alike),  // out of reach: left alone
            (1.20, unlike), // within reach, repelling
        ];
        for gpu in gpus() {
            let name = &gpu.info.name;
            let early = pair_gaps(&gpu, &pairs, 2);
            assert!(
                early[0].0 < 1.25 && early[1].0 > 0.55 && early[3].0 > 1.20,
                "{name} {early:?}"
            );
            let gaps = pair_gaps(&gpu, &pairs, 150);
            assert!((gaps[0].0 - 1.0).abs() < 0.03, "{name} {gaps:?}");
            assert!((gaps[1].0 - 1.0).abs() < 0.03, "{name} {gaps:?}");
            assert!((gaps[2].0 - 1.8).abs() < 1e-3, "{name} {gaps:?}");
            assert!(gaps[3].0 > 1.45, "{name} {gaps:?}");
            // What one cell does to the other, the other does to it.
            for (_, drift) in &gaps {
                assert!(*drift < 1e-3, "{name} {gaps:?}");
            }
        }
    }

    /// State hashes of the 8-neuron engine after 150 ticks of `small()` and 60 ticks of the clonal
    /// preset, so that unintended changes to the dynamics do not go unnoticed. Floating-point results are only comparable on the same GPU and driver,
    /// so other machines skip this; after a driver update, regenerate them from a known-good commit.
    ///
    /// The references predate contact adhesion and hash the state as it was then
    /// ([`SimEngine::core_state_hash`]): with adhesion off, worlds run exactly as they did.
    #[test]
    fn default_network_reproduces_the_reference_worlds() {
        for gpu in gpus() {
            let run = |cfg: SimConfig, ticks| {
                let mut sim = engine(&gpu, &cfg);
                sim.step(ticks);
                blake3::Hash::from_bytes(sim.core_state_hash())
                    .to_hex()
                    .to_string()
            };
            let got = [
                run(small(), 150),
                run(SimConfig::clonal_butterfly_512(), 60),
            ];
            let expected = if gpu.info.driver_info == "580.178.04" {
                [
                    "2d092c4d01bf0bce441ee196e71929faafc2673257557fe7aad9a9bff20cd345",
                    "04510f5dcfdcd95b91ac009a7bd16b65759bcf5f937068c6ff929f42ab494373",
                ]
            } else if gpu.info.name.contains("RAPHAEL")
                && gpu.info.driver_info.starts_with("Mesa 26.1.6")
            {
                [
                    "5f3e46b375201fa6590fa36c770daf5b518812d855c7df9d79c5234c687bbce0",
                    "b69fabcfb682150c9a7d823cb790bffd1afc79abb61d0619bde4a1148f4dfb26",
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
    fn larger_networks() -> [SimConfig; 2] {
        [(64, 64), (40, 16)].map(|(rnn_hidden, rnn_fan_in)| SimConfig {
            rnn_hidden,
            rnn_fan_in,
            ..small()
        })
    }

    /// Runs one tick on hand-made genomes without input weights, so that the next hidden state and
    /// the division readout follow from the uploaded state alone, and recomputes both on the CPU.
    #[test]
    fn networks_match_a_cpu_reference() {
        let decode = |word: u32| word.to_le_bytes().map(|b| f32::from(b as i8) / 127.0 * 4.0);
        for gpu in gpus() {
            for cfg in larger_networks().into_iter().chain([small()]) {
                let cfg = SimConfig {
                    divide_threshold: 0.01,
                    ..cfg
                };
                let shape = cfg.rnn_shape().unwrap();
                let mut sim = engine(&gpu, &cfg);
                let mut state = sim.download_state();
                let lo = sim.weights_half_slots() as usize;
                let hi = cfg.max_cells as usize - lo;
                let inputs = (shape.hidden() * 6) as usize;
                state.weights_lo[..inputs * lo].fill(0);
                state.weights_hi[..inputs * hi].fill(0);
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
                let at = shape.offsets();
                let (n, k) = (shape.hidden() as usize, shape.fan_in() as usize);
                let (gain_rec, gain_out) = ((8.0 / k as f32).sqrt(), (8.0 / n as f32).sqrt());
                let mut dividing = 0;
                for slot in (0..cfg.initial_pop as usize).chain([lo - 1, lo]) {
                    if state.cells[slot].flags_color & ALIVE_BIT == 0 {
                        continue;
                    }
                    let weights = |row: u32, count: usize| -> Vec<f32> {
                        (row as usize..row as usize + count / 4)
                            .flat_map(|w| {
                                decode(if slot < lo {
                                    state.weights_lo[w * lo + slot]
                                } else {
                                    state.weights_hi[w * hi + slot - lo]
                                })
                            })
                            .collect()
                    };
                    let (w_rec, b_h) = (weights(at.w_rec, n * k), weights(at.b_h, n));
                    let (b_leak, w_out) = (weights(at.b_leak, n), weights(at.w_out, 16 * n));
                    let before = hidden(&state, slot);
                    let next: Vec<f32> = (0..n)
                        .map(|i| {
                            let heard = shape
                                .sources(i as u32 / 4)
                                .into_iter()
                                .flat_map(|g| before[g as usize * 4..][..4].to_vec());
                            let drive: f32 =
                                heard.zip(&w_rec[i * k..]).map(|(h, w)| h * w).sum::<f32>();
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
                    let readout: f32 = next.iter().zip(&w_out[15 * n..]).map(|(h, w)| h * w).sum();
                    let bias = weights(at.b_out, 16)[15];
                    dividing += u32::from(bias + readout * gain_out > 0.0);
                }
                let requests = after.stats.birth_requests;
                assert!(
                    dividing > 1000 && dividing.abs_diff(requests) <= 3,
                    "{shape}: {dividing} cells should divide, {requests} did"
                );
            }
        }
    }

    #[test]
    fn network_size_changes_only_through_reset() {
        for gpu in gpus() {
            let [dense, sparse] = larger_networks();
            let mut sim = engine(&gpu, &small());
            let (hash, initial) = (sim.shader_hash(), sim.compute_state_hash());
            sim.step(5);
            sim.update_config(dense.clone());
            assert_eq!(sim.rnn_shape(), RnnShape::default());
            assert_eq!(sim.config().rnn_hidden, 8);

            for cfg in [dense, sparse] {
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

    /// Id, cell and remaining per-cell words of everything alive, in an order that does not depend
    /// on the slots. Ids are random, so a few are shared by chance.
    fn inhabitants(state: &EngineState) -> Vec<(u32, Cell, Vec<u32>)> {
        let (slots, lo) = (state.cells.len(), state.cells.len().div_ceil(2));
        let mut all: Vec<_> = (0..slots)
            .filter(|&slot| state.cells[slot].flags_color & ALIVE_BIT != 0)
            .map(|slot| {
                let (shard, column, row) = if slot < lo {
                    (&state.weights_lo, slot, lo)
                } else {
                    (&state.weights_hi, slot - lo, slots - lo)
                };
                let ext = state.hidden_ext[slot.min(state.hidden_ext.len())..].iter();
                let words = shard[column..]
                    .iter()
                    .step_by(row)
                    .chain(ext.step_by(slots));
                (
                    state.cell_ids[slot],
                    state.cells[slot],
                    words.copied().collect(),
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
                    mutations_per_genome: 1.0,
                    ..small()
                };
                let mut a = engine(&gpu, &cfg);
                a.step(20);
                let state = a.download_state();

                // The same world with every cell moved to the mirrored slot.
                let mut mirrored = state.clone();
                let (slots, lo) = (state.cells.len(), state.cells.len().div_ceil(2));
                mirrored.cells.reverse();
                mirrored.cell_ids.reverse();
                mirrored
                    .hidden_ext
                    .chunks_exact_mut(slots)
                    .for_each(<[u32]>::reverse);
                for word in 0..a.rnn_shape().weight_words() as usize {
                    let (los, his) = (
                        word * lo..(word + 1) * lo,
                        word * (slots - lo)..(word + 1) * (slots - lo),
                    );
                    let row = [
                        &state.weights_lo[los.clone()],
                        &state.weights_hi[his.clone()],
                    ]
                    .concat();
                    let row: Vec<u32> = row.into_iter().rev().collect();
                    mirrored.weights_lo[los].copy_from_slice(&row[..lo]);
                    mirrored.weights_hi[his].copy_from_slice(&row[lo..]);
                }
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
            let mut control = engine(&gpu, &SimConfig::clonal_butterfly_512());
            control.step(400);
            let before = control.read_stats();
            control.freeze_supply();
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
            changed.cells[victim].energy = -1.0;
            let mut fork = engine(&gpu, control.config());
            fork.upload_state(&changed).unwrap();

            let control_shape = control.rnn_shape();
            let mut births = 0;
            for _ in 0..20 {
                control.step(1);
                fork.step(1);
                let stats = [control.read_stats(), fork.read_stats()];
                births += stats[0].births_accepted;
                for s in stats {
                    assert_eq!(s.births_refused(), 0);
                    assert_eq!(s.oasis_power_eff, before.oasis_power_eff);
                    assert_eq!(s.ambient_energy_eff, before.ambient_energy_eff);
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
            for (id, cell, words) in far {
                // Wide, faint fields do arrive, so positions may differ in their last digits; the
                // genome (the first words) of every cell born since has to match exactly.
                let genome = control_shape.weight_words() as usize;
                let same = forked.get(id).is_some_and(|candidates| {
                    candidates.iter().any(|(other, other_words)| {
                        let [dx, dy] = [0, 1].map(|axis| (cell.pos[axis] - other.pos[axis]).abs());
                        dx < 0.01 && dy < 0.01 && words[..genome] == other_words[..genome]
                    })
                });
                assert!(same, "{id} at {:?} on {}", cell.pos, gpu.info.name);
            }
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
        let networks = larger_networks().into_iter().chain([small()]);
        let configs: Vec<_> = networks
            .map(|cfg| SimConfig {
                mutations_per_genome: 1.0,
                lineage_drift_prob: 0.0,
                // Enough energy for daughters whatever the random networks do.
                divide_threshold: 1.5,
                ..cfg
            })
            .collect();
        for (gpu, cfg) in gpus()
            .iter()
            .flat_map(|gpu| configs.iter().map(move |cfg| (gpu, cfg)))
        {
            let mut sim = engine(gpu, cfg);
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
                changed += (0..cfg.rnn_shape().unwrap().weight_words() as usize)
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
                ..SimConfig::search_default()
            };
            let mut sim = engine(&gpu, &hot);
            sim.step(300);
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
    fn feeding_oasis_schedule_is_seeded_and_staggered() {
        use crate::config::FoodSpawn;
        let mut cfg = SimConfig {
            food_particles: true,
            food_spawn: FoodSpawn::Fixed,
            food_oasis_count: 2,
            food_oasis_lifetime: 100,
            food_oasis_speed: 0.25,
            ..small()
        };
        let spots = |cfg: &SimConfig, tick| SimUniforms::from_config(cfg, tick).food_oases;
        let start = spots(&cfg, 0);
        assert_eq!(start, spots(&cfg, 1000));
        cfg.food_spawn = FoodSpawn::Moving;
        assert_eq!(start, spots(&cfg, 0));
        let moved = spots(&cfg, 20);
        for i in 0..2 {
            let delta = |j: usize| {
                let d = (moved[i][j] - start[i][j]).abs();
                d.min(cfg.grid_size as f32 - d)
            };
            assert!((delta(0).hypot(delta(1)) - 5.0).abs() < 0.001);
        }
        cfg.food_spawn = FoodSpawn::Relocating;
        let fading = spots(&cfg, 49);
        assert_eq!(fading[0], start[0]);
        assert!(fading[1][3] < start[1][3] * 0.01);
        let fresh = spots(&cfg, 50);
        assert_eq!(fresh[0], start[0]);
        assert_ne!(&fresh[1][..2], &start[1][..2]);
        assert_eq!(fresh[1][3], start[1][3]);
        assert_eq!(fresh, spots(&cfg, 50));
    }

    #[test]
    fn feeding_background_is_independent_of_oasis_strength_and_ignored_in_uniform_mode() {
        use crate::config::FoodSpawn;
        for gpu in gpus() {
            let cfg = SimConfig {
                initial_pop: 0,
                food_particles: true,
                food_spawn_rate: 0.002,
                food_background_rate: 0.0,
                ..small()
            };
            let mut sim = engine(&gpu, &cfg);
            sim.step(1);
            let reference = sim.download_state().food;
            assert!(reference.iter().any(|&word| word != 0));
            for mode in [
                FoodSpawn::Uniform,
                FoodSpawn::Fixed,
                FoodSpawn::Moving,
                FoodSpawn::Relocating,
            ] {
                sim.reset(SimConfig {
                    food_spawn: mode,
                    food_spawn_rate: if mode == FoodSpawn::Uniform {
                        cfg.food_spawn_rate
                    } else {
                        0.0
                    },
                    food_background_rate: cfg.food_spawn_rate,
                    ..cfg.clone()
                })
                .unwrap();
                sim.step(1);
                assert_eq!(sim.download_state().food, reference, "{mode:?}");
            }
        }
    }

    #[test]
    fn feeding_oases_spawn_only_inside_wrapped_discs() {
        use crate::config::FoodSpawn;
        for gpu in gpus() {
            let cfg = SimConfig {
                initial_pop: 0,
                food_particles: true,
                food_spawn: FoodSpawn::Fixed,
                food_oasis_count: 1,
                food_oasis_radius: 15.0,
                food_background_rate: 0.0,
                food_spawn_rate: 0.01,
                ..small()
            };
            let g = cfg.grid_size as f32;
            let mut sim = engine(&gpu, &cfg);
            for mode in [FoodSpawn::Fixed, FoodSpawn::Moving, FoodSpawn::Relocating] {
                let config = SimConfig {
                    food_spawn: mode,
                    ..cfg.clone()
                };
                sim.reset(config.clone()).unwrap();
                sim.set_tick(1200);
                let [x, y, inv_r2, _] = SimUniforms::from_config(&config, 1200).food_oases[0];
                sim.step(1);
                let mut count = 0;
                for (i, &word) in sim.download_state().food.iter().enumerate() {
                    if word == 0 {
                        continue;
                    }
                    count += 1;
                    let delta = |bin: usize, offset: i8, centre: f32| {
                        let d = bin as f32 + 0.5 + offset as f32 / 256.0 - centre;
                        d - g * (d / g).round()
                    };
                    let dx = delta(i % g as usize, (word >> 16) as i8, x);
                    let dy = delta(i / g as usize, (word >> 24) as i8, y);
                    assert!(dx.hypot(dy) <= inv_r2.sqrt().recip() + 0.01);
                }
                assert!(count > 50, "{mode:?} produced only {count} pellets");
            }
        }
    }

    #[test]
    fn feeding_replaces_existing_nutrients_and_recycling() {
        for gpu in gpus() {
            let cfg = SimConfig {
                food_particles: true,
                food_spawn_rate: 0.0,
                num_oases: 4,
                initial_pop: 2,
                cost_basal: 0.01,
                cost_move: 0.0,
                cost_emit: 0.0,
                affinity_bias: -1.0,
                divide_threshold: 10.0,
                ..small()
            };
            let mut sim = engine(&gpu, &cfg);
            let mut state = sim.download_state();
            state.food[0] = 512;
            state.food[30] = 512;
            state.cells[0].pos = [0.5, 0.5];
            state.cells[0].energy = 1.0;
            state.cells[0].age = 0.0; // exactly 0.01 basal cost
            state.cells[1].energy = 0.001; // lysis on the first tick
            assert!(state.fine_a.iter().all(|v| v[0] > 0.0));
            sim.upload_state(&state).unwrap();
            let replace = SimConfig {
                replace_energy: true,
                ..cfg.clone()
            };
            sim.update_config(replace.clone());
            sim.step(1);
            let after = sim.download_state();
            assert!(after.fine_a.iter().all(|v| v[0] == 0.0));
            assert_eq!(after.stats.pellets_eaten, 1);
            assert_eq!(after.stats.deaths_this_tick, 1);
            assert_eq!(after.stats.ambient_energy_eff, 0.0);
            assert_eq!(after.stats.oasis_power_eff, 0.0);
            assert!((after.cells[0].energy - 1.49).abs() < 1e-5);
            sim.step(3);
            assert!(sim.download_state().fine_a.iter().all(|v| v[0] == 0.0));
            sim.update_config(cfg);
            sim.step(2);
            assert!(sim.download_state().fine_a.iter().all(|v| v[0] > 0.0));
            sim.reset(replace).unwrap();
            assert!(sim.download_state().fine_a.iter().all(|v| v[0] == 0.0));
        }
    }

    #[test]
    fn feeding_motion_wraps_and_resolves_competing_moves() {
        for gpu in gpus() {
            let cfg = SimConfig {
                initial_pop: 0,
                grid_size: 64,
                max_cells: 1024,
                target_pop: 1,
                food_particles: true,
                food_spawn_rate: 0.0,
                ..SimConfig::search_default()
            };
            let mut sim = engine(&gpu, &cfg);
            let mut state = sim.download_state();
            // The adjacent pellets straddle the world seam and should drift apart.
            state.food[0] = 512;
            state.food[63] = 512;
            // Pairs push their inner pellets towards the same empty slot (11).
            let pellet = |x: i8| 512u32 | ((x as u8 as u32) << 16);
            state.food[9] = pellet(127);
            state.food[10] = pellet(127);
            state.food[12] = pellet(-127);
            state.food[13] = pellet(-127);
            sim.upload_state(&state).unwrap();
            sim.step(1);
            let after = sim.download_state();
            let dx = |i: usize| (after.food[i] >> 16) as i8;
            assert!(dx(0) > 0 && dx(63) < 0);
            assert_ne!(after.food[11], 0);
            assert_eq!(after.food.iter().filter(|&&w| w != 0).count(), 6);
            assert_eq!(after.food.iter().map(|w| w & 1023).sum::<u32>(), 6 * 508);
            sim.step(127);
            assert!(sim.download_state().food.iter().all(|&w| w == 0));
        }
    }

    #[test]
    fn feeding_energy_is_fixed_at_spawn_and_debited_on_decay() {
        for gpu in gpus() {
            let cfg = SimConfig {
                grid_size: 64,
                max_cells: 1024,
                initial_pop: 1,
                target_pop: 1,
                food_particles: true,
                food_spawn_rate: 1.0,
                food_energy: 2.0,
                uptake_max: 0.0,
                cost_basal: 0.0,
                cost_move: 0.0,
                cost_emit: 0.0,
                divide_threshold: 10.0,
                ..SimConfig::search_default()
            };
            let mut sim = engine(&gpu, &cfg);
            sim.step(1);
            let mut state = sim.download_state();
            let spawned = state.food[0];
            assert_eq!((spawned >> 10) & 63, 20);
            state.food.fill(0);
            state.food[0] = spawned;
            state.cells[0].pos = [32.0, 32.0];
            sim.update_config(SimConfig {
                food_spawn_rate: 0.0,
                food_energy: 0.1,
                ..cfg
            });
            sim.upload_state(&state).unwrap();
            sim.step(64);
            let mut half = sim.download_state();
            half.cells[0].pos = [0.5, 0.5];
            half.cells[0].energy = 1.0;
            sim.upload_state(&half).unwrap();
            sim.step(1);
            let after = sim.download_state();
            assert_eq!(after.stats.pellets_eaten, 1);
            assert_eq!(after.cells[0].energy, 2.0);
        }
    }

    #[test]
    fn feeding_resolves_contacts_once_across_the_seam() {
        for gpu in gpus() {
            let cfg = SimConfig {
                initial_pop: 5,
                grid_size: 64,
                max_cells: 1024,
                target_pop: 5,
                predation: true,
                predation_efficiency: 0.5,
                food_particles: true,
                food_spawn_rate: 0.0,
                uptake_max: 0.0,
                cost_basal: 0.0,
                cost_emit: 0.0,
                cost_move: 0.0,
                divide_threshold: 10.0,
                ..SimConfig::search_default()
            };
            let mut sim = engine(&gpu, &cfg);
            let mut state = sim.download_state();
            // The strongest of two hunters gets both the pellet and the prey.
            // A smaller sibling is protected, and the prey cannot eat its own target.
            for (i, (x, e, family)) in [
                (0.25, 3.0, 1),
                (0.4, 2.5, 1),
                (63.55, 1.0, 2),
                (0.7, 0.5, 1),
                (62.7, 0.5, 3),
            ]
            .into_iter()
            .enumerate()
            {
                state.cells[i].pos = [x, 0.5];
                state.cells[i].energy = e;
                state.cells[i].lineage_id = family;
            }
            state.food[0] = 512;
            state.food[32] = 512;
            sim.upload_state(&state).unwrap();
            sim.step(1);
            let after = sim.download_state();
            assert_eq!(after.stats.pellets_eaten, 1);
            assert_eq!(after.stats.kills_this_tick, 1);
            assert_eq!(after.stats.deaths_this_tick, 1);
            assert_eq!(after.stats.live_count, 4);
            assert_eq!(after.food[0], 0);
            assert_eq!(after.food[32], 508);
            assert_eq!(after.cells[0].energy, 4.0);
            assert_eq!(after.cells[1].energy, 2.5);
            assert_eq!(after.cells[2].flags_color & ALIVE_BIT, 0);

            sim.update_config(SimConfig {
                predation: false,
                ..cfg.clone()
            });
            sim.upload_state(&state).unwrap();
            sim.step(1);
            let grazing = sim.download_state();
            assert_eq!(grazing.stats.kills_this_tick, 0);
            assert_eq!(grazing.cells[0].energy, 3.5);
            sim.update_config(SimConfig {
                food_particles: false,
                ..cfg
            });
            assert!(sim.download_state().food.iter().all(|&e| e == 0));
            sim.step(1);
            assert!(sim.read_stats().kills_this_tick > 0);
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn feeding_throughput() {
        for gpu in gpus().into_iter().take(1) {
            for (food_particles, predation) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let mut sim = engine(
                    &gpu,
                    &SimConfig {
                        food_particles,
                        predation,
                        ..SimConfig::clonal_butterfly_512()
                    },
                );
                sim.step(250);
                sim.read_stats();
                let start = std::time::Instant::now();
                sim.step(1000);
                let stats = sim.read_stats();
                let rate = 1000.0 / start.elapsed().as_secs_f32();
                assert_eq!(stats.non_finite_count, 0);
                let pellets = sim.download_state().food.iter().filter(|&&e| e > 0).count();
                println!(
                    "{} food={food_particles} predation={predation} {rate:.0} ticks/s live={} kills={} eaten={} pellets={pellets}",
                    gpu.info.name, stats.live_count, stats.kills_this_tick, stats.pellets_eaten
                );
            }
        }
    }

    /// First GPU only: `cargo test --release -p sim-core --lib adhesion_throughput -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn adhesion_throughput() {
        for gpu in gpus().into_iter().take(1) {
            for adhesion in [false, true] {
                let mut sim = engine(
                    &gpu,
                    &SimConfig {
                        adhesion,
                        ..SimConfig::clonal_butterfly_512()
                    },
                );
                sim.step(2000);
                sim.read_stats();
                let start = std::time::Instant::now();
                sim.step(1000);
                let stats = sim.read_stats();
                let rate = 1000.0 / start.elapsed().as_secs_f32();
                assert_eq!(stats.non_finite_count, 0);
                println!(
                    "{} adhesion={adhesion} {rate:.0} ticks/s live={}",
                    gpu.info.name, stats.live_count
                );
            }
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
