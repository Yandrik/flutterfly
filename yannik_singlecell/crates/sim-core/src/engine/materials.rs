//! GPU side of minerals, materials & crafting (materials_plan.md 3, contract in section 8).
//!
//! Everything here exists only in worlds with `materials.enabled`. Group 1 of every compute
//! pipeline then binds the material uniforms, the inventories, the ground items, the material
//! stats and a per-tick scratch buffer; the shaders' `MATERIALS` regions (see
//! `rnn::select_materials`) use them. Without materials neither the buffers nor the bindings nor
//! the passes exist.

use bytemuck::{Pod, Zeroable};

use super::{Grid, SimEngine, Slot, compile_shader, lo_slots, texels, with_error_scope};
use crate::config::SimConfig;
use crate::crafting::{
    CraftingTree, EMPTY_ITEM, MAX_ITEMS, MaterialCounter, MaterialSnapshot, MaterialStats, NEVER,
    Recipe, SLOT_AMOUNT_SCALE,
};
use crate::rnn::RnnShape;

/// Mineral veins the uniforms hold (15 minerals x 8 veins fit).
const MAX_DEPOSITS: usize = 128;
/// Scratch words per cell (`SCRATCH_WORDS` in the shaders) and per texel.
const SCRATCH_CELL_WORDS: u64 = 9;
const SCRATCH_TEXEL_WORDS: u64 = 2;
/// Smoothing of the bonus and supply EMAs of the offset, about 50 ticks.
const OFFSET_EMA_ALPHA: f32 = 0.02;
const STATS_SIZE: u64 = std::mem::size_of::<MaterialStats>() as u64;
const COUNTER_SIZE: u64 = std::mem::size_of::<MaterialCounter>() as u64;
/// Byte ranges of the words that are cleared every tick; the rest (`bonus_ema`, `supply_ema`,
/// `supply_factor`, `full_supply_ema`) carry over.
const PER_TICK: [std::ops::Range<u64>; 2] = [0..16, 28..136];
const WORKGROUP: u32 = 128;
/// `init_rand` stream of the founders' enzyme bits, four bits per stream.
pub(super) const STREAM_ENZYMES: u32 = 0x2010;

/// Uniforms of the material code (`MatUniforms` in the shaders' `MATBIND` block).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MaterialUniforms {
    pub num_items: u32,
    pub num_minerals: u32,
    /// 1: decisions come from the automatic policy; 0: read persistent RNN actions.
    pub auto_policy: u32,
    pub share_enabled: u32,
    /// `max_stack` at `SLOT_AMOUNT_SCALE`.
    pub max_stack: u32,
    pub num_deposits: u32,
    /// `freeze_supply` pins the supply factor.
    pub factor_frozen: u32,
    pub enzyme_word: u32,
    pub mineral_spawn_rate: f32,
    pub energy_per_unit: f32,
    pub a_max: f32,
    pub material_offset: f32,
    pub offset_floor: f32,
    pub enzyme_mutation_rate: f32,
    pub enzyme_cost: f32,
    pub ema_alpha: f32,
    pub recipes: [Recipe; MAX_ITEMS as usize],
    /// Centre xy (texels), 1 / radius², mineral id.
    pub deposits: [[f32; 4]; MAX_DEPOSITS],
}

const _: () = assert!(std::mem::size_of::<MaterialUniforms>() == 64 + 2048 + 2048);

impl MaterialUniforms {
    pub(crate) fn new(cfg: &SimConfig, tree: &CraftingTree, shape: RnnShape, frozen: bool) -> Self {
        let m = &cfg.materials;
        let mut recipes = [Recipe::default(); MAX_ITEMS as usize];
        for (slot, record) in recipes.iter_mut().zip(tree.gpu_records(m.craft_cost_base)) {
            *slot = record;
        }
        let mut deposits = [[0.0; 4]; MAX_DEPOSITS];
        let sites = tree.deposit_sites(m, cfg.grid_size);
        for (slot, site) in deposits.iter_mut().zip(&sites) {
            *slot = [
                site.center[0],
                site.center[1],
                site.radius.max(0.5).powi(2).recip(),
                site.mineral as f32,
            ];
        }
        Self {
            num_items: tree.items.len() as u32,
            num_minerals: tree.num_minerals(),
            auto_policy: u32::from(m.auto),
            share_enabled: u32::from(m.share_enabled),
            max_stack: m.max_stack * SLOT_AMOUNT_SCALE as u32,
            num_deposits: sites.len().min(MAX_DEPOSITS) as u32,
            factor_frozen: u32::from(frozen),
            enzyme_word: shape.enzyme_word().unwrap_or(0),
            mineral_spawn_rate: m.mineral_spawn_rate,
            energy_per_unit: m.energy_per_unit,
            a_max: m.a_max,
            material_offset: m.material_offset,
            offset_floor: m.offset_floor,
            enzyme_mutation_rate: m.enzyme_mutation_rate,
            enzyme_cost: m.enzyme_cost,
            ema_alpha: OFFSET_EMA_ALPHA,
            recipes,
            deposits,
        }
    }
}

/// Group 1 of every compute pipeline in a world with materials.
pub(super) fn group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_sparse_layout(
        device,
        "materials",
        &[
            (0, Slot::Uniform),
            (1, Slot::Rw),
            (2, Slot::Rw),
            (3, Slot::Rw),
            (4, Slot::Rw),
            (8, Slot::Tex),
            (9, Slot::Rw),
        ],
    )
}

pub(super) fn item_field_scatter_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_sparse_layout(
        device,
        "material item-field scatter",
        &[(0, Slot::Uniform), (2, Slot::Rw), (5, Slot::Out)],
    )
}

pub(super) fn item_field_blur_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    make_sparse_layout(
        device,
        "material item-field blur",
        &[(6, Slot::Tex), (7, Slot::Out)],
    )
}

/// Group 0 of the passes in materials.wgsl.
pub(super) fn passes_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    use Slot::{Ro, Uniform};
    make_layout(
        device,
        "material passes",
        &[Uniform, Ro, Ro, Ro, Ro, Ro, Ro],
    )
}

fn make_layout(device: &wgpu::Device, label: &str, slots: &[Slot]) -> wgpu::BindGroupLayout {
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
}

fn make_sparse_layout(
    device: &wgpu::Device,
    label: &str,
    slots: &[(u32, Slot)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = slots
        .iter()
        .map(|&(binding, slot)| wgpu::BindGroupLayoutEntry {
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
}

/// Entry points of materials.wgsl.
pub(super) struct MaterialPipelines {
    item_drift: wgpu::ComputePipeline,
    item_move: wgpu::ComputePipeline,
    intent: wgpu::ComputePipeline,
    offer: wgpu::ComputePipeline,
    settle_gift: wgpu::ComputePipeline,
    receive: wgpu::ComputePipeline,
    pick: wgpu::ComputePipeline,
    take: wgpu::ComputePipeline,
    drop_claim: wgpu::ComputePipeline,
    drop_apply: wgpu::ComputePipeline,
    death_claim: wgpu::ComputePipeline,
    death_apply: wgpu::ComputePipeline,
    census_clear: wgpu::ComputePipeline,
    census_cells: wgpu::ComputePipeline,
    census_ground: wgpu::ComputePipeline,
    item_field_scatter: wgpu::ComputePipeline,
    neighbour_sense: wgpu::ComputePipeline,
}

impl MaterialPipelines {
    pub(super) fn build(
        device: &wgpu::Device,
        passes: &wgpu::BindGroupLayout,
        group: &wgpu::BindGroupLayout,
        item_field_scatter_group: &wgpu::BindGroupLayout,
        source: &str,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        let module = with_error_scope(device, || compile_shader(device, "materials.wgsl", source))
            .context("materials.wgsl failed to compile")?;
        with_error_scope(device, || {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("material passes"),
                bind_group_layouts: &[passes, group],
                push_constant_ranges: &[],
            });
            let make = |entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            };
            Self {
                item_drift: make("item_drift"),
                item_move: make("item_move"),
                intent: make("intent"),
                offer: make("offer"),
                settle_gift: make("settle_gift"),
                receive: make("receive"),
                pick: make("pick"),
                take: make("take"),
                drop_claim: make("drop_claim"),
                drop_apply: make("drop_apply"),
                death_claim: make("death_claim"),
                death_apply: make("death_apply"),
                census_clear: make("census_clear"),
                census_cells: make("census_cells"),
                census_ground: make("census_ground"),
                item_field_scatter: {
                    let groups = [passes, item_field_scatter_group];
                    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("item_field_scatter"),
                        bind_group_layouts: &groups,
                        push_constant_ranges: &[],
                    });
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("item_field_scatter"),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some("item_field_scatter"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
                },
                neighbour_sense: make("neighbour_sense"),
            }
        })
        .context("material pipeline creation failed")
    }
}

/// Buffers and bind groups of a world with materials.
pub(super) struct MaterialGpu {
    pub(super) uniforms: wgpu::Buffer,
    /// `array<vec4<u32>, max_cells>`: four inventory slots per cell.
    pub(super) cell_items: wgpu::Buffer,
    /// `array<u32, G * G>`: the item on each texel.
    pub(super) ground: wgpu::Buffer,
    /// Persistent RNN output words, read by `intent` on the following tick.
    pub(super) outputs: wgpu::Buffer,
    /// `MaterialStats`, then `MaterialCounter` x 64.
    pub(super) stats: wgpu::Buffer,
    /// Cleared every tick: 9 words per cell, then 2 per texel.
    scratch: wgpu::Buffer,
    /// Raw and blurred medium-resolution ground item fields; rebuilt every tick.
    _item_field_raw: Grid,
    _item_field: Grid,
    /// Group 1 of every pipeline.
    pub(super) group: wgpu::BindGroup,
    /// Restricted resources for item-field scatter.
    item_field_scatter_group: wgpu::BindGroup,
    /// Restricted texture bindings for `step_items`, avoiding read/write aliases in its pass.
    item_field_blur_group: wgpu::BindGroup,
    /// Group 0 of the material passes.
    passes: wgpu::BindGroup,
}

impl MaterialGpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn allocate(
        device: &wgpu::Device,
        group_layout: &wgpu::BindGroupLayout,
        item_field_scatter_layout: &wgpu::BindGroupLayout,
        item_field_blur_layout: &wgpu::BindGroupLayout,
        passes_layout: &wgpu::BindGroupLayout,
        cfg: &SimConfig,
        sim_uniforms: &wgpu::Buffer,
        cells: &wgpu::Buffer,
        cell_ids: &wgpu::Buffer,
        heads: &wgpu::Buffer,
        links: &wgpu::Buffer,
        weights: [&wgpu::Buffer; 2],
    ) -> Self {
        use wgpu::BufferUsages as Usage;
        let slots = u64::from(cfg.max_cells);
        let buffer = |label: &str, size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let state = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
        let uniforms = buffer(
            "material uniforms",
            std::mem::size_of::<MaterialUniforms>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let cell_items = buffer("cell_items", slots * 16, state);
        let ground = buffer("ground items", texels(cfg.grid_size) * 4, state);
        let outputs = buffer("material outputs", slots * 4, state);
        let stats = buffer(
            "material stats",
            STATS_SIZE + u64::from(MAX_ITEMS) * COUNTER_SIZE,
            state,
        );
        let scratch = buffer(
            "material scratch",
            (slots * SCRATCH_CELL_WORDS + texels(cfg.grid_size) * SCRATCH_TEXEL_WORDS) * 4,
            Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        );
        let item_field_raw = Grid::new(device, "items_med raw", cfg.grid_size / 2);
        let item_field = Grid::new(device, "items_med", cfg.grid_size / 2);
        let bind = |label: &str, layout: &wgpu::BindGroupLayout, buffers: &[&wgpu::Buffer]| {
            let entries: Vec<_> = (0u32..)
                .zip(buffers)
                .map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("materials"),
            layout: group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cell_items.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ground.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: stats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scratch.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&item_field.view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: outputs.as_entire_binding(),
                },
            ],
        });
        let item_field_scatter_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material item-field scatter"),
            layout: item_field_scatter_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ground.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&item_field_raw.view),
                },
            ],
        });
        let item_field_blur_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material item-field blur"),
            layout: item_field_blur_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&item_field_raw.view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&item_field.view),
                },
            ],
        });
        let passes = bind(
            "material passes",
            passes_layout,
            &[
                sim_uniforms,
                cells,
                cell_ids,
                heads,
                links,
                weights[0],
                weights[1],
            ],
        );
        Self {
            uniforms,
            cell_items,
            ground,
            outputs,
            stats,
            scratch,
            _item_field_raw: item_field_raw,
            _item_field: item_field,
            group,
            item_field_scatter_group,
            item_field_blur_group,
            passes,
        }
    }

    /// Buffers that make up the material state (checkpoint, rewind, hash), in a fixed order.
    pub(super) fn state_buffers(&self) -> [&wgpu::Buffer; 4] {
        [&self.cell_items, &self.ground, &self.outputs, &self.stats]
    }

    /// Zeroes the per-tick words and the scratch; the EMAs, the supply factor and the counters
    /// carry over.
    pub(super) fn begin_tick(&self, encoder: &mut wgpu::CommandEncoder) {
        for range in PER_TICK {
            encoder.clear_buffer(&self.stats, range.start, Some(range.end - range.start));
        }
        encoder.clear_buffer(&self.scratch, 0, None);
    }

    /// After the meals: ground items move and spawn, then hand-over, pickup and drops.
    pub(super) fn encode_exchange(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipes: &MaterialPipelines,
        cfg: &SimConfig,
    ) {
        let cells = cfg.max_cells.div_ceil(WORKGROUP);
        let side = cfg.grid_size.div_ceil(8);
        pass.set_bind_group(0, &self.passes, &[]);
        for (pipeline, per_texel) in [
            (&pipes.item_drift, true),
            (&pipes.item_move, true),
            (&pipes.intent, false),
            (&pipes.neighbour_sense, false),
            (&pipes.offer, false),
            (&pipes.settle_gift, false),
            (&pipes.receive, false),
            (&pipes.pick, true),
            (&pipes.take, false),
            (&pipes.drop_claim, false),
            (&pipes.drop_apply, false),
        ] {
            pass.set_pipeline(pipeline);
            if per_texel {
                pass.dispatch_workgroups(side, side, 1);
            } else {
                pass.dispatch_workgroups(cells, 1, 1);
            }
        }
    }

    /// Builds the raw item field after exchange, in its own pass so the later blur can sample it.
    pub(super) fn encode_item_field_scatter(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipes: &MaterialPipelines,
        cfg: &SimConfig,
    ) {
        pass.set_bind_group(0, &self.passes, &[]);
        pass.set_bind_group(1, &self.item_field_scatter_group, &[]);
        pass.set_pipeline(&pipes.item_field_scatter);
        let side = cfg.grid_size.div_ceil(16);
        pass.dispatch_workgroups(side, side, 1);
    }

    pub(super) fn bind_item_field_blur_group<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        pass.set_bind_group(1, &self.item_field_blur_group, &[]);
    }

    /// After cell_sense_rnn: the inventories of this tick's dead go to the ground.
    pub(super) fn encode_deaths(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipes: &MaterialPipelines,
        cfg: &SimConfig,
    ) {
        pass.set_bind_group(0, &self.passes, &[]);
        for pipeline in [&pipes.death_claim, &pipes.death_apply] {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(cfg.max_cells.div_ceil(WORKGROUP), 1, 1);
        }
    }
}

/// Tick-0 contents of the material state buffers.
pub(super) fn initial_stats() -> (MaterialStats, [MaterialCounter; MAX_ITEMS as usize]) {
    let stats = MaterialStats {
        supply_factor: 1.0,
        ..MaterialStats::zeroed()
    };
    let counters = [MaterialCounter {
        first_tick: NEVER,
        ..MaterialCounter::zeroed()
    }; MAX_ITEMS as usize];
    (stats, counters)
}

/// Every slot empty.
pub(super) const EMPTY_SLOTS: [u32; 4] = [EMPTY_ITEM; 4];

/// Enzyme word of founder genome `founder`: each bit on with `enzyme_founder_density`.
pub(super) fn founder_enzymes(cfg: &SimConfig, founder: u32) -> u32 {
    let density = cfg.materials.enzyme_founder_density;
    (0..8u32).fold(0, |word, k| {
        let r = super::init_unit(cfg, founder, STREAM_ENZYMES + k);
        (0..4).fold(word, |word, lane| {
            word | (u32::from(r[lane] < density) << (4 * k + lane as u32))
        })
    })
}

/// Bytes of the stats buffer that are state: the census rewrites `held`, `ground` and `capable`
/// whenever someone reads them, so those are left out.
pub(super) fn hashed_stats(bytes: &[u8]) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    for item in 0..MAX_ITEMS as usize {
        let at = STATS_SIZE as usize + item * COUNTER_SIZE as usize;
        for field in [0usize, 4, 20] {
            bytes[at + field..at + field + 4].fill(0);
        }
    }
    bytes
}

impl SimEngine {
    fn material_gpu(&self) -> Option<&MaterialGpu> {
        self.gpu.materials.as_ref()
    }

    /// The crafting tree of the running world; `None` without materials.
    pub fn crafting_tree(&self) -> Option<&crate::crafting::CraftingTree> {
        self.tree.as_ref()
    }

    /// Deterministic founder enzyme word used when an older genome enters a materials world.
    pub(crate) fn founder_enzymes_for(&self, founder: u32) -> u32 {
        founder_enzymes(&self.config, founder)
    }

    /// Installs the full tree saved by a checkpoint before any continuation tick is submitted.
    pub(crate) fn restore_crafting_tree(&mut self, tree: CraftingTree) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.config.materials.enabled,
            "checkpoint has a tree but materials are disabled"
        );
        anyhow::ensure!(
            tree.items.len() <= MAX_ITEMS as usize
                && tree.summary.num_minerals as usize <= tree.items.len(),
            "checkpoint crafting tree has invalid item counts"
        );
        anyhow::ensure!(
            tree.items
                .iter()
                .enumerate()
                .all(|(id, item)| item.id as usize == id),
            "checkpoint crafting tree item ids are not contiguous"
        );
        self.tree = Some(tree);
        self.write_material_uniforms();
        Ok(())
    }

    /// Rewrites the material uniforms from the current config (live settings, supply freeze).
    pub(super) fn write_material_uniforms(&self) {
        if let (Some(gpu), Some(tree)) = (self.material_gpu(), &self.tree) {
            let uniforms =
                MaterialUniforms::new(&self.config, tree, self.shape, self.supply_frozen);
            self.queue
                .write_buffer(&gpu.uniforms, 0, bytemuck::bytes_of(&uniforms));
        }
    }

    /// Recounts the stock and the crafting capability, then reads the material stats and
    /// counters (one per item of the tree). Blocks until every submitted tick is done. `None`
    /// without materials.
    pub fn read_materials(&self) -> Option<MaterialSnapshot> {
        let (gpu, pipes, tree) = (
            self.material_gpu()?,
            self.pipelines.materials.as_ref()?,
            self.tree.as_ref()?,
        );
        let mut encoder = self.encoder("material census");
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("material census"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &gpu.passes, &[]);
            pass.set_bind_group(1, &gpu.group, &[]);
            pass.set_pipeline(&pipes.census_clear);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&pipes.census_cells);
            pass.dispatch_workgroups(self.config.max_cells.div_ceil(WORKGROUP), 1, 1);
            pass.set_pipeline(&pipes.census_ground);
            let side = self.config.grid_size.div_ceil(8);
            pass.dispatch_workgroups(side, side, 1);
        }
        self.queue.submit([encoder.finish()]);
        let bytes: Vec<u8> = self.read_vec(&gpu.stats);
        let stats = bytemuck::pod_read_unaligned(&bytes[..STATS_SIZE as usize]);
        let counters = bytes[STATS_SIZE as usize..]
            .chunks_exact(COUNTER_SIZE as usize)
            .take(tree.items.len())
            .map(bytemuck::pod_read_unaligned)
            .collect();
        Some(MaterialSnapshot { stats, counters })
    }

    /// Inventory, enzyme word and last decision of `slot` (in range); `None` without materials.
    pub(super) fn inspect_materials(&self, slot: u32) -> Option<super::CellMaterials> {
        let gpu = self.material_gpu()?;
        let word = self.shape.enzyme_word()?;
        let mut slots = [0u32; 4];
        self.read_buffer(&gpu.cell_items, u64::from(slot) * 16, 16, |bytes| {
            slots.copy_from_slice(bytemuck::cast_slice(bytes));
        });
        let lo = lo_slots(&self.config);
        let (buffer, index) = if slot < lo {
            (
                &self.gpu.weights_lo,
                u64::from(word) * u64::from(lo) + u64::from(slot),
            )
        } else {
            let hi = self.config.max_cells - lo;
            (
                &self.gpu.weights_hi,
                u64::from(word) * u64::from(hi) + u64::from(slot - lo),
            )
        };
        let mut enzymes = 0u32;
        self.read_buffer(buffer, index * 4, 4, |bytes| {
            enzymes = bytemuck::pod_read_unaligned(bytes)
        });
        let mut decision = 0u32;
        self.read_buffer(
            &gpu.scratch,
            u64::from(slot) * SCRATCH_CELL_WORDS * 4,
            4,
            |bytes| {
                decision = bytemuck::pod_read_unaligned(bytes);
            },
        );
        Some(super::CellMaterials {
            slots,
            enzymes,
            // `pack_decision`: exchange is the first snorm8, the offered slot bits 24..25.
            exchange: f32::from(decision as u8 as i8).max(-127.0) / 127.0,
            selected_slot: (decision >> 24) & 3,
        })
    }

    /// Enzyme words of the live cells, in slot order (empty without materials).
    pub fn live_enzymes(&self) -> Vec<u32> {
        let Some(word) = self.shape.enzyme_word() else {
            return Vec::new();
        };
        let lo = u64::from(lo_slots(&self.config));
        let hi = u64::from(self.config.max_cells) - lo;
        let mut words: Vec<u32> = Vec::with_capacity(self.config.max_cells as usize);
        for (buffer, row) in [(&self.gpu.weights_lo, lo), (&self.gpu.weights_hi, hi)] {
            self.read_buffer(buffer, u64::from(word) * row * 4, row * 4, |bytes| {
                words.extend_from_slice(bytemuck::cast_slice(bytes));
            });
        }
        let cells: Vec<crate::layout::Cell> = self.read_vec(&self.gpu.cells);
        cells
            .iter()
            .zip(words)
            .filter(|(cell, _)| cell.flags_color & crate::layout::ALIVE_BIT != 0)
            .map(|(_, word)| word)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{InitMode, MaterialsConfig};
    use crate::crafting::COUNTER_AMOUNT_SCALE;
    use crate::engine::EngineState;
    use crate::gpu::GpuContext;
    use crate::layout::ALIVE_BIT;

    fn gpus() -> Vec<GpuContext> {
        (0..GpuContext::list_adapters().len())
            .filter_map(|i| GpuContext::new_headless(i).ok())
            .collect()
    }

    fn engine(gpu: &GpuContext, cfg: &SimConfig) -> SimEngine {
        SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone()).unwrap()
    }

    fn plain() -> SimConfig {
        SimConfig {
            grid_size: 136,
            max_cells: 20_001,
            target_pop: 15_000,
            initial_pop: 9_000,
            oasis_radius: 14.0,
            chirality_scale: 0.5,
            init_mode: InitMode::Clonal,
            ..SimConfig::search_default()
        }
    }

    /// A clonal world in automatic mode where every founder can craft every material and minerals
    /// lie everywhere, so that the economy gets going within a few hundred ticks.
    fn busy() -> SimConfig {
        SimConfig {
            materials: MaterialsConfig {
                enabled: true,
                auto: true,
                num_minerals: 3,
                num_materials: 4,
                enzyme_founder_density: 1.0,
                lock_forbid: false,
                mineral_spawn_rate: 0.05,
                deposit_radius: 25.0,
                ..MaterialsConfig::default()
            },
            ..plain()
        }
    }

    /// Item amount of a state at `SLOT_AMOUNT_SCALE`: every inventory slot and the ground.
    fn units(state: &EngineState) -> u64 {
        let held: u64 = state
            .cell_items
            .iter()
            .flatten()
            .map(|&w| u64::from(w >> 8))
            .sum();
        let ground: u64 = state
            .items
            .iter()
            .map(|&w| u64::from((w >> 6) & 1023) * 256)
            .sum();
        held + ground
    }

    #[test]
    fn worlds_without_materials_bind_nothing_of_them() {
        // materials.wgsl itself is not even compiled without materials.
        for (name, source) in &super::super::SHADERS[..super::super::SHADER_COUNT - 1] {
            let off = crate::rnn::specialize(name, source, RnnShape::default()).unwrap();
            assert!(
                !off.contains("@group(1)") && !off.contains("MATERIALS"),
                "{name}"
            );
            let on = crate::rnn::specialize(name, source, RnnShape::default().with_materials(true))
                .unwrap();
            assert!(!on.contains("MATERIALS"), "{name}");
        }
        for gpu in gpus() {
            let mut reference = engine(&gpu, &plain());
            reference.step(30);
            // A world with materials leaves nothing behind when the next one has none.
            let mut sim = engine(&gpu, &busy());
            sim.step(5);
            assert!(sim.crafting_tree().is_some() && sim.read_materials().is_some());
            sim.reset(plain()).unwrap();
            assert!(sim.gpu.materials.is_none() && sim.pipelines.materials.is_none());
            assert!(sim.crafting_tree().is_none() && sim.read_materials().is_none());
            sim.step(30);
            assert_eq!(
                sim.compute_state_hash(),
                reference.compute_state_hash(),
                "{}",
                gpu.info.name
            );
            assert!(sim.download_state().cell_items.is_empty());
        }
    }

    #[test]
    fn automatic_economy_crafts_and_pays_a_bonus() {
        for gpu in gpus() {
            let mut sim = engine(&gpu, &busy());
            let (mut bonus, mut burned, mut picked) = (0u64, 0u64, 0u64);
            for _ in 0..300 {
                sim.step(1);
                let s = sim.read_materials().unwrap().stats;
                bonus += u64::from(s.material_energy_fixed);
                burned += u64::from(s.units_burned_fixed);
                picked += u64::from(s.items_picked);
            }
            let snapshot = sim.read_materials().unwrap();
            let tree = sim.crafting_tree().unwrap();
            let crafted: u32 = snapshot.counters.iter().map(|c| c.crafted_total).sum();
            let name = &gpu.info.name;
            assert!(
                picked > 1_000 && crafted > 100,
                "{name}: picked {picked}, crafted {crafted}"
            );
            assert!(
                bonus > 10_000 && burned > 0,
                "{name}: bonus {bonus}, burned {burned}"
            );
            assert!(snapshot.discovered() > 0 && snapshot.deepest_tier(tree) >= 1);
            for (item, counter) in tree.items.iter().zip(&snapshot.counters) {
                assert_eq!(
                    counter.crafted_total > 0,
                    counter.first_tick != crate::crafting::NEVER
                );
                if item.is_mineral() {
                    assert_eq!((counter.crafted_total, counter.capable), (0, 0));
                }
            }
            // Everyone can craft everything but the few whose genes mutated.
            let live = sim.read_stats().live_count;
            let capable = snapshot.counters[tree.num_minerals() as usize].capable;
            assert!(
                capable <= live && capable > live * 9 / 10,
                "{capable} of {live}"
            );
            assert!(snapshot.units_held() > 0.0 && snapshot.units_ground() > 0.0);
            assert_eq!(sim.read_stats().non_finite_count, 0);
        }
    }

    #[test]
    fn manual_rnn_outputs_reach_intent_and_gate_crafting() {
        for gpu in gpus() {
            let cfg = SimConfig {
                grid_size: 64,
                max_cells: 2048,
                initial_pop: 1000,
                target_pop: 1500,
                init_mode: InitMode::Clonal,
                materials: MaterialsConfig {
                    enabled: true,
                    auto: false,
                    num_minerals: 3,
                    num_materials: 2,
                    enzyme_founder_density: 1.0,
                    mineral_spawn_rate: 0.0,
                    craft_cost_base: 0.0,
                    ..MaterialsConfig::default()
                },
                ..SimConfig::search_default()
            };
            let mut sim = engine(&gpu, &cfg);
            let mut state = sim.download_state();
            let shape = sim.rnn_shape();
            let offsets = shape.offsets();
            let lo = state.cells.len().div_ceil(2);
            for row in state
                .weights_lo
                .chunks_exact_mut(lo)
                .skip(offsets.m_in as usize)
            {
                row.fill(0);
            }
            let hi = state.cells.len() - lo;
            for row in state
                .weights_hi
                .chunks_exact_mut(hi)
                .skip(offsets.m_in as usize)
            {
                row.fill(0);
            }
            let tree = sim.crafting_tree().unwrap();
            let out = tree.num_minerals() as usize;
            for (slot, &id) in tree.items[out].inputs.iter().enumerate() {
                state.cell_items[0][slot] = id | ((SLOT_AMOUNT_SCALE as u32) << 8);
            }
            sim.upload_state(&state).unwrap();
            sim.step(3);
            let snapshot = sim.read_materials().unwrap();
            assert!(snapshot.counters.iter().all(|c| c.crafted_total == 0));

            let mut state = sim.download_state();
            let lo = state.cells.len().div_ceil(2);
            state.weights_lo[offsets.m_b as usize * lo] = 64 << 8; // positive craft bias, output 21
            sim.upload_state(&state).unwrap();
            sim.step(1); // cell_sense stores the current RNN action for next tick's intent
            let action = sim.download_state().material_outputs[0];
            assert!(((action >> 8) as u8 as i8) > 0);
            sim.step(1); // intent consumes that persistent word
            let snapshot = sim.read_materials().unwrap();
            assert_eq!(snapshot.counters[out].crafted_total, 1);
        }
    }

    #[test]
    fn materials_worlds_with_the_same_seed_hash_identically() {
        for gpu in gpus() {
            let cfg = SimConfig {
                seed: 0xA11C_E55,
                grid_size: 64,
                max_cells: 1_024,
                initial_pop: 256,
                target_pop: 512,
                init_mode: InitMode::Clonal,
                materials: MaterialsConfig {
                    enabled: true,
                    num_minerals: 3,
                    num_materials: 4,
                    mineral_spawn_rate: 0.04,
                    ..MaterialsConfig::default()
                },
                ..SimConfig::search_default()
            };
            let mut first = engine(&gpu, &cfg);
            let mut second = engine(&gpu, &cfg);
            first.step(20);
            second.step(20);
            assert_eq!(first.compute_state_hash(), second.compute_state_hash());
        }
    }

    /// Items only enter by spawning and leave by crafting, burning and the (counted) losses on the
    /// ground; hand-over, pickup, drops, division and death move them exactly.
    #[test]
    fn item_amounts_are_conserved() {
        let unit = SLOT_AMOUNT_SCALE as i64;
        for gpu in gpus() {
            let cfg = SimConfig {
                // Dying cells, divisions and offers of what the genes cannot use.
                materials: MaterialsConfig {
                    enzyme_founder_density: 0.5,
                    lock_max_bits: 2,
                    ..busy().materials
                },
                predation: true,
                ..busy()
            };
            let mut sim = engine(&gpu, &cfg);
            sim.step(150);
            let tree = sim.crafting_tree().unwrap().clone();
            let mut expected = units(&sim.download_state()) as i64;
            let (mut moved, mut deaths) = ([0u64; 3], 0u32);
            for _ in 0..60 {
                sim.step(1);
                let snapshot = sim.read_materials().unwrap();
                let s = &snapshot.stats;
                expected += i64::from(s.items_spawned) * unit;
                expected -= i64::from(s.units_burned_fixed) + i64::from(s.units_lost_fixed);
                for (item, c) in tree.items.iter().zip(&snapshot.counters) {
                    expected += i64::from(c.crafted_tick) * (1 - item.arity as i64) * unit;
                }
                moved[0] += u64::from(s.items_given);
                moved[1] += u64::from(s.items_picked);
                moved[2] += u64::from(s.items_dropped);
                deaths += sim.read_stats().deaths_this_tick;
                assert_eq!(
                    units(&sim.download_state()) as i64,
                    expected,
                    "{}",
                    gpu.info.name
                );
            }
            assert!(
                moved.iter().all(|&n| n > 0) && deaths > 0,
                "{moved:?} {deaths}"
            );
            // Dead slots hold nothing.
            let state = sim.download_state();
            for (cell, slots) in state.cells.iter().zip(&state.cell_items) {
                if cell.flags_color & ALIVE_BIT == 0 {
                    assert_eq!(*slots, EMPTY_SLOTS);
                }
            }
            // The census counts what is there, in 1/16 units rounded down per slot.
            let snapshot = sim.read_materials().unwrap();
            let ground: u64 = state
                .items
                .iter()
                .map(|&w| u64::from((w >> 6) & 1023))
                .sum();
            assert_eq!(
                snapshot.units_ground(),
                ground as f32 / COUNTER_AMOUNT_SCALE
            );
        }
    }

    /// Change of the world's energy (nutrient field and cells) against the ledger.
    #[test]
    fn energy_ledger_balances() {
        for gpu in gpus() {
            let cfg = SimConfig {
                adhesion: true,
                ..busy()
            };
            let mut sim = engine(&gpu, &cfg);
            sim.step(150);
            let world = |state: &EngineState| {
                let field: f64 = state.fine_a.iter().map(|t| f64::from(t[0])).sum();
                let cells: f64 = state
                    .cells
                    .iter()
                    .filter(|c| c.flags_color & ALIVE_BIT != 0)
                    .map(|c| f64::from(c.energy))
                    .sum();
                field + cells
            };
            let mut before = world(&sim.download_state());
            let (mut drift, mut bound, mut flows, mut bonus) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for _ in 0..40 {
                sim.step(1);
                let s = sim.read_materials().unwrap().stats;
                let stats = sim.read_stats();
                let e = |v: u32| f64::from(v) / 1024.0;
                let inflow =
                    e(s.ledger_field_injected) + e(s.material_energy_fixed) + e(s.ledger_lysis);
                let outflow = e(s.ledger_field_decay)
                    + (e(s.ledger_uptake_debit) - e(s.ledger_uptake))
                    + e(s.ledger_cost_basal)
                    + e(s.ledger_cost_toxic)
                    + e(s.ledger_cost_enzyme)
                    + e(s.ledger_cost_motor)
                    + e(s.ledger_cost_emit)
                    + e(s.ledger_cost_adhesion)
                    + e(s.ledger_cost_divide)
                    + e(s.ledger_cost_craft)
                    + e(s.ledger_clamp)
                    + f64::from(s.ledger_death) / 1024.0;
                let after = world(&sim.download_state());
                drift += (after - before) - (inflow - outflow);
                before = after;
                flows += inflow + outflow;
                bonus += e(s.material_energy_fixed);
                // Half a fixed-point step per workgroup and word (11 sense words, 3 field words),
                // per birth, and two and a half per death (lysis is deposited on 4 texels).
                let workgroups = (2 * cfg.max_cells.div_ceil(128) * 11
                    + texels(cfg.grid_size).div_ceil(64) as u32 * 3)
                    as f64;
                bound += (0.5 * workgroups
                    + 0.5 * f64::from(stats.births_accepted)
                    + 2.5 * f64::from(stats.deaths_this_tick))
                    / 1024.0;
            }
            let name = &gpu.info.name;
            assert!(bonus > 1.0, "{name}: no bonus to account for ({bonus})");
            // Floating-point sums of the field and the cells add a little on top of the bound.
            assert!(
                drift.abs() < bound + 1e-5 * flows,
                "{name}: off by {drift}, bound {bound}, flows {flows}"
            );
            println!(
                "{name}: ledger off by {drift:.4} over 40 ticks (bound {bound:.2}, flows {flows:.0})"
            );
        }
    }

    /// With `material_offset = 1` the supply makes room for the bonus: injection plus bonus stays
    /// at the supply of a world without the offset, whose injection is exactly that of a world
    /// without materials (both inject `ambient + oases` with factor 1).
    #[test]
    fn material_offset_keeps_the_inflow() {
        let world = |offset: f32| SimConfig {
            thermostat_gamma: 0.0,
            materials: MaterialsConfig {
                num_minerals: 2,
                num_materials: 1,
                mineral_spawn_rate: 0.2,
                deposit_radius: 50.0,
                energy_per_unit: 2.0,
                craft_cost_base: 0.0,
                max_stack: 16,
                material_offset: offset,
                ..busy().materials
            },
            ..busy()
        };
        for gpu in gpus().into_iter().take(1) {
            let mut totals = Vec::new();
            for offset in [0.0, 1.0] {
                let mut sim = engine(&gpu, &world(offset));
                let (mut injected, mut bonus) = (0.0f64, 0.0f64);
                for tick in 0..400 {
                    sim.step(1);
                    let s = sim.read_materials().unwrap().stats;
                    if tick >= 200 {
                        injected += f64::from(s.supply_injected_fixed) / 1024.0;
                        bonus += f64::from(s.material_energy_fixed) / 1024.0;
                    }
                }
                totals.push((injected, bonus));
            }
            let [(supply, free_bonus), (injected, bonus)] = totals[..] else {
                unreachable!()
            };
            let name = &gpu.info.name;
            // The bonus is substantial; without the offset it comes on top of the supply.
            assert!(
                free_bonus > 0.2 * supply && bonus > 0.2 * supply,
                "{name}: {totals:?}"
            );
            let inflow = injected + bonus;
            assert!(
                (inflow / supply - 1.0).abs() < 0.05,
                "{name}: {inflow} vs {supply} ({totals:?})"
            );
            println!(
                "{name}: supply {supply:.0}, offset 0: +{free_bonus:.0}, offset 1: {inflow:.0}"
            );
        }
    }

    #[test]
    fn genes_gate_crafting() {
        for gpu in gpus() {
            // Every bit on and no mutation: materials that forbid a bit can never be crafted.
            let cfg = SimConfig {
                materials: MaterialsConfig {
                    num_minerals: 3,
                    num_materials: 8,
                    lock_forbid: true,
                    max_tier: 3,
                    enzyme_mutation_rate: 0.0,
                    ..busy().materials
                },
                ..busy()
            };
            let mut sim = engine(&gpu, &cfg);
            sim.step(400);
            let tree = sim.crafting_tree().unwrap().clone();
            let snapshot = sim.read_materials().unwrap();
            let name = &gpu.info.name;
            assert!(
                tree.materials().iter().any(|m| m.forbid != 0),
                "{name}: no lock forbids anything"
            );
            let live = sim.read_stats().live_count;
            let mut allowed = 0;
            for (m, c) in tree
                .items
                .iter()
                .zip(&snapshot.counters)
                .skip(tree.num_minerals() as usize)
            {
                if m.forbid != 0 {
                    assert_eq!((c.crafted_total, c.capable), (0, 0), "{name}: {}", m.name);
                } else {
                    assert_eq!(c.capable, live, "{name}: {}", m.name);
                    allowed += c.crafted_total;
                }
            }
            assert!(allowed > 0, "{name}: nothing crafted at all");
            assert!(sim.live_enzymes().iter().all(|&e| e == u32::MAX));

            // No bits at all: nobody crafts, though the cells hold minerals.
            let cfg = SimConfig {
                materials: MaterialsConfig {
                    enzyme_founder_density: 0.0,
                    ..cfg.materials.clone()
                },
                ..cfg.clone()
            };
            sim.reset(cfg).unwrap();
            sim.step(300);
            let snapshot = sim.read_materials().unwrap();
            assert!(
                snapshot
                    .counters
                    .iter()
                    .all(|c| c.crafted_total == 0 && c.capable == 0),
                "{name}"
            );
            assert!(sim.live_enzymes().iter().all(|&e| e == 0));
            assert_eq!(snapshot.stats.material_energy_fixed, 0);
        }
    }

    #[test]
    fn enzyme_genes_mutate_bit_by_bit() {
        for gpu in gpus() {
            let cfg = SimConfig {
                materials: MaterialsConfig {
                    enzyme_founder_density: 0.0,
                    enzyme_mutation_rate: 1.0 / 64.0,
                    ..busy().materials
                },
                mutations_per_genome: 0.0,
                ..busy()
            };
            let mut sim = engine(&gpu, &cfg);
            sim.step(200);
            let words = sim.live_enzymes();
            let bits: u32 = words.iter().map(|w| w.count_ones()).sum();
            // Each division flips about half a bit; the int8 mutation does not touch the word.
            let per_cell = bits as f32 / words.len() as f32;
            assert!(
                per_cell > 0.05 && per_cell < 4.0,
                "{}: {per_cell}",
                gpu.info.name
            );
            // Every other genome word is still that of a founder: without int8 mutations only the
            // enzyme word changes.
            let genomes = |state: &EngineState| -> Vec<Vec<u32>> {
                let (slots, lo) = (state.cells.len(), state.cells.len().div_ceil(2));
                let words = sim.rnn_shape().enzyme_word().unwrap() as usize;
                (0..slots)
                    .filter(|&slot| state.cells[slot].flags_color & ALIVE_BIT != 0)
                    .map(|slot| {
                        (0..words)
                            .map(|w| {
                                if slot < lo {
                                    state.weights_lo[w * lo + slot]
                                } else {
                                    state.weights_hi[w * (slots - lo) + slot - lo]
                                }
                            })
                            .collect()
                    })
                    .collect()
            };
            let founders: std::collections::HashSet<Vec<u32>> =
                genomes(&engine(&gpu, &cfg).download_state())
                    .into_iter()
                    .collect();
            assert!(
                genomes(&sim.download_state())
                    .iter()
                    .all(|g| founders.contains(g))
            );
        }
    }

    #[test]
    fn materials_replay_bit_exact() {
        for gpu in gpus() {
            let cfg = SimConfig {
                food_particles: true,
                predation: true,
                ..busy()
            };
            let mut a = engine(&gpu, &cfg);
            a.step(120);
            let reference = a.compute_state_hash();
            let mut b = engine(&gpu, &cfg);
            b.step(60);
            // Reading the stats (and running the census) changes nothing.
            b.read_materials().unwrap();
            let halfway = b.download_state();
            let mut c = engine(
                &gpu,
                &SimConfig {
                    seed: 7,
                    ..cfg.clone()
                },
            );
            c.step(3);
            c.upload_state(&halfway).unwrap();
            c.update_config(cfg.clone());
            c.step(60);
            b.step(60);
            assert_eq!(b.compute_state_hash(), reference, "{}", gpu.info.name);
            assert_eq!(c.compute_state_hash(), reference, "{}", gpu.info.name);
        }
    }
}
