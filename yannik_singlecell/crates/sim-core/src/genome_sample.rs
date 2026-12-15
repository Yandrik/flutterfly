//! Genomes of a random sample of live cells, gathered on the GPU so that only the sample comes
//! back to the CPU: the input of genome diversity measures.
//!
//! Reading a few hundred genomes straight from the weight buffers would take one copy per genome
//! word, since the weights are stored structure-of-arrays. One small compute pass gathers them
//! into a compact buffer instead (see `genome_sample.wgsl`).

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};

use crate::engine::SimEngine;
use crate::gpu::Readback;

const WORKGROUP: u32 = 256;
/// Words before every sampled genome: slot, position x and y, lineage id, flags and colour.
const HEADER_WORDS: usize = 5;
/// Words before the records: how many cells were taken (possibly more than fit), live count, pad.
const PREFIX_WORDS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    max_cells: u32,
    half: u32,
    words: u32,
    capacity: u32,
    wanted: u32,
    seed: u32,
    _pad: [u32; 2],
}

/// One sampled live cell.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledCell {
    pub slot: u32,
    pub pos: [f32; 2],
    pub lineage_id: u32,
    /// `Cell::flags_color`: RGB8 colour in bits 0..23.
    pub flags_color: u32,
    /// Packed int8 weights, four per word, as in the weight buffers.
    pub genome: Vec<u32>,
}

/// A uniform random sample of live cells, ordered by slot.
#[derive(Clone, Debug, Default)]
pub struct GenomeSample {
    /// Words per genome.
    pub words: u32,
    /// Live cells when the sample was taken.
    pub live_count: u32,
    pub cells: Vec<SampledCell>,
}

impl GenomeSample {
    /// Decodes what [`GenomeSampler::start`] read back. At most `wanted` cells are kept: the ones
    /// with the lowest slots of a slightly larger sample, so the result stays uniform.
    pub fn from_bytes(bytes: &[u8], words: u32, wanted: usize) -> Result<Self> {
        ensure!(
            bytes.len().is_multiple_of(4) && bytes.len() >= PREFIX_WORDS * 4,
            "short genome sample"
        );
        let data: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_le_bytes(b))
            .collect();
        let stride = HEADER_WORDS + words as usize;
        let capacity = (data.len() - PREFIX_WORDS) / stride;
        let taken = (data[0] as usize).min(capacity);
        let mut cells: Vec<SampledCell> = data[PREFIX_WORDS..]
            .chunks_exact(stride)
            .take(taken)
            .map(|r| SampledCell {
                slot: r[0],
                pos: [f32::from_bits(r[1]), f32::from_bits(r[2])],
                lineage_id: r[3],
                flags_color: r[4],
                genome: r[HEADER_WORDS..].to_vec(),
            })
            .collect();
        cells.sort_unstable_by_key(|c| c.slot);
        if cells.len() > wanted {
            // The hash already made the choice random; which ones fitted was a race, so drop an
            // even spread rather than the last ones.
            let keep: Vec<SampledCell> = (0..wanted)
                .map(|i| cells[i * cells.len() / wanted].clone())
                .collect();
            cells = keep;
        }
        Ok(Self {
            words,
            live_count: data[1],
            cells,
        })
    }
}

/// Gathers random live cells' genomes on the GPU.
pub struct GenomeSampler {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    output: Option<(wgpu::Buffer, u64)>,
}

impl GenomeSampler {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<Self> {
        let create = || Self::create(device.clone(), queue);
        match crate::gpu::scoped(&device, wgpu::ErrorFilter::OutOfMemory, create) {
            (_, Some(error)) => {
                Err(anyhow::anyhow!("{error}")).context("genome sampler setup failed")
            }
            (sampler, None) => Ok(sampler),
        }
    }

    fn create(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        use wgpu::BufferBindingType as Binding;
        let read = Binding::Storage { read_only: true };
        let entries: Vec<_> = (0u32..)
            .zip([
                Binding::Uniform,
                read,
                read,
                read,
                read,
                Binding::Storage { read_only: false },
            ])
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("genome_sample"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("genome_sample"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("genome_sample.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/genome_sample.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("genome_sample"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("genome sample params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            layout,
            pipeline,
            params,
            output: None,
        }
    }

    /// Queues the gathering of about `wanted` random live cells of `engine`'s last submitted tick
    /// and starts reading them back; decode the bytes with [`GenomeSample::from_bytes`] and the
    /// engine's [`weight_words`](crate::RnnShape::weight_words). Does not change the simulation.
    pub fn start(&mut self, engine: &SimEngine, wanted: u32, seed: u32) -> Result<Readback> {
        ensure!(
            *self.device == **engine.device(),
            "GenomeSampler and SimEngine must share one GPU device"
        );
        let cfg = engine.config();
        let words = engine.rnn_shape().weight_words();
        let wanted = wanted.clamp(1, cfg.max_cells);
        // Room for a sample well above the expected `wanted`, so it is rarely cut short.
        let capacity = (wanted + wanted / 2 + 32).min(cfg.max_cells);
        let size =
            ((PREFIX_WORDS + capacity as usize * (HEADER_WORDS + words as usize)) * 4) as u64;
        if self.output.as_ref().is_none_or(|(_, have)| *have < size) {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("genome sample"),
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.output = Some((buffer, size));
        }
        let Some((output, _)) = &self.output else {
            unreachable!("made above")
        };
        self.queue.write_buffer(
            &self.params,
            0,
            bytemuck::bytes_of(&Params {
                max_cells: cfg.max_cells,
                half: engine.weights_half_slots(),
                words,
                capacity,
                wanted,
                seed,
                _pad: [0; 2],
            }),
        );
        // Rebuilt every time because `SimEngine::reset` replaces the buffers.
        let entries: Vec<_> = (0u32..)
            .zip([
                &self.params,
                engine.stats_buffer(),
                engine.cells_buffer(),
                engine.weights_lo_buffer(),
                engine.weights_hi_buffer(),
                output,
            ])
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("genome_sample"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("genome sample"),
            });
        encoder.clear_buffer(output, 0, Some((PREFIX_WORDS * 4) as u64));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("genome sample"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(&self.pipeline);
            pass.dispatch_workgroups(cfg.max_cells.div_ceil(WORKGROUP), 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(Readback::copy(&self.device, &self.queue, output, 0, size))
    }

    /// Gathers and reads a sample, blocking until the GPU is done (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn sample(&mut self, engine: &SimEngine, wanted: u32, seed: u32) -> Result<GenomeSample> {
        let readback = self.start(engine, wanted, seed)?;
        let bytes = pollster::block_on(readback.bytes())?;
        GenomeSample::from_bytes(&bytes, engine.rnn_shape().weight_words(), wanted as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{genome_of, is_alive};
    use crate::config::SimConfig;
    use crate::gpu::GpuContext;

    #[test]
    fn sampled_genomes_match_the_state() {
        let Some(gpu) =
            (0..GpuContext::list_adapters().len()).find_map(|i| GpuContext::new_headless(i).ok())
        else {
            return;
        };
        // Odd `max_cells` gives unequal weight shards; founders fill the first slots, into both.
        let cfg = SimConfig {
            grid_size: 136,
            max_cells: 20_001,
            target_pop: 15_000,
            initial_pop: 15_000,
            ..SimConfig::search_default()
        };
        let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).unwrap();
        engine.step(20);
        let mut sampler = GenomeSampler::new(gpu.device.clone(), gpu.queue.clone()).unwrap();
        let sample = sampler.sample(&engine, 200, 7).unwrap();
        let state = engine.download_state();
        assert_eq!(sample.live_count, state.stats.live_count);
        assert!(
            sample.cells.len() > 120 && sample.cells.len() <= 200,
            "{}",
            sample.cells.len()
        );
        let (mut lo, mut hi) = (false, false);
        for cell in &sample.cells {
            let slot = cell.slot as usize;
            assert!(is_alive(&state.cells[slot]));
            assert_eq!(cell.genome, genome_of(&state, slot));
            assert_eq!(cell.pos, state.cells[slot].pos);
            assert_eq!(cell.lineage_id, state.cells[slot].lineage_id);
            lo |= slot < state.cells.len().div_ceil(2);
            hi |= slot >= state.cells.len().div_ceil(2);
        }
        assert!(lo && hi, "both weight shards are sampled");
        // Another seed takes other cells.
        let other = sampler.sample(&engine, 200, 8).unwrap();
        assert_ne!(
            sample.cells.iter().map(|c| c.slot).collect::<Vec<_>>(),
            other.cells.iter().map(|c| c.slot).collect::<Vec<_>>()
        );
    }
}
