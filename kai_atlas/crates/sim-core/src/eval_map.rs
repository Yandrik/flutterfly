//! 256x256 coarse evaluation map and Tier-0 telemetry (spec sections 7.1 and 7.2).

use std::io::Write;
use std::path::Path;
use std::sync::{Arc, mpsc};

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::checkpoint::write_atomic;
use crate::engine::SimEngine;

/// Coarse evaluation map resolution (256x256 per spec.md Section 7.2).
pub const EVAL_MAP_SIZE: u32 = 256;

const BIN_COUNT: usize = (EVAL_MAP_SIZE * EVAL_MAP_SIZE) as usize;
const WORKGROUP: u32 = 256;
/// Fixed-point scales of the shader's velocity / speed and energy sums.
const VEL_SCALE: f64 = 1024.0;
const ENERGY_SCALE: f64 = 256.0;
/// `BinAccum` in `eval_map.wgsl`: nine 32-bit atomics.
const ACCUM_SIZE: u64 = BIN_COUNT as u64 * 9 * 4;
const OUTPUT_SIZE: u64 = (BIN_COUNT * std::mem::size_of::<EvalBin>()) as u64;

/// Fast Tier-0 health/structure telemetry computed from the 256x256 eval map + GPU stats.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Tier0Metrics {
    pub tick: u32,
    pub live_count: u32,
    pub target_pop: u32,
    pub births_accepted: u32,
    pub deaths_this_tick: u32,
    pub non_finite_count: u32,
    /// Mean speed of the live cells (world texels/tick).
    pub mean_speed: f32,
    pub mean_energy: f32,
    /// Gini coefficient of the bin densities: 0 = perfectly even, towards 1 = concentrated.
    pub field_gini: f32,
    pub occupied_bin_fraction: f32,
    pub unique_dominant_lineages: u32,
    /// Global polar alignment order parameter `|sum(v_i)| / sum(|v_i|) in [0, 1]`.
    /// High values (> 0.65) identify global Vicsek flocking rivers rather than discrete organisms.
    #[serde(default)]
    pub polar_order: f32,
}

/// CPU-side 256x256 coarse world summary ready for Python connected-component tracking (`FLM1`).
/// All planes are row-major with bin `(x, y)` at `y * width + x`.
#[derive(Clone, Debug)]
pub struct EvalMap {
    pub width: u32,
    pub height: u32,
    pub tick: u32,
    pub grid_size: u32,
    /// Cell count density per 256x256 bin (length = 256*256).
    pub density: Vec<f32>,
    /// Dominant lineage ID (lineage of highest-energy cell in bin; 0 if empty).
    pub dominant_lineage: Vec<u32>,
    /// Mean velocity X per bin (world texels/tick).
    pub vx: Vec<f32>,
    /// Mean velocity Y per bin (world texels/tick).
    pub vy: Vec<f32>,
    /// Mean RGB8 color per bin (length = 256*256*3).
    pub rgb: Vec<u8>,
    pub metrics: Tier0Metrics,
}

impl EvalMap {
    /// Serializes to the flat little-endian `FLM1` format: `"FLM1"`, `width`, `height`, `tick`,
    /// `grid_size`, `metrics_json_len` (all `u32`), the metrics JSON, then the planes `density`
    /// (`f32`), `dominant_lineage` (`u32`), `vx`, `vy` (`f32`) and `rgb` (3 x `u8`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let json = serde_json::to_vec(&self.metrics)
            .expect("a struct of plain numbers always serializes to JSON");
        let mut out =
            Vec::with_capacity(24 + json.len() + self.density.len() * 16 + self.rgb.len());
        out.extend_from_slice(b"FLM1");
        for v in [
            self.width,
            self.height,
            self.tick,
            self.grid_size,
            json.len() as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&json);
        out.extend(self.density.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.dominant_lineage.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.vx.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.vy.iter().flat_map(|v| v.to_le_bytes()));
        out.extend_from_slice(&self.rgb);
        out
    }

    /// Writes [`Self::to_bytes`] atomically, so a polling reader never sees a partial map.
    pub fn save_binary(&self, path: &Path) -> Result<()> {
        write_atomic(path, |file| Ok(file.write_all(&self.to_bytes())?))
    }
}

/// Uniforms of `eval_map.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvalUniforms {
    max_cells: u32,
    bins_per_texel: f32,
    _pad: [u32; 2],
}

/// Per-bin readback record. Sums stay fixed-point so the divisions happen on the CPU, where they
/// round identically whatever GPU produced them.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct EvalBin {
    count: u32,
    lineage: u32,
    vx_fixed: i32,
    vy_fixed: i32,
    speed_fixed: u32,
    energy_fixed: u32,
    rgb: u32,
}

/// GPU compute extractor that bins live cells onto a 256x256 coarse map.
pub struct EvalMapExtractor {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    layout: wgpu::BindGroupLayout,
    bin_cells: wgpu::ComputePipeline,
    resolve_bins: wgpu::ComputePipeline,
    uniforms: wgpu::Buffer,
    accum: wgpu::Buffer,
    output: wgpu::Buffer,
    staging: wgpu::Buffer,
}

impl EvalMapExtractor {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let extractor = Self::create(device.clone(), queue);
        // Always pop both scopes before returning.
        let validation = pollster::block_on(device.pop_error_scope());
        let out_of_memory = pollster::block_on(device.pop_error_scope());
        match validation.or(out_of_memory) {
            Some(error) => {
                Err(anyhow::anyhow!("{error}")).context("eval map pipeline setup failed")
            }
            None => Ok(extractor),
        }
    }

    fn create(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        use wgpu::{BufferBindingType as Binding, BufferUsages as Usage};
        let entries = (0u32..)
            .zip([
                Binding::Uniform,
                Binding::Storage { read_only: true },
                Binding::Storage { read_only: false },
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
            .collect::<Vec<_>>();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eval_map"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eval_map"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eval_map.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/eval_map.wgsl").into()),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let buffer = |label: &str, size: u64, usage: Usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            bin_cells: pipeline("bin_cells"),
            resolve_bins: pipeline("resolve_bins"),
            uniforms: buffer(
                "eval uniforms",
                std::mem::size_of::<EvalUniforms>() as u64,
                Usage::UNIFORM | Usage::COPY_DST,
            ),
            accum: buffer("eval accum", ACCUM_SIZE, Usage::STORAGE | Usage::COPY_DST),
            output: buffer("eval bins", OUTPUT_SIZE, Usage::STORAGE | Usage::COPY_SRC),
            staging: buffer(
                "eval readback",
                OUTPUT_SIZE,
                Usage::MAP_READ | Usage::COPY_DST,
            ),
            layout,
            device,
            queue,
        }
    }

    /// Bins the current post-tick state of `engine`. Blocks until every submitted tick is done and
    /// does not modify the simulation.
    pub fn extract(&mut self, engine: &SimEngine) -> Result<EvalMap> {
        ensure!(
            *self.device == **engine.device(),
            "EvalMapExtractor and SimEngine must share one GPU device"
        );
        let cfg = engine.config();
        self.queue.write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&EvalUniforms {
                max_cells: cfg.max_cells,
                bins_per_texel: EVAL_MAP_SIZE as f32 / cfg.grid_size as f32,
                _pad: [0; 2],
            }),
        );
        // Rebuilt every time because `SimEngine::reset` may replace the cells buffer.
        let entries = (0u32..)
            .zip([
                &self.uniforms,
                engine.resources().cells_buffer,
                &self.accum,
                &self.output,
            ])
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eval_map"),
            layout: &self.layout,
            entries: &entries,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("eval map"),
            });
        encoder.clear_buffer(&self.accum, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("eval map"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(&self.bin_cells);
            pass.dispatch_workgroups(cfg.max_cells.div_ceil(WORKGROUP), 1, 1);
            pass.set_pipeline(&self.resolve_bins);
            pass.dispatch_workgroups((BIN_COUNT as u32).div_ceil(WORKGROUP), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.staging, 0, OUTPUT_SIZE);
        self.queue.submit([encoder.finish()]);

        let bins = self.read_staging()?;
        Ok(build_map(engine, &bins))
    }

    fn read_staging(&self) -> Result<Vec<EvalBin>> {
        let slice = self.staging.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            // The receiver only disappears if `read_staging` already returned an error.
            let _ = sender.send(result);
        });
        self.device.poll(wgpu::Maintain::Wait);
        receiver
            .recv()
            .context("eval map readback was dropped")?
            .context("eval map readback failed")?;
        let bins = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.staging.unmap();
        Ok(bins)
    }
}

fn build_map(engine: &SimEngine, bins: &[EvalBin]) -> EvalMap {
    let stats = engine.read_stats();
    let mean = |sum: f64, n: u64, scale: f64| {
        if n == 0 {
            0.0
        } else {
            (sum / (n as f64 * scale)) as f32
        }
    };
    let total = |field: fn(&EvalBin) -> u32| bins.iter().map(|b| u64::from(field(b))).sum::<u64>();
    let cells = total(|b| b.count);
    let occupied = || bins.iter().filter(|b| b.count > 0);

    let mut lineages: Vec<u32> = occupied().map(|b| b.lineage).collect();
    lineages.sort_unstable();
    lineages.dedup();

    let sum_vx: f64 = bins.iter().map(|b| f64::from(b.vx_fixed)).sum();
    let sum_vy: f64 = bins.iter().map(|b| f64::from(b.vy_fixed)).sum();
    let sum_speed = total(|b| b.speed_fixed) as f64;
    let polar_order = if sum_speed > 1e-6 {
        (sum_vx.hypot(sum_vy) / sum_speed).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    let metrics = Tier0Metrics {
        tick: engine.tick(),
        live_count: stats.live_count,
        target_pop: engine.config().target_pop,
        births_accepted: stats.births_accepted,
        deaths_this_tick: stats.deaths_this_tick,
        non_finite_count: stats.non_finite_count,
        // Summed over the binned cells instead of `SimStats`: those sums miss this tick's
        // daughters and are still zero right after seeding.
        mean_speed: mean(sum_speed, cells, VEL_SCALE),
        mean_energy: mean(total(|b| b.energy_fixed) as f64, cells, ENERGY_SCALE),
        field_gini: gini(bins.iter().map(|b| b.count).collect()),
        occupied_bin_fraction: occupied().count() as f32 / bins.len() as f32,
        unique_dominant_lineages: lineages.len() as u32,
        polar_order,
    };
    EvalMap {
        width: EVAL_MAP_SIZE,
        height: EVAL_MAP_SIZE,
        tick: engine.tick(),
        grid_size: engine.config().grid_size,
        density: bins.iter().map(|b| b.count as f32).collect(),
        dominant_lineage: bins.iter().map(|b| b.lineage).collect(),
        vx: bins
            .iter()
            .map(|b| mean(f64::from(b.vx_fixed), b.count.into(), VEL_SCALE))
            .collect(),
        vy: bins
            .iter()
            .map(|b| mean(f64::from(b.vy_fixed), b.count.into(), VEL_SCALE))
            .collect(),
        rgb: bins
            .iter()
            .flat_map(|b| {
                let [r, g, b, _] = b.rgb.to_le_bytes();
                [r, g, b]
            })
            .collect(),
        metrics,
    }
}

/// Exact Gini coefficient `sum_i (2i - n - 1) x_i / (n sum x)` over the sorted values (`i` from 1);
/// 0 for an empty world.
fn gini(mut values: Vec<u32>) -> f32 {
    values.sort_unstable();
    let n = values.len() as i64;
    let sum: i64 = values.iter().map(|&x| i64::from(x)).sum();
    if sum == 0 {
        return 0.0;
    }
    let weighted: i64 = (1..)
        .zip(&values)
        .map(|(i, &x)| (2 * i - n - 1) * i64::from(x))
        .sum();
    (weighted as f64 / (n * sum) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{InitMode, SimConfig};
    use crate::gpu::GpuContext;
    use crate::layout::{ALIVE_BIT, Cell};

    /// Every hardware GPU of this machine (empty on GPU-less CI, where GPU tests pass vacuously).
    fn gpus() -> Vec<GpuContext> {
        (0..GpuContext::list_adapters().len())
            .filter_map(|i| GpuContext::new_headless(i).ok())
            .collect()
    }

    fn engine(gpu: &GpuContext, cfg: SimConfig) -> SimEngine {
        SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg).unwrap()
    }

    fn extractor(gpu: &GpuContext) -> EvalMapExtractor {
        EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone()).unwrap()
    }

    fn world(init_mode: InitMode) -> SimConfig {
        SimConfig {
            init_mode,
            grid_size: 512,
            max_cells: 60_001,
            target_pop: 50_000,
            initial_pop: 40_000,
            ..SimConfig::search_default()
        }
    }

    #[test]
    fn gini_matches_known_distributions() {
        assert_eq!(gini(vec![]), 0.0);
        assert_eq!(gini(vec![0; 8]), 0.0);
        assert_eq!(gini(vec![7; 100]), 0.0);
        assert_eq!(gini(vec![0, 0, 12, 0]), 0.75); // everything in one of n bins: 1 - 1/n
        assert_eq!(gini(vec![3, 1]), 0.25);
        // Worst case of the integer sums: 2^22 cells in one bin.
        let mut spike = vec![0; BIN_COUNT];
        spike[5] = 4_194_304;
        assert_eq!(gini(spike), 1.0 - 1.0 / 65536.0);
    }

    /// Straightforward CPU version of the map, compared bin by bin.
    #[test]
    fn map_matches_a_cpu_reference() {
        for gpu in gpus() {
            let mut sim = engine(&gpu, world(InitMode::Uniform));
            let mut extractor = extractor(&gpu);
            for steps in [0, 60] {
                sim.step(steps);
                let hash = sim.compute_state_hash();
                let map = extractor.extract(&sim).unwrap();
                assert_eq!(
                    sim.compute_state_hash(),
                    hash,
                    "extract must not touch the sim"
                );

                let state = sim.download_state();
                let mut bins: Vec<Vec<(u32, &Cell)>> = vec![Vec::new(); BIN_COUNT];
                for (slot, cell) in (0u32..).zip(&state.cells) {
                    if cell.flags_color & ALIVE_BIT != 0 {
                        let [x, y] = cell.pos.map(|v| (v * 256.0 / 512.0) as usize);
                        bins[y * 256 + x].push((slot, cell));
                    }
                }
                for (i, bin) in bins.iter().enumerate() {
                    assert_eq!(map.density[i], bin.len() as f32);
                    let n = bin.len().max(1) as f32;
                    for (axis, got) in [map.vx[i], map.vy[i]].into_iter().enumerate() {
                        let want = bin.iter().map(|(_, c)| c.vel[axis]).sum::<f32>() / n;
                        assert!((got - want).abs() < 1e-3, "{got} {want}");
                    }
                    for channel in 0..3 {
                        let byte = |c: &Cell| (c.flags_color >> (8 * channel)) & 0xFF;
                        let sum: u32 = bin.iter().map(|(_, c)| byte(c)).sum();
                        let want = (sum as f32 / n).round() as i32;
                        assert!((i32::from(map.rgb[3 * i + channel]) - want).abs() <= 1);
                    }
                    let dominant = bin.iter().max_by_key(|(slot, c)| {
                        (((c.energy * 128.0) as u32).clamp(1, 1023), *slot)
                    });
                    assert_eq!(
                        map.dominant_lineage[i],
                        dominant.map_or(0, |(_, c)| c.lineage_id),
                        "bin {i} on {}",
                        gpu.info.name
                    );
                }

                let live: Vec<&Cell> = bins.iter().flatten().map(|(_, c)| *c).collect();
                let m = &map.metrics;
                assert_eq!((m.tick, map.tick), (sim.tick(), sim.tick()));
                assert_eq!(m.live_count, live.len() as u32);
                assert_eq!(m.non_finite_count, 0);
                assert_eq!(m.target_pop, 50_000);
                let n = live.len() as f64;
                let speed: f64 = live.iter().map(|c| f64::from(c.vel[0].hypot(c.vel[1]))).sum();
                assert!((f64::from(m.mean_speed) - speed / n).abs() < 1e-3);
                let svx: f64 = live.iter().map(|c| f64::from(c.vel[0])).sum();
                let svy: f64 = live.iter().map(|c| f64::from(c.vel[1])).sum();
                let want_polar = if speed > 1e-6 { svx.hypot(svy) / speed } else { 0.0 };
                assert!(
                    (f64::from(m.polar_order) - want_polar).abs() < 5e-3,
                    "polar_order {} != {}",
                    m.polar_order,
                    want_polar
                );
                let energy = live.iter().map(|c| f64::from(c.energy));
                assert!((f64::from(m.mean_energy) - energy.sum::<f64>() / n).abs() < 1e-2);
                let occupied = bins.iter().filter(|b| !b.is_empty()).count();
                assert_eq!(m.occupied_bin_fraction, occupied as f32 / 65536.0);
            }
        }
    }

    #[test]
    fn density_sums_to_live_count_and_gini_separates_clusters_from_soup() {
        for gpu in gpus() {
            let mut extractor = extractor(&gpu);
            let mut sim = engine(&gpu, world(InitMode::Uniform));
            let mut gini_of = |sim: &SimEngine| {
                let map = extractor.extract(sim).unwrap();
                let live = sim.read_stats().live_count;
                assert!(live > 0);
                assert_eq!(map.density.iter().map(|&d| d as u32).sum::<u32>(), live);
                for (&lineage, &density) in map.dominant_lineage.iter().zip(&map.density) {
                    assert_eq!(lineage == 0, density == 0.0);
                }
                let m = map.metrics;
                assert!((0.0..=1.0).contains(&m.field_gini));
                assert!(m.unique_dominant_lineages > 0);
                println!(
                    "{} {:?} tick {}: gini {:.3} occupied {:.3} lineages {}",
                    gpu.info.name,
                    sim.config().init_mode,
                    m.tick,
                    m.field_gini,
                    m.occupied_bin_fraction,
                    m.unique_dominant_lineages,
                );
                m.field_gini
            };
            let soup = gini_of(&sim);
            sim.step(30);
            gini_of(&sim);
            // Also covers a reset that reallocates the cells buffer under the extractor.
            sim.reset(SimConfig {
                max_cells: 70_000,
                ..world(InitMode::Clonal)
            })
            .unwrap();
            let clonal = gini_of(&sim);
            assert!(clonal > soup + 0.05, "clonal {clonal} soup {soup}");
            sim.step(30);
            gini_of(&sim);
        }
    }

    #[test]
    fn flm1_bytes_round_trip() {
        for gpu in gpus() {
            let mut sim = engine(&gpu, world(InitMode::Clonal));
            sim.step(20);
            let map = extractor(&gpu).extract(&sim).unwrap();
            let dir = std::env::temp_dir().join(format!(
                "flutterfly-evalmap-{}-{}",
                std::process::id(),
                gpu.info.index
            ));
            let path = dir.join("nested/map.flm");
            map.save_binary(&path).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            assert_eq!(bytes, map.to_bytes());

            let mut rest = &bytes[..];
            let mut take = |n: usize| {
                let (head, tail) = rest.split_at(n);
                rest = tail;
                head.to_vec()
            };
            let words = |bytes: Vec<u8>| -> Vec<u32> {
                let (words, []) = bytes.as_chunks::<4>() else {
                    panic!("not a whole number of words")
                };
                words.iter().map(|w| u32::from_le_bytes(*w)).collect()
            };
            let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
            assert_eq!(take(4), b"FLM1");
            let header = words(take(20));
            assert_eq!(header[..4], [256, 256, 20, 512]);
            let json = take(header[4] as usize);
            let metrics: Tier0Metrics = serde_json::from_slice(&json).unwrap();
            assert_eq!(format!("{metrics:?}"), format!("{:?}", map.metrics));
            let plane = BIN_COUNT * 4;
            assert_eq!(words(take(plane)), bits(&map.density));
            assert_eq!(words(take(plane)), map.dominant_lineage);
            assert_eq!(words(take(plane)), bits(&map.vx));
            assert_eq!(words(take(plane)), bits(&map.vy));
            assert_eq!(take(BIN_COUNT * 3), map.rgb);
            assert!(rest.is_empty());
        }
    }
}
