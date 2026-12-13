//! Interactive rewind. The live world and the frozen copy share a GPU queue, so no
//! fence is needed between ticks and capture. Only the small staging buffer is mapped.
use super::{SimConfig, SimEngine, TEXEL_SIZE, extent, with_error_scope};
use anyhow::{Result, ensure};
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use wgpu::{Buffer, BufferUsages};

const INTERVAL: u32 = 512;
const MAX_CHUNK: u64 = 8 << 20;
const RAM_BUDGET: u64 = 4 << 30;

#[derive(Default)]
pub(super) enum Rewind {
    #[default]
    Empty,
    Active(Box<History>),
    Disabled,
}

struct Snapshot {
    tick: u32,
    config: SimConfig,
    bytes: Vec<u8>,
}

pub(super) struct History {
    frozen: Buffer,
    staging: Buffer,
    pending: Option<Arc<OnceLock<Result<(), wgpu::BufferAsyncError>>>>,
    // Only the newest entry may be incomplete. It always matches frozen.
    entries: VecDeque<Snapshot>,
    capacity: usize,
    until_capture: u32,
}

impl SimEngine {
    // Use the very same offsets for sizing, freezing and restoring, including
    // 256-byte row padding on grids with nonstandard dimensions.
    fn snapshot_layout(&self, copy: Option<(&Buffer, bool)>) -> u64 {
        let mut encoder = copy.map(|_| self.encoder("rewind"));
        let mut offset = 0;
        for buf in [
            &self.gpu.stats,
            &self.gpu.cells,
            &self.gpu.cell_ids,
            &self.gpu.adhesion,
            &self.gpu.food,
            &self.gpu.weights_lo,
            &self.gpu.weights_hi,
        ]
        .into_iter()
        .chain(self.hidden_ext())
        .chain(self.gpu.materials.iter().flat_map(|m| m.state_buffers()))
        {
            if let (Some((frozen, restore)), Some(enc)) = (copy, &mut encoder) {
                if restore {
                    enc.copy_buffer_to_buffer(frozen, offset, buf, 0, buf.size());
                } else {
                    enc.copy_buffer_to_buffer(buf, 0, frozen, offset, buf.size());
                }
            }
            offset += buf.size();
        }
        offset = offset.next_multiple_of(u64::from(TEXEL_SIZE));
        for grid in self.gpu.grids[0].all() {
            let pitch =
                (grid.size * TEXEL_SIZE).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            if let (Some((frozen, restore)), Some(enc)) = (copy, &mut encoder) {
                let buffer = wgpu::TexelCopyBufferInfo {
                    buffer: frozen,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset,
                        bytes_per_row: Some(pitch),
                        rows_per_image: None,
                    },
                };
                let texture = grid.texture.as_image_copy();
                if restore {
                    enc.copy_buffer_to_texture(buffer, texture, extent(grid.size));
                } else {
                    enc.copy_texture_to_buffer(texture, buffer, extent(grid.size));
                }
            }
            offset += u64::from(pitch) * u64::from(grid.size);
        }
        if let Some(enc) = encoder {
            self.queue.submit([enc.finish()]);
        }
        offset
    }

    /// Call once per interactive frame/worker iteration, even with zero steps.
    /// Batch boundaries never move the capture tick. Headless callers use plain step().
    pub fn step_with_rewind(&mut self, mut steps: u32) {
        let mut rewind = std::mem::take(&mut self.rewind);
        if matches!(rewind, Rewind::Empty) && steps > 0 {
            rewind = match History::new(self) {
                Ok(h) => Rewind::Active(Box::new(h)),
                Err(error) => {
                    tracing::warn!(%error, "rewind unavailable for this world");
                    Rewind::Disabled
                }
            };
        }
        if let Rewind::Active(h) = &mut rewind {
            while steps > 0 {
                if h.until_capture == 0 {
                    if h.pending.is_none() {
                        h.capture(self);
                    } else {
                        tracing::debug!(
                            tick = self.tick,
                            "skipping rewind snapshot while readback is busy"
                        );
                    }
                    h.until_capture = INTERVAL;
                }
                let n = steps.min(h.until_capture);
                self.step(n);
                steps -= n;
                h.until_capture -= n;
            }
            if let Err(error) = h.poll(self) {
                tracing::warn!(%error, "rewind readback failed");
                rewind = Rewind::Disabled;
            }
        } else {
            self.step(steps);
        }
        self.rewind = rewind;
    }

    /// Most recent snapshot strictly before the live state.
    pub fn rewind_tick(&self) -> Option<u32> {
        let Rewind::Active(h) = &self.rewind else {
            return None;
        };
        h.entries
            .iter()
            .rev()
            .find(|s| s.tick != self.tick)
            .map(|s| s.tick)
    }

    /// Restore the previous snapshot and its physics settings, dropping the abandoned future.
    pub fn rewind_once(&mut self) -> bool {
        let Some(target) = self.rewind_tick() else {
            return false;
        };
        let Rewind::Active(mut h) = std::mem::take(&mut self.rewind) else {
            unreachable!()
        };
        if h.entries.back().unwrap().tick != target {
            h.entries.pop_back();
            if h.pending.take().is_some() {
                // A late callback owns only its old completion flag, never the next snapshot.
                h.staging.unmap();
            }
            self.write_buffer(&h.frozen, 0, &h.entries.back().unwrap().bytes);
        }
        self.snapshot_layout(Some((&h.frozen, true)));
        self.tick = target;
        self.config = h.entries.back().unwrap().config.clone();
        self.write_material_uniforms();
        h.until_capture = INTERVAL;
        self.rewind = Rewind::Active(h);
        true
    }
}

impl History {
    fn new(engine: &SimEngine) -> Result<Self> {
        let size = engine.snapshot_layout(None);
        ensure!(
            size <= engine.device.limits().max_buffer_size.min(RAM_BUDGET),
            "snapshot exceeds the device or 4 GiB rewind limit"
        );
        // Spread ordinary worlds over about 16 polls. Limit each CPU copy even
        // when a large world needs more polls than this to finish.
        let chunk = size.div_ceil(16).next_multiple_of(1 << 20).min(MAX_CHUNK);
        with_error_scope(&engine.device, || Self {
            frozen: engine.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rewind snapshot"),
                size,
                usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            staging: engine.readback_buffer(chunk.min(size)),
            pending: None,
            entries: VecDeque::new(),
            capacity: (RAM_BUDGET / size) as usize,
            until_capture: 0,
        })
    }

    fn capture(&mut self, engine: &SimEngine) {
        engine.snapshot_layout(Some((&self.frozen, false)));
        let mut bytes = if self.entries.len() == self.capacity {
            self.entries.pop_front().unwrap().bytes
        } else {
            Vec::new()
        };
        bytes.clear();
        self.entries.push_back(Snapshot {
            tick: engine.tick,
            config: engine.config.clone(),
            bytes,
        });
    }

    fn poll(&mut self, engine: &SimEngine) -> Result<()> {
        // With only one slot the frozen GPU copy is all we need.
        if self.capacity == 1 {
            return Ok(());
        }
        let snapshot = self.entries.back_mut().unwrap();
        let size = self.frozen.size();
        if let Some(ready) = &self.pending {
            engine.device.poll(wgpu::Maintain::Poll);
            let Some(result) = ready.get() else {
                return Ok(());
            };
            result.clone()?;
            self.pending = None;
            let n = self.staging.size().min(size - snapshot.bytes.len() as u64);
            snapshot
                .bytes
                .try_reserve_exact(size as usize - snapshot.bytes.len())?;
            snapshot
                .bytes
                .extend_from_slice(&self.staging.slice(..n).get_mapped_range());
            self.staging.unmap();
        }
        let offset = snapshot.bytes.len() as u64;
        if offset < size {
            let n = self.staging.size().min(size - offset);
            let mut enc = engine.encoder("rewind chunk");
            enc.copy_buffer_to_buffer(&self.frozen, offset, &self.staging, 0, n);
            engine.queue.submit([enc.finish()]);
            let ready = Arc::new(OnceLock::new());
            self.pending = Some(ready.clone());
            self.staging
                .slice(..n)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = ready.set(result);
                });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use crate::config::MaterialsConfig;

    fn drain(sim: &mut SimEngine) {
        for _ in 0..256 {
            sim.device.poll(wgpu::Maintain::Wait);
            sim.step_with_rewind(0);
            let Rewind::Active(h) = &sim.rewind else {
                panic!("missing history")
            };
            if h.pending.is_none() {
                assert_eq!(
                    h.entries.back().unwrap().bytes.len() as u64,
                    h.frozen.size()
                );
                return;
            }
        }
        panic!("rewind readback did not finish");
    }

    #[test]
    fn rewind_gpu_ram_and_branch() {
        for i in 0..GpuContext::list_adapters().len() {
            let gpu = GpuContext::new_headless(i).unwrap();
            let config = SimConfig {
                grid_size: 136,    // padded rows
                max_cells: 10_001, // odd split and multiple chunks
                initial_pop: 6_000,
                target_pop: 8_000,
                food_particles: true,
                predation: true,
                rnn_hidden: 16,
                ..SimConfig::search_default()
            };
            let mut sim =
                SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config.clone()).unwrap();
            sim.step(7); // stand in for a loaded checkpoint at a nonzero tick
            let initial = sim.compute_state_hash();
            sim.step(INTERVAL);
            let reference = sim.compute_state_hash();
            sim.reset(config.clone()).unwrap();
            sim.step(7);
            assert!(!sim.rewind_once());
            sim.step_with_rewind(INTERVAL - 3);
            drain(&mut sim);
            sim.step_with_rewind(8);
            assert_eq!(sim.rewind_tick(), Some(7 + INTERVAL));
            sim.update_config(SimConfig {
                drag: 0.1,
                ..config.clone()
            });
            assert!(sim.rewind_once());
            assert_eq!(sim.config.drag, config.drag);
            assert_eq!(sim.compute_state_hash(), reference);
            // The mapped chunk for the second snapshot has not been consumed.
            assert!(sim.rewind_once());
            assert_eq!(sim.compute_state_hash(), initial);
            assert!(!sim.rewind_once());
            sim.step_with_rewind(INTERVAL);
            assert_eq!(sim.compute_state_hash(), reference);
            sim.step_with_rewind(1);
            drain(&mut sim);
            sim.reset(config.clone()).unwrap();
            sim.step_with_rewind(1);
            sim.reset(config).unwrap();
            assert!(sim.rewind_tick().is_none());
            sim.step_with_rewind(1);
            drain(&mut sim);
            let state = sim.download_state();
            sim.upload_state(&state).unwrap();
            assert!(!sim.rewind_once());
        }
    }

    #[test]
    fn busy_capture_skips_and_history_reuses_oldest() {
        for i in 0..GpuContext::list_adapters().len() {
            let gpu = GpuContext::new_headless(i).unwrap();
            let config = SimConfig {
                grid_size: 64,
                max_cells: 2048,
                initial_pop: 1000,
                target_pop: 1500,
                ..SimConfig::search_default()
            };
            let mut sim = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config).unwrap();
            sim.step_with_rewind(1);
            let Rewind::Active(h) = &mut sim.rewind else {
                panic!()
            };
            h.capacity = 2;
            sim.step_with_rewind(INTERVAL);
            assert_eq!(sim.rewind_tick(), Some(0));
            drain(&mut sim);
            sim.step_with_rewind(INTERVAL - 1);
            let second_boundary_hash = sim.compute_state_hash();
            sim.step_with_rewind(1);
            drain(&mut sim);
            sim.step_with_rewind(INTERVAL);
            assert_eq!(sim.rewind_tick(), Some(3 * INTERVAL));
            assert!(sim.rewind_once());
            assert!(sim.rewind_once());
            assert_eq!(sim.compute_state_hash(), second_boundary_hash);
            assert!(!sim.rewind_once());
        }
    }

    #[test]
    fn materials_rewind_restores_items_and_rnn_actions() {
        for i in 0..GpuContext::list_adapters().len() {
            let gpu = GpuContext::new_headless(i).unwrap();
            let config = SimConfig {
                grid_size: 64,
                max_cells: 2048,
                initial_pop: 1000,
                target_pop: 1500,
                materials: MaterialsConfig {
                    enabled: true,
                    auto: true,
                    num_minerals: 3,
                    num_materials: 4,
                    enzyme_founder_density: 1.0,
                    mineral_spawn_rate: 0.05,
                    deposit_radius: 24.0,
                    ..MaterialsConfig::default()
                },
                ..SimConfig::search_default()
            };
            let mut sim = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config).unwrap();
            sim.step_with_rewind(1);
            drain(&mut sim);
            sim.step_with_rewind(INTERVAL - 1);
            drain(&mut sim);
            let boundary = sim.compute_state_hash();
            sim.step_with_rewind(1);
            drain(&mut sim);
            let replay = sim.compute_state_hash();
            assert!(sim.download_state().items.iter().any(|&item| item != 0));
            assert!(sim.rewind_once());
            assert_eq!(sim.compute_state_hash(), boundary);
            sim.step_with_rewind(1);
            assert_eq!(sim.compute_state_hash(), replay);
        }
    }
}
