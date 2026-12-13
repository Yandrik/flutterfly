//! Two worlds that differ by one intervention, stepped in lockstep.
//!
//! The original stays in the caller's engine and runs exactly as it would without the experiment,
//! thermostat included. The experiment owns the altered world, which takes the original's food
//! supply every tick (see [`SimEngine::step_with_follower`]), so the population thermostat cannot
//! carry a single cell's difference to the whole world within one tick.
use std::sync::Arc;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::butterfly::{Intervention, InterventionRecord, Target, apply, resolve};
use crate::{EngineState, SimConfig, SimEngine, SimStats};

/// Which world carries on when an experiment ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Keep {
    /// The original as it is now; the altered world is dropped.
    Original,
    /// The altered world as it is now becomes the world.
    Altered,
    /// The original as it was at the fork, before the intervention.
    ForkPoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PopulationSample {
    pub tick: u32,
    pub main: u32,
    pub fork: u32,
}

/// Bounded population history: past `capacity` samples every other one is dropped and samples are
/// taken half as often.
#[derive(Clone, Debug)]
pub struct PopulationHistory {
    samples: Vec<PopulationSample>,
    stride: u32,
    capacity: usize,
}

impl PopulationHistory {
    pub const CAPACITY: usize = 2048;

    pub fn new(first: PopulationSample) -> Self {
        Self { samples: vec![first], stride: 1, capacity: Self::CAPACITY }
    }

    pub fn samples(&self) -> &[PopulationSample] {
        &self.samples
    }

    /// Keeps `sample` unless it is too close to the previous one. Returns whether it was kept.
    pub fn record(&mut self, sample: PopulationSample) -> bool {
        let last = *self.samples.last().expect("never empty");
        if sample.tick < last.tick.saturating_add(self.stride) {
            return false;
        }
        self.samples.push(sample);
        if self.samples.len() > self.capacity {
            let mut i = 0;
            self.samples.retain(|_| {
                i += 1;
                i % 2 == 1
            });
            self.stride = self.stride.saturating_mul(2);
        }
        true
    }
}

/// A forked world and how it came about.
pub struct Experiment {
    pub fork: SimEngine,
    /// The original at the fork, before the intervention.
    origin: Arc<EngineState>,
    /// The config both worlds run with: the original's at the fork.
    config: SimConfig,
    pub record: InterventionRecord,
    pub history: PopulationHistory,
}

/// Resolves `action` against `state` as [`Experiment::create`] would.
pub fn preview(
    state: &EngineState,
    config: &SimConfig,
    target: &Target,
    action: Intervention,
) -> Result<InterventionRecord> {
    resolve(state, config, target, action)
}

/// `origin` with `record` applied.
pub fn altered_state(origin: &EngineState, record: &InterventionRecord) -> Result<EngineState> {
    let mut state = origin.clone();
    apply(&mut state, record)?;
    Ok(state)
}

impl Experiment {
    /// Forks `main` at its current tick. `origin` must be its downloaded state (it is passed in so
    /// that a paused world is downloaded once for previews and the fork). On error, `main` is
    /// left exactly as it was.
    pub fn create(
        main: &mut SimEngine,
        origin: Arc<EngineState>,
        target: &Target,
        action: Intervention,
    ) -> Result<Self> {
        ensure!(origin.tick == main.tick(), "the snapshot is not of the current tick");
        let config = main.config().clone();
        let record = preview(&origin, &config, target, action)?;
        let altered = altered_state(&origin, &record)?;
        let mut fork = SimEngine::new(main.device().clone(), main.queue().clone(), config.clone())?;
        fork.upload_state(&altered)?;
        // Nothing below can fail: only now does the original change. It records no snapshots
        // while the experiment runs.
        main.clear_rewind();
        let first = PopulationSample {
            tick: origin.tick,
            main: origin.stats.live_count,
            fork: altered.stats.live_count,
        };
        Ok(Self {
            fork,
            origin,
            config,
            record,
            history: PopulationHistory::new(first),
        })
    }

    /// The altered world, for callers that drive both worlds themselves.
    pub fn into_fork(self) -> SimEngine {
        self.fork
    }

    pub fn fork_tick(&self) -> u32 {
        self.origin.tick
    }

    pub fn origin(&self) -> &Arc<EngineState> {
        &self.origin
    }

    /// The config both worlds run with: the original's at the fork.
    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// Advances both worlds by the same number of ticks, the altered one with the original's food.
    pub fn step(&mut self, main: &mut SimEngine, ticks: u32) {
        main.step_with_follower(&mut self.fork, ticks);
        debug_assert_eq!(main.tick(), self.fork.tick());
    }

    /// Population of both worlds now, plus the stats of each. Waits for the GPU.
    pub fn sample(&self, main: &SimEngine) -> (PopulationSample, SimStats, SimStats) {
        let (a, b) = (main.read_stats(), self.fork.read_stats());
        let sample = PopulationSample { tick: main.tick(), main: a.live_count, fork: b.live_count };
        (sample, a, b)
    }

    /// Restarts both worlds from the fork, with the same intervention.
    pub fn replay(&mut self, main: &mut SimEngine) -> Result<()> {
        let altered = altered_state(&self.origin, &self.record)?;
        self.fork.upload_state(&altered)?;
        main.upload_state(&self.origin)?;
        self.history = PopulationHistory::new(PopulationSample {
            tick: self.origin.tick,
            main: self.origin.stats.live_count,
            fork: altered.stats.live_count,
        });
        Ok(())
    }

    /// Makes `main` an ordinary world again. Returns the fork-point state, e.g. to try another
    /// intervention from it.
    pub fn end(mut self, main: &mut SimEngine, keep: Keep) -> Result<Arc<EngineState>> {
        match keep {
            Keep::Original => {}
            Keep::Altered => std::mem::swap(main, &mut self.fork),
            Keep::ForkPoint => main.upload_state(&self.origin)?,
        }
        main.clear_rewind();
        Ok(self.origin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuContext;
    use crate::butterfly::{Change, WeightChoice, target_of};
    use crate::config::SimConfig;

    #[test]
    fn history_stays_bounded_and_keeps_its_start() {
        let mut h = PopulationHistory::new(PopulationSample { tick: 0, main: 1, fork: 1 });
        for tick in 1..100_000 {
            h.record(PopulationSample { tick, main: tick, fork: tick });
        }
        assert!(h.samples().len() <= PopulationHistory::CAPACITY);
        assert_eq!(h.samples()[0].tick, 0);
        assert!(h.samples().windows(2).all(|w| w[0].tick < w[1].tick));
        assert!(h.samples().last().unwrap().tick > 90_000);
        assert!(!h.record(PopulationSample { tick: 99_999, main: 0, fork: 0 }));
    }

    fn worlds() -> Option<(GpuContext, Vec<SimConfig>)> {
        let small = |adhesion: bool, complement: bool| SimConfig {
            grid_size: 136,
            max_cells: 4096,
            initial_pop: 1500,
            target_pop: 2000,
            adhesion,
            adhesion_complement: complement,
            ..SimConfig::search_default()
        };
        let gpu = (0..GpuContext::list_adapters().len())
            .find_map(|i| GpuContext::new_headless(i).ok())?;
        let mut wide = small(true, false);
        wide.rnn_hidden = 32;
        wide.rnn_fan_in = 0;
        Some((gpu, vec![small(false, false), small(true, false), small(true, true), wide]))
    }

    fn engine(gpu: &GpuContext, cfg: &SimConfig) -> SimEngine {
        SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone()).unwrap()
    }

    fn some_cell(state: &EngineState) -> Target {
        let slot = state.cells.iter().position(crate::checkpoint::is_alive).unwrap();
        target_of(state, slot as u32).unwrap()
    }

    #[test]
    fn unedited_branches_stay_identical_and_replay_reproduces_the_fork() {
        let Some((gpu, configs)) = worlds() else { return };
        for cfg in configs {
            let mut main = engine(&gpu, &cfg);
            main.step(40);
            let origin = Arc::new(main.download_state());
            let target = some_cell(&origin);
            // The original must run exactly like an untouched copy of the fork point, thermostat
            // and all: the experiment does not change how the world develops.
            let mut copy = engine(&gpu, &cfg);
            let action = Intervention::Rotate { degrees: 1. };
            let mut exp = Experiment::create(&mut main, origin.clone(), &target, action).unwrap();
            copy.upload_state(&origin).unwrap();
            exp.step(&mut main, 60);
            copy.step(60);
            assert_eq!(main.compute_state_hash(), copy.compute_state_hash(), "{cfg:?}");
            let after = (main.compute_state_hash(), exp.fork.compute_state_hash());
            assert_ne!(after.0, after.1, "a 1° turn changes something within 60 ticks");
            exp.replay(&mut main).unwrap();
            assert_eq!(main.tick(), origin.tick);
            exp.step(&mut main, 60);
            assert_eq!((main.compute_state_hash(), exp.fork.compute_state_hash()), after);
            exp.end(&mut main, Keep::ForkPoint).unwrap();
            let mut fresh = engine(&gpu, &cfg);
            fresh.upload_state(&origin).unwrap();
            assert_eq!(main.compute_state_hash(), fresh.compute_state_hash());
            assert_eq!(main.config().thermostat_gamma, cfg.thermostat_gamma);
        }
    }

    #[test]
    fn a_follower_eats_what_the_leader_is_served() {
        let Some((gpu, configs)) = worlds() else { return };
        for cfg in configs {
            let mut leader = engine(&gpu, &cfg);
            leader.step(30);
            let origin = leader.download_state();
            let world = || {
                let mut e = engine(&gpu, &cfg);
                e.upload_state(&origin).unwrap();
                e
            };
            let (mut alone, mut same, mut recorder, mut taped) = (world(), world(), world(), world());
            let mut tape = Vec::new();
            // 300 ticks take two chunks of the GPU tape.
            for n in [1, 7, 300] {
                alone.step(n);
                leader.step_with_follower(&mut same, n);
                tape.extend(recorder.step_recording_stats(n).1);
            }
            taped.step_supplied_counting_refusals(&tape);
            // Leading leaves a world as it is, and an unchanged follower stays identical to it,
            // whether it follows on the GPU or from a recorded tape.
            let hash = alone.compute_state_hash();
            for (name, e) in [("leader", &leader), ("follower", &same), ("recorder", &recorder), ("taped", &taped)] {
                assert_eq!(e.compute_state_hash(), hash, "{name}: {cfg:?}");
            }

            // A changed follower goes its own way on the same food.
            let record = preview(&origin, &cfg, &some_cell(&origin), Intervention::Kill).unwrap();
            let (mut lead, mut changed) = (world(), world());
            changed.upload_state(&altered_state(&origin, &record).unwrap()).unwrap();
            for _ in 0..40 {
                lead.step_with_follower(&mut changed, 5);
                let (a, b) = (lead.read_stats(), changed.read_stats());
                assert_eq!(
                    (a.oasis_power_eff, a.ambient_energy_eff),
                    (b.oasis_power_eff, b.ambient_energy_eff)
                );
            }
            assert_ne!(lead.compute_state_hash(), changed.compute_state_hash());
        }
    }

    #[test]
    fn every_intervention_changes_only_its_own_state() {
        let Some((gpu, configs)) = worlds() else { return };
        let cfg = configs[1].clone();
        let mut main = engine(&gpu, &cfg);
        main.step(30);
        let origin = main.download_state();
        let target = some_cell(&origin);
        let slot = target.slot as usize;
        for action in [
            Intervention::Nudge { dx: 0.01, dy: 0. },
            Intervention::Move { to: [5., 6.] },
            Intervention::Rotate { degrees: 1. },
            Intervention::MutateWeight { choice: WeightChoice::Thrust, delta: 1 },
            Intervention::MutateWeight { choice: WeightChoice::Random { seed: 1 }, delta: -1 },
            Intervention::MutateAdhesion { channel: 2, delta: 1 },
            Intervention::Kill,
            Intervention::Clone { dx: 1., dy: 0. },
        ] {
            let record = preview(&origin, &cfg, &target, action).unwrap();
            let edited = altered_state(&origin, &record).unwrap();
            let changed_cells: Vec<_> = (0..origin.cells.len())
                .filter(|&i| {
                    bytemuck::bytes_of(&origin.cells[i]) != bytemuck::bytes_of(&edited.cells[i])
                })
                .collect();
            let changed_genome = origin.weights_lo != edited.weights_lo
                || origin.weights_hi != edited.weights_hi;
            match record.change {
                Change::Moved { .. } | Change::Rotated { .. } | Change::Removed => {
                    assert_eq!(changed_cells, [slot], "{action:?}");
                    assert!(!changed_genome);
                }
                Change::Weight { .. } => {
                    assert!(changed_cells.is_empty());
                    assert!(changed_genome);
                }
                Change::Added { slot: dst, .. } => {
                    assert_eq!(changed_cells, [dst as usize]);
                    assert_eq!(edited.stats.live_count, origin.stats.live_count + 1);
                }
            }
            assert_eq!(origin.fine_a, edited.fine_a, "fields stay as they are");
            assert_eq!(origin.food, edited.food);
        }
    }

    #[test]
    fn a_failed_fork_leaves_the_original_untouched() {
        let Some((gpu, configs)) = worlds() else { return };
        let cfg = configs[0].clone();
        let mut main = engine(&gpu, &cfg);
        main.step(20);
        let hash = main.compute_state_hash();
        let origin = Arc::new(main.download_state());
        let mut stale = some_cell(&origin);
        stale.cell_id ^= 1;
        assert!(Experiment::create(&mut main, origin, &stale, Intervention::Kill).is_err());
        assert_eq!(main.compute_state_hash(), hash);
        assert_eq!(main.config().thermostat_gamma, cfg.thermostat_gamma);
    }

    #[test]
    fn promoting_the_fork_swaps_the_worlds() {
        let Some((gpu, configs)) = worlds() else { return };
        let cfg = configs[0].clone();
        let mut main = engine(&gpu, &cfg);
        main.step(20);
        let origin = Arc::new(main.download_state());
        let target = some_cell(&origin);
        let mut exp = Experiment::create(&mut main, origin, &target, Intervention::Kill).unwrap();
        exp.step(&mut main, 10);
        let fork = exp.fork.compute_state_hash();
        exp.end(&mut main, Keep::Altered).unwrap();
        assert_eq!(main.compute_state_hash(), fork);
        assert_eq!(main.config().thermostat_gamma, cfg.thermostat_gamma);
    }
}
