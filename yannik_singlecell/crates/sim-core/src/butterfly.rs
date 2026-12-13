//! Single-cell interventions applied to a paused, downloaded fork.
//!
//! An intervention is first resolved against the state it will change: random choices are made,
//! destinations and free slots are found, and the exact before and after values are recorded. The
//! resulting [`InterventionRecord`] is what previews, replays, videos and saved experiments share;
//! applying it to the same state always makes the same change.
use crate::checkpoint::{genome_of, hidden_ext_of, is_alive, set_genome, set_hidden_ext, wrap};
use crate::layout::{ALIVE_BIT, RNN_ADHESION_OUTPUTS, fresh_cell_id, pcg4d, unpack2x16snorm};
use crate::{EngineState, SimConfig};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Which weight of the genome a mutation changes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WeightChoice {
    /// The thrust output's connection from the neuron with the strongest activation at the fork.
    Thrust,
    /// A random weight of the core block (the network without its contact and adhesion parts).
    Random { seed: u64 },
    /// One byte of the genome, counted from the start.
    Index { index: usize },
}

/// What the user asks for, before it is resolved against a state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Intervention {
    /// Displace by `[dx, dy]` cell diameters, keeping everything else.
    Nudge { dx: f32, dy: f32 },
    /// Place at a world position, keeping everything else.
    Move { to: [f32; 2] },
    /// Turn the polarity vector counter-clockwise, keeping its length. Velocity is untouched.
    Rotate { degrees: f32 },
    /// Add `delta` to one signed weight byte, saturating at the i8 range.
    MutateWeight { choice: WeightChoice, delta: i8 },
    /// Add `delta` to one of the four adhesion output biases: 0..2 are the adhesion values X, Y and
    /// Z, 3 is the polarity bias.
    MutateAdhesion { channel: u8, delta: i8 },
    /// Remove immediately, without releasing a corpse or energy.
    Kill,
    /// Copy into a free slot `[dx, dy]` cell diameters away, with its own id and the same lineage.
    Clone { dx: f32, dy: f32 },
}

/// The exact change, as resolved against the fork state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Change {
    Moved { from: [f32; 2], to: [f32; 2] },
    Rotated { from: [f32; 2], to: [f32; 2] },
    /// `index` counts bytes from the start of the genome.
    Weight { index: usize, before: i8, after: i8 },
    Removed,
    Added { slot: u32, id: u32, pos: [f32; 2] },
}

/// The cell an intervention targets, as the user saw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Target {
    pub tick: u32,
    pub slot: u32,
    pub cell_id: u32,
}

/// A resolved intervention: replaying it on the state at `tick` makes exactly `change`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterventionRecord {
    pub tick: u32,
    pub slot: u32,
    pub cell_id: u32,
    /// Position of the cell before the change.
    pub position: [f32; 2],
    pub action: Intervention,
    pub change: Change,
}

const ADHESION_NAMES: [&str; RNN_ADHESION_OUTPUTS as usize] =
    ["adhesion X", "adhesion Y", "adhesion Z", "polarity bias"];

impl InterventionRecord {
    /// One line for people, e.g. "Rotated one cell by 1°". The cell is in `slot` and `cell_id`.
    pub fn describe(&self) -> String {
        match (self.action, self.change) {
            (Intervention::Nudge { dx, dy }, _) => {
                format!("Nudged one cell by {} of its diameter", percent(dx.hypot(dy)))
            }
            (Intervention::Move { .. }, Change::Moved { from, to }) => format!(
                "Moved one cell from ({:.1}, {:.1}) to ({:.1}, {:.1})",
                from[0], from[1], to[0], to[1]
            ),
            (Intervention::Rotate { degrees }, _) => {
                format!("Rotated one cell by {}°", trim(f64::from(degrees)))
            }
            (Intervention::MutateAdhesion { channel, .. }, Change::Weight { before, after, .. }) => {
                let name = ADHESION_NAMES.get(usize::from(channel)).unwrap_or(&"adhesion");
                format!("Changed the {name} bias of one cell: {before} → {after}")
            }
            (_, Change::Weight { index, before, after }) => {
                format!("Changed neural weight {index} of one cell: {before} → {after}")
            }
            (_, Change::Removed) => "Removed one cell".to_owned(),
            (_, Change::Added { .. }) => "Cloned one cell".to_owned(),
            _ => "Changed one cell".to_owned(),
        }
    }

    /// Where the change happened, for highlights: the new position for moves and clones.
    pub fn focus(&self) -> [f32; 2] {
        match self.change {
            Change::Moved { to, .. } => to,
            Change::Added { pos, .. } => pos,
            _ => self.position,
        }
    }
}

fn percent(diameters: f32) -> String {
    format!("{}%", trim(f64::from(diameters) * 100.0))
}

/// Up to three decimals, without trailing zeros.
fn trim(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn wrapped(cfg: &SimConfig, p: [f32; 2]) -> [f32; 2] {
    let g = cfg.grid_size as f32;
    [wrap(p[0], g), wrap(p[1], g)]
}

fn genome_byte(state: &EngineState, slot: usize, index: usize) -> i8 {
    genome_of(state, slot)[index / 4].to_le_bytes()[index % 4] as i8
}

fn set_genome_byte(state: &mut EngineState, slot: usize, index: usize, value: i8) {
    let mut genome = genome_of(state, slot);
    let mut bytes = genome[index / 4].to_le_bytes();
    bytes[index % 4] = value as u8;
    genome[index / 4] = u32::from_le_bytes(bytes);
    set_genome(state, slot, &genome);
}

/// Thrust output's connection from the strongest current hidden activation (as in Phase 0).
fn thrust_index(state: &EngineState, slot: usize) -> usize {
    let neuron = state.cells[slot]
        .hidden_packed
        .into_iter()
        .chain(hidden_ext_of(state, slot))
        .flat_map(unpack2x16snorm)
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map_or(0, |(i, _)| i);
    state.shape.offsets().w_out as usize * 4 + neuron
}

/// Byte offset of an adhesion output bias.
pub fn adhesion_bias_index(state: &EngineState, channel: u8) -> Result<usize> {
    ensure!(
        u32::from(channel) < RNN_ADHESION_OUTPUTS,
        "adhesion channel {channel} is not in 0..{RNN_ADHESION_OUTPUTS}"
    );
    Ok(state.shape.offsets().x_b as usize * 4 + usize::from(channel))
}

fn mutated(before: i8, delta: i8) -> i8 {
    let after = before.saturating_add(delta);
    // A step that saturates still changes the weight, in the other direction.
    if after == before && delta != 0 { before.saturating_sub(delta.signum()) } else { after }
}

/// The live cell `target` names, or why it no longer exists.
fn live_target(state: &EngineState, target: &Target) -> Result<usize> {
    ensure!(
        state.tick == target.tick,
        "the selection is from tick {}, the world is at tick {}",
        target.tick,
        state.tick
    );
    let slot = target.slot as usize;
    ensure!(
        state.cells.get(slot).is_some_and(is_alive),
        "slot {slot} holds no live cell"
    );
    ensure!(
        state.cell_ids[slot] == target.cell_id,
        "slot {slot} now holds cell #{}, not #{}",
        state.cell_ids[slot],
        target.cell_id
    );
    Ok(slot)
}

/// Works out exactly what `action` would change, without changing anything.
pub fn resolve(
    state: &EngineState,
    cfg: &SimConfig,
    target: &Target,
    action: Intervention,
) -> Result<InterventionRecord> {
    let slot = live_target(state, target)?;
    let source = state.cells[slot];
    let diameters = |dx: f32, dy: f32| {
        ensure!(dx.is_finite() && dy.is_finite(), "invalid displacement");
        let d = cfg.cell_diameter_texels;
        Ok(wrapped(cfg, [source.pos[0] + dx * d, source.pos[1] + dy * d]))
    };
    let change = match action {
        Intervention::Nudge { dx, dy } => {
            let to = diameters(dx, dy)?;
            ensure!(to != source.pos, "the displacement rounds to zero");
            Change::Moved { from: source.pos, to }
        }
        Intervention::Move { to } => {
            ensure!(to.iter().all(|v| v.is_finite()), "invalid destination");
            let to = wrapped(cfg, to);
            ensure!(to != source.pos, "the cell is already there");
            Change::Moved { from: source.pos, to }
        }
        Intervention::Rotate { degrees } => {
            ensure!(degrees.is_finite(), "invalid angle");
            let (s, c) = f64::from(degrees).to_radians().sin_cos();
            let [x, y] = source.polarity.map(f64::from);
            let to = [(c * x - s * y) as f32, (s * x + c * y) as f32];
            ensure!(to != source.polarity, "the rotation rounds to zero or the cell has no polarity");
            Change::Rotated { from: source.polarity, to }
        }
        Intervention::MutateWeight { choice, delta } => {
            ensure!(delta != 0, "the change is zero");
            let bytes = state.shape.weight_words() as usize * 4;
            let index = match choice {
                WeightChoice::Thrust => thrust_index(state, slot),
                WeightChoice::Random { seed } => {
                    let core = state.shape.core_weight_words() as usize * 4;
                    let r = pcg4d([seed as u32, (seed >> 32) as u32, target.cell_id, 0xB077]);
                    r[0] as usize % core
                }
                WeightChoice::Index { index } => index,
            };
            ensure!(index < bytes, "weight {index} is outside the genome of {bytes} bytes");
            let before = genome_byte(state, slot, index);
            Change::Weight { index, before, after: mutated(before, delta) }
        }
        Intervention::MutateAdhesion { channel, delta } => {
            ensure!(delta != 0, "the change is zero");
            let index = adhesion_bias_index(state, channel)?;
            let before = genome_byte(state, slot, index);
            Change::Weight { index, before, after: mutated(before, delta) }
        }
        Intervention::Kill => Change::Removed,
        Intervention::Clone { dx, dy } => {
            let dst = state
                .cells
                .iter()
                .position(|c| !is_alive(c))
                .context("the world is full: a clone would have to replace a living cell")?;
            Change::Added {
                slot: dst as u32,
                id: fresh_cell_id(state.tick, dst as u32),
                pos: diameters(dx, dy)?,
            }
        }
    };
    Ok(InterventionRecord {
        tick: state.tick,
        slot: target.slot,
        cell_id: target.cell_id,
        position: source.pos,
        action,
        change,
    })
}

/// Makes the change `record` describes. Fails without changing anything if `state` is not the
/// state it was resolved against.
pub fn apply(state: &mut EngineState, record: &InterventionRecord) -> Result<()> {
    let target = Target { tick: record.tick, slot: record.slot, cell_id: record.cell_id };
    let slot = live_target(state, &target)?;
    ensure!(state.cells[slot].pos == record.position, "the cell has moved since");
    match record.change {
        Change::Moved { to, .. } => state.cells[slot].pos = to,
        Change::Rotated { from, to } => {
            ensure!(state.cells[slot].polarity == from, "the cell has turned since");
            state.cells[slot].polarity = to;
        }
        Change::Weight { index, before, after } => {
            ensure!(
                genome_byte(state, slot, index) == before,
                "weight {index} is no longer {before}"
            );
            set_genome_byte(state, slot, index, after);
        }
        Change::Removed => {
            state.cells[slot].flags_color &= !ALIVE_BIT;
            state.stats.live_count -= 1;
            state.stats.free_count = state.cells.len() as u32 - state.stats.live_count;
        }
        Change::Added { slot: dst, id, pos } => {
            let dst = dst as usize;
            if state.cells.get(dst).is_none_or(is_alive) {
                bail!("slot {dst} is no longer free");
            }
            let genome = genome_of(state, slot);
            let extra = hidden_ext_of(state, slot);
            state.cells[dst] = state.cells[slot];
            state.cells[dst].pos = pos;
            state.cell_ids[dst] = id;
            state.adhesion[dst] = state.adhesion[slot];
            set_genome(state, dst, &genome);
            set_hidden_ext(state, dst, &extra);
            state.stats.live_count += 1;
            state.stats.free_count = state.cells.len() as u32 - state.stats.live_count;
        }
    }
    Ok(())
}

/// Live slot nearest to `point` (wrapped), for picking a target without the dashboard.
pub fn nearest_live_slot(state: &EngineState, cfg: &SimConfig, point: [f32; 2]) -> Option<u32> {
    let g = cfg.grid_size as f32;
    let d = |a: f32, b: f32| {
        let d = (a - b).abs() % g;
        d.min(g - d)
    };
    state
        .cells
        .iter()
        .enumerate()
        .filter(|(_, c)| is_alive(c))
        .min_by(|(_, a), (_, b)| {
            let da = d(a.pos[0], point[0]).hypot(d(a.pos[1], point[1]));
            let db = d(b.pos[0], point[0]).hypot(d(b.pos[1], point[1]));
            da.total_cmp(&db)
        })
        .map(|(i, _)| i as u32)
}

/// The target naming the cell in `slot` right now.
pub fn target_of(state: &EngineState, slot: u32) -> Result<Target> {
    let cell = state.cells.get(slot as usize).filter(|c| is_alive(c));
    ensure!(cell.is_some(), "slot {slot} holds no live cell");
    Ok(Target { tick: state.tick, slot, cell_id: state.cell_ids[slot as usize] })
}

/// The kinds of change [`RandomTries`] chooses from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TryKind {
    Nudge,
    Move,
    Rotate,
    Weight,
    Adhesion,
    Kill,
    Clone,
}

impl TryKind {
    pub const ALL: [TryKind; 7] = [
        TryKind::Nudge,
        TryKind::Move,
        TryKind::Rotate,
        TryKind::Weight,
        TryKind::Adhesion,
        TryKind::Kill,
        TryKind::Clone,
    ];

    pub fn name(self) -> &'static str {
        match self {
            TryKind::Nudge => "nudge",
            TryKind::Move => "move",
            TryKind::Rotate => "rotate",
            TryKind::Weight => "weight",
            TryKind::Adhesion => "adhesion",
            TryKind::Kill => "kill",
            TryKind::Clone => "clone",
        }
    }

    pub fn of(action: &Intervention) -> Self {
        match action {
            Intervention::Nudge { .. } => TryKind::Nudge,
            Intervention::Move { .. } => TryKind::Move,
            Intervention::Rotate { .. } => TryKind::Rotate,
            Intervention::MutateWeight { .. } => TryKind::Weight,
            Intervention::MutateAdhesion { .. } => TryKind::Adhesion,
            Intervention::Kill => TryKind::Kill,
            Intervention::Clone { .. } => TryKind::Clone,
        }
    }
}

impl std::str::FromStr for TryKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        TryKind::ALL
            .into_iter()
            .find(|k| k.name().eq_ignore_ascii_case(s.trim()))
            .ok_or_else(|| {
                let names: Vec<_> = TryKind::ALL.iter().map(|k| k.name()).collect();
                format!("unknown kind '{s}', expected one of {}", names.join(", "))
            })
    }
}

/// Reproducible random changes to random live cells of one fork state.
///
/// Try `index` depends only on the seed, the state and the kinds, never on which tries were drawn
/// before it, so any number of workers can draw tries in any order. Sizes are log-uniform, so a
/// run covers changes from imperceptible to large:
///
/// - nudge: 0.1% to 100% of a diameter in a random direction;
/// - move: 1 to 20 diameters away;
/// - rotate: 0.1° to 30° either way;
/// - weight: a random core weight, changed by ±1 to ±8;
/// - adhesion: a random adhesion or polarity bias, changed by ±1 to ±8;
/// - kill;
/// - clone: one diameter away in a random direction.
#[derive(Clone, Debug)]
pub struct RandomTries {
    seed: u64,
    tick: u32,
    live: Vec<u32>,
    kinds: Vec<TryKind>,
}

impl RandomTries {
    /// Kinds that cannot apply to `state` are left out: adhesion when contact adhesion is off,
    /// clone when the world is full.
    pub fn new(state: &EngineState, cfg: &SimConfig, seed: u64, kinds: &[TryKind]) -> Result<Self> {
        let live: Vec<u32> = (0..state.cells.len() as u32)
            .filter(|&slot| is_alive(&state.cells[slot as usize]))
            .collect();
        ensure!(!live.is_empty(), "the world has no live cell to change");
        let mut kinds = kinds.to_vec();
        kinds.sort_unstable();
        kinds.dedup();
        let full = live.len() == state.cells.len();
        kinds.retain(|k| match k {
            TryKind::Adhesion => cfg.adhesion,
            TryKind::Clone => !full,
            _ => true,
        });
        ensure!(
            !kinds.is_empty(),
            "none of the chosen kinds can apply (adhesion needs contact adhesion, clone a free slot)"
        );
        Ok(Self { seed, tick: state.tick, live, kinds })
    }

    /// The kinds tries choose from, after leaving out those that cannot apply.
    pub fn kinds(&self) -> &[TryKind] {
        &self.kinds
    }

    /// Try `index`: a live cell of `state` and what to change about it.
    pub fn get(&self, state: &EngineState, cfg: &SimConfig, index: u32) -> Result<(Target, Intervention)> {
        ensure!(state.tick == self.tick, "the tries were drawn for tick {}", self.tick);
        let mut draw = Draw { key: [self.seed as u32, (self.seed >> 32) as u32 ^ 0x52a9_d1e3, index], n: 0 };
        let slot = self.live[draw.below(self.live.len())];
        let target = target_of(state, slot)?;
        let kind = self.kinds[draw.below(self.kinds.len())];
        let delta = |draw: &mut Draw| (1 + draw.below(8) as i8) * draw.sign() as i8;
        let action = match kind {
            TryKind::Nudge => {
                let d = significant(draw.log_uniform(0.001, 1.0));
                let (s, c) = draw.direction();
                Intervention::Nudge { dx: (d * c) as f32, dy: (d * s) as f32 }
            }
            TryKind::Move => {
                let d = (draw.log_uniform(1.0, 20.0) * 100.0).round() / 100.0;
                let (s, c) = draw.direction();
                let r = d * f64::from(cfg.cell_diameter_texels);
                let p = state.cells[slot as usize].pos.map(f64::from);
                Intervention::Move { to: wrapped(cfg, [(p[0] + r * c) as f32, (p[1] + r * s) as f32]) }
            }
            TryKind::Rotate => {
                let degrees = (draw.log_uniform(0.1, 30.0) * 100.0).round() / 100.0 * draw.sign();
                Intervention::Rotate { degrees: degrees as f32 }
            }
            TryKind::Weight => Intervention::MutateWeight {
                choice: WeightChoice::Random { seed: u64::from(draw.next()) },
                delta: delta(&mut draw),
            },
            TryKind::Adhesion => Intervention::MutateAdhesion {
                channel: draw.below(RNN_ADHESION_OUTPUTS as usize) as u8,
                delta: delta(&mut draw),
            },
            TryKind::Kill => Intervention::Kill,
            TryKind::Clone => {
                let (s, c) = draw.direction();
                let r = |v: f64| ((v * 1000.0).round() / 1000.0) as f32;
                Intervention::Clone { dx: r(c), dy: r(s) }
            }
        };
        Ok((target, action))
    }
}

/// A stream of hashed numbers for one try.
struct Draw {
    key: [u32; 3],
    n: u32,
}

impl Draw {
    fn next(&mut self) -> u32 {
        let r = pcg4d([self.key[0], self.key[1], self.key[2], self.n]);
        self.n += 1;
        r[0]
    }

    /// Uniform in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        ((u64::from(self.next()) * n as u64) >> 32) as usize
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.next()) / 4_294_967_296.0
    }

    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo * (hi / lo).powf(self.unit())
    }

    fn sign(&mut self) -> f64 {
        if self.next() & 1 == 0 { 1.0 } else { -1.0 }
    }

    /// Sine and cosine of a whole number of degrees.
    fn direction(&mut self) -> (f64, f64) {
        (self.below(360) as f64).to_radians().sin_cos()
    }
}

/// `v` rounded to three significant digits.
fn significant(v: f64) -> f64 {
    let scale = 10f64.powi(2 - v.abs().log10().floor() as i32);
    (v * scale).round() / scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cell, RnnShape, SimStats, layout::pack2x16snorm};

    fn fixture() -> (EngineState, SimConfig) {
        let cfg = SimConfig::search_default();
        let shape = RnnShape::new(16, 16).unwrap();
        let mut state = EngineState {
            shape,
            cells: vec![Cell::default(); 3],
            weights_lo: vec![0; shape.weight_words() as usize * 2],
            weights_hi: vec![0x7f7f7f7f; shape.weight_words() as usize],
            hidden_ext: vec![0; shape.hidden_ext_words() as usize * 3],
            cell_ids: vec![0, 0, 1234],
            adhesion: vec![0, 0, 42],
            stats: SimStats { live_count: 1, free_count: 2, ..Default::default() },
            ..Default::default()
        };
        state.cells[2].flags_color = ALIVE_BIT;
        state.cells[2].pos = [cfg.grid_size as f32 - 0.5, 4.];
        state.cells[2].polarity = [1., 0.];
        state.hidden_ext[2] = pack2x16snorm(0., -1.);
        (state, cfg)
    }

    const CELL: Target = Target { tick: 0, slot: 2, cell_id: 1234 };

    fn run(state: &mut EngineState, cfg: &SimConfig, action: Intervention) -> Result<Change> {
        let record = resolve(state, cfg, &CELL, action)?;
        apply(state, &record)?;
        Ok(record.change)
    }

    #[test]
    fn one_signed_byte_in_the_thrust_row_changes() {
        let (mut state, cfg) = fixture();
        let before = state.clone();
        let action = Intervention::MutateWeight { choice: WeightChoice::Thrust, delta: 1 };
        let change = run(&mut state, &cfg, action).unwrap();
        let Change::Weight { index, before: 127, after: 126 } = change else { panic!() };
        assert_eq!(index, state.shape.offsets().w_out as usize * 4 + 9);
        let mut expected = before.weights_hi;
        expected[index / 4] -= 1 << (8 * (index % 4));
        assert_eq!(state.weights_hi, expected);
        assert_eq!(state.weights_lo, before.weights_lo);
    }

    #[test]
    fn random_and_explicit_weights_resolve_once_and_replay_exactly() {
        let (state, cfg) = fixture();
        let action = Intervention::MutateWeight { choice: WeightChoice::Random { seed: 7 }, delta: -3 };
        let a = resolve(&state, &cfg, &CELL, action).unwrap();
        assert_eq!(a, resolve(&state, &cfg, &CELL, action).unwrap());
        let Change::Weight { index, before: 127, after: 124 } = a.change else { panic!() };
        assert!(index < state.shape.core_weight_words() as usize * 4);
        let bytes = state.shape.weight_words() as usize * 4;
        let past = Intervention::MutateWeight { choice: WeightChoice::Index { index: bytes }, delta: 1 };
        assert!(resolve(&state, &cfg, &CELL, past).is_err());
        let mut edited = state.clone();
        apply(&mut edited, &a).unwrap();
        assert!(apply(&mut edited, &a).is_err(), "a record only applies to its own state");
    }

    #[test]
    fn adhesion_bias_is_the_last_genome_word() {
        let (mut state, cfg) = fixture();
        let change = run(&mut state, &cfg, Intervention::MutateAdhesion { channel: 3, delta: -2 }).unwrap();
        let words = state.shape.weight_words() as usize;
        assert_eq!(change, Change::Weight { index: words * 4 - 1, before: 127, after: 125 });
        assert_eq!(genome_of(&state, 2)[words - 1], 0x7d7f7f7f);
        let bad = Intervention::MutateAdhesion { channel: 4, delta: 1 };
        assert!(resolve(&state, &cfg, &CELL, bad).is_err());
    }

    #[test]
    fn rotation_keeps_length_and_velocity() {
        let (mut state, cfg) = fixture();
        state.cells[2].vel = [0.25, -0.5];
        let mut expected = state.cells[2];
        run(&mut state, &cfg, Intervention::Rotate { degrees: 90. }).unwrap();
        let p = state.cells[2].polarity;
        assert!(p[0].abs() < 1e-7 && (p[1] - 1.).abs() < 1e-7);
        expected.polarity = p;
        assert_eq!(bytemuck::bytes_of(&state.cells[2]), bytemuck::bytes_of(&expected));
        let one = resolve(&state, &cfg, &CELL, Intervention::Rotate { degrees: 1. }).unwrap();
        let Change::Rotated { from, to } = one.change else { panic!() };
        assert!((from[0].hypot(from[1]) - to[0].hypot(to[1])).abs() < 1e-6);
        assert_eq!(one.describe(), "Rotated one cell by 1°");
    }

    #[test]
    fn clone_copies_across_shards_and_never_replaces_residents() {
        let (mut state, cfg) = fixture();
        let clone = Intervention::Clone { dx: 1., dy: 0. };
        run(&mut state, &cfg, clone).unwrap();
        assert_eq!(state.cells[0].pos, [0.5, 4.]);
        assert_eq!(genome_of(&state, 0), genome_of(&state, 2));
        assert_eq!(hidden_ext_of(&state, 0), hidden_ext_of(&state, 2));
        assert_eq!(state.adhesion[0], 42);
        assert_eq!(state.cells[0].lineage_id, state.cells[2].lineage_id);
        assert_ne!(state.cell_ids[0], state.cell_ids[2]);
        run(&mut state, &cfg, clone).unwrap();
        assert!(run(&mut state, &cfg, clone).is_err());
        assert_eq!(state.stats.live_count, 3);
        assert_eq!(state.stats.free_count, 0);
    }

    #[test]
    fn nudge_wraps_and_stale_or_dead_targets_are_rejected() {
        let (mut state, cfg) = fixture();
        let mut expected = state.cells[2];
        expected.pos = [0.5, 4.];
        run(&mut state, &cfg, Intervention::Nudge { dx: 1., dy: 0. }).unwrap();
        assert_eq!(bytemuck::bytes_of(&state.cells[2]), bytemuck::bytes_of(&expected));
        let wrong_id = Target { cell_id: 99, ..CELL };
        assert!(resolve(&state, &cfg, &wrong_id, Intervention::Kill).is_err());
        let wrong_tick = Target { tick: 5, ..CELL };
        assert!(resolve(&state, &cfg, &wrong_tick, Intervention::Kill).is_err());
        run(&mut state, &cfg, Intervention::Kill).unwrap();
        assert_eq!(state.stats.live_count, 0);
        assert_eq!(state.stats.free_count, 3);
        assert!(run(&mut state, &cfg, Intervention::Kill).is_err());
    }

    #[test]
    fn records_survive_json() {
        let (state, cfg) = fixture();
        for action in [
            Intervention::Nudge { dx: 0.01, dy: 0. },
            Intervention::Move { to: [3., 4.] },
            Intervention::Rotate { degrees: 1. },
            Intervention::MutateWeight { choice: WeightChoice::Random { seed: 3 }, delta: 1 },
            Intervention::MutateAdhesion { channel: 2, delta: 1 },
            Intervention::Kill,
            Intervention::Clone { dx: 1., dy: 0. },
        ] {
            let record = resolve(&state, &cfg, &CELL, action).unwrap();
            let text = serde_json::to_string(&record).unwrap();
            assert_eq!(serde_json::from_str::<InterventionRecord>(&text).unwrap(), record);
            assert!(!record.describe().is_empty());
        }
    }

    #[test]
    fn random_tries_are_reproducible_live_and_cover_every_kind() {
        let (mut state, mut cfg) = fixture();
        cfg.adhesion = true;
        state.cells[0] = state.cells[2];
        state.cells[0].pos = [10., 10.];
        state.cell_ids[0] = 77;
        state.stats.live_count = 2;
        state.stats.free_count = 1;
        let tries = RandomTries::new(&state, &cfg, 9, &TryKind::ALL).unwrap();
        assert_eq!(tries.kinds(), TryKind::ALL);
        let all: Vec<_> = (0..400).map(|i| tries.get(&state, &cfg, i).unwrap()).collect();
        // Drawing backwards gives the same tries: each depends on its index alone.
        for i in (0..400).rev() {
            assert_eq!(tries.get(&state, &cfg, i).unwrap(), all[i as usize]);
        }
        let other = RandomTries::new(&state, &cfg, 10, &TryKind::ALL).unwrap();
        assert_ne!(other.get(&state, &cfg, 0).unwrap(), all[0]);
        let mut seen = std::collections::BTreeSet::new();
        let mut slots = std::collections::BTreeSet::new();
        for (target, action) in &all {
            assert!(is_alive(&state.cells[target.slot as usize]));
            slots.insert(target.slot);
            seen.insert(TryKind::of(action));
            let record = resolve(&state, &cfg, target, *action).unwrap();
            assert!(!record.describe().is_empty());
            match *action {
                Intervention::Nudge { dx, dy } => assert!((0.000_99..=1.0).contains(&dx.hypot(dy))),
                Intervention::Rotate { degrees } => assert!((0.1..=30.0).contains(&degrees.abs())),
                Intervention::MutateWeight { delta, .. } | Intervention::MutateAdhesion { delta, .. } => {
                    assert!((1..=8).contains(&delta.abs()))
                }
                _ => {}
            }
        }
        assert_eq!(seen.len(), TryKind::ALL.len());
        assert_eq!(slots, [0, 2].into());
    }

    #[test]
    fn random_tries_leave_out_kinds_that_cannot_apply() {
        let (mut state, mut cfg) = fixture();
        cfg.adhesion = false;
        let tries = RandomTries::new(&state, &cfg, 1, &[TryKind::Adhesion, TryKind::Kill]).unwrap();
        assert_eq!(tries.kinds(), [TryKind::Kill]);
        assert!(RandomTries::new(&state, &cfg, 1, &[TryKind::Adhesion]).is_err());
        for c in &mut state.cells {
            c.flags_color = ALIVE_BIT;
        }
        let tries = RandomTries::new(&state, &cfg, 1, &[TryKind::Clone, TryKind::Rotate]).unwrap();
        assert_eq!(tries.kinds(), [TryKind::Rotate]);
        assert_eq!("Weight".parse::<TryKind>().unwrap(), TryKind::Weight);
        assert!("teleport".parse::<TryKind>().is_err());
    }
}
