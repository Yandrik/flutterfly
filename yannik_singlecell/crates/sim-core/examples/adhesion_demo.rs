//! Contact adhesion without evolution: cells with hand-made genomes that do nothing but show fixed
//! adhesion values and wander a little, so that what the physics alone does can be watched.
//!
//! ```sh
//! cargo run --release -p sim-core --example adhesion_demo -- sort /tmp/sort
//! ```
//!
//! writes a checkpoint (`.flf`) at tick 0 and at a few later ticks; open them in the viewer or
//! render them with `sim-server render-crops`. Scenarios:
//!
//! - `sort`: two kinds that stick to their own much more than to the other, mixed at random.
//! - `engulf`: a sticky and a less sticky kind, mixed at random.
//! - `chains`: one kind that is sticky at its poles.
//! - `sheets`: one kind that is sticky at its sides.
//! - `weave`: two kinds that stick to each other and not to their own (`adhesion_complement`),
//!   mixed at random.

use std::f32::consts::TAU;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use sim_core::layout::{pack2x16snorm, pack4xi8, pack_flags_color, pcg4d};
use sim_core::{Cell, GpuContext, SimConfig, SimEngine, save_checkpoint};

/// One kind of cell: adhesion values, polarity bias, forward thrust and hue.
#[derive(Clone, Copy)]
struct Kind {
    adhesion: [f32; 3],
    polarity: f32,
    thrust: f32,
    hue: f32,
}

struct Scenario {
    kinds: Vec<Kind>,
    cells: usize,
    /// Cells per cell area when the scenario starts.
    density: f32,
    base: f32,
    strength: f32,
    /// Opposites attract on the third adhesion value.
    complement: bool,
    ticks: Vec<u32>,
}

fn scenario(name: &str) -> Result<Scenario> {
    let kind = |adhesion: [f32; 3], polarity: f32, thrust: f32, hue: f32| Kind {
        adhesion,
        polarity,
        thrust,
        hue,
    };
    Ok(match name {
        "sort" => Scenario {
            kinds: vec![
                kind([0.6, 0.0, 0.0], 0.0, 0.6, 0.0),
                kind([-0.6, 0.0, 0.0], 0.0, 0.6, 0.5),
            ],
            cells: 3000,
            density: 1.1,
            base: 0.45,
            strength: 0.3,
            complement: false,
            ticks: vec![1000, 5000, 20000, 60000],
        },
        "engulf" => Scenario {
            kinds: vec![
                kind([0.95, 0.0, 0.0], 0.0, 0.4, 0.0),
                kind([0.45, 0.0, 0.0], 0.0, 0.4, 0.5),
            ],
            cells: 3000,
            density: 1.1,
            base: 0.0,
            strength: 0.12,
            complement: false,
            ticks: vec![1000, 5000, 20000, 60000],
        },
        "chains" => Scenario {
            kinds: vec![kind([0.9, 0.0, 0.0], 0.95, 0.3, 0.1)],
            cells: 2500,
            density: 0.25,
            base: 0.0,
            strength: 0.4,
            complement: false,
            ticks: vec![1000, 5000, 20000],
        },
        "sheets" => Scenario {
            kinds: vec![kind([0.9, 0.0, 0.0], -0.95, 0.3, 0.6)],
            cells: 2500,
            density: 0.25,
            base: 0.0,
            strength: 0.4,
            complement: false,
            ticks: vec![1000, 5000, 20000],
        },
        "weave" => Scenario {
            kinds: vec![
                kind([0.0, 0.0, 0.9], 0.0, 0.6, 0.3),
                kind([0.0, 0.0, -0.9], 0.0, 0.6, 0.78),
            ],
            cells: 3000,
            density: 1.1,
            base: 0.0,
            strength: 0.3,
            complement: true,
            ticks: vec![1000, 5000, 20000],
        },
        other => bail!("unknown scenario {other:?}; try sort, engulf, chains, sheets or weave"),
    })
}

/// The int8 weight whose readout `tanh` gives `value`.
fn bias(value: f32) -> i8 {
    let y = value.clamp(-0.999, 0.999).atanh();
    (y / 4.0 * 127.0).round().clamp(-127.0, 127.0) as i8
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(name), Some(out)) = (args.next(), args.next()) else {
        bail!("usage: adhesion_demo <sort|engulf|chains|sheets|weave> <out-dir> [gpu]");
    };
    let gpu_index = args.next().map_or(Ok(0), |s| s.parse()).context("gpu index")?;
    let out = PathBuf::from(out);
    let plan = scenario(&name)?;

    // No metabolism, no births, no deaths: only motion.
    let cfg = SimConfig {
        preset_name: format!("adhesion_demo_{name}"),
        grid_size: 256,
        max_cells: 8192,
        target_pop: plan.cells as u32,
        initial_pop: plan.cells as u32,
        adhesion: true,
        adhesion_base: plan.base,
        adhesion_strength: plan.strength,
        adhesion_complement: plan.complement,
        contact_inhibition: 0.0,
        cost_adhesion: 0.0,
        cost_basal: 0.0,
        cost_age_factor: 0.0,
        cost_move: 0.0,
        cost_emit: 0.0,
        polarity_relax: 0.0,
        thermostat_gamma: 0.0,
        ..SimConfig::search_default()
    };
    let gpu = GpuContext::new_headless(gpu_index)?;
    let mut sim = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    let shape = sim.rnn_shape();
    let mut state = sim.download_state();
    let slots = state.cells.len();
    let lo = slots.div_ceil(2);

    // Everything in a disc at the scenario's density.
    let centre = cfg.grid_size as f32 * 0.5;
    let radius =
        (plan.cells as f32 / (std::f32::consts::PI * plan.density)).sqrt() * cfg.cell_diameter_texels;
    state.cells.fill(Cell::default());
    state.weights_lo.fill(0);
    state.weights_hi.fill(0);
    state.hidden_ext.fill(0);
    state.adhesion.fill(0);
    let thrust_word = shape.core_weight_words() as usize - 4; // biases of outputs 0..3
    let adhesion_word = shape.weight_words() as usize - 1; // biases of the adhesion outputs
    for slot in 0..plan.cells {
        let r = pcg4d([cfg.seed as u32, 0xD3E0, slot as u32, 0]).map(|v| (v >> 8) as f32 / 16_777_216.0);
        let kind = plan.kinds[slot % plan.kinds.len()];
        let (sin, cos) = (TAU * r[1]).sin_cos();
        let (psin, pcos) = (TAU * r[2]).sin_cos();
        let [red, green, blue] = sim_core::layout::hsv_to_rgb(kind.hue, 0.85, 0.8);
        state.cells[slot] = Cell {
            pos: [centre + radius * r[0].sqrt() * cos, centre + radius * r[0].sqrt() * sin],
            polarity: [pcos, psin],
            energy: 1.0,
            lineage_id: (kind.hue * 4_294_967_296.0) as u32,
            flags_color: pack_flags_color(red, green, blue, true),
            traits_packed: [pack2x16snorm(0.0, 0.0), pack2x16snorm(1.0, 0.0)],
            ..Cell::default()
        };
        let [a, b, c] = kind.adhesion.map(bias);
        let genome = [
            (thrust_word, pack4xi8([bias(kind.thrust), 0, 0, 0])),
            (adhesion_word, pack4xi8([a, b, c, bias(kind.polarity)])),
        ];
        for (word, value) in genome {
            if slot < lo {
                state.weights_lo[word * lo + slot] = value;
            } else {
                state.weights_hi[word * (slots - lo) + slot - lo] = value;
            }
        }
    }
    state.stats.live_count = plan.cells as u32;
    state.stats.free_count = (slots - plan.cells) as u32;
    sim.upload_state(&state)?;

    std::fs::create_dir_all(&out)?;
    let save = |sim: &SimEngine| -> Result<()> {
        let path = out.join(format!("{name}_t{:06}.flf", sim.tick()));
        save_checkpoint(sim, &gpu.info.name, "", &path)?;
        let stats = sim.read_stats();
        println!("{} live={} non_finite={}", path.display(), stats.live_count, stats.non_finite_count);
        Ok(())
    };
    save(&sim)?;
    for tick in plan.ticks {
        sim.step(tick - sim.tick());
        save(&sim)?;
    }
    Ok(())
}
