//! Can a body of bonded cells move? Hand-made cells that all push the same way, in discs of
//! different sizes, and a packed disc of cells that push at random.
//!
//! ```sh
//! cargo run --release -p sim-core --example motion_demo -- swim /tmp/swim
//! cargo run --release -p sim-core --example motion_demo -- calm /tmp/calm
//! ```
//!
//! `swim` prints, per disc, how fast its centre travels compared with a single cell and whether it
//! holds together. `calm` prints how much a packed tissue jitters. Both take the contact stiffness
//! and the strongest pull as optional third and fourth arguments.

use std::f32::consts::TAU;
use std::path::PathBuf;

use anyhow::{Result, bail};
use sim_core::layout::{pack2x16snorm, pack4xi8, pack_flags_color, pcg4d};
use sim_core::{Cell, GpuContext, SimConfig, SimEngine, save_checkpoint};

/// The int8 weight whose readout `tanh` gives `value`.
fn bias(value: f32) -> i8 {
    let y = value.clamp(-0.999, 0.999).atanh();
    (y / 4.0 * 127.0).round().clamp(-127.0, 127.0) as i8
}

struct Body {
    /// A hexagonal packing around a centre cell, or a random disc.
    cells: Vec<[f32; 2]>,
    /// Heading of every cell, or none for random headings.
    heading: Option<[f32; 2]>,
}

fn hex_disc(centre: [f32; 2], rings: i32, dc: f32) -> Vec<[f32; 2]> {
    let mut cells = Vec::new();
    for q in -rings..=rings {
        for r in (-rings).max(-q - rings)..=rings.min(-q + rings) {
            let x = dc * (q as f32 + 0.5 * r as f32);
            let y = dc * 0.866_025_4 * r as f32;
            cells.push([centre[0] + x, centre[1] + y]);
        }
    }
    cells
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(name), Some(out)) = (args.next(), args.next()) else {
        bail!("usage: motion_demo <swim|calm> <out-dir> [contact stiffness] [strongest pull]");
    };
    let out = PathBuf::from(out);
    let stiffness: f32 = args.next().map_or(Ok(2.0), |s| s.parse())?;
    let strength: f32 = args.next().map_or(Ok(0.3), |s| s.parse())?;
    let thrust = if name == "swim" { 0.9 } else { 0.3 };

    // No metabolism, no births, no deaths: only motion.
    let cfg = SimConfig {
        preset_name: format!("motion_demo_{name}"),
        grid_size: 256,
        max_cells: 8192,
        target_pop: 4000,
        initial_pop: 4000,
        adhesion: true,
        adhesion_base: 0.0,
        adhesion_strength: strength,
        adhesion_repulsion: stiffness,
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
    let dc = cfg.cell_diameter_texels;
    let size = cfg.grid_size as f32;
    let bodies: Vec<Body> = match name.as_str() {
        "swim" => [(0, 20.0), (1, 45.0), (3, 75.0), (6, 115.0), (12, 185.0)]
            .into_iter()
            .map(|(rings, y)| Body {
                cells: hex_disc([40.0, y], rings, dc),
                heading: Some([1.0, 0.0]),
            })
            .collect(),
        "calm" => {
            let count = 3000;
            let radius = (count as f32 / (std::f32::consts::PI * 1.1)).sqrt() * dc;
            let cells = (0..count)
                .map(|i| {
                    let r = pcg4d([7, 0xCA1, i, 0]).map(|v| (v >> 8) as f32 / 16_777_216.0);
                    let (sin, cos) = (TAU * r[1]).sin_cos();
                    [128.0 + radius * r[0].sqrt() * cos, 128.0 + radius * r[0].sqrt() * sin]
                })
                .collect();
            vec![Body { cells, heading: None }]
        }
        other => bail!("unknown scenario {other:?}; try swim or calm"),
    };

    let gpu = GpuContext::new_headless(0)?;
    let mut sim = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    let shape = sim.rnn_shape();
    let mut state = sim.download_state();
    let slots = state.cells.len();
    let lo = slots.div_ceil(2);
    state.cells.fill(Cell::default());
    state.weights_lo.fill(0);
    state.weights_hi.fill(0);
    state.hidden_ext.fill(0);
    state.adhesion.fill(0);
    let thrust_word = shape.core_weight_words() as usize - 4; // biases of outputs 0..3
    let adhesion_word = shape.weight_words() as usize - 1; // biases of the adhesion outputs
    let mut owner = Vec::new();
    for (body, spec) in bodies.iter().enumerate() {
        for pos in &spec.cells {
            let slot = owner.len();
            owner.push(body);
            let r = pcg4d([11, 0xD3E0, slot as u32, 0]).map(|v| (v >> 8) as f32 / 16_777_216.0);
            let (sin, cos) = (TAU * r[2]).sin_cos();
            let [red, green, blue] =
                sim_core::layout::hsv_to_rgb(0.08 + 0.17 * body as f32, 0.85, 0.8);
            state.cells[slot] = Cell {
                pos: *pos,
                polarity: spec.heading.unwrap_or([cos, sin]),
                energy: 1.0,
                lineage_id: 1 + body as u32,
                flags_color: pack_flags_color(red, green, blue, true),
                traits_packed: [pack2x16snorm(0.0, 0.0), pack2x16snorm(1.0, 0.0)],
                ..Cell::default()
            };
            let sticky = (0.95f32 * 127.0).round() as i8;
            state.adhesion[slot] = pack4xi8([sticky, 0, 0, 0]);
            let genome = [
                (thrust_word, pack4xi8([bias(thrust), 0, 0, 0])),
                (adhesion_word, pack4xi8([bias(0.95), 0, 0, 0])),
            ];
            for (word, value) in genome {
                if slot < lo {
                    state.weights_lo[word * lo + slot] = value;
                } else {
                    state.weights_hi[word * (slots - lo) + slot - lo] = value;
                }
            }
        }
    }
    let live = owner.len();
    state.stats.live_count = live as u32;
    state.stats.free_count = (slots - live) as u32;
    sim.upload_state(&state)?;
    std::fs::create_dir_all(&out)?;
    save_checkpoint(&sim, &gpu.info.name, "", &out.join(format!("{name}_start.flf")))?;

    // Nothing is born or dies, so a cell keeps its slot. Positions are unwrapped by adding up
    // the short steps between samples.
    let wrap = |d: f32| d - size * (d / size).round();
    let positions = |sim: &SimEngine| -> Vec<([f32; 2], [f32; 2])> {
        let state = sim.download_state();
        (0..live).map(|i| (state.cells[i].pos, state.cells[i].vel)).collect()
    };
    let mut last = positions(&sim);
    let mut path: Vec<[f32; 2]> = last.iter().map(|(p, _)| *p).collect();
    let (warm, total, every) = (300, 1300, 20);
    let mut at_warm = path.clone();
    println!("tick  body: cells  speed of the centre (dc/tick)  speed within the body  widest (dc)");
    while sim.tick() < total {
        sim.step(every);
        let now = positions(&sim);
        for i in 0..live {
            path[i][0] += wrap(now[i].0[0] - last[i].0[0]);
            path[i][1] += wrap(now[i].0[1] - last[i].0[1]);
        }
        last = now;
        if sim.tick() == warm {
            at_warm = path.clone();
        }
        if sim.tick() % 250 == 0 || sim.tick() == total {
            let stats = sim.read_stats();
            assert_eq!((stats.live_count as usize, stats.non_finite_count), (live, 0));
            for body in 0..bodies.len() {
                let members: Vec<usize> = (0..live).filter(|&i| owner[i] == body).collect();
                let n = members.len() as f32;
                let mean = |f: &dyn Fn(usize) -> f32| members.iter().map(|&i| f(i)).sum::<f32>() / n;
                let centre = [mean(&|i| path[i][0]), mean(&|i| path[i][1])];
                let drift = [mean(&|i| last[i].1[0]), mean(&|i| last[i].1[1])];
                let within = mean(&|i| {
                    ((last[i].1[0] - drift[0]).powi(2) + (last[i].1[1] - drift[1]).powi(2)).sqrt()
                });
                let widest = members
                    .iter()
                    .map(|&i| ((path[i][0] - centre[0]).powi(2) + (path[i][1] - centre[1]).powi(2)).sqrt())
                    .fold(0.0, f32::max);
                let travelled = if sim.tick() > warm {
                    let start = [mean(&|i| at_warm[i][0]), mean(&|i| at_warm[i][1])];
                    ((centre[0] - start[0]).powi(2) + (centre[1] - start[1]).powi(2)).sqrt()
                        / (sim.tick() - warm) as f32
                } else {
                    (drift[0] * drift[0] + drift[1] * drift[1]).sqrt()
                };
                println!(
                    "{:5} {body}: {:4}  {:.4}  {:.4}  {:.1}",
                    sim.tick(),
                    members.len(),
                    travelled / dc,
                    within / dc,
                    widest / dc,
                );
            }
        }
    }
    save_checkpoint(&sim, &gpu.info.name, "", &out.join(format!("{name}_end.flf")))?;
    Ok(())
}
