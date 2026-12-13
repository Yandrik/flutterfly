//! Growth without evolution: single non-motile founders with hand-made genomes that eat, divide
//! and stick to their own kind, so that what division geometry and polarity do to the shape of a
//! clone can be watched.
//!
//! ```sh
//! cargo run --release -p sim-core --example growth_shapes -- /tmp/shapes
//! ```
//!
//! Six founders, two of each polarity bias -1 (sticky at the sides), 0 and +1 (sticky at the
//! poles), far apart. Writes checkpoints at a few ticks and prints, per clone, how many cells it
//! has, its radius of gyration and its aspect ratio (1 for a round clone, large for a line).
//!
//! Optional arguments after the output directory: `relax=<polarity_relax>`, `ticks=a,b,c`,
//! `bias=w1,w2,w3` (the three biases), `founders=<n>` (each clone starts as n cells in a small
//! disc with random headings instead of one) and `gpu=<index>`.

use std::f32::consts::TAU;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use sim_core::layout::{pack2x16snorm, pack4xi8, pack_flags_color};
use sim_core::{Cell, GpuContext, SimConfig, SimEngine, save_checkpoint};

/// The int8 weight whose readout `tanh` gives `value`.
fn bias(value: f32) -> i8 {
    let y = value.clamp(-0.999, 0.999).atanh();
    (y / 4.0 * 127.0).round().clamp(-127.0, 127.0) as i8
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(out) = args.next() else {
        bail!("usage: growth_shapes <out-dir> [relax=0] [ticks=2000,4000,8000] [bias=-1,0,1] [gpu=0]");
    };
    let out = PathBuf::from(out);
    let (mut relax, mut gpu_index, mut per_clone) = (0.0f32, 0usize, 1usize);
    let mut ticks = vec![2000u32, 4000, 6000, 8000];
    let mut biases = [-1.0f32, 0.0, 1.0];
    for arg in args {
        let (key, value) = arg.split_once('=').context("arguments are key=value")?;
        match key {
            "relax" => relax = value.parse()?,
            "gpu" => gpu_index = value.parse()?,
            "founders" => per_clone = value.parse()?,
            "ticks" => ticks = value.split(',').map(str::parse).collect::<Result<_, _>>()?,
            "bias" => {
                let v: Vec<f32> = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
                biases = v.try_into().map_err(|_| anyhow::anyhow!("three biases"))?;
            }
            other => bail!("unknown argument {other:?}"),
        }
    }

    // Food everywhere, cheap living, no motion of their own, no mutation.
    let cfg = SimConfig {
        preset_name: "growth_shapes".to_string(),
        grid_size: 256,
        max_cells: 65_536,
        target_pop: 60_000,
        initial_pop: 6 * per_clone as u32,
        adhesion: true,
        adhesion_base: 0.0,
        adhesion_strength: 0.4,
        cost_adhesion: 0.0,
        cost_basal: 0.003,
        cost_age_factor: 0.0,
        cost_move: 0.0,
        cost_emit: 0.0,
        affinity_bias: -0.5,
        corpse_toxicity: 0.0,
        polarity_relax: relax,
        thermostat_gamma: 0.0,
        mutations_per_genome: 0.0,
        trait_mutation_sigma: 0.0,
        lineage_drift_prob: 0.0,
        ..SimConfig::search_default()
    };
    let gpu = GpuContext::new_headless(gpu_index)?;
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
    let divide_word = shape.core_weight_words() as usize - 1; // biases of outputs 12..15
    let adhesion_word = shape.weight_words() as usize - 1; // biases of the adhesion outputs
    let size = cfg.grid_size as f32;
    let founders: Vec<([f32; 2], usize, f32)> = (0..6)
        .map(|k| {
            let (col, row) = (k % 3, k / 3);
            let pos = [size * (col as f32 + 0.5) / 3.0, size * (row as f32 + 0.5) / 2.0];
            // Headings differ between the two rows, so the shape does not follow the grid.
            (pos, col, TAU * (0.11 + 0.17 * row as f32))
        })
        .collect();
    let hues = [0.6, 0.0, 0.3];
    for slot in 0..founders.len() * per_clone {
        let clone = slot / per_clone;
        let (centre, kind, mut heading) = founders[clone];
        let mut pos = centre;
        if per_clone > 1 {
            // A disc at the density of a tissue, every cell heading its own way.
            let r = sim_core::layout::pcg4d([7, 0x5EED, slot as u32, 0])
                .map(|v| (v >> 8) as f32 / 16_777_216.0);
            let radius = (per_clone as f32 / std::f32::consts::PI).sqrt() * cfg.cell_diameter_texels;
            let (sin, cos) = (TAU * r[1]).sin_cos();
            pos = [centre[0] + radius * r[0].sqrt() * cos, centre[1] + radius * r[0].sqrt() * sin];
            heading = TAU * r[2];
        }
        let [red, green, blue] = sim_core::layout::hsv_to_rgb(hues[kind], 0.85, 0.8);
        state.cells[slot] = Cell {
            pos,
            polarity: [heading.cos(), heading.sin()],
            energy: 1.6,
            lineage_id: clone as u32 * 0x2000_0000 + (hues[kind] * 268_435_456.0) as u32,
            flags_color: pack_flags_color(red, green, blue, true),
            traits_packed: [pack2x16snorm(0.0, 0.0), pack2x16snorm(0.0, 0.0)],
            ..Cell::default()
        };
        let shown = [0.9, 0.0, 0.0, biases[kind]];
        let genome = [
            (divide_word, pack4xi8([0, 0, 0, 64])),
            (adhesion_word, pack4xi8(shown.map(bias))),
        ];
        for (word, value) in genome {
            if slot < lo {
                state.weights_lo[word * lo + slot] = value;
            } else {
                state.weights_hi[word * (slots - lo) + slot - lo] = value;
            }
        }
        state.adhesion[slot] = pack4xi8(shown.map(|v| (v * 127.0f32).round() as i8));
    }
    state.stats.live_count = (founders.len() * per_clone) as u32;
    state.stats.free_count = (slots - founders.len() * per_clone) as u32;
    sim.upload_state(&state)?;

    std::fs::create_dir_all(&out)?;
    let report = |sim: &SimEngine| -> Result<()> {
        let path = out.join(format!("shapes_t{:06}.flf", sim.tick()));
        save_checkpoint(sim, &gpu.info.name, "", &path)?;
        let state = sim.download_state();
        let live: Vec<&Cell> = state.cells.iter().filter(|c| c.flags_color >> 24 & 1 == 1).collect();
        println!("{} live {}", path.display(), live.len());
        for (k, &(origin, kind, _)) in founders.iter().enumerate() {
            // Cells of this clone, unwrapped around its founder's spot.
            let wrap = |d: f32| d - size * (d / size).round();
            let clone: Vec<&&Cell> = live.iter().filter(|c| c.lineage_id >> 29 == k as u32).collect();
            let pts: Vec<[f32; 2]> =
                clone.iter().map(|c| [wrap(c.pos[0] - origin[0]), wrap(c.pos[1] - origin[1])]).collect();
            // Mean axis of the polarities (nematic: a heading and its opposite count alike).
            let q = clone.iter().fold([0.0f32, 0.0], |a, c| {
                let [x, y] = c.polarity;
                [a[0] + x * x - y * y, a[1] + 2.0 * x * y]
            });
            let order = (q[0] * q[0] + q[1] * q[1]).sqrt() / clone.len().max(1) as f32;
            let polarity_axis = 0.5 * q[1].atan2(q[0]);
            let n = pts.len() as f32;
            if pts.is_empty() {
                println!("  clone {k} bias {:+.1}: extinct", biases[kind]);
                continue;
            }
            let m = pts.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
            let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
            for p in &pts {
                let (dx, dy) = (p[0] - m[0], p[1] - m[1]);
                xx += dx * dx / n;
                yy += dy * dy / n;
                xy += dx * dy / n;
            }
            let (tr, det) = (xx + yy, xx * yy - xy * xy);
            let disc = (tr * tr / 4.0 - det).max(0.0).sqrt();
            let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(1e-6));
            // Mean neighbours within 1.5 diameters (brute force: clones are small).
            // and how well each cell's polarity axis agrees with theirs (nematic order of the
            // little group, averaged over cells: about 0.35 for random headings).
            let mut pairs = 0usize;
            let axis = |c: &Cell| {
                let [x, y] = c.polarity;
                [x * x - y * y, 2.0 * x * y]
            };
            let mut groups: Vec<[f32; 3]> = clone.iter().map(|c| { let a = axis(c); [a[0], a[1], 1.0] }).collect();
            for (i, p) in pts.iter().enumerate() {
                for (j, q) in pts.iter().enumerate().skip(i + 1) {
                    if (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) < 2.25 * cfg.cell_diameter_texels.powi(2) {
                        pairs += 2;
                        let (a, b) = (axis(clone[i]), axis(clone[j]));
                        groups[i] = [groups[i][0] + b[0], groups[i][1] + b[1], groups[i][2] + 1.0];
                        groups[j] = [groups[j][0] + a[0], groups[j][1] + a[1], groups[j][2] + 1.0];
                    }
                }
            }
            let local_order =
                groups.iter().map(|g| (g[0] * g[0] + g[1] * g[1]).sqrt() / g[2]).sum::<f32>() / n;
            let rg = tr.sqrt() / cfg.cell_diameter_texels;
            // Angle between the long axis of the clone and its polarity axis, 0..90 degrees.
            let long_axis = 0.5 * (2.0 * xy).atan2(xx - yy);
            let mut between = (long_axis - polarity_axis).to_degrees().rem_euclid(180.0);
            if between > 90.0 {
                between = 180.0 - between;
            }
            println!(
                "  clone {k} bias {:+.1}: cells {:5} radius of gyration {:6.1} dc  aspect {:5.2}  \
                 rg/sqrt(cells) {:4.2}  neighbours {:4.2}  long axis vs polarity {:3.0} deg  \
                 polarity order {:4.2} (local {:4.2})",
                biases[kind],
                pts.len(),
                rg,
                (l1 / l2).sqrt(),
                rg / n.sqrt(),
                pairs as f32 / n,
                between,
                order,
                local_order
            );
        }
        Ok(())
    };
    report(&sim)?;
    for tick in ticks {
        sim.step(tick - sim.tick());
        report(&sim)?;
    }
    Ok(())
}
