//! What the cells of a checkpoint do with adhesion: how far apart neighbours sit, how many cells
//! each one touches, and which adhesion values they show.
//!
//! ```sh
//! cargo run --release -p sim-core --example adhesion_stats -- world.flf
//! ```

use std::path::PathBuf;

use anyhow::{Result, bail};
use sim_core::{GpuContext, SimEngine, load_checkpoint, read_checkpoint_meta};

fn main() -> Result<()> {
    let Some(path) = std::env::args().nth(1).map(PathBuf::from) else {
        bail!("usage: adhesion_stats <checkpoint.flf>");
    };
    let meta = read_checkpoint_meta(&path)?;
    let cfg = meta.config.clone();
    let gpu = GpuContext::new_headless(0)?;
    let mut sim = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    load_checkpoint(&mut sim, &path)?;
    let state = sim.download_state();

    let size = cfg.grid_size as f32;
    let dc = cfg.cell_diameter_texels;
    let reach = cfg.adhesion_range;
    let live: Vec<usize> = (0..state.cells.len())
        .filter(|&i| state.cells[i].flags_color >> 24 & 1 == 1)
        .collect();
    let show = |slot: usize| -> [f32; 4] {
        state.adhesion[slot]
            .to_le_bytes()
            .map(|b| (b as i8 as f32 / 127.0).max(-1.0))
    };

    // Buckets one reach wide.
    let bucket = dc * reach;
    let side = (size / bucket).floor().max(1.0) as usize;
    let cell_of = |p: [f32; 2]| -> (usize, usize) {
        let f = |v: f32| ((v / size * side as f32) as usize).min(side - 1);
        (f(p[0]), f(p[1]))
    };
    let mut buckets = vec![Vec::new(); side * side];
    for &i in &live {
        let (x, y) = cell_of(state.cells[i].pos);
        buckets[y * side + x].push(i);
    }

    let mut nearest_hist = [0u32; 12]; // 0.1 dc wide, from 0.4
    let mut count_hist = [0u32; 10];
    let (mut affinity_sum, mut grip_sum, mut pairs) = (0.0f64, 0.0f64, 0u64);
    let mut affinity_hist = [0u32; 8]; // -1..1 in steps of 0.25
    for &i in &live {
        let p = state.cells[i].pos;
        let (bx, by) = cell_of(p);
        let a = show(i);
        let (mut nearest, mut count) = (f32::MAX, 0usize);
        for oy in [side - 1, 0, 1] {
            for ox in [side - 1, 0, 1] {
                for &j in &buckets[(by + oy) % side * side + (bx + ox) % side] {
                    if i == j {
                        continue;
                    }
                    let q = state.cells[j].pos;
                    let wrap = |d: f32| d - size * (d / size).round();
                    let s = (wrap(q[0] - p[0]).powi(2) + wrap(q[1] - p[1]).powi(2)).sqrt() / dc;
                    nearest = nearest.min(s);
                    if s < reach {
                        count += 1;
                        let b = show(j);
                        let affinity =
                            (cfg.adhesion_base + a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
                                .clamp(-1.0, 1.0);
                        affinity_sum += affinity as f64;
                        grip_sum += (cfg.adhesion_strength * affinity) as f64;
                        affinity_hist[(((affinity + 1.0) / 0.25) as usize).min(7)] += 1;
                        pairs += 1;
                    }
                }
            }
        }
        let slot = (((nearest - 0.4) / 0.1).max(0.0) as usize).min(nearest_hist.len() - 1);
        nearest_hist[slot] += 1;
        count_hist[count.min(count_hist.len() - 1)] += 1;
    }

    let n = live.len() as f32;
    let percent = |hist: &[u32]| -> String {
        hist.iter()
            .map(|&c| format!("{:4.1}", 100.0 * c as f32 / n))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!(
        "{}: tick {} live {} dc {dc} reach {reach}",
        path.display(),
        meta.tick,
        live.len()
    );
    println!("nearest neighbour, % of cells, 0.1 dc steps from 0.4 (last = further):");
    println!("  {}", percent(&nearest_hist));
    println!("neighbours within reach, % of cells, 0 1 2 .. 9+:");
    println!("  {}", percent(&count_hist));
    let mut mean = [0.0f32; 4];
    let mut size_sum = 0.0;
    let mut speed = 0.0;
    for &i in &live {
        let a = show(i);
        for k in 0..4 {
            mean[k] += a[k] / n;
        }
        size_sum += (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() / n;
        let v = state.cells[i].vel;
        speed += (v[0] * v[0] + v[1] * v[1]).sqrt() / dc / n;
    }
    println!("adhesion shown: mean {mean:.2?} (last = polarity bias), mean length {size_sum:.2}");
    println!(
        "touching pairs: mean affinity {:.2}, mean grip {:.3}; affinity -1..1 in 0.25 steps, %: {}",
        affinity_sum / pairs.max(1) as f64,
        grip_sum / pairs.max(1) as f64,
        affinity_hist
            .iter()
            .map(|&c| format!("{:.0}", 100.0 * c as f64 / pairs.max(1) as f64))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("mean speed {speed:.3} dc/tick");
    Ok(())
}
