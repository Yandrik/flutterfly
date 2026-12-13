use crate::protocol::resolve_preset;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sim_core::butterfly::{Intervention, WeightChoice, apply, resolve, target_of};
use sim_core::layout::ALIVE_BIT;
use sim_core::{
    EngineState, EvalMap, EvalMapExtractor, GpuContext, SimConfig, SimEngine, load_checkpoint,
    read_checkpoint_meta,
};
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, clap::Args)]
pub struct Args {
    /// Preset name, JSON config, or .flf checkpoint.
    #[arg(long, default_value = "search")]
    input: String,
    #[arg(long, default_value_t = 0)]
    gpu: usize,
    /// Additional ticks before the fork (default 400 for presets, 0 for checkpoints).
    #[arg(long)]
    warmup: Option<u32>,
    /// Increasing tick offsets from the fork.
    #[arg(long, value_delimiter = ',', default_value = "1,10,100,500,1000,5000")]
    samples: Vec<u32>,
    /// Override automatic selection with specific live slots.
    #[arg(long, value_delimiter = ',')]
    slots: Vec<usize>,
    /// Write a new JSON report. Existing files are protected.
    #[arg(long)]
    output: PathBuf,
}

#[derive(Serialize)]
struct Target {
    kind: &'static str,
    slot: usize,
    id: u32,
    pos: [f32; 2],
    neighbors: u32,
    food: f32,
}

// Local proxies, independent of lineage. Rank occupied sites by the population
// of their surrounding 3x3 tiles and by asymmetry across opposite sides.
fn targets(state: &EngineState, cfg: &SimConfig, slots: &[usize]) -> Result<Vec<Target>> {
    let g = cfg.grid_size as usize;
    let n = ((g as f32 / (2. * cfg.cell_diameter_texels)) as usize).clamp(3, g);
    let tile = |v: f32| ((v * n as f32 / g as f32) as usize).min(n - 1);
    let mut count = vec![0u32; n * n];
    let mut food = vec![0f32; n * n];
    for (i, f) in state.fine_a.iter().enumerate() {
        let j = tile((i / g) as f32) * n + tile((i % g) as f32);
        food[j] += if cfg.food_particles {
            ((state.food[i] >> 10) & 63) as f32 / 10.
        } else {
            0.
        } + if cfg.replace_energy { 0. } else { f[0] };
    }
    let live = || {
        state
            .cells
            .iter()
            .enumerate()
            .filter(|(_, c)| c.flags_color & ALIVE_BIT != 0)
    };
    for (_, c) in live() {
        count[tile(c.pos[1]) * n + tile(c.pos[0])] += 1;
    }
    let mut chosen = Vec::<Target>::new();
    let mut best = [f32::NEG_INFINITY; 4];
    let mut picks = [None; 4];
    let assess = |slot: usize, kind| {
        let pos = state.cells[slot].pos;
        let [x, y] = pos.map(tile);
        let mut neighbors = 0;
        let mut supply = 0.;
        let mut moment = [0., 0.];
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let j =
                    ((y + n).wrapping_add_signed(dy) % n) * n + (x + n).wrapping_add_signed(dx) % n;
                neighbors += count[j];
                supply += food[j];
                moment[0] += dx as f32 * count[j] as f32;
                moment[1] += dy as f32 * count[j] as f32;
            }
        }
        let edge = moment[0].hypot(moment[1]) / (neighbors as f32).sqrt();
        (
            Target {
                kind,
                slot,
                id: state.cell_ids[slot],
                pos,
                neighbors: neighbors - 1,
                food: supply,
            },
            edge,
        )
    };
    if !slots.is_empty() {
        for &slot in slots {
            ensure!(
                state
                    .cells
                    .get(slot)
                    .is_some_and(|c| c.flags_color & ALIVE_BIT != 0),
                "slot {slot} is absent or dead"
            );
            chosen.push(assess(slot, "manual").0);
        }
    } else {
        for (slot, _) in live() {
            let (t, edge) = assess(slot, "");
            let density = t.neighbors as f32;
            for (i, score) in [edge, density, -density, t.food].into_iter().enumerate() {
                if score > best[i] {
                    best[i] = score;
                    picks[i] = Some(slot);
                }
            }
        }
        for (kind, slot) in ["edge", "dense", "isolated", "food"].into_iter().zip(picks) {
            if let Some(slot) = slot {
                if kind == "food" && best[3] <= 0. {
                    continue;
                }
                chosen.push(assess(slot, kind).0);
            }
        }
    }
    ensure!(!chosen.is_empty(), "no live cells at fork");
    Ok(chosen)
}

/// How an edited world differs from its control at one moment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Difference {
    pub density_l1: f64,
    pub regional_density_l1: f64,
    pub changed_bins: usize,
    pub occupied_union: usize,
    pub farthest_changed_bin_texels: f32,
    pub velocity_rmse_shared: f64,
    pub lineage_changes_shared: usize,
    pub population_delta: i64,
}

pub(crate) fn difference(a: &EvalMap, b: &EvalMap, origin: [f32; 2]) -> Difference {
    // Sum signed differences before taking absolute values. Movement within a
    // region cancels out, separating fine rearrangements from larger shifts.
    const SIDE: usize = 16;
    let mut regions = [0f64; SIDE * SIDE];
    let mut total = 0.;
    let mut error = 0.;
    let mut shared = 0;
    let mut velocity = 0.;
    let mut occupied_union = 0;
    let mut lineage_changes_shared = 0;
    let mut changed_bins = 0;
    let mut farthest = 0f32;
    let g = a.grid_size as f32;
    let distance = |bin: u32, len: u32, x: f32| {
        let d = ((bin as f32 + 0.5) * g / len as f32 - x).abs();
        d.min(g - d)
    };
    for (i, (&x, &y)) in a.density.iter().zip(&b.density).enumerate() {
        if x + y == 0. {
            continue;
        }
        occupied_union += 1;
        total += f64::from(x + y);
        error += f64::from((x - y).abs());
        if x * y > 0. {
            shared += 1;
            velocity += f64::from((a.vx[i] - b.vx[i]).powi(2) + (a.vy[i] - b.vy[i]).powi(2));
            lineage_changes_shared += usize::from(a.dominant_lineage[i] != b.dominant_lineage[i]);
        }
        if x != y {
            let col = (i % a.width as usize) * SIDE / a.width as usize;
            let row = (i / a.width as usize) * SIDE / a.height as usize;
            regions[row * SIDE + col] += f64::from(x - y);
            changed_bins += 1;
            let dx = distance(i as u32 % a.width, a.width, origin[0]);
            let dy = distance(i as u32 / a.width, a.height, origin[1]);
            farthest = farthest.max(dx.hypot(dy));
        }
    }
    Difference {
        density_l1: error / total.max(1.),
        regional_density_l1: regions.into_iter().map(f64::abs).sum::<f64>() / total.max(1.),
        changed_bins,
        occupied_union,
        farthest_changed_bin_texels: farthest,
        velocity_rmse_shared: (velocity / f64::from(shared.max(1))).sqrt(),
        lineage_changes_shared,
        population_delta: i64::from(b.metrics.live_count) - i64::from(a.metrics.live_count),
    }
}

/// An engine running `input` (a preset name, JSON config or `.flf` checkpoint), warmed up by
/// `warmup` ticks: by default 400 for presets and configs, none for checkpoints.
pub(crate) fn warm_up(gpu: &GpuContext, input: &str, warmup: Option<u32>) -> Result<(SimEngine, u32)> {
    let path = Path::new(input);
    let checkpoint = path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("flf"));
    let cfg = if checkpoint {
        read_checkpoint_meta(path)?.config
    } else {
        resolve_preset(input, None)?
    };
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg)?;
    if checkpoint {
        load_checkpoint(&mut engine, path)?;
    }
    let warmup = warmup.unwrap_or(if checkpoint { 0 } else { 400 });
    engine.step(warmup);
    Ok((engine, warmup))
}

pub fn run(args: Args) -> Result<()> {
    ensure!(
        !args.samples.is_empty()
            && args.samples[0] > 0
            && args.samples.windows(2).all(|p| p[0] < p[1]),
        "samples must be strictly increasing positive offsets"
    );
    ensure!(!args.output.exists(), "output already exists");
    let gpu = GpuContext::new_headless(args.gpu)?;
    let new_engine = |cfg| SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg);
    let (mut original, warmup) = warm_up(&gpu, &args.input, args.warmup)?;
    let cfg = original.config().clone();
    let origin = original.download_state();
    let selected = targets(&origin, &cfg, &args.slots)?;
    let mut branch = new_engine(cfg.clone())?;
    branch.upload_state(&origin)?;
    let mut extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
    let hash = original.compute_state_hash();
    ensure!(hash == branch.compute_state_hash(), "fork mismatch");
    // Run the two identical controls first. Cache only the small spatial maps and the
    // control's food supply, so every intervention can reuse the same baseline and second
    // GPU world. The second control and every edited branch take that supply each tick in
    // place of their own thermostat's, which would carry one cell's difference everywhere.
    let mut reference = Vec::new();
    let mut supply = Vec::new();
    let mut controls = Vec::new();
    let mut previous = 0;
    let mut refused = 0;
    let mut seconds = 0.;
    for &offset in &args.samples {
        let start = Instant::now();
        let delta = offset - previous;
        let (left, tape) = original.step_recording_stats(delta);
        let right = branch.step_supplied_counting_refusals(&tape);
        seconds += start.elapsed().as_secs_f64();
        if refused == 0 && left > 0 {
            eprintln!(
                "Warning: control reached capacity between +{previous} and +{offset}. \
                 Refused births can couple distant regions from this interval onward."
            );
        }
        refused += left;
        let expected = original.compute_state_hash();
        ensure!(
            left == right && expected == branch.compute_state_hash(),
            "unchanged replay diverged at +{offset}"
        );
        let map = extractor.extract(&original)?;
        ensure!(
            map.metrics.non_finite_count == 0,
            "non-finite control at +{offset}"
        );
        controls.push(json!({
            "offset": offset,
            "hash": blake3::Hash::from_bytes(expected).to_hex().as_str(),
            "live": map.metrics.live_count,
            "refused_total": refused,
        }));
        reference.push(map);
        supply.push(tape);
        previous = offset;
    }
    let paired_sps = f64::from(previous) / seconds;
    println!(
        "{} tick {}: controls identical, {:.1} paired ticks/s, {refused} refused births",
        args.input, origin.tick, paired_sps
    );
    let mut trials = Vec::new();
    let mut skipped = Vec::new();
    for target in &selected {
        for edit in [
            Intervention::Nudge { dx: 0.01, dy: 0. },
            Intervention::Nudge { dx: 0.1, dy: 0. },
            Intervention::Nudge { dx: 1., dy: 0. },
            Intervention::Rotate { degrees: 1. },
            Intervention::Kill,
            Intervention::MutateWeight { choice: WeightChoice::Thrust, delta: 1 },
            Intervention::Clone { dx: 1., dy: 0. },
        ] {
            if matches!(edit, Intervention::Clone { .. }) && origin.stats.live_count == cfg.max_cells {
                skipped.push(json!({"target":target,"edit":edit,"reason":"no free slot"}));
                continue;
            }
            let mut state = origin.clone();
            let record = resolve(&state, &cfg, &target_of(&state, target.slot as u32)?, edit)?;
            apply(&mut state, &record)?;
            let change = record.change;
            branch.upload_state(&state)?;
            drop(state);
            let mut samples = Vec::new();
            let mut denied = 0;
            let mut peak = 0f64;
            for ((&offset, baseline), tape) in args.samples.iter().zip(&reference).zip(&supply) {
                denied += branch.step_supplied_counting_refusals(tape);
                let map = extractor.extract(&branch)?;
                ensure!(
                    map.metrics.non_finite_count == 0,
                    "non-finite trial at +{offset}"
                );
                let diff = difference(baseline, &map, target.pos);
                peak = peak.max(diff.density_l1);
                samples.push(json!({"offset":offset,"refused_total":denied,"difference":diff}));
            }
            println!(
                "{:8} slot {:6} {} peak density L1 {peak:.6}, {denied} refused",
                target.kind, target.slot, record.describe()
            );
            trials.push(json!({
                "target": target,
                "edit": edit,
                "change": change,
                "samples": samples,
                "peak_density_l1": peak,
                "capacity_limited": denied > 0 || refused > 0,
            }));
        }
    }
    let report = json!({
        "input": args.input,
        "warmup": warmup,
        "fork_tick": origin.tick,
        "config": cfg,
        "supply": "edited branches take the control's food supply every tick",
        "fork_hash": blake3::Hash::from_bytes(hash).to_hex().as_str(),
        "gpu": gpu.info,
        "shader_hash": original.shader_hash(),
        "paired_ticks_per_second": paired_sps,
        "controls": controls,
        "trials": trials,
        "skipped": skipped,
    });
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create_new(&args.output).context("creating report")?;
    let mut writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &report)?;
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(density: Vec<f32>) -> EvalMap {
        let n = density.len();
        EvalMap {
            width: n as u32,
            height: 1,
            tick: 0,
            grid_size: n as u32,
            density,
            dominant_lineage: vec![0; n],
            vx: vec![0.; n],
            vy: vec![0.; n],
            rgb: vec![0; n * 3],
            metrics: Default::default(),
        }
    }

    #[test]
    fn density_distance_wraps_and_handles_extinction() {
        let a = map(vec![1., 0., 0., 0.]);
        let b = map(vec![0., 0., 0., 1.]);
        let diff = difference(&a, &b, [0.5, 2.]);
        assert_eq!(diff.density_l1, 1.);
        assert_eq!(diff.changed_bins, 2);
        assert_eq!(diff.farthest_changed_bin_texels, 1.);
        let empty = map(vec![0.; 4]);
        assert_eq!(difference(&empty, &empty, [0.; 2]).density_l1, 0.);
        assert_eq!(difference(&a, &a, [0.; 2]).changed_bins, 0);
    }

    #[test]
    fn regional_density_ignores_motion_within_a_region() {
        let mut a = map(vec![0.; 32]);
        let mut b = a.clone();
        a.density[0] = 1.;
        b.density[1] = 1.;
        let diff = difference(&a, &b, [0.; 2]);
        assert_eq!(diff.density_l1, 1.);
        assert_eq!(diff.regional_density_l1, 0.);
        b.density.swap(1, 2);
        assert_eq!(difference(&a, &b, [0.; 2]).regional_density_l1, 1.);
    }

    #[test]
    fn equal_population_can_have_different_density_and_motion() {
        let a = map(vec![1., 3.]);
        let mut b = map(vec![2., 2.]);
        b.vx[0] = 3.;
        b.vy[0] = 4.;
        b.dominant_lineage[0] = 1;
        let diff = difference(&a, &b, [0.; 2]);
        assert_eq!(diff.density_l1, 0.25);
        assert_eq!(diff.velocity_rmse_shared, 12.5f64.sqrt());
        assert_eq!(diff.lineage_changes_shared, 1);
    }
}
