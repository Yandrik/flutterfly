//! Empirical 200-genome Gen-0 self-organization probe (+ null-genome baseline).
//!
//! Runs 1 null genome and 200 random Gen-0 developmental genomes on 256^2 (40k cells, dc = 0.68,
//! matching the exact physical density of 512^2 / 160k and 1024^2 / 1M) for 600 ticks each,
//! measuring spatial structure, polar order, and multi-color epigenetic differentiation, and
//! renders PNG snapshots of the null baseline + top differentiated worlds for visual inspection.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use sim_core::config::{CameraState, RenderConfig, RenderMode, SensorFrame, SimConfig};
use sim_core::{EvalMap, EvalMapExtractor, GpuContext, SimEngine, SimRenderer, WorldGenome};

struct ProbeRow {
    label: String,
    frame: SensorFrame,
    seed: u64,
    gini: f32,
    dispersion: f32,
    polar_order: f32,
    mean_speed: f32,
    color_std: f32,
    sat_mean: f32,
    hue_spread: f32,
    score: f32,
}

fn color_metrics(map: &EvalMap) -> (f32, f32, f32, f32) {
    let n = map.density.len();
    let mean_d = map.density.iter().sum::<f32>() / n.max(1) as f32;
    let var_d = map
        .density
        .iter()
        .map(|&d| (d - mean_d) * (d - mean_d))
        .sum::<f32>()
        / n.max(1) as f32;
    let dispersion = var_d / mean_d.max(1e-6);

    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let mut sat_sum = 0.0f64;
    let mut hue_cos = 0.0f64;
    let mut hue_sin = 0.0f64;
    let mut sat_n = 0u64;

    for i in 0..n {
        if map.density[i] < 1.0 {
            continue;
        }
        let r = map.rgb[3 * i] as f32;
        let g = map.rgb[3 * i + 1] as f32;
        let b = map.rgb[3 * i + 2] as f32;
        rs.push(r);
        gs.push(g);
        bs.push(b);
        let hi = r.max(g).max(b);
        let lo = r.min(g).min(b);
        let sat = if hi > 1.0 { (hi - lo) / hi } else { 0.0 };
        sat_sum += f64::from(sat);
        if sat > 0.15 {
            // 2D chroma vector in opponent color space
            let cx = f64::from(r - 0.5 * (g + b));
            let cy = f64::from(0.866_025_4 * (g - b));
            let mag = cx.hypot(cy);
            if mag > 1e-3 {
                hue_cos += cx / mag;
                hue_sin += cy / mag;
                sat_n += 1;
            }
        }
    }
    let m = rs.len().max(1) as f32;
    let std_of = |v: &[f32]| -> f32 {
        let mean = v.iter().sum::<f32>() / m;
        (v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / m).sqrt()
    };
    let color_std = (std_of(&rs) + std_of(&gs) + std_of(&bs)) / 3.0;
    let sat_mean = (sat_sum / f64::from(m)) as f32;
    let hue_spread = if sat_n > 32 {
        (1.0 - hue_cos.hypot(hue_sin) / sat_n as f64) as f32
    } else {
        0.0
    };
    (dispersion, color_std, sat_mean, hue_spread)
}

fn main() -> Result<()> {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/gen0_probe"));
    std::fs::create_dir_all(&out_dir)?;
    let n_genomes: u64 = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let ticks: u32 = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(600);

    let gpu = GpuContext::new_headless(0)?;
    eprintln!("Gen-0 probe on {} ({n_genomes} genomes x {ticks} ticks)", gpu.info.name);

    let base_for = |frame: SensorFrame, seed: u64| {
        let mut cfg = match frame {
            SensorFrame::Bilateral => SimConfig::dev_bilateral_512(),
            SensorFrame::Polar => SimConfig::dev_polar_512(),
            SensorFrame::Cartesian => SimConfig::dev_cartesian_512(),
        };
        cfg.grid_size = 256;
        cfg.max_cells = 48_000;
        cfg.target_pop = 40_000;
        cfg.initial_pop = 40_000;
        cfg.seed = seed;
        cfg
    };

    let init_cfg = base_for(SensorFrame::Bilateral, 1);
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), init_cfg.clone())?;
    let mut extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        512,
        512,
    )?;

    let mut rcfg = RenderConfig::default();
    rcfg.mode = RenderMode::StainedGlass;
    rcfg.contours_enabled = false;
    rcfg.contour_opacity = 0.0;

    let t0 = Instant::now();

    // 1. Null-genome control (all-zero weights)
    let null_cfg = base_for(SensorFrame::Bilateral, 999_001);
    let shape = null_cfg.rnn_shape()?;
    engine.reset_with_genome(null_cfg.clone(), WorldGenome::zero(shape))?;
    engine.step(ticks);
    let null_map = extractor.extract(&engine)?;
    let (null_disp, null_cstd, null_sat, null_hue) = color_metrics(&null_map);
    let nm = null_map.metrics;
    println!(
        "NULL_CONTROL: live={} gini={:.4} disp={:.2} polar={:.3} speed={:.4} cstd={:.2} sat={:.3} hue_spread={:.3}",
        nm.live_count, nm.field_gini, null_disp, nm.polar_order, nm.mean_speed, null_cstd, null_sat, null_hue
    );
    let cam_macro = CameraState::centered(null_cfg.grid_size);
    renderer.save_png(&engine.resources(), &cam_macro, &rcfg, 512, 512, &out_dir.join("00_null_macro.png"))?;

    // 2. Sweep N random Gen-0 genomes across Bilateral (60%), Polar (20%), Cartesian (20%)
    let mut rows = Vec::with_capacity(n_genomes as usize);
    for idx in 1..=n_genomes {
        let frame = if idx * 10 <= n_genomes * 6 {
            SensorFrame::Bilateral
        } else if idx * 10 <= n_genomes * 8 {
            SensorFrame::Polar
        } else {
            SensorFrame::Cartesian
        };
        let cfg = base_for(frame, 10_000 + idx);
        engine.reset(cfg.clone())?;
        engine.step(ticks);
        let map = extractor.extract(&engine)?;
        let (disp, cstd, sat, hue_spread) = color_metrics(&map);
        let m = map.metrics;
        let gini_gain = (m.field_gini - nm.field_gini).max(0.0);
        let flock_pen = if m.polar_order > 0.65 { 0.1 } else { 1.0 };
        let score = flock_pen
            * (cstd / 30.0)
            * (0.25 + hue_spread)
            * (0.35 + gini_gain * 4.0)
            * (0.4 + sat);
        rows.push(ProbeRow {
            label: format!("{frame:?}_s{}", cfg.seed),
            frame,
            seed: cfg.seed,
            gini: m.field_gini,
            dispersion: disp,
            polar_order: m.polar_order,
            mean_speed: m.mean_speed,
            color_std: cstd,
            sat_mean: sat,
            hue_spread,
            score,
        });
    }
    let elapsed = t0.elapsed().as_secs_f64();

    let n = rows.len() as f32;
    let structured = rows
        .iter()
        .filter(|r| r.gini > nm.field_gini + 0.08 && r.polar_order <= 0.65)
        .count();
    let multi_color = rows
        .iter()
        .filter(|r| r.color_std >= 18.0 && r.hue_spread >= 0.15 && r.polar_order <= 0.65)
        .count();
    let rich_both = rows
        .iter()
        .filter(|r| {
            r.gini > nm.field_gini + 0.06
                && r.color_std >= 18.0
                && r.hue_spread >= 0.15
                && r.polar_order <= 0.65
        })
        .count();
    let flocks = rows.iter().filter(|r| r.polar_order > 0.65).count();

    println!(
        "\nSUMMARY ({} genomes in {:.1}s = {:.2}s/genome):",
        rows.len(),
        elapsed,
        elapsed / rows.len() as f64
    );
    println!(
        "  structured (gini > null+0.08, polar<=0.65): {structured}/{} ({:.1}%)",
        rows.len(),
        100.0 * structured as f32 / n
    );
    println!(
        "  multi-color (cstd>=18, hue_spread>=0.15):   {multi_color}/{} ({:.1}%)",
        rows.len(),
        100.0 * multi_color as f32 / n
    );
    println!(
        "  BOTH structured + multi-color:              {rich_both}/{} ({:.1}%)",
        rows.len(),
        100.0 * rich_both as f32 / n
    );
    println!(
        "  global flocks (polar_order > 0.65):         {flocks}/{} ({:.1}%)",
        rows.len(),
        100.0 * flocks as f32 / n
    );

    rows.sort_by(|a, b| b.score.total_cmp(&a.score));
    println!("\nTOP 12 GEN-0 WORLDS:");
    for (rank, r) in rows.iter().take(12).enumerate() {
        println!(
            "  #{:02} {:<20} score={:.3} gini={:.3} disp={:5.1} polar={:.2} spd={:.3} cstd={:4.1} sat={:.2} hue={:.2}",
            rank + 1,
            r.label,
            r.score,
            r.gini,
            r.dispersion,
            r.polar_order,
            r.mean_speed,
            r.color_std,
            r.sat_mean,
            r.hue_spread
        );
    }

    // Re-run and render the top 6 worlds (macro 1x + zoom 3.5x) for direct visual inspection.
    for (rank, r) in rows.iter().take(6).enumerate() {
        let cfg = base_for(r.frame, r.seed);
        engine.reset(cfg.clone())?;
        engine.step(ticks);
        let cam_zoom = CameraState {
            cx: cfg.grid_size as f32 * 0.5,
            cy: cfg.grid_size as f32 * 0.5,
            zoom: 3.5,
        };
        renderer.save_png(
            &engine.resources(),
            &cam_macro,
            &rcfg,
            512,
            512,
            &out_dir.join(format!("top{:02}_{}_macro.png", rank + 1, r.label)),
        )?;
        let mut dome_rcfg = rcfg.clone();
        dome_rcfg.mode = RenderMode::VoronoiDome;
        renderer.save_png(
            &engine.resources(),
            &cam_zoom,
            &dome_rcfg,
            512,
            512,
            &out_dir.join(format!("top{:02}_{}_zoom.png", rank + 1, r.label)),
        )?;
    }

    println!("\nSaved snapshots to {}", out_dir.display());
    Ok(())
}
