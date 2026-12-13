use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sim_core::config::{CameraState, RenderConfig, RenderMode, SimConfig};
use sim_core::layout::{
    ALIVE_BIT, Cell, fresh_cell_id, hsv_to_rgb, pack_flags_color, pack2x16snorm, pcg4d,
};
use sim_core::{
    EngineState, EvalMapExtractor, GpuContext, SimEngine, SimRenderer, SimStats, load_checkpoint,
    read_checkpoint_meta, save_checkpoint,
};
use tracing::info;

#[derive(Clone, Debug, Deserialize)]
pub struct CropSpec {
    /// Optional checkpoint override (allows batching crops across multiple checkpoints).
    pub checkpoint: Option<PathBuf>,
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
    #[serde(default = "default_crop_size")]
    pub width: u32,
    #[serde(default = "default_crop_size")]
    pub height: u32,
    #[serde(default)]
    pub contours: bool,
    #[serde(default = "default_mode")]
    pub mode: RenderMode,
    pub out: PathBuf,
}

fn default_crop_size() -> u32 {
    384
}

fn default_mode() -> RenderMode {
    RenderMode::StainedGlass
}

/// Render a JSON list of zoomed organism crops from one or more `.flf` checkpoints.
pub fn render_crops_batch(
    default_checkpoint: Option<&Path>,
    crops_json_path: &Path,
    gpu_index: usize,
) -> Result<usize> {
    let text = std::fs::read_to_string(crops_json_path)
        .with_context(|| format!("Failed to read crops JSON at {:?}", crops_json_path))?;
    let specs: Vec<CropSpec> = serde_json::from_str(&text)
        .with_context(|| format!("Failed to parse crops JSON at {:?}", crops_json_path))?;
    if specs.is_empty() {
        return Ok(0);
    }

    // Group crops by checkpoint path so each .flf is loaded onto GPU at most once.
    let mut grouped: BTreeMap<PathBuf, Vec<CropSpec>> = BTreeMap::new();
    for spec in specs {
        let ckpt = spec
            .checkpoint
            .clone()
            .or_else(|| default_checkpoint.map(Path::to_path_buf))
            .context("Each crop entry requires `checkpoint` or CLI `--checkpoint`")?;
        grouped.entry(ckpt).or_default().push(spec);
    }

    let gpu = GpuContext::new_headless(gpu_index)?;
    let mut engine: Option<SimEngine> = None;
    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        384,
        384,
    )?;

    let mut total = 0usize;
    for (ckpt_path, batch) in grouped {
        let meta = read_checkpoint_meta(&ckpt_path)?;
        let eng = match engine.as_mut() {
            Some(e) => e,
            None => {
                engine = Some(SimEngine::new(
                    gpu.device.clone(),
                    gpu.queue.clone(),
                    meta.config.clone(),
                )?);
                engine.as_mut().unwrap()
            }
        };
        load_checkpoint(eng, &ckpt_path)?;

        let res = eng.resources();
        for spec in batch {
            if let Some(parent) = spec.out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let mut cam = CameraState {
                cx: spec.cx,
                cy: spec.cy,
                zoom: spec.zoom,
            };
            cam.wrap(eng.config().grid_size);

            let mut rcfg = RenderConfig::default();
            rcfg.mode = spec.mode;
            rcfg.contours_enabled = spec.contours;
            if !spec.contours {
                rcfg.contour_opacity = 0.0;
            }
            renderer.save_png(&res, &cam, &rcfg, spec.width, spec.height, &spec.out)?;
            total += 1;
        }
    }

    info!(count = total, "Rendered organism crop batch");
    Ok(total)
}

#[derive(Serialize)]
struct SyntheticGroundTruth {
    grid_size: u32,
    crop_size: u32,
    butterfly_targets: Vec<String>,
    circle_distractors: Vec<String>,
    noise_distractors: Vec<String>,
    sequence_ticks: Vec<u32>,
    butterfly_trajectory: Vec<[f32; 2]>,
    butterfly_velocity: [f32; 2],
    distractor_circle_center: [f32; 2],
}

fn rand01(seed: u32, a: u32, b: u32, c: u32) -> [f32; 4] {
    let h = pcg4d([seed, a, b, c]);
    let s = 1.0 / (u32::MAX as f32);
    [
        h[0] as f32 * s,
        h[1] as f32 * s,
        h[2] as f32 * s,
        h[3] as f32 * s,
    ]
}

fn make_cell(
    pos: [f32; 2],
    vel: [f32; 2],
    polarity: [f32; 2],
    energy: f32,
    lineage_id: u32,
    rgb: [f32; 3],
) -> Cell {
    Cell {
        pos,
        vel,
        polarity,
        energy,
        age: 120.0,
        hidden_packed: [pack2x16snorm(0.2, -0.1); 4],
        traits_packed: [pack2x16snorm(0.2, 0.2), pack2x16snorm(0.2, 0.5)],
        lineage_id,
        flags_color: pack_flags_color(rgb[0], rgb[1], rgb[2], true) | ALIVE_BIT,
    }
}

/// Build a bilaterally symmetric multi-organ Voronoi butterfly organism centered at `center`,
/// facing direction `heading_rad` (where `-PI/2` = pointing straight UP in screen coordinates).
#[allow(clippy::too_many_arguments)]
fn append_synthetic_butterfly(
    out: &mut Vec<Cell>,
    center: [f32; 2],
    heading_rad: f32,
    scale: f32,
    vel: [f32; 2],
    lineage_id: u32,
    variant_seed: u32,
    grid_size: f32,
) {
    let fwd = [heading_rad.cos(), heading_rad.sin()];
    let right = [-fwd[1], fwd[0]];

    let r_pal = rand01(variant_seed, 11, 22, 33);
    let hue_wing = r_pal[0];
    let hue_hind = (hue_wing + 0.14 + 0.12 * r_pal[1]).rem_euclid(1.0);
    let hue_spine = (hue_wing + 0.45).rem_euclid(1.0);
    let hue_head = (hue_wing + 0.22).rem_euclid(1.0);
    let hue_spot = (hue_wing + 0.58).rem_euclid(1.0);

    let wing_sweep = 0.25 + 0.35 * r_pal[2];
    let wing_span = (13.0 + 4.0 * r_pal[3]) * scale;
    let body_len = (10.5 + 2.0 * r_pal[1]) * scale;

    let mut push_local = |lx: f32, ly: f32, energy: f32, rgb: [f32; 3]| {
        // lx = lateral (+right), ly = forward (+fwd)
        let wx = (center[0] + right[0] * lx + fwd[0] * ly).rem_euclid(grid_size);
        let wy = (center[1] + right[1] * lx + fwd[1] * ly).rem_euclid(grid_size);
        out.push(make_cell([wx, wy], vel, fwd, energy, lineage_id, rgb));
    };

    // 1. Axial body (head prow + compressed thorax spine + tapered abdomen tail)
    for i in 0..70u32 {
        let u = rand01(variant_seed, 100, i, 1);
        let t = (i as f32 / 69.0) * 2.0 - 1.0; // -1 (tail) .. +1 (head)
        let ly = t * body_len * 0.72;
        let width = if t > 0.45 {
            2.1 * scale // head
        } else if t > -0.2 {
            1.7 * scale // thorax
        } else {
            (1.4 - 0.8 * ((-t - 0.2) / 0.8)) * scale // tapered tail
        };
        let lx = (u[0] * 2.0 - 1.0) * width;
        let rgb = if t > 0.45 {
            hsv_to_rgb(hue_head, 0.92, 1.0)
        } else if t > -0.25 {
            hsv_to_rgb(hue_spine, 0.92, 0.96)
        } else {
            hsv_to_rgb((hue_spine + 0.12).rem_euclid(1.0), 0.88, 0.90)
        };
        push_local(lx, ly, 2.2, rgb);
    }

    // 2. Bilateral mirrored forewings + hindwings + glowing eyespots (exact left/right mirror!)
    // Forewings: ~160 mirrored pairs = 320 cells
    for i in 0..160u32 {
        let u = rand01(variant_seed, 200, i, 2);
        // Sample polar coordinates inside an asymmetric swept butterfly forewing lobe
        let theta = u[0] * std::f32::consts::PI; // 0..pi on right half
        let r_frac = u[1].sqrt();
        // Butterfly wing envelope: wider near upper-outer tip, pinched near waist
        let lobe_r =
            wing_span * (0.55 + 0.48 * theta.sin() + 0.22 * (2.0 * theta - 0.4).sin().max(0.0));
        let rad = r_frac * lobe_r;
        let lx = 1.6 * scale + rad * theta.sin().max(0.08);
        let ly = rad * theta.cos() * 0.72 + wing_sweep * lx + 1.8 * scale;

        // Eyespot on outer forewing
        let spot_dx = lx - wing_span * 0.56;
        let spot_dy = ly - wing_span * 0.34;
        let in_spot = (spot_dx * spot_dx + spot_dy * spot_dy) < (2.4 * scale).powi(2);

        let rgb = if in_spot {
            hsv_to_rgb(hue_spot, 0.95, 1.0)
        } else {
            let edge_tint = (r_frac * 0.08).clamp(0.0, 0.12);
            let val = (0.98 - 0.25 * r_frac).clamp(0.65, 1.0);
            hsv_to_rgb((hue_wing + edge_tint).rem_euclid(1.0), 0.92, val)
        };
        let e = 2.0 - 0.6 * r_frac;
        push_local(lx, ly, e, rgb);
        push_local(-lx, ly, e, rgb);
    }

    // Hindwings: ~95 mirrored pairs = 190 cells
    for i in 0..95u32 {
        let u = rand01(variant_seed, 300, i, 3);
        let theta = u[0] * std::f32::consts::PI;
        let r_frac = u[1].sqrt();
        let lobe_r = wing_span * 0.62 * (0.6 + 0.4 * theta.sin());
        let rad = r_frac * lobe_r;
        let lx = 1.4 * scale + rad * theta.sin().max(0.1);
        let ly = -body_len * 0.25 - rad * (0.45 + 0.55 * theta.cos().abs()) * 0.62;
        let rgb = hsv_to_rgb(hue_hind, 0.90, (0.95 - 0.25 * r_frac).clamp(0.6, 1.0));
        let e = 1.8 - 0.5 * r_frac;
        push_local(lx, ly, e, rgb);
        push_local(-lx, ly, e, rgb);
    }

    // 3. Antennae tips (2 mirrored arcs at prow)
    for i in 0..10u32 {
        let t = (i as f32 + 1.0) / 10.0;
        let lx = (1.0 + 3.2 * t.powf(1.3)) * scale;
        let ly = (body_len * 0.72 + 4.8 * t) * scale;
        let rgb = hsv_to_rgb(hue_head, 0.95, 1.0);
        push_local(lx, ly, 1.7, rgb);
        push_local(-lx, ly, 1.7, rgb);
    }
}

/// Build a featureless radially symmetric circular blob distractor (must score ~0 on S_sym!).
fn append_circle_distractor(
    out: &mut Vec<Cell>,
    center: [f32; 2],
    radius: f32,
    lineage_id: u32,
    seed: u32,
    grid_size: f32,
) {
    let hue = rand01(seed, 400, 1, 2)[0];
    let rgb_core = hsv_to_rgb(hue, 0.9, 0.95);
    let rgb_rim = hsv_to_rgb((hue + 0.12).rem_euclid(1.0), 0.85, 0.85);
    for i in 0..260u32 {
        let u = rand01(seed, 401, i, 7);
        let r = radius * u[0].sqrt();
        let ang = u[1] * std::f32::consts::TAU;
        let wx = (center[0] + r * ang.cos()).rem_euclid(grid_size);
        let wy = (center[1] + r * ang.sin()).rem_euclid(grid_size);
        let rgb = if r < radius * 0.55 { rgb_core } else { rgb_rim };
        out.push(make_cell(
            [wx, wy],
            [0.0, 0.0],
            [1.0, 0.0],
            1.8,
            lineage_id,
            rgb,
        ));
    }
}

/// Build an asymmetric amorphous noise blob distractor.
fn append_noise_distractor(
    out: &mut Vec<Cell>,
    center: [f32; 2],
    radius: f32,
    lineage_id: u32,
    seed: u32,
    grid_size: f32,
) {
    for i in 0..220u32 {
        let u = rand01(seed, 501, i, 13);
        let ang = u[0] * std::f32::consts::TAU;
        // Strongly asymmetric distorted radius
        let asym =
            0.45 + 0.75 * (ang + 0.8).sin().max(0.0) + 0.55 * (3.0 * ang - 0.5).cos().max(0.0);
        let r = radius * u[1].sqrt() * asym;
        let wx = (center[0] + r * ang.cos()).rem_euclid(grid_size);
        let wy = (center[1] + r * ang.sin()).rem_euclid(grid_size);
        let rgb = hsv_to_rgb(u[2], 0.9, 0.92);
        out.push(make_cell(
            [wx, wy],
            [0.0, 0.0],
            [ang.cos(), ang.sin()],
            1.6,
            lineage_id.wrapping_add(i * 2654435761),
            rgb,
        ));
    }
}

fn upload_synthetic_cells(engine: &mut SimEngine, live_cells: &[Cell], tick: u32) -> Result<()> {
    let cfg = engine.config().clone();
    let slots = cfg.max_cells as usize;
    let lo_slots = engine.weights_half_slots() as usize;
    let hi_slots = slots - lo_slots;
    let shape = engine.rnn_shape();
    let words = shape.weight_words() as usize;
    let g = cfg.grid_size as usize;
    let m = g / 2;
    let c = g / 8;

    let mut cells = vec![Cell::default(); slots];
    let n = live_cells.len().min(slots);
    cells[..n].copy_from_slice(&live_cells[..n]);

    let state = EngineState {
        shape,
        tick,
        stats: SimStats {
            live_count: n as u32,
            free_count: (slots - n) as u32,
            pop_ema: n as f32,
            oasis_power_eff: cfg.oasis_power,
            ..SimStats::default()
        },
        cells,
        weights_lo: vec![0u32; lo_slots * words],
        weights_hi: vec![0u32; hi_slots * words],
        hidden_ext: vec![0u32; slots * shape.hidden_ext_words() as usize],
        fine_a: vec![[0.0; 4]; g * g],
        fine_b: vec![[0.0; 4]; g * g],
        med: vec![[0.0; 4]; m * m],
        coarse: vec![[0.0; 4]; c * c],
        food: vec![0; g * g],
        cell_ids: (0..cfg.max_cells)
            .map(|slot| fresh_cell_id(tick, slot))
            .collect(),
        adhesion: vec![0; slots],
        ..EngineState::default()
    };
    engine.upload_state(&state)?;
    Ok(())
}

/// Generate in-style synthetic Voronoi butterfly target images, negative distractors,
/// and a 4-snapshot moving synthetic butterfly FLM1 + checkpoint sequence for Milestone 3
/// end-to-end validation (spec.md Section 7.3).
pub fn generate_synthetic_suite(
    out_dir: &Path,
    gpu_index: usize,
    butterfly_count: usize,
    crop_size: u32,
) -> Result<()> {
    let bf_dir = out_dir.join("butterflies");
    let dist_dir = out_dir.join("distractors");
    let seq_dir = out_dir.join("sequence");
    std::fs::create_dir_all(&bf_dir)?;
    std::fs::create_dir_all(&dist_dir)?;
    std::fs::create_dir_all(&seq_dir)?;

    let mut cfg = SimConfig::search_default();
    cfg.preset_name = "synthetic_voronoi_suite".to_string();
    cfg.grid_size = 512;
    cfg.max_cells = 16_384;
    cfg.target_pop = 2_000;
    cfg.initial_pop = 1_024;
    cfg.num_oases = 0;
    cfg.oasis_power = 0.0;
    cfg.ambient_energy = 0.0;

    let gpu = GpuContext::new_headless(gpu_index)?;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        crop_size,
        crop_size,
    )?;
    let mut eval_extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;

    let mut rcfg = RenderConfig::default();
    rcfg.mode = RenderMode::StainedGlass;
    rcfg.contours_enabled = false;
    rcfg.contour_opacity = 0.0;
    rcfg.splat_radius_cells = 2.6;
    rcfg.bokeh_gamma = 1.75;
    rcfg.bloom_strength = 0.25;

    let cam_center = CameraState {
        cx: 256.0,
        cy: 256.0,
        zoom: 11.0,
    };

    // 1. Canonical upward-facing synthetic Voronoi butterfly targets (for SigLIP/CLIP embedding bank)
    let mut butterfly_targets = Vec::new();
    for i in 0..butterfly_count {
        let mut cells = Vec::with_capacity(640);
        let scale = 0.85 + 0.30 * rand01(1000 + i as u32, 1, 2, 3)[0];
        append_synthetic_butterfly(
            &mut cells,
            [256.0, 256.0],
            -std::f32::consts::FRAC_PI_2, // nose pointing straight UP in screen coords
            scale,
            [0.0, -0.6],
            0xB077_0001u32 + i as u32,
            1000 + i as u32,
            512.0,
        );
        upload_synthetic_cells(&mut engine, &cells, 0)?;
        let fname = format!("butterflies/butterfly_{i:02}.png");
        let res = engine.resources();
        renderer.save_png(
            &res,
            &cam_center,
            &rcfg,
            crop_size,
            crop_size,
            &out_dir.join(&fname),
        )?;
        butterfly_targets.push(fname);
    }

    // 2. Negative distractors rendered through the EXACT SAME Voronoi shader
    let mut circle_distractors = Vec::new();
    for i in 0..4usize {
        let mut cells = Vec::with_capacity(300);
        append_circle_distractor(
            &mut cells,
            [256.0, 256.0],
            11.0 + i as f32 * 1.2,
            0xC1C0_0001u32 + i as u32,
            2000 + i as u32,
            512.0,
        );
        upload_synthetic_cells(&mut engine, &cells, 0)?;
        let fname = format!("distractors/circle_{i:02}.png");
        let res = engine.resources();
        renderer.save_png(
            &res,
            &cam_center,
            &rcfg,
            crop_size,
            crop_size,
            &out_dir.join(&fname),
        )?;
        circle_distractors.push(fname);
    }

    let mut noise_distractors = Vec::new();
    for i in 0..4usize {
        let mut cells = Vec::with_capacity(300);
        append_noise_distractor(
            &mut cells,
            [256.0, 256.0],
            12.0 + i as f32 * 1.0,
            0xDEAD_0001u32 + i as u32,
            3000 + i as u32,
            512.0,
        );
        upload_synthetic_cells(&mut engine, &cells, 0)?;
        let fname = format!("distractors/noise_{i:02}.png");
        let res = engine.resources();
        renderer.save_png(
            &res,
            &cam_center,
            &rcfg,
            crop_size,
            crop_size,
            &out_dir.join(&fname),
        )?;
        noise_distractors.push(fname);
    }

    // 3. Moving 4-snapshot synthetic butterfly trajectory (FLM1 + checkpoints) for full ROI tracker test!
    // Butterfly swims diagonally along heading = -0.65 rad (up-right) across open void,
    // alongside a stationary circular distractor so the tracker + symmetry scorer must separate them.
    let heading = -0.65f32;
    let speed = 0.22f32; // 0.22 texels/tick => 33 texels per 150-tick interval!
    let vel = [heading.cos() * speed, heading.sin() * speed];
    let circle_pos = [370.0f32, 355.0f32];
    let ticks = [150u32, 300, 450, 600];
    let mut trajectory = Vec::new();

    for (step_idx, &tick) in ticks.iter().enumerate() {
        let dt = (step_idx as f32) * 150.0;
        let pos = [
            (180.0 + vel[0] * dt).rem_euclid(512.0),
            (310.0 + vel[1] * dt).rem_euclid(512.0),
        ];
        trajectory.push(pos);

        let mut cells = Vec::with_capacity(1200);
        append_synthetic_butterfly(
            &mut cells,
            pos,
            heading,
            1.15,
            vel,
            0xB077_7777u32,
            9001,
            512.0,
        );
        append_circle_distractor(&mut cells, circle_pos, 12.0, 0xC1C1_1111u32, 9002, 512.0);
        // Add a tiny dash of sparse background specks far from both objects
        for k in 0..80u32 {
            let u = rand01(9999, tick, k, 5);
            let px = u[0] * 512.0;
            let py = u[1] * 512.0;
            let d_bf = ((px - pos[0]).powi(2) + (py - pos[1]).powi(2)).sqrt();
            let d_ci = ((px - circle_pos[0]).powi(2) + (py - circle_pos[1]).powi(2)).sqrt();
            if d_bf > 45.0 && d_ci > 45.0 {
                cells.push(make_cell(
                    [px, py],
                    [0.0, 0.0],
                    [1.0, 0.0],
                    0.5,
                    0x1000_0000u32 + k,
                    hsv_to_rgb(u[2], 0.8, 0.7),
                ));
            }
        }

        upload_synthetic_cells(&mut engine, &cells, tick)?;
        let em = eval_extractor.extract(&engine)?;
        em.save_binary(&seq_dir.join(format!("eval_t{tick:06}.flm")))?;
        save_checkpoint(
            &engine,
            &gpu.info.name,
            &renderer.shader_hash(),
            &seq_dir.join(format!("ckpt_t{tick:06}.flf")),
        )?;
        let res = engine.resources();
        renderer.save_png(
            &res,
            &CameraState::centered(512),
            &rcfg,
            384,
            384,
            &seq_dir.join(format!("macro_t{tick:06}.png")),
        )?;
    }

    let gt = SyntheticGroundTruth {
        grid_size: 512,
        crop_size,
        butterfly_targets,
        circle_distractors,
        noise_distractors,
        sequence_ticks: ticks.to_vec(),
        butterfly_trajectory: trajectory,
        butterfly_velocity: vel,
        distractor_circle_center: circle_pos,
    };
    std::fs::write(
        out_dir.join("ground_truth.json"),
        serde_json::to_string_pretty(&gt)?,
    )?;

    info!(
        out_dir = ?out_dir,
        butterflies = butterfly_count,
        "Generated synthetic Voronoi butterfly suite"
    );
    Ok(())
}
