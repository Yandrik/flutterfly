use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result};
use sim_core::config::{CameraState, RenderConfig, RenderMode};
use sim_core::{
    EvalMapExtractor, GpuContext, SimEngine, SimRenderer, export_genome_bank, load_checkpoint,
    load_genome_bank, save_checkpoint, seed_engine_from_genome_bank,
};
use tracing::{info, warn};

use crate::protocol::resolve_preset;

pub struct RenderVideoArgs {
    pub input: String,
    pub seed: Option<u64>,
    pub output: PathBuf,
    pub gpu: usize,
    pub warmup_ticks: u32,
    pub frames: u32,
    pub ticks_per_frame: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
    pub supersample: bool,
    pub zoom_start: f32,
    pub zoom_end: f32,
    pub mode: RenderMode,
    pub contours: bool,
    pub crf: u32,
}

/// Export an H.264 BT.709 MP4 video via `ffmpeg` using optional 2x supersampling.
pub fn export_video(args: RenderVideoArgs) -> Result<()> {
    let gpu = GpuContext::new_headless(args.gpu)?;

    let (mut engine, grid_size) = if args.input.ends_with(".flf") {
        let meta = sim_core::read_checkpoint_meta(std::path::Path::new(&args.input))?;
        let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), meta.config.clone())?;
        load_checkpoint(&mut engine, std::path::Path::new(&args.input))?;
        let g = engine.config().grid_size;
        (engine, g)
    } else {
        let cfg = resolve_preset(&args.input, args.seed)?;
        let g = cfg.grid_size;
        let engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg)?;
        (engine, g)
    };

    if args.warmup_ticks > 0 {
        info!(ticks = args.warmup_ticks, "Running warmup ticks before video capture");
        let mut rem = args.warmup_ticks;
        while rem > 0 {
            let chunk = rem.min(64);
            engine.step(chunk);
            rem -= chunk;
        }
        gpu.device.poll(wgpu::Maintain::Wait);
    }

    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        args.width,
        args.height,
    )?;

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let size_arg = format!("{}x{}", args.width, args.height);
    let fps_arg = args.fps.to_string();
    let crf_arg = args.crf.to_string();

    let mut child = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &size_arg,
            "-r",
            &fps_arg,
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-crf",
            &crf_arg,
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
        ])
        .arg(&args.output)
        .stdin(Stdio::piped())
        .spawn()
        .context("Failed to spawn ffmpeg (is ffmpeg installed on PATH?)")?;

    let mut stdin = child
        .stdin
        .take()
        .context("Failed to open ffmpeg stdin pipe")?;

    let mut render_cfg = RenderConfig::default();
    render_cfg.mode = args.mode;
    render_cfg.contours_enabled = args.contours;

    let mut camera = CameraState::centered(grid_size);
    let t0 = Instant::now();

    for frame_idx in 0..args.frames {
        let frac = if args.frames <= 1 {
            0.0
        } else {
            frame_idx as f32 / (args.frames - 1) as f32
        };
        // Smooth log-space zoom interpolation (matches microscope feel)
        let log_z0 = args.zoom_start.max(0.5).ln();
        let log_z1 = args.zoom_end.max(0.5).ln();
        camera.zoom = (log_z0 + (log_z1 - log_z0) * frac).exp();

        if frame_idx > 0 && args.ticks_per_frame > 0 {
            engine.step(args.ticks_per_frame);
            gpu.device.poll(wgpu::Maintain::Wait);
        }

        let res = engine.resources();
        let rgba = if args.supersample {
            renderer.render_to_rgba8_supersampled(&res, &camera, &render_cfg, args.width, args.height)?
        } else {
            renderer.render_to_rgba8(&res, &camera, &render_cfg, args.width, args.height)?
        };
        stdin
            .write_all(&rgba)
            .context("Failed writing RGBA frame to ffmpeg stdin")?;
    }

    drop(stdin);
    let status = child.wait().context("Failed waiting on ffmpeg process")?;
    anyhow::ensure!(status.success(), "ffmpeg exited with status {status}");

    info!(
        output = ?args.output,
        frames = args.frames,
        elapsed_s = t0.elapsed().as_secs_f32(),
        supersample = args.supersample,
        "Exported MP4 video"
    );
    Ok(())
}

pub struct HeadlessRunArgs {
    pub preset: String,
    pub seed: Option<u64>,
    pub gpu: usize,
    pub ticks: u32,
    pub eval_interval: u32,
    pub macro_interval: u32,
    pub out_dir: PathBuf,
    pub save_checkpoint: bool,
    pub keep_last_checkpoints: usize,
    pub save_preview_png: bool,
    pub genome_bank: Option<PathBuf>,
    pub export_genome_bank: Option<PathBuf>,
    pub export_genome_count: usize,
    pub early_stop_pop_frac: f32,
}

/// Run a deterministic headless trial, dumping 256x256 `.flm` eval maps + `metrics.jsonl`
/// + periodic macro PNGs + rolling checkpoints + optional genome bank I/O (for Milestone 3).
pub fn run_headless_trial(args: HeadlessRunArgs) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    let cfg = resolve_preset(&args.preset, args.seed)?;
    let gpu = GpuContext::new_headless(args.gpu)?;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;

    if let Some(bank_path) = &args.genome_bank {
        let (_meta, genomes) = load_genome_bank(bank_path)?;
        let seeded = seed_engine_from_genome_bank(&mut engine, &genomes)?;
        info!(bank = ?bank_path, seeded, "Seeded trial from genome bank");
    }

    let mut eval_extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
    let need_renderer = args.save_preview_png || args.macro_interval > 0;
    let mut renderer = if need_renderer {
        Some(SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            384,
            384,
        )?)
    } else {
        None
    };
    let render_hash = renderer
        .as_ref()
        .map(SimRenderer::shader_hash)
        .unwrap_or_default();

    let metrics_path = args.out_dir.join("metrics.jsonl");
    let mut metrics_file = BufWriter::new(File::create(&metrics_path)?);
    std::fs::write(
        args.out_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;

    let t0 = Instant::now();
    let eval_iv = args.eval_interval.max(1);
    let macro_iv = args.macro_interval;
    let mut next_eval = eval_iv;
    let mut next_macro = if macro_iv > 0 { macro_iv } else { u32::MAX };
    let mut rolling_ckpts: VecDeque<PathBuf> = VecDeque::new();
    let mut early_stopped_reason: Option<String> = None;

    let macro_cam = CameraState::centered(cfg.grid_size);
    let macro_rcfg = RenderConfig::default();

    while engine.tick() < args.ticks {
        let cur = engine.tick();
        let next_stop = args.ticks.min(next_eval).min(next_macro);
        let mut step_rem = next_stop.saturating_sub(cur);
        while step_rem > 0 {
            let batch = step_rem.min(64);
            engine.step(batch);
            step_rem -= batch;
        }
        gpu.device.poll(wgpu::Maintain::Wait);
        let tick = engine.tick();

        if tick >= next_eval || tick == args.ticks {
            let eval_map = eval_extractor.extract(&engine)?;
            let flm_path = args.out_dir.join(format!("eval_t{tick:06}.flm"));
            eval_map.save_binary(&flm_path)?;
            serde_json::to_writer(&mut metrics_file, &eval_map.metrics)?;
            writeln!(metrics_file)?;
            metrics_file.flush()?;

            // Fast Tier-0 early-stop check right inside runner (kills broken/extinct runs in < 1s)
            if eval_map.metrics.non_finite_count > 0 {
                early_stopped_reason = Some(format!(
                    "non_finite_count={} at tick={tick}",
                    eval_map.metrics.non_finite_count
                ));
                break;
            }
            let min_pop = ((cfg.target_pop as f32) * args.early_stop_pop_frac).round() as u32;
            if tick >= 500 && args.early_stop_pop_frac > 0.0 && eval_map.metrics.live_count < min_pop {
                early_stopped_reason = Some(format!(
                    "extinction live={} < min_pop={} at tick={tick}",
                    eval_map.metrics.live_count, min_pop
                ));
                break;
            }

            if args.keep_last_checkpoints > 0 {
                let ckpt_path = args.out_dir.join(format!("ckpt_t{tick:06}.flf"));
                save_checkpoint(&engine, &gpu.info.name, &render_hash, &ckpt_path)?;
                rolling_ckpts.push_back(ckpt_path);
                while rolling_ckpts.len() > args.keep_last_checkpoints {
                    if let Some(old) = rolling_ckpts.pop_front() {
                        let _ = std::fs::remove_file(old);
                    }
                }
            }
            next_eval = tick.saturating_add(eval_iv);
        }

        if macro_iv > 0 && (tick >= next_macro || tick == args.ticks) {
            if let Some(ren) = renderer.as_mut() {
                let res = engine.resources();
                ren.save_png(
                    &res,
                    &macro_cam,
                    &macro_rcfg,
                    384,
                    384,
                    &args.out_dir.join(format!("macro_t{tick:06}.png")),
                )?;
            }
            next_macro = tick.saturating_add(macro_iv);
        }
    }
    metrics_file.flush()?;

    if let Some(reason) = &early_stopped_reason {
        warn!(reason = %reason, "Early-stopped headless trial");
        std::fs::write(
            args.out_dir.join("early_stopped.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "tick": engine.tick(),
                "reason": reason,
            }))?,
        )?;
    }

    if args.save_preview_png {
        if let Some(ren) = renderer.as_mut() {
            let final_macro = args.out_dir.join(format!("macro_t{:06}.png", engine.tick()));
            if !final_macro.exists() {
                let res = engine.resources();
                ren.save_png(&res, &macro_cam, &macro_rcfg, 768, 768, &final_macro)?;
            }
        }
    }

    if args.save_checkpoint && early_stopped_reason.is_none() {
        let ckpt_path = args
            .out_dir
            .join(format!("{}_s{}_t{:06}.flf", cfg.preset_name, cfg.seed, engine.tick()));
        save_checkpoint(&engine, &gpu.info.name, &render_hash, &ckpt_path)?;
    }

    if let Some(bank_out) = &args.export_genome_bank {
        if early_stopped_reason.is_none() {
            if let Ok(n) = export_genome_bank(&engine, args.export_genome_count.max(1), bank_out) {
                info!(path = ?bank_out, genomes = n, "Exported elite genome bank");
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let ran_ticks = engine.tick();
    let sps = ran_ticks as f64 / elapsed.max(1e-6);
    info!(
        out_dir = ?args.out_dir,
        ticks = ran_ticks,
        elapsed_s = elapsed,
        steps_per_sec = sps,
        early_stopped = early_stopped_reason.is_some(),
        "Headless trial complete"
    );
    Ok(())
}
