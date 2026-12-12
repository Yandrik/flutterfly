use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result};
use sim_core::config::{CameraState, RenderConfig, RenderMode};
use sim_core::{
    EvalMapExtractor, GpuContext, SimEngine, SimRenderer, load_checkpoint, save_checkpoint,
};
use tracing::info;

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
    pub out_dir: PathBuf,
    pub save_checkpoint: bool,
    pub save_preview_png: bool,
}

/// Run a deterministic headless trial, dumping 256x256 `.flm` eval maps + `metrics.jsonl`
/// + optional final `.flf` checkpoint & PNG snapshot (for Milestone 3 Python evaluator).
pub fn run_headless_trial(args: HeadlessRunArgs) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    let cfg = resolve_preset(&args.preset, args.seed)?;
    let gpu = GpuContext::new_headless(args.gpu)?;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;
    let mut eval_extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;

    let metrics_path = args.out_dir.join("metrics.jsonl");
    let mut metrics_file = BufWriter::new(File::create(&metrics_path)?);
    std::fs::write(
        args.out_dir.join("config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;

    let t0 = Instant::now();
    let interval = args.eval_interval.max(1);
    let mut remaining = args.ticks;
    while remaining > 0 {
        let step_now = remaining.min(interval);
        let mut chunk_rem = step_now;
        while chunk_rem > 0 {
            let batch = chunk_rem.min(64);
            engine.step(batch);
            chunk_rem -= batch;
        }
        gpu.device.poll(wgpu::Maintain::Wait);
        remaining -= step_now;

        let eval_map = eval_extractor.extract(&engine)?;
        let flm_path = args.out_dir.join(format!("eval_t{:06}.flm", eval_map.tick));
        eval_map.save_binary(&flm_path)?;
        serde_json::to_writer(&mut metrics_file, &eval_map.metrics)?;
        writeln!(metrics_file)?;
    }
    metrics_file.flush()?;

    let mut render_hash = String::new();
    if args.save_preview_png {
        let mut renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            768,
            768,
        )?;
        render_hash = renderer.shader_hash();
        let res = engine.resources();
        let cam = CameraState::centered(cfg.grid_size);
        let rcfg = RenderConfig::default();
        renderer.save_png(
            &res,
            &cam,
            &rcfg,
            768,
            768,
            &args.out_dir.join(format!("macro_t{:06}.png", engine.tick())),
        )?;
    }

    if args.save_checkpoint {
        let ckpt_path = args
            .out_dir
            .join(format!("{}_s{}_t{:06}.flf", cfg.preset_name, cfg.seed, engine.tick()));
        save_checkpoint(&engine, &gpu.info.name, &render_hash, &ckpt_path)?;
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let sps = args.ticks as f64 / elapsed.max(1e-6);
    info!(
        out_dir = ?args.out_dir,
        ticks = args.ticks,
        elapsed_s = elapsed,
        steps_per_sec = sps,
        "Headless trial complete"
    );
    Ok(())
}
