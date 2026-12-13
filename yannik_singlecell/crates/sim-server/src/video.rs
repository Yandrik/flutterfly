use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sim_core::config::{CameraState, RenderConfig, RenderMode, SimConfig};
use sim_core::{
    EVAL_MAP_SIZE, EvalMapExtractor, GpuContext, SimEngine, SimRenderer, export_genome_bank,
    export_specimen, load_checkpoint, load_genome_bank, read_checkpoint_meta, save_checkpoint,
    seed_engine_from_genome_bank, transplant_specimen,
};
use sim_core::butterfly::{Intervention, WeightChoice, nearest_live_slot, target_of};
use sim_core::experiment::Experiment;
use tracing::{info, warn};

use crate::comparison::{Composition, Output, Overlays, Shoot, shoot};
use crate::protocol::{NetworkArgs, resolve_preset};
use crate::videos::VideoWorld;

/// Single keyframe in a choreographed hero video `storyboard.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoryboardKeyframe {
    /// Normalized timeline position in `[0.0, 1.0]`.
    pub t: f32,
    pub cx: f32,
    pub cy: f32,
    pub zoom: f32,
    #[serde(default = "default_render_mode")]
    pub mode: RenderMode,
    #[serde(default = "default_true")]
    pub contours: bool,
    #[serde(default = "default_contour_opacity")]
    pub contour_opacity: f32,
    #[serde(default = "default_bloom")]
    pub bloom: f32,
    #[serde(default = "default_exposure")]
    pub exposure: f32,
}

fn default_render_mode() -> RenderMode {
    RenderMode::StainedGlass
}
fn default_true() -> bool {
    true
}
fn default_contour_opacity() -> f32 {
    0.38
}
fn default_bloom() -> f32 {
    0.32
}
fn default_exposure() -> f32 {
    1.15
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Storyboard {
    pub keyframes: Vec<StoryboardKeyframe>,
}

impl Storyboard {
    fn sample(&self, t: f32, grid_size: f32) -> (CameraState, RenderConfig) {
        let mut rcfg = RenderConfig::default();
        if self.keyframes.is_empty() {
            return (CameraState::centered(grid_size as u32), rcfg);
        }
        let t = t.clamp(0.0, 1.0);
        let mut idx = 0usize;
        while idx + 1 < self.keyframes.len() && self.keyframes[idx + 1].t <= t {
            idx += 1;
        }
        let a = &self.keyframes[idx];
        let b = if idx + 1 < self.keyframes.len() {
            &self.keyframes[idx + 1]
        } else {
            a
        };
        let span = (b.t - a.t).max(1e-6);
        let u = ((t - a.t) / span).clamp(0.0, 1.0);
        // Smoothstep cubic ease-in-out
        let s = u * u * (3.0 - 2.0 * u);

        // Shortest toroidal pan between keyframe centers
        let mut dx = b.cx - a.cx;
        dx -= grid_size * (dx / grid_size).round();
        let mut dy = b.cy - a.cy;
        dy -= grid_size * (dy / grid_size).round();

        let mut cam = CameraState {
            cx: a.cx + dx * s,
            cy: a.cy + dy * s,
            zoom: (a.zoom.max(0.5).ln() + (b.zoom.max(0.5).ln() - a.zoom.max(0.5).ln()) * s)
                .exp(),
        };
        cam.wrap(grid_size as u32);

        // Step shader mode at midpoint (clean microscope filter switch)
        let active = if u < 0.5 { a } else { b };
        rcfg.mode = active.mode;
        rcfg.contours_enabled = active.contours;
        rcfg.contour_opacity = a.contour_opacity + (b.contour_opacity - a.contour_opacity) * s;
        rcfg.bloom_strength = if rcfg.mode == RenderMode::Brightfield {
            0.0
        } else {
            a.bloom + (b.bloom - a.bloom) * s
        };
        rcfg.exposure = a.exposure + (b.exposure - a.exposure) * s;
        (cam, rcfg)
    }
}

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
    pub cx: Option<f32>,
    pub cy: Option<f32>,
    pub zoom_start: f32,
    pub zoom_end: f32,
    pub mode: RenderMode,
    pub contours: bool,
    pub follow_roi: bool,
    pub storyboard: Option<PathBuf>,
    pub crf: u32,
    pub x264_preset: String,
    pub fork: ForkArgs,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum CliIntervention {
    Nudge,
    Move,
    Rotate,
    Weight,
    Adhesion,
    Kill,
    Clone,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliWorld {
    #[default]
    Main,
    Fork,
    SideBySide,
    /// Two synchronized files, `<output>_original.mp4` and `<output>_altered.mp4`.
    Separate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CliOverlay {
    None,
    Labels,
    Tick,
    Population,
    Graph,
    Highlight,
    Caption,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliFollowWorld {
    #[default]
    Original,
    Altered,
}

/// Forking the world for a comparison video.
#[derive(clap::Args, Clone, Debug, Default)]
pub struct ForkArgs {
    /// After warm-up, fork the world and make this change to one cell of the copy.
    #[arg(long, value_enum)]
    pub intervention: Option<CliIntervention>,
    /// Slot of the cell to change (default: the live cell nearest the camera centre).
    #[arg(long)]
    pub slot: Option<u32>,
    /// Counter-clockwise rotation of the polarity for `rotate`.
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    pub degrees: f32,
    /// Offset in cell diameters for `nudge` (default 0.01) and `clone` (default 1).
    #[arg(long, allow_hyphen_values = true)]
    pub dx: Option<f32>,
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    pub dy: f32,
    /// Destination of `move` in world texels, `X,Y`.
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    pub to: Vec<f32>,
    /// Signed change of the weight or adhesion bias.
    #[arg(long, default_value_t = 1, allow_hyphen_values = true)]
    pub delta: i8,
    /// Genome byte for `weight` (default: the thrust connection of the most active neuron).
    #[arg(long)]
    pub weight_index: Option<usize>,
    /// Change a random core weight for `weight`, chosen with this seed.
    #[arg(long, conflicts_with = "weight_index")]
    pub weight_seed: Option<u64>,
    /// Bias for `adhesion`: 0, 1, 2 = adhesion X, Y, Z; 3 = polarity bias.
    #[arg(long, default_value_t = 0)]
    pub channel: u8,
    /// What the video shows.
    #[arg(long, value_enum, default_value_t = CliWorld::Main)]
    pub world: CliWorld,
    /// Comma-separated overlays, or `none`. Default: all but `graph` side by side, none otherwise.
    #[arg(long, value_enum, value_delimiter = ',')]
    pub overlays: Option<Vec<CliOverlay>>,
    /// The world `--follow-roi` tracks; both use its camera.
    #[arg(long, value_enum, default_value_t = CliFollowWorld::Original)]
    pub follow_world: CliFollowWorld,
}

impl ForkArgs {
    fn intervention(&self) -> Result<Option<Intervention>> {
        let Some(kind) = self.intervention else { return Ok(None) };
        Ok(Some(match kind {
            CliIntervention::Nudge => Intervention::Nudge { dx: self.dx.unwrap_or(0.01), dy: self.dy },
            CliIntervention::Move => {
                let [x, y] = self.to[..] else { anyhow::bail!("move needs --to X,Y") };
                Intervention::Move { to: [x, y] }
            }
            CliIntervention::Rotate => Intervention::Rotate { degrees: self.degrees },
            CliIntervention::Weight => Intervention::MutateWeight {
                choice: match (self.weight_index, self.weight_seed) {
                    (Some(index), _) => WeightChoice::Index { index },
                    (None, Some(seed)) => WeightChoice::Random { seed },
                    (None, None) => WeightChoice::Thrust,
                },
                delta: self.delta,
            },
            CliIntervention::Adhesion => {
                Intervention::MutateAdhesion { channel: self.channel, delta: self.delta }
            }
            CliIntervention::Kill => Intervention::Kill,
            CliIntervention::Clone => Intervention::Clone { dx: self.dx.unwrap_or(1.0), dy: self.dy },
        }))
    }

    fn world(&self) -> VideoWorld {
        match self.world {
            CliWorld::Main => VideoWorld::Main,
            CliWorld::Fork => VideoWorld::Fork,
            CliWorld::SideBySide => VideoWorld::SideBySide,
            CliWorld::Separate => VideoWorld::Separate,
        }
    }

    fn overlays(&self, forked: bool) -> Overlays {
        let Some(list) = &self.overlays else {
            return if self.world == CliWorld::SideBySide { Overlays::comparison(forked) } else { Overlays::default() };
        };
        let on = |o| list.contains(&o);
        Overlays {
            labels: on(CliOverlay::Labels),
            tick: on(CliOverlay::Tick),
            population: on(CliOverlay::Population),
            graph: on(CliOverlay::Graph),
            highlight: on(CliOverlay::Highlight),
            caption: on(CliOverlay::Caption),
        }
    }
}

/// `<stem><suffix>.mp4` next to `output`.
fn sibling(output: &Path, suffix: &str) -> PathBuf {
    let stem = output.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    output.with_file_name(format!("{stem}{suffix}.mp4"))
}

/// An `ffmpeg` process turning sRGB RGBA frames into an H.264 BT.709 MP4.
pub struct Mp4Encoder {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl Mp4Encoder {
    /// Both sides of `size` must be even.
    pub fn start(
        output: &Path,
        (width, height): (u32, u32),
        fps: u32,
        crf: u32,
        x264_preset: &str,
    ) -> Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args(["-y", "-nostdin", "-loglevel", "error"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgba"])
            .args(["-s", &format!("{width}x{height}"), "-r", &fps.to_string(), "-i", "-"])
            // Without the explicit matrix, ffmpeg converts with BT.601 and players show shifted colours.
            .args(["-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int"])
            .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
            .args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
            .args(["-color_range", "tv", "-crf", &crf.to_string(), "-preset", x264_preset])
            .args(["-movflags", "+faststart", "-f", "mp4"])
            .arg(output)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to start ffmpeg (is it installed and on PATH?)")?;
        let stdin = child.stdin.take();
        Ok(Self { child, stdin })
    }

    pub fn write(&mut self, rgba: &[u8]) -> Result<()> {
        let stdin = self.stdin.as_mut().context("ffmpeg has already finished")?;
        if let Err(e) = stdin.write_all(rgba) {
            // ffmpeg quit early; its own message says why.
            self.finish()?;
            return Err(e).context("Failed to pass a frame to ffmpeg");
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        drop(self.stdin.take());
        let mut errors = String::new();
        if let Some(mut stderr) = self.child.stderr.take() {
            let _ = stderr.read_to_string(&mut errors);
        }
        let status = self.child.wait().context("Failed waiting for ffmpeg")?;
        anyhow::ensure!(status.success(), "ffmpeg failed ({status}): {}", errors.trim());
        Ok(())
    }
}

impl Drop for Mp4Encoder {
    fn drop(&mut self) {
        // Only does something when the video was abandoned half way.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Smoothly refine tracked `(cx, cy)` toward the local density center-of-mass within `search_radius`
/// world texels (toroidally wrapped) using the 256x256 GPU eval map.
fn track_local_centroid(
    eval_extractor: &mut EvalMapExtractor,
    engine: &SimEngine,
    cx: f32,
    cy: f32,
    search_radius: f32,
) -> Result<(f32, f32)> {
    let em = eval_extractor.extract(engine)?;
    let g = engine.config().grid_size as f32;
    let bin_world = g / (EVAL_MAP_SIZE as f32);
    let r_bins = (search_radius / bin_world).ceil() as i32;
    let cbx = ((cx / bin_world).floor() as i32).rem_euclid(EVAL_MAP_SIZE as i32);
    let cby = ((cy / bin_world).floor() as i32).rem_euclid(EVAL_MAP_SIZE as i32);
    let r2 = search_radius * search_radius;

    let mut w_sum = 0.0f64;
    let mut dx_sum = 0.0f64;
    let mut dy_sum = 0.0f64;
    for oy in -r_bins..=r_bins {
        let by = (cby + oy).rem_euclid(EVAL_MAP_SIZE as i32) as usize;
        for ox in -r_bins..=r_bins {
            let bx = (cbx + ox).rem_euclid(EVAL_MAP_SIZE as i32) as usize;
            let d = em.density[by * (EVAL_MAP_SIZE as usize) + bx];
            if d <= 0.5 {
                continue;
            }
            let wx = (bx as f32 + 0.5) * bin_world;
            let wy = (by as f32 + 0.5) * bin_world;
            let mut dx = wx - cx;
            dx -= g * (dx / g).round();
            let mut dy = wy - cy;
            dy -= g * (dy / g).round();
            if dx * dx + dy * dy <= r2 {
                // Weight higher-density core bins slightly more strongly to lock onto organisms
                let w = (d as f64) * (d as f64);
                w_sum += w;
                dx_sum += w * dx as f64;
                dy_sum += w * dy as f64;
            }
        }
    }

    if w_sum > 1e-3 {
        let nx = (cx + (dx_sum / w_sum) as f32).rem_euclid(g);
        let ny = (cy + (dy_sum / w_sum) as f32).rem_euclid(g);
        Ok((nx, ny))
    } else {
        Ok((cx, cy))
    }
}

/// Moves `(cx, cy)` a quarter of the way to the organism around it, so the camera glides.
pub fn follow_organism(
    eval_extractor: &mut EvalMapExtractor,
    engine: &SimEngine,
    (cx, cy): (f32, f32),
    zoom: f32,
) -> (f32, f32) {
    let g = engine.config().grid_size as f32;
    let search_r = (g / zoom.max(2.0) * 0.45).clamp(18.0, 96.0);
    let Ok((nx, ny)) = track_local_centroid(eval_extractor, engine, cx, cy, search_r) else {
        return (cx, cy);
    };
    let mut dx = nx - cx;
    dx -= g * (dx / g).round();
    let mut dy = ny - cy;
    dy -= g * (dy / g).round();
    ((cx + 0.25 * dx).rem_euclid(g), (cy + 0.25 * dy).rem_euclid(g))
}

/// Export an H.264 BT.709 MP4 video via `ffmpeg` using optional 2x supersampling,
/// multi-keyframe storyboard choreography, and optional ROI centroid tracking.
pub fn export_video(args: RenderVideoArgs) -> Result<()> {
    let gpu = GpuContext::new_headless(args.gpu)?;

    let (mut engine, grid_size) = if args.input.ends_with(".flf") {
        let meta = read_checkpoint_meta(Path::new(&args.input))?;
        let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), meta.config.clone())?;
        load_checkpoint(&mut engine, Path::new(&args.input))?;
        let g = engine.config().grid_size;
        (engine, g)
    } else {
        let cfg = resolve_preset(&args.input, args.seed)?;
        let g = cfg.grid_size;
        let engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg)?;
        (engine, g)
    };

    let storyboard: Option<Storyboard> = match &args.storyboard {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("Failed to read storyboard JSON at {:?}", path))?;
            let mut sb: Storyboard = serde_json::from_str(&text)
                .with_context(|| format!("Failed to parse storyboard JSON at {:?}", path))?;
            sb.keyframes.sort_by(|a, b| a.t.total_cmp(&b.t));
            Some(sb)
        }
        None => None,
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

    // The comparison: the original stays in `engine`, the copy gets the change.
    let world = args.fork.world();
    let g_f32 = grid_size as f32;
    let mut tracked_cx = args.cx.unwrap_or(g_f32 * 0.5).rem_euclid(g_f32);
    let mut tracked_cy = args.cy.unwrap_or(g_f32 * 0.5).rem_euclid(g_f32);
    let (mut fork, record, fork_tick) = match args.fork.intervention()? {
        Some(action) => {
            let state = Arc::new(engine.download_state());
            let slot = match args.fork.slot {
                Some(slot) => slot,
                None => nearest_live_slot(&state, engine.config(), [tracked_cx, tracked_cy])
                    .context("there is no live cell to change")?,
            };
            let target = target_of(&state, slot)?;
            let exp = Experiment::create(&mut engine, state, &target, action)?;
            info!(tick = exp.fork_tick(), slot, change = %exp.record.describe(), "Forked the world");
            let (record, tick) = (exp.record, exp.fork_tick());
            (Some(exp.into_fork()), Some(record), Some(tick))
        }
        None => {
            ensure!(world == VideoWorld::Main, "--world {:?} needs --intervention", args.fork.world);
            (None, None, None)
        }
    };
    let overlays = args.fork.overlays(fork.is_some());

    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        args.width,
        args.height,
    )?;
    let mut eval_extractor = if args.follow_roi {
        Some(EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?)
    } else {
        None
    };

    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let files: Vec<(Composition, PathBuf)> = match world {
        VideoWorld::Main => vec![(Composition::Main, args.output.clone())],
        VideoWorld::Fork => vec![(Composition::Fork, args.output.clone())],
        VideoWorld::SideBySide => vec![(Composition::SideBySide, args.output.clone())],
        VideoWorld::Separate => vec![
            (Composition::Main, sibling(&args.output, "_original")),
            (Composition::Fork, sibling(&args.output, "_altered")),
        ],
    };
    let mut outputs = files
        .iter()
        .map(|(composition, path)| {
            let encoder = Mp4Encoder::start(
                path,
                (args.width, args.height),
                args.fps,
                args.crf,
                &args.x264_preset,
            )?;
            Ok(Output { composition: *composition, overlays, encoder })
        })
        .collect::<Result<Vec<_>>>()?;

    let t0 = Instant::now();
    let frames = args.frames;
    let follow_fork = args.fork.follow_world == CliFollowWorld::Altered;
    let mut direct = |frame_idx: u32,
                      main: &SimEngine,
                      fork: Option<&SimEngine>,
                      camera: &mut CameraState,
                      style: &mut RenderConfig| {
        let frac = if frames <= 1 { 0.0 } else { frame_idx as f32 / (frames - 1) as f32 };
        let (cam, render_cfg) = if let Some(sb) = &storyboard {
            sb.sample(frac, g_f32)
        } else {
            let mut rcfg = RenderConfig::default();
            rcfg.mode = args.mode;
            rcfg.contours_enabled = args.contours;
            if rcfg.mode == RenderMode::Brightfield {
                rcfg.bloom_strength = 0.0;
            }
            let log_z0 = args.zoom_start.max(0.5).ln();
            let log_z1 = args.zoom_end.max(0.5).ln();
            let mut cam = CameraState {
                cx: tracked_cx,
                cy: tracked_cy,
                zoom: (log_z0 + (log_z1 - log_z0) * frac).exp(),
            };
            cam.wrap(grid_size);
            (cam, rcfg)
        };
        *camera = cam;
        *style = render_cfg;
        if let Some(ext) = eval_extractor.as_mut() {
            let tracked = if follow_fork { fork.context("no altered world to follow")? } else { main };
            let target = (tracked_cx, tracked_cy);
            (tracked_cx, tracked_cy) = follow_organism(ext, tracked, target, camera.zoom);
            camera.cx = tracked_cx;
            camera.cy = tracked_cy;
        }
        Ok(())
    };
    let mut camera = CameraState::centered(grid_size);
    let mut style = RenderConfig::default();
    shoot(
        Shoot {
            main: &mut engine,
            fork: fork.as_mut(),
            renderer: &mut renderer,
            outputs: &mut outputs,
            frames,
            ticks_per_frame: args.ticks_per_frame,
            fps: args.fps,
            size: (args.width, args.height),
            supersample: args.supersample,
            record,
            fork_tick,
            from_fork_point: record.is_some(),
        },
        &mut camera,
        &mut style,
        &mut direct,
        &mut |_| true,
    )?;

    info!(
        outputs = ?files.iter().map(|(_, p)| p).collect::<Vec<_>>(),
        frames = args.frames,
        elapsed_s = t0.elapsed().as_secs_f32(),
        supersample = args.supersample,
        follow_roi = args.follow_roi,
        "Exported MP4 video"
    );
    Ok(())
}

/// Extract a single organism specimen (positions + states + weights) around `(cx, cy, radius)`
/// from a `.flf` checkpoint into a `.flsp` file.
pub fn export_specimen_cli(
    checkpoint: &Path,
    cx: f32,
    cy: f32,
    radius: f32,
    output: &Path,
    gpu_index: usize,
) -> Result<usize> {
    let meta = read_checkpoint_meta(checkpoint)?;
    let gpu = GpuContext::new_headless(gpu_index)?;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), meta.config.clone())?;
    load_checkpoint(&mut engine, checkpoint)?;

    let g = engine.config().grid_size as f32;
    let r = radius.clamp(4.0, g * 0.45);
    let bbox_min = [(cx - r).rem_euclid(g), (cy - r).rem_euclid(g)];
    let bbox_max = [(cx + r).rem_euclid(g), (cy + r).rem_euclid(g)];
    let count = export_specimen(&engine, bbox_min, bbox_max, output)?;
    info!(
        checkpoint = ?checkpoint,
        output = ?output,
        cells = count,
        cx,
        cy,
        radius = r,
        "Exported organism specimen"
    );
    Ok(count)
}

pub struct BreedHeroArgs {
    pub specimen: PathBuf,
    pub base_config: String,
    pub output_checkpoint: PathBuf,
    pub preview_png: Option<PathBuf>,
    pub gpu: usize,
    pub grid_size: u32,
    pub target_pop: u32,
    pub copies: u32,
    pub seed: Option<u64>,
    pub warmup_ticks: u32,
    pub genome_bank: Option<PathBuf>,
}

/// Build a constant-density Hero SimConfig scaled from `base` onto `grid_size` & `target_pop`.
pub fn scale_config_to_hero(mut base: SimConfig, grid_size: u32, target_pop: u32) -> SimConfig {
    let old_density = (base.target_pop as f32) / ((base.grid_size as f32) * (base.grid_size as f32));
    let new_density = (target_pop as f32) / ((grid_size as f32) * (grid_size as f32));
    let density_ratio = (new_density / old_density.max(1e-4)).clamp(0.25, 4.0);
    // Keep physical cell diameter scaled cleanly when moving from 1M to 2M-3M dense hero
    if density_ratio > 1.35 {
        base.cell_diameter_texels = (base.cell_diameter_texels / density_ratio.sqrt()).clamp(0.5, 1.5);
    }
    base.preset_name = format!("{}_hero_{}", base.preset_name, grid_size);
    base.grid_size = grid_size;
    base.target_pop = target_pop;
    base.max_cells = ((target_pop as f64) * 1.15).ceil() as u32;
    base.max_cells = base.max_cells.clamp(target_pop + 8192, 4_194_304);
    // Keep initial background lighter so transplanted specimens have room to bloom cleanly
    base.initial_pop = (target_pop / 6).clamp(8_000, base.max_cells / 2);
    if base.num_oases > 0 {
        let scale_g = (grid_size as f32) / 512.0;
        base.oasis_radius = (base.oasis_radius * scale_g).clamp(16.0, 140.0);
        base.num_oases = (base.num_oases + 2).min(8);
    }
    base
}

/// Arrange `copies` transplant centers cleanly around `(grid/2, grid/2)` with primary copy dead-center.
pub fn specimen_ring_centers(grid_size: u32, copies: u32) -> Vec<[f32; 2]> {
    let g = grid_size as f32;
    let half = g * 0.5;
    let n = copies.clamp(1, 16) as usize;
    let mut centers = Vec::with_capacity(n);
    centers.push([half, half]);
    if n > 1 {
        let ring = n - 1;
        let radius = g * 0.22;
        for i in 0..ring {
            let angle = (i as f32) * std::f32::consts::TAU / (ring as f32);
            centers.push([
                (half + radius * angle.cos()).rem_euclid(g),
                (half + radius * angle.sin()).rem_euclid(g),
            ]);
        }
    }
    centers
}

/// Transplant a winning `.flsp` organism specimen into a fresh `1024²` Hero (`1M–3M`) world,
/// optionally warm it up, and save a ready-to-render `.flf` checkpoint + preview PNG.
pub fn breed_hero_cli(args: BreedHeroArgs) -> Result<usize> {
    let base_cfg = if args.base_config.ends_with(".flf") {
        read_checkpoint_meta(Path::new(&args.base_config))?.config
    } else {
        resolve_preset(&args.base_config, args.seed)?
    };
    let mut hero_cfg = scale_config_to_hero(base_cfg, args.grid_size, args.target_pop);
    if let Some(s) = args.seed {
        hero_cfg.seed = s;
    }
    hero_cfg.validate()?;

    let gpu = GpuContext::new_headless(args.gpu)?;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), hero_cfg.clone())?;

    if let Some(bank_path) = &args.genome_bank {
        let (_meta, genomes) = load_genome_bank(bank_path)?;
        let seeded = seed_engine_from_genome_bank(&mut engine, &genomes)?;
        info!(bank = ?bank_path, seeded, "Seeded hero background from genome bank");
    }

    let centers = specimen_ring_centers(hero_cfg.grid_size, args.copies);
    let mut total_transplanted = 0usize;
    for center in &centers {
        total_transplanted += transplant_specimen(&mut engine, &args.specimen, *center)?;
    }

    if args.warmup_ticks > 0 {
        let mut rem = args.warmup_ticks;
        while rem > 0 {
            let batch = rem.min(64);
            engine.step(batch);
            rem -= batch;
        }
        gpu.device.poll(wgpu::Maintain::Wait);
    }

    let mut render_hash = String::new();
    if let Some(png_path) = &args.preview_png {
        let mut renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            1024,
            1024,
        )?;
        render_hash = renderer.shader_hash();
        let res = engine.resources();
        let cam = CameraState {
            cx: hero_cfg.grid_size as f32 * 0.5,
            cy: hero_cfg.grid_size as f32 * 0.5,
            zoom: 6.0,
        };
        let rcfg = RenderConfig::default();
        renderer.save_png(&res, &cam, &rcfg, 1024, 1024, png_path)?;
    }

    save_checkpoint(&engine, &gpu.info.name, &render_hash, &args.output_checkpoint)?;
    info!(
        specimen = ?args.specimen,
        output = ?args.output_checkpoint,
        copies = centers.len(),
        transplanted_cells = total_transplanted,
        grid_size = hero_cfg.grid_size,
        target_pop = hero_cfg.target_pop,
        warmup_ticks = args.warmup_ticks,
        "Bred specimen into Hero world checkpoint"
    );
    Ok(total_transplanted)
}

pub struct HeadlessRunArgs {
    pub preset: String,
    pub network: NetworkArgs,
    pub seed: Option<u64>,
    pub gpu: usize,
    pub ticks: u32,
    pub eval_interval: u32,
    pub macro_interval: u32,
    pub out_dir: PathBuf,
    pub save_checkpoint: bool,
    pub keep_last_checkpoints: usize,
    pub tail_checkpoints: bool,
    pub save_preview_png: bool,
    pub genome_bank: Option<PathBuf>,
    pub export_genome_bank: Option<PathBuf>,
    pub export_genome_count: usize,
    pub early_stop_pop_frac: f32,
    /// Also keep a checkpoint of this tick as `mid_tNNNNNN.flf` (sweeps: part-way through a run).
    pub keep_checkpoint_at: Option<u32>,
    /// Edge of a square `final_hires.jpg` of the whole world at the end of the run (0 = none).
    pub final_image_size: u32,
}

/// The high-resolution image `final_image_size` asks for.
const FINAL_IMAGE: &str = "final_hires.jpg";
const FINAL_JPEG_QUALITY: u8 = 88;

/// Name of the checkpoint `--keep-checkpoint-at` keeps.
pub fn mid_checkpoint_name(tick: u32) -> String {
    format!("mid_t{tick:06}.flf")
}

// A partial last interval also produces a snapshot at the requested final tick.
fn in_checkpoint_tail(tick: u32, end: u32, interval: u32, keep: usize) -> bool {
    ((end - tick).div_ceil(interval) as usize) < keep
}

#[test]
fn checkpoint_tail_counts_final_partial_interval() {
    let selected = |end, keep| {
        [160, 320, 480, end]
            .into_iter()
            .filter(|&t| in_checkpoint_tail(t, end, 160, keep))
            .collect::<Vec<_>>()
    };
    assert_eq!(selected(640, 2), [480, 640]);
    assert_eq!(selected(481, 2), [480, 481]);
    assert_eq!(selected(481, 4), [160, 320, 480, 481]);
    assert!(selected(640, 0).is_empty());
}

fn finish_snapshot(writer: &mut Option<std::thread::JoinHandle<Result<()>>>) -> Result<()> {
    if let Some(handle) = writer.take() {
        handle.join().map_err(|_| anyhow::anyhow!("checkpoint writer panicked"))??;
    }
    Ok(())
}

/// Run a deterministic headless trial, dumping 256x256 `.flm` eval maps + `metrics.jsonl`
/// + periodic macro PNGs + rolling checkpoints + optional genome bank I/O (for Milestone 3).
pub fn run_headless_trial(args: HeadlessRunArgs) -> Result<()> {
    std::fs::create_dir_all(&args.out_dir)?;
    let cfg = args.network.apply(resolve_preset(&args.preset, args.seed)?)?;
    let gpu = GpuContext::new_headless(args.gpu)?;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone())?;

    if let Some(bank_path) = &args.genome_bank {
        let (_meta, genomes) = load_genome_bank(bank_path)?;
        let seeded = seed_engine_from_genome_bank(&mut engine, &genomes)?;
        info!(bank = ?bank_path, seeded, "Seeded trial from genome bank");
    }

    // Sweeps and checkpoint regeneration both request rolling checkpoints.
    if args.keep_last_checkpoints > 0 {
        std::fs::write(
            args.out_dir.join("initial_state_hash.txt"),
            blake3::Hash::from_bytes(engine.compute_state_hash()).to_hex().as_str(),
        )?;
    }

    let mut eval_extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
    let need_renderer =
        args.save_preview_png || args.macro_interval > 0 || args.final_image_size > 0;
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
    let mut writer = None;
    let mut rolling_ckpts: VecDeque<PathBuf> = VecDeque::new();
    let keep_at = args.keep_checkpoint_at.filter(|&t| t > 0 && t < args.ticks);
    let mut next_keep = keep_at.unwrap_or(u32::MAX);
    let mut early_stopped_reason: Option<String> = None;

    let macro_cam = CameraState::centered(cfg.grid_size);
    let macro_rcfg = RenderConfig::default();

    while engine.tick() < args.ticks {
        let cur = engine.tick();
        let next_stop = args.ticks.min(next_eval).min(next_macro).min(next_keep);
        let mut step_rem = next_stop.saturating_sub(cur);
        while step_rem > 0 {
            let batch = step_rem.min(64);
            engine.step(batch);
            step_rem -= batch;
        }
        gpu.device.poll(wgpu::Maintain::Wait);
        let tick = engine.tick();

        if tick >= next_keep {
            // Written next to the simulation like the tail checkpoints; one state in memory at most.
            finish_snapshot(&mut writer)?;
            let path = args.out_dir.join(mid_checkpoint_name(tick));
            let write =
                sim_core::checkpoint::capture_checkpoint(&engine, &gpu.info.name, &render_hash);
            writer = Some(std::thread::spawn(move || write(&path).map(|_| ())));
            next_keep = u32::MAX;
        }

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

            if args.tail_checkpoints {
                if in_checkpoint_tail(tick, args.ticks, eval_iv, args.keep_last_checkpoints) {
                    // Bound host memory to one downloaded state per worker, even on slow disks.
                    finish_snapshot(&mut writer)?;
                    let path = args.out_dir.join(format!("ckpt_t{tick:06}.flf"));
                    let write = sim_core::checkpoint::capture_checkpoint(
                        &engine, &gpu.info.name, &render_hash,
                    );
                    writer = Some(std::thread::spawn(move || write(&path).map(|_| ())));
                }
            } else if args.keep_last_checkpoints > 0 {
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
    finish_snapshot(&mut writer)?;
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

    if args.final_image_size > 0 && early_stopped_reason.is_none() {
        if let Some(ren) = renderer.as_mut() {
            let res = engine.resources();
            let size = args.final_image_size;
            let rgba = ren.render_to_rgba8(&res, &macro_cam, &macro_rcfg, size, size)?;
            // A JPEG: a 4K PNG of a busy world is near 40 MB, this a fifth of that.
            let jpeg = crate::jpeg::encode_rgba(&rgba, size as u16, size as u16, FINAL_JPEG_QUALITY)?;
            std::fs::write(args.out_dir.join(FINAL_IMAGE), jpeg)?;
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
