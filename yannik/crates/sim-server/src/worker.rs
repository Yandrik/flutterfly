use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use jpeg_encoder::{ColorType, Encoder};
use sim_core::config::{CameraState, RenderConfig, SimConfig};
use sim_core::{
    CellInspectInfo, EvalMapExtractor, FieldAutoRange, GpuContext, SimEngine, SimRenderer,
    SimStats, WorldGenome, export_specimen, load_checkpoint, save_checkpoint, transplant_specimen,
};
use tokio::sync::{broadcast, mpsc, oneshot};
use tracing::{error, info, warn};

use crate::protocol::{
    GenomeSummary, NetworkArgs,
    ClientMessage, GpuWorkerSummary, PhysicsSnapshot, RenderStyleSnapshot, ServerMessage,
    resolve_preset,
};
use crate::video::{scale_config_to_hero, specimen_ring_centers};

/// "genome 3", or what the whole set is called in a world of `count` genomes.
fn genome_label(slot: Option<u32>, count: u32) -> String {
    match slot {
        Some(slot) => format!("genome {}", slot + 1),
        None if count == 1 => "the DNA".to_owned(),
        None => format!("all {count} genomes"),
    }
}

/// Single encoded JPEG frame shared (zero-copy) across all connected WS clients on one GPU.
#[derive(Clone, Debug)]
pub struct EncodedFrame {
    pub tick: u32,
    pub width: u16,
    pub height: u16,
    pub jpeg: Vec<u8>,
}

/// Commands dispatched from HTTP/WS handlers to a dedicated GPU worker thread.
pub enum WorkerCommand {
    Client {
        msg: ClientMessage,
        reply_tx: Option<oneshot::Sender<ServerMessage>>,
    },
    ExtractEvalMap {
        reply_tx: oneshot::Sender<Result<Vec<u8>>>,
    },
    ForceFrame,
    Shutdown,
}

/// Thread-safe handle to one dedicated GPU simulation + render worker.
pub struct GpuWorkerHandle {
    pub cmd_tx: mpsc::UnboundedSender<WorkerCommand>,
    pub frame_tx: broadcast::Sender<Arc<EncodedFrame>>,
    pub telemetry_tx: broadcast::Sender<ServerMessage>,
    pub summary: Arc<RwLock<GpuWorkerSummary>>,
    pub latest_telemetry: Arc<RwLock<Option<ServerMessage>>>,
    pub active_viewers: Arc<AtomicUsize>,
    pub ready_viewers: Arc<AtomicUsize>,
}

impl GpuWorkerHandle {
    pub fn spawn(
        gpu_id: usize,
        initial_config: SimConfig,
        checkpoints_dir: PathBuf,
        archive_dir: PathBuf,
        initial_target_sps: f32,
    ) -> Result<Self> {
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (frame_tx, _) = broadcast::channel(4);
        let (telemetry_tx, _) = broadcast::channel(16);
        let active_viewers = Arc::new(AtomicUsize::new(0));
        let ready_viewers = Arc::new(AtomicUsize::new(0));

        // Probe GPU metadata synchronously on the worker thread so startup fails fast if GPU index is invalid.
        let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<GpuWorkerSummary>>();

        let frame_tx_w = frame_tx.clone();
        let telemetry_tx_w = telemetry_tx.clone();
        let active_w = active_viewers.clone();
        let ready_w = ready_viewers.clone();
        let summary_slot: Arc<RwLock<GpuWorkerSummary>> = Arc::new(RwLock::new(GpuWorkerSummary {
            gpu_id,
            name: String::new(),
            backend: String::new(),
            driver: String::new(),
            preset_name: initial_config.preset_name.clone(),
            seed: initial_config.seed,
            grid_size: initial_config.grid_size,
            max_cells: initial_config.max_cells,
            tick: 0,
            live_count: 0,
            target_pop: initial_config.target_pop,
            paused: false,
            active_viewers: 0,
            ws_path: format!("/ws/gpu/{gpu_id}"),
        }));
        let summary_w = summary_slot.clone();
        let latest_telemetry: Arc<RwLock<Option<ServerMessage>>> = Arc::new(RwLock::new(None));
        let latest_w = latest_telemetry.clone();

        thread::Builder::new()
            .name(format!("flutterfly-gpu-{gpu_id}"))
            .spawn(move || {
                run_worker_thread(
                    gpu_id,
                    initial_config,
                    checkpoints_dir,
                    archive_dir,
                    initial_target_sps,
                    cmd_rx,
                    frame_tx_w,
                    telemetry_tx_w,
                    summary_w,
                    latest_w,
                    active_w,
                    ready_w,
                    init_tx,
                );
            })
            .with_context(|| format!("Failed to spawn worker thread for GPU {gpu_id}"))?;

        let init_summary = init_rx
            .recv()
            .context("GPU worker thread exited during initialization")??;
        *summary_slot.write().unwrap() = init_summary;

        Ok(Self {
            cmd_tx,
            frame_tx,
            telemetry_tx,
            summary: summary_slot,
            latest_telemetry,
            active_viewers,
            ready_viewers,
        })
    }

    pub fn summary(&self) -> GpuWorkerSummary {
        let mut s = self.summary.read().unwrap().clone();
        s.active_viewers = self.active_viewers.load(Ordering::Relaxed);
        s
    }

    pub fn latest_telemetry(&self) -> Option<ServerMessage> {
        self.latest_telemetry.read().unwrap().clone()
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_thread(
    gpu_id: usize,
    mut config: SimConfig,
    checkpoints_dir: PathBuf,
    archive_dir: PathBuf,
    mut target_sps: f32,
    mut cmd_rx: mpsc::UnboundedReceiver<WorkerCommand>,
    frame_tx: broadcast::Sender<Arc<EncodedFrame>>,
    telemetry_tx: broadcast::Sender<ServerMessage>,
    summary_lock: Arc<RwLock<GpuWorkerSummary>>,
    latest_telemetry_lock: Arc<RwLock<Option<ServerMessage>>>,
    active_viewers: Arc<AtomicUsize>,
    ready_viewers: Arc<AtomicUsize>,
    init_tx: std::sync::mpsc::Sender<Result<GpuWorkerSummary>>,
) {
    let init_res = (|| -> Result<(GpuContext, SimEngine, SimRenderer, EvalMapExtractor)> {
        let gpu = GpuContext::new_headless(gpu_id)?;
        let engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config.clone())?;
        let renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            768,
            768,
        )?;
        let eval_extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
        Ok((gpu, engine, renderer, eval_extractor))
    })();

    let (gpu, mut engine, mut renderer, mut eval_extractor) = match init_res {
        Ok(v) => {
            let stats = engine_initial_stats(&v.1);
            let sum = GpuWorkerSummary {
                gpu_id,
                name: v.0.info.name.clone(),
                backend: v.0.info.backend.clone(),
                driver: v.0.info.driver_info.clone(),
                preset_name: config.preset_name.clone(),
                seed: config.seed,
                grid_size: config.grid_size,
                max_cells: config.max_cells,
                tick: v.1.tick(),
                live_count: stats.live_count,
                target_pop: config.target_pop,
                paused: false,
                active_viewers: 0,
                ws_path: format!("/ws/gpu/{gpu_id}"),
            };
            let _ = init_tx.send(Ok(sum));
            v
        }
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };

    info!(
        gpu = gpu_id,
        name = %gpu.info.name,
        preset = %config.preset_name,
        "GPU worker ready"
    );

    // Presets are launched by name with the network size this server was started with.
    let network = NetworkArgs {
        rnn_hidden: Some(config.rnn_hidden),
        rnn_fan_in: Some(config.rnn_fan_in),
        dense: config.rnn_fan_in == config.rnn_hidden,
        genomes: Some(config.num_genomes),
    };
    let mut camera = CameraState::centered(config.grid_size);
    let mut render_cfg = RenderConfig::default();
    let mut field_auto_range = FieldAutoRange::default();
    let mut paused = false;
    let mut step_once = false;

    // Stream parameters
    let mut stream_w: u16 = 768;
    let mut stream_h: u16 = 768;
    let mut target_fps: u8 = 25;
    let mut pinned_quality: Option<u8> = None;
    let mut adaptive_quality: u8 = 86;

    // Timing & telemetry state
    let mut last_loop = Instant::now();
    let mut step_accum: f64 = 0.0;
    let mut sps_ema: f32 = 0.0;
    let mut render_fps_ema: f32 = 0.0;
    let mut stream_kbps_ema: f32 = 0.0;
    let mut last_frame_sent = Instant::now() - Duration::from_secs(1);
    let mut last_telemetry_sent = Instant::now() - Duration::from_secs(1);
    let mut last_gini_poll = Instant::now() - Duration::from_secs(5);
    let mut last_field_gini: f32 = 0.0;
    let mut jpeg_buf: Vec<u8> = Vec::with_capacity(256 * 1024);

    loop {
        // 1. Drain all pending control/HTTP commands cleanly.
        let mut shutdown = false;
        let mut force_render = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                WorkerCommand::Shutdown => {
                    shutdown = true;
                    break;
                }
                WorkerCommand::ForceFrame => {
                    force_render = true;
                }
                WorkerCommand::ExtractEvalMap { reply_tx } => {
                    let res = eval_extractor
                        .extract(&engine)
                        .map(|em| {
                            last_field_gini = em.metrics.field_gini;
                            em.to_bytes()
                        });
                    let _ = reply_tx.send(res);
                }
                WorkerCommand::Client { msg, reply_tx } => {
                    let reply = handle_client_command(
                        msg,
                        &gpu,
                        &mut engine,
                        &mut renderer,
                        &mut config,
                        &mut camera,
                        &mut render_cfg,
                        &mut paused,
                        &mut step_once,
                        &mut target_sps,
                        &mut stream_w,
                        &mut stream_h,
                        &mut target_fps,
                        &mut pinned_quality,
                        &checkpoints_dir,
                        &archive_dir,
                        &mut force_render,
                        &network,
                    );
                    if let (Some(tx), Some(resp)) = (reply_tx, reply) {
                        let _ = tx.send(resp);
                    }
                }
            }
        }
        if shutdown {
            info!(gpu = gpu_id, "GPU worker shutting down");
            break;
        }

        // 2. Advance simulation ticks according to target_sps (or pause/step).
        let now = Instant::now();
        let dt = now.duration_since(last_loop).as_secs_f64().min(0.2);
        last_loop = now;

        let mut steps_this_iter: u32 = 0;
        if step_once {
            steps_this_iter = 1;
            step_once = false;
            force_render = true;
        } else if !paused {
            step_accum += dt * target_sps as f64;
            let max_batch = if active_viewers.load(Ordering::Relaxed) > 0 {
                16
            } else {
                32
            };
            steps_this_iter = (step_accum.floor() as u32).min(max_batch);
            step_accum = (step_accum - steps_this_iter as f64).min(4.0);
        }

        if steps_this_iter > 0 {
            engine.step(steps_this_iter);
            if dt > 1e-6 {
                let inst = steps_this_iter as f32 / dt as f32;
                sps_ema = sps_ema * 0.88 + inst * 0.12;
            }
        } else if paused {
            sps_ema *= 0.85;
        }

        // 3. Zero-overhead streaming gate: ONLY render & JPEG-encode when at least one
        //    browser client is attached AND has < 2 frames in flight (ACK-gated!).
        let viewers = active_viewers.load(Ordering::Relaxed);
        let ready = ready_viewers.load(Ordering::Relaxed);
        let frame_interval = Duration::from_secs_f64(1.0 / (target_fps.clamp(5, 60) as f64));
        if viewers > 0 && ready > 0 && (force_render || last_frame_sent.elapsed() >= frame_interval) {
            let frame_dt = last_frame_sent.elapsed().as_secs_f32().max(1e-4);
            let quality = pinned_quality.unwrap_or(adaptive_quality).clamp(70, 96);

            let res = engine.resources();
            if let Err(e) = field_auto_range.update(&renderer, &res, &mut render_cfg) {
                warn!(gpu = gpu_id, "Field range error: {e}");
            }
            match renderer.render_to_rgba8(
                &res,
                &camera,
                &render_cfg,
                stream_w as u32,
                stream_h as u32,
            ) {
                Ok(rgba) => {
                    jpeg_buf.clear();
                    let encoder = Encoder::new(&mut jpeg_buf, quality);
                    if let Err(e) = encoder.encode(&rgba, stream_w, stream_h, ColorType::Rgba) {
                        warn!(gpu = gpu_id, "JPEG encode error: {e}");
                    } else {
                        let byte_len = jpeg_buf.len();
                        let frame = Arc::new(EncodedFrame {
                            tick: engine.tick(),
                            width: stream_w,
                            height: stream_h,
                            jpeg: jpeg_buf.clone(),
                        });
                        let _ = frame_tx.send(frame);

                        let inst_fps = (1.0 / frame_dt).min(target_fps as f32 * 1.5);
                        render_fps_ema = render_fps_ema * 0.82 + inst_fps * 0.18;
                        let kbps = (byte_len as f32 / 1024.0) * render_fps_ema;
                        stream_kbps_ema = stream_kbps_ema * 0.82 + kbps * 0.18;

                        // Adaptive quality in [78, 92] targeting ~4-10 MB/s max on LAN/Tailscale.
                        if pinned_quality.is_none() {
                            if kbps > 9500.0 && adaptive_quality > 78 {
                                adaptive_quality -= 1;
                            } else if kbps < 4500.0 && adaptive_quality < 92 {
                                adaptive_quality += 1;
                            }
                        }
                        last_frame_sent = Instant::now();
                    }
                }
                Err(e) => {
                    warn!(gpu = gpu_id, "Offscreen render error: {e}");
                }
            }
        } else if viewers == 0 {
            render_fps_ema = 0.0;
            stream_kbps_ema = 0.0;
        }

        // 4. Periodic telemetry & Tier-0 Gini update (~6 Hz when viewed, ~1 Hz headless).
        let telemetry_period = if viewers > 0 {
            Duration::from_millis(150)
        } else {
            Duration::from_millis(1000)
        };
        if last_telemetry_sent.elapsed() >= telemetry_period {
            let last_stats = engine.read_stats();
            if viewers > 0 && last_gini_poll.elapsed() >= Duration::from_millis(750) {
                if let Ok(em) = eval_extractor.extract(&engine) {
                    last_field_gini = em.metrics.field_gini;
                }
                last_gini_poll = Instant::now();
            }

            let mean_speed = if last_stats.live_count > 0 {
                (last_stats.speed_sum_fixed as f32 / 1024.0) / last_stats.live_count as f32
            } else {
                0.0
            };
            let mean_energy = if last_stats.live_count > 0 {
                (last_stats.energy_sum_fixed as f32 / 256.0) / last_stats.live_count as f32
            } else {
                0.0
            };

            let msg = ServerMessage::Telemetry {
                gpu_id,
                gpu_name: gpu.info.name.clone(),
                preset_name: config.preset_name.clone(),
                seed: config.seed,
                grid_size: config.grid_size,
                rnn_hidden: config.rnn_hidden,
                rnn_dense: network.dense,
                tick: engine.tick(),
                pop: last_stats.live_count,
                target_pop: config.target_pop,
                births: last_stats.births_accepted,
                deaths: last_stats.deaths_this_tick,
                steps_per_sec: sps_ema,
                target_steps_per_sec: target_sps,
                render_fps: render_fps_ema,
                jpeg_quality: pinned_quality.unwrap_or(adaptive_quality),
                stream_kbps: stream_kbps_ema,
                field_gini: last_field_gini,
                mean_speed,
                mean_energy,
                life_mu: last_stats.life_mu,
                genome_hash: engine.genome_hashes()[0].clone(),
                genomes: (0u32..)
                    .zip(engine.read_genome_counts())
                    .zip(engine.genome_hashes())
                    .map(|((slot, cells), hash)| GenomeSummary {
                        slot,
                        cells,
                        hash: hash.clone(),
                    })
                    .collect(),
                non_finite_count: last_stats.non_finite_count,
                paused,
                camera,
                render_style: RenderStyleSnapshot::from(&render_cfg),
                physics: PhysicsSnapshot::from(&config),
            };
            *latest_telemetry_lock.write().unwrap() = Some(msg.clone());
            if viewers > 0 {
                let _ = telemetry_tx.send(msg);
            }

            if let Ok(mut sum) = summary_lock.write() {
                sum.preset_name = config.preset_name.clone();
                sum.seed = config.seed;
                sum.grid_size = config.grid_size;
                sum.max_cells = config.max_cells;
                sum.tick = engine.tick();
                sum.live_count = last_stats.live_count;
                sum.target_pop = config.target_pop;
                sum.paused = paused;
            }
            last_telemetry_sent = Instant::now();
        }

        // Prevent hot-spinning when paused or throttled.
        if steps_this_iter == 0 {
            thread::sleep(Duration::from_millis(2));
        }
    }
}

fn engine_initial_stats(engine: &SimEngine) -> SimStats {
    engine.read_stats()
}

#[allow(clippy::too_many_arguments)]
fn handle_client_command(
    msg: ClientMessage,
    gpu: &GpuContext,
    engine: &mut SimEngine,
    renderer: &mut SimRenderer,
    config: &mut SimConfig,
    camera: &mut CameraState,
    render_cfg: &mut RenderConfig,
    paused: &mut bool,
    step_once: &mut bool,
    target_sps: &mut f32,
    stream_w: &mut u16,
    stream_h: &mut u16,
    target_fps: &mut u8,
    pinned_quality: &mut Option<u8>,
    checkpoints_dir: &Path,
    archive_dir: &Path,
    force_render: &mut bool,
    network: &NetworkArgs,
) -> Option<ServerMessage> {
    match msg {
        ClientMessage::FrameAck { .. } => None,
        ClientMessage::CameraSet { cx, cy, zoom } => {
            camera.cx = cx;
            camera.cy = cy;
            camera.zoom = zoom;
            camera.wrap(config.grid_size);
            *force_render = true;
            None
        }
        ClientMessage::ViewportSet {
            width,
            height,
            target_fps: fps,
            quality,
        } => {
            if let Some(w) = width {
                *stream_w = w.clamp(256, 1440) & !1;
            }
            if let Some(h) = height {
                *stream_h = h.clamp(256, 1440) & !1;
            }
            if let Some(f) = fps {
                *target_fps = f.clamp(5, 60);
            }
            if let Some(q) = quality {
                *pinned_quality = if q == 0 { None } else { Some(q.clamp(70, 96)) };
            }
            *force_render = true;
            None
        }
        ClientMessage::SimControl {
            paused: p,
            target_steps_per_sec,
            step_once: step,
        } => {
            if let Some(p) = p {
                *paused = p;
            }
            if let Some(sps) = target_steps_per_sec {
                *target_sps = sps.clamp(1.0, 1024.0);
            }
            if step == Some(true) {
                *paused = true;
                *step_once = true;
            }
            None
        }
        ClientMessage::RenderStyle {
            mode,
            contours_enabled,
            contour_opacity,
            contour_freq,
            bloom_strength,
            exposure,
            splat_radius_cells,
            bokeh_gamma,
            seam_strength,
            macro_gain,
            field_view,
            field_opacity,
            field_auto_range,
            field_range,
        } => {
            if let Some(v) = mode {
                render_cfg.mode = v;
            }
            if let Some(v) = contours_enabled {
                render_cfg.contours_enabled = v;
            }
            if let Some(v) = contour_opacity {
                render_cfg.contour_opacity = v.clamp(0.0, 2.0);
            }
            if let Some(v) = contour_freq {
                render_cfg.contour_freq = v.clamp(0.25, 10.0);
            }
            if let Some(v) = bloom_strength {
                render_cfg.bloom_strength = v.clamp(0.0, 2.0);
            }
            if let Some(v) = exposure {
                render_cfg.exposure = v.clamp(0.1, 5.0);
            }
            if let Some(v) = splat_radius_cells {
                render_cfg.splat_radius_cells = v.clamp(0.5, 8.0);
            }
            if let Some(v) = bokeh_gamma {
                render_cfg.bokeh_gamma = v.clamp(0.3, 5.0);
            }
            if let Some(v) = seam_strength {
                render_cfg.seam_strength = v.clamp(0.0, 1.0);
            }
            if let Some(v) = macro_gain {
                render_cfg.macro_gain = v.clamp(0.05, 6.0);
            }
            if let Some(v) = field_view {
                render_cfg.field_view = v;
            }
            if let Some(v) = field_opacity {
                render_cfg.field_opacity = v.clamp(0.0, 1.0);
            }
            if let Some(v) = field_auto_range {
                render_cfg.field_auto_range = v;
            }
            if let Some(v) = field_range {
                render_cfg.field_range = v.clamp(0.001, 500.0);
            }
            *force_render = true;
            None
        }
        ClientMessage::UpdatePhysics {
            sensor_frame,
            motor_strength,
            swirl_strength,
            turnover_rate,
            coarse_diff_passes,
            chirality_scale,
            lenia_strength,
            oasis_power,
            ambient_energy,
            adhesion_strength,
            identity_rate,
            color_source,
        } => {
            if let Some(v) = sensor_frame {
                config.sensor_frame = v;
            }
            if let Some(v) = motor_strength {
                config.motor_strength = v.clamp(0.0, 2.0);
            }
            if let Some(v) = swirl_strength {
                config.swirl_strength = v.clamp(0.0, 2.0);
            }
            if let Some(v) = turnover_rate {
                let max_r = (0.15 / config.dt.max(1e-3)).min(0.15);
                config.turnover_rate = v.clamp(0.0, max_r);
            }
            if let Some(v) = coarse_diff_passes {
                config.coarse_diff_passes = v.clamp(1, 8);
            }
            if let Some(v) = chirality_scale {
                config.chirality_scale = v.clamp(0.0, 2.0);
            }
            if let Some(v) = lenia_strength {
                config.lenia_strength = v.clamp(0.0, 3.0);
            }
            if let Some(v) = oasis_power {
                config.oasis_power = v.clamp(0.0, 2.0);
            }
            if let Some(v) = ambient_energy {
                config.ambient_energy = v.clamp(0.0, 0.1);
            }
            if let Some(v) = adhesion_strength {
                config.adhesion_strength = v.clamp(0.0, 4.0);
            }
            if let Some(v) = identity_rate {
                config.identity_rate = v.clamp(0.0, 1.0);
            }
            if let Some(v) = color_source {
                config.color_source = v;
            }
            engine.update_config(config.clone());
            None
        }
        ClientMessage::ExportGenome { slot } => Some(match engine.genomes().get(slot as usize) {
            Some(genome) => ServerMessage::Genome {
                slot,
                genome: genome.clone(),
            },
            None => ServerMessage::Status {
                ok: false,
                message: format!("Genome {} does not exist", slot + 1),
            },
        }),
        ClientMessage::ImportGenome { slot, .. } | ClientMessage::InjectGenome { slot }
            if slot >= config.num_genomes =>
        {
            Some(ServerMessage::Status {
                ok: false,
                message: format!(
                    "Genome {} does not exist; this world has {}",
                    slot + 1,
                    config.num_genomes
                ),
            })
        }
        ClientMessage::ImportGenome { slot, genome } => Some(match engine.set_genome(slot, genome) {
            Ok(()) => {
                *force_render = true;
                ServerMessage::Status {
                    ok: true,
                    message: format!(
                        "Imported DNA into genome {} (hash {})",
                        slot + 1,
                        &engine.genome_hashes()[slot as usize][..8]
                    ),
                }
            }
            Err(e) => ServerMessage::Status {
                ok: false,
                message: format!("DNA import failed: {e}"),
            },
        }),
        ClientMessage::InjectGenome { slot } => {
            // A colony of 2 % of the population, large enough to hold its ground.
            let live = engine.read_stats().live_count;
            let count = (live / 50).clamp(200, 20_000);
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1);
            Some(match engine.inject_genome(slot, count, seed) {
                Ok(planted) => {
                    *force_render = true;
                    ServerMessage::Status {
                        ok: true,
                        message: format!("Planted {planted} cells of genome {}", slot + 1),
                    }
                }
                Err(e) => ServerMessage::Status {
                    ok: false,
                    message: format!("Planting failed: {e}"),
                },
            })
        }
        ClientMessage::RerollGenome { seed, slot } => {
            let new_seed = seed.unwrap_or_else(|| {
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(1);
                config.seed.wrapping_mul(6364136223846793005).wrapping_add(now ^ 0x9E37_79B9)
            });
            let mut probe = config.clone();
            probe.seed = new_seed;
            // One genome keeps the world's seed; rerolling all of them moves the world to it.
            let slots = match slot {
                Some(slot) => slot..slot + 1,
                None => 0..config.num_genomes,
            };
            let rerolled = slots.clone().try_for_each(|slot| {
                WorldGenome::from_seed_slot(&probe, slot).and_then(|g| engine.set_genome(slot, g))
            });
            match rerolled {
                Ok(()) => {
                    if slot.is_none() {
                        config.seed = new_seed;
                        engine.update_config(config.clone());
                    }
                    *force_render = true;
                    Some(ServerMessage::Status {
                        ok: true,
                        message: format!(
                            "Rerolled {} (seed {}, hash {})",
                            genome_label(slot, config.num_genomes),
                            new_seed,
                            &engine.genome_hashes()[slots.start as usize][..8]
                        ),
                    })
                }
                Err(e) => Some(ServerMessage::Status {
                    ok: false,
                    message: format!("DNA reroll failed: {e}"),
                }),
            }
        }
        ClientMessage::MutateGenome { sigma, frac, slot } => {
            let s = sigma.unwrap_or(0.16).clamp(0.01, 2.0);
            let f = frac.unwrap_or(0.25).clamp(0.01, 1.0);
            let salt = (engine.tick() as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(7);
            let slots = match slot {
                Some(slot) => slot..slot + 1,
                None => 0..config.num_genomes,
            };
            let mutated = slots.clone().try_for_each(|slot| {
                let genome = engine
                    .genomes()
                    .get(slot as usize)
                    .with_context(|| format!("genome {} does not exist", slot + 1))?;
                let next = genome.mutate(salt.wrapping_add(u64::from(slot)), s, f);
                engine.set_genome(slot, next)
            });
            match mutated {
                Ok(()) => {
                    *force_render = true;
                    Some(ServerMessage::Status {
                        ok: true,
                        message: format!(
                            "Mutated {} (σ={s:.2}, frac={:.0}%, hash {})",
                            genome_label(slot, config.num_genomes),
                            f * 100.0,
                            &engine.genome_hashes()[slots.start as usize][..8]
                        ),
                    })
                }
                Err(e) => Some(ServerMessage::Status {
                    ok: false,
                    message: format!("DNA mutation failed: {e}"),
                }),
            }
        }
        ClientMessage::LoadJob {
            preset,
            seed,
            checkpoint_id,
            config: inline_cfg,
            genome_id,
            hero_grid_size,
            hero_target_pop,
            rnn_hidden,
            num_genomes,
        } => {
            if let Some(ckpt_id) = checkpoint_id.filter(|s| !s.is_empty()) {
                // Sanitize filename to prevent path traversal
                let Some(safe_name) = Path::new(&ckpt_id).file_name() else {
                    return Some(ServerMessage::Status {
                        ok: false,
                        message: "Invalid checkpoint name".to_string(),
                    });
                };
                let full_path = checkpoints_dir.join(safe_name);
                match load_checkpoint(engine, &full_path) {
                    Ok(meta) => {
                        *config = meta.config.clone();
                        *camera = CameraState::centered(config.grid_size);
                        *force_render = true;
                        Some(ServerMessage::Status {
                            ok: true,
                            message: format!(
                                "Loaded checkpoint {} (tick {}, pop {})",
                                ckpt_id, meta.tick, meta.live_count
                            ),
                        })
                    }
                    Err(e) => {
                        error!("Failed to load checkpoint {:?}: {e:#}", full_path);
                        Some(ServerMessage::Status {
                            ok: false,
                            message: format!("Checkpoint load failed: {e}"),
                        })
                    }
                }
            } else {
                let target_cfg_res = if let Some(mut cfg) = inline_cfg {
                    if let Some(s) = seed {
                        cfg.seed = s;
                    }
                    if let (Some(hg), Some(hp)) = (hero_grid_size, hero_target_pop) {
                        cfg = scale_config_to_hero(cfg, hg.clamp(128, 2048), hp.clamp(10_000, 4_000_000));
                    }
                    if let Some(n) = num_genomes {
                        cfg.num_genomes = n;
                    }
                    cfg.validate().map(|_| cfg)
                } else {
                    let preset_name = preset.unwrap_or_else(|| "dev_bilateral".to_string());
                    let mut network = network.clone();
                    if rnn_hidden.is_some() && network.rnn_hidden != rnn_hidden {
                        // The server's fan-in was chosen for the server's size.
                        network.rnn_hidden = rnn_hidden;
                        network.rnn_fan_in = None;
                    }
                    network.genomes = num_genomes.or(network.genomes);
                    resolve_preset(&preset_name, seed).and_then(|cfg| network.apply(cfg))
                };
                match target_cfg_res.and_then(|cfg| engine.reset(cfg.clone()).map(|_| cfg)) {
                    Ok(cfg) => {
                        let mut genome_note = String::new();
                        if let Some(rel) = genome_id.filter(|s| !s.is_empty()) {
                            let rel_path = Path::new(&rel);
                            let safe = !rel_path.is_absolute()
                                && !rel_path.components().any(|c| {
                                    matches!(
                                        c,
                                        std::path::Component::ParentDir
                                            | std::path::Component::RootDir
                                    )
                                });
                            if safe {
                                let gpath = archive_dir.join(rel_path);
                                if gpath.is_file() {
                                    match WorldGenome::load_json(&gpath)
                                        .and_then(|g| engine.set_genome(0, g))
                                    {
                                        Ok(()) => genome_note = format!(" + DNA {rel}"),
                                        Err(e) => {
                                            warn!("Failed loading genome {:?}: {e}", gpath);
                                            genome_note = format!(" without DNA: {e}");
                                        }
                                    }
                                } else {
                                    warn!("Requested genome {:?} not found", gpath);
                                    genome_note = format!(" (DNA {rel} not found)");
                                }
                            }
                        }
                        *config = cfg;
                        *camera = CameraState::centered(config.grid_size);
                        *force_render = true;
                        Some(ServerMessage::Status {
                            ok: true,
                            message: format!(
                                "Launched '{}' (seed {}, G={}, {} neurons){genome_note}",
                                config.preset_name,
                                config.seed,
                                config.grid_size,
                                config.rnn_hidden
                            ),
                        })
                    }
                    Err(e) => Some(ServerMessage::Status {
                        ok: false,
                        message: format!("World launch failed: {e}"),
                    }),
                }
            }
        }
        ClientMessage::BreedSpecimen {
            checkpoint_id,
            cx,
            cy,
            radius,
            copies,
            hero_grid_size,
            hero_target_pop,
            warmup_ticks,
        } => {
            let res = (|| -> Result<String> {
                if !checkpoint_id.is_empty() {
                    let safe_name = Path::new(&checkpoint_id)
                        .file_name()
                        .context("Invalid checkpoint filename")?;
                    let ckpt_path = checkpoints_dir.join(safe_name);
                    load_checkpoint(engine, &ckpt_path)?;
                }
                let src_cfg = engine.config().clone();
                let g = src_cfg.grid_size as f32;
                let r = radius.clamp(6.0, g * 0.45);
                let bbox_min = [(cx - r).rem_euclid(g), (cy - r).rem_euclid(g)];
                let bbox_max = [(cx + r).rem_euclid(g), (cy + r).rem_euclid(g)];

                std::fs::create_dir_all(checkpoints_dir)?;
                let tmp_specimen = checkpoints_dir.join(format!(".breed_{}.flsp", std::process::id()));
                let extracted = export_specimen(engine, bbox_min, bbox_max, &tmp_specimen)?;

                let h_grid = hero_grid_size.unwrap_or(1024).clamp(512, 1024);
                let h_pop = hero_target_pop.unwrap_or(1_000_000).clamp(100_000, 3_000_000);
                let hero_cfg = scale_config_to_hero(src_cfg, h_grid, h_pop);
                hero_cfg.validate()?;
                engine.reset(hero_cfg.clone())?;

                let centers = specimen_ring_centers(hero_cfg.grid_size, copies.unwrap_or(4));
                let mut placed = 0usize;
                for c in &centers {
                    placed += transplant_specimen(engine, &tmp_specimen, *c)?;
                }
                let _ = std::fs::remove_file(&tmp_specimen);

                let warm = warmup_ticks.unwrap_or(60).min(500);
                let mut rem = warm;
                while rem > 0 {
                    let b = rem.min(32);
                    engine.step(b);
                    rem -= b;
                }

                *config = hero_cfg;
                *camera = CameraState {
                    cx: config.grid_size as f32 * 0.5,
                    cy: config.grid_size as f32 * 0.5,
                    zoom: 8.0,
                };
                *force_render = true;
                Ok(format!(
                    "Bred specimen ({extracted} cells x {} = {placed}) into {}² Hero ({} target pop)",
                    centers.len(),
                    config.grid_size,
                    config.target_pop
                ))
            })();
            match res {
                Ok(msg) => Some(ServerMessage::Status { ok: true, message: msg }),
                Err(e) => {
                    error!("BreedSpecimen failed: {e:#}");
                    Some(ServerMessage::Status {
                        ok: false,
                        message: format!("Breed failed: {e}"),
                    })
                }
            }
        }
        ClientMessage::SaveCheckpoint { name } => {
            if let Err(e) = std::fs::create_dir_all(checkpoints_dir) {
                return Some(ServerMessage::Status {
                    ok: false,
                    message: format!("Failed to create checkpoints dir: {e}"),
                });
            }
            let base = name
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    s.chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                                c
                            } else {
                                '_'
                            }
                        })
                        .collect::<String>()
                })
                .unwrap_or_else(|| {
                    format!(
                        "{}_s{}_t{:06}",
                        config.preset_name,
                        config.seed,
                        engine.tick()
                    )
                });
            let filename = if base.ends_with(".flf") {
                base
            } else {
                format!("{base}.flf")
            };
            let path = checkpoints_dir.join(&filename);
            match save_checkpoint(engine, &gpu.info.name, &renderer.shader_hash(), &path) {
                Ok(meta) => Some(ServerMessage::Status {
                    ok: true,
                    message: format!(
                        "Saved checkpoint {filename} (tick {}, pop {})",
                        meta.tick, meta.live_count
                    ),
                }),
                Err(e) => Some(ServerMessage::Status {
                    ok: false,
                    message: format!("Checkpoint save failed: {e}"),
                }),
            }
        }
        ClientMessage::InspectPixel { px, py } => {
            // Ensure Voronoi pick uses the same stream dimensions the browser displays.
            renderer.resize(*stream_w as u32, *stream_h as u32);
            let res = engine.resources();
            let px_c = px.min((*stream_w as u32).saturating_sub(1));
            let py_c = py.min((*stream_h as u32).saturating_sub(1));
            let info: Option<CellInspectInfo> = renderer
                .pick_slot_at_pixel(&res, camera, render_cfg, px_c, py_c)
                .and_then(|slot| engine.inspect_cell(slot));
            match info {
                Some(cell) => Some(ServerMessage::from_inspect(&cell)),
                None => Some(ServerMessage::Status {
                    ok: true,
                    message: "No cell under cursor".to_string(),
                }),
            }
        }
    }
}
