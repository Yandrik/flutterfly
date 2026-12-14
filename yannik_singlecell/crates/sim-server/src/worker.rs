use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use sim_core::butterfly::{InterventionRecord, Target};
use sim_core::checkpoint::{capture_checkpoint, state_checkpoint_writer};
use sim_core::config::{CameraState, RenderConfig, SimConfig};
use sim_core::experiment::{Experiment, Keep, preview};
use sim_core::{
    CellInspectInfo, EngineState, EvalMapExtractor, FieldAutoRange, GpuContext, SimEngine,
    SimRenderer, SimStats, export_specimen, load_checkpoint, load_genome_bank, save_checkpoint,
    seed_engine_from_genome_bank, transplant_specimen,
};
use tokio::sync::{broadcast, mpsc, oneshot};
use tracing::{error, info, warn};

use crate::fork::{self, ExperimentFile};
use crate::h264::{self, H264Encoder};
use crate::jpeg::encode_rgba;
use crate::protocol::{
    ClientMessage, ExperimentTelemetry, ForkView, FrameLayout, GpuWorkerSummary, NetworkArgs,
    PhysicsSnapshot, RenderStyleSnapshot, ServerMessage, StreamCodec, World, resolve_preset,
    sanitize_name,
};
use crate::video::{scale_config_to_hero, specimen_ring_centers};
use crate::videos::{
    ForkSource, RunStart, Scene, SceneSource, SnapshotWriter, TempFile, VideoRequest, VideoStart,
    VideoWorld,
};

/// Streamed picture until a viewer asks for another size.
const STREAM_SIZE: (u16, u16) = (1280, 720);
/// Largest side of the streamed picture (4K).
const MAX_STREAM_SIDE: u16 = 3840;

/// One encoded frame shared (zero-copy) across all WS clients of one GPU that use its codec.
#[derive(Clone, Debug)]
pub struct EncodedFrame {
    pub tick: u32,
    pub width: u16,
    pub height: u16,
    pub layout: FrameLayout,
    pub codec: StreamCodec,
    /// Always true for JPEG.
    pub keyframe: bool,
    pub data: Vec<u8>,
}

/// The second world of a running experiment, as the live view shows it.
struct LiveExperiment {
    exp: Experiment,
    /// New for every experiment and replay, so clients refetch the history.
    id: u32,
    view: ForkView,
    /// Either world filled up at some point since the fork.
    capacity_hit: bool,
}

fn layout_of(experiment: &Option<LiveExperiment>) -> FrameLayout {
    match experiment.as_ref().map(|l| l.view) {
        Some(ForkView::Both) => FrameLayout::SideBySide,
        Some(ForkView::Altered) => FrameLayout::Fork,
        Some(ForkView::Original) | None => FrameLayout::Main,
    }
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
    /// Hands over the world or worlds an offline video starts from.
    CaptureScene {
        request: Box<VideoRequest>,
        reply_tx: oneshot::Sender<Result<Scene>>,
    },
    /// Hands over a writer for the live world as it is now (the original during an experiment).
    Snapshot {
        reply_tx: oneshot::Sender<SnapshotWriter>,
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
    /// Viewers with room for another frame, by the codec they receive.
    pub ready_jpeg: Arc<AtomicUsize>,
    pub ready_h264: Arc<AtomicUsize>,
    pub h264: Arc<H264Encoder>,
}

impl GpuWorkerHandle {
    pub fn spawn(
        gpu_id: usize,
        initial_config: SimConfig,
        checkpoints_dir: PathBuf,
        archive_dir: PathBuf,
        videos_dir: PathBuf,
        initial_target_sps: f32,
    ) -> Result<Self> {
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        // JPEG and H.264 frames share the channel.
        let (frame_tx, _) = broadcast::channel(8);
        let (telemetry_tx, _) = broadcast::channel(16);
        let active_viewers = Arc::new(AtomicUsize::new(0));
        let ready_jpeg = Arc::new(AtomicUsize::new(0));
        let ready_h264 = Arc::new(AtomicUsize::new(0));
        let h264 = H264Encoder::new();

        // Probe GPU metadata synchronously on the worker thread so startup fails fast if GPU index is invalid.
        let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<GpuWorkerSummary>>();

        let frame_tx_w = frame_tx.clone();
        let telemetry_tx_w = telemetry_tx.clone();
        let gate_w = StreamGate {
            active: active_viewers.clone(),
            ready_jpeg: ready_jpeg.clone(),
            ready_h264: ready_h264.clone(),
            h264: h264.clone(),
        };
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
                    videos_dir,
                    initial_target_sps,
                    cmd_rx,
                    frame_tx_w,
                    telemetry_tx_w,
                    summary_w,
                    latest_w,
                    gate_w,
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
            ready_jpeg,
            ready_h264,
            h264,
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

/// Viewer counts and the H.264 encoder, as the worker thread sees them.
struct StreamGate {
    active: Arc<AtomicUsize>,
    ready_jpeg: Arc<AtomicUsize>,
    ready_h264: Arc<AtomicUsize>,
    h264: Arc<H264Encoder>,
}

#[allow(clippy::too_many_arguments)]
fn run_worker_thread(
    gpu_id: usize,
    mut config: SimConfig,
    checkpoints_dir: PathBuf,
    archive_dir: PathBuf,
    videos_dir: PathBuf,
    mut target_sps: f32,
    mut cmd_rx: mpsc::UnboundedReceiver<WorkerCommand>,
    frame_tx: broadcast::Sender<Arc<EncodedFrame>>,
    telemetry_tx: broadcast::Sender<ServerMessage>,
    summary_lock: Arc<RwLock<GpuWorkerSummary>>,
    latest_telemetry_lock: Arc<RwLock<Option<ServerMessage>>>,
    gate: StreamGate,
    init_tx: std::sync::mpsc::Sender<Result<GpuWorkerSummary>>,
) {
    let init_res = (|| -> Result<(GpuContext, SimEngine, SimRenderer, EvalMapExtractor)> {
        let gpu = GpuContext::new_headless(gpu_id)?;
        let engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config.clone())?;
        let renderer = SimRenderer::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            wgpu::TextureFormat::Rgba8Unorm,
            STREAM_SIZE.0.into(),
            STREAM_SIZE.1.into(),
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
    gate.h264.start(gpu_id, &GpuContext::list_adapters(), frame_tx.clone());
    let active_viewers = &gate.active;

    // Presets are launched by name with the network size this server was started with.
    let network = NetworkArgs {
        rnn_hidden: Some(config.rnn_hidden),
        rnn_fan_in: Some(config.rnn_fan_in),
        dense: config.rnn_fan_in == config.rnn_hidden,
    };
    let mut run_start = RunStart::Launch {
        config: Box::new(config.clone()),
        genome_bank: None,
    };
    let mut camera = CameraState::centered(config.grid_size);
    let mut render_cfg = RenderConfig::default();
    let mut field_auto_range = FieldAutoRange::default();
    let mut paused = false;
    let mut step_once = false;

    // Stream parameters
    let (mut stream_w, mut stream_h) = STREAM_SIZE;
    let mut target_fps: u8 = 25;
    let mut pinned_quality: Option<u8> = None;
    let mut adaptive_quality: u8 = 86;

    // Timing & telemetry state
    let mut last_loop = Instant::now();
    let mut step_accum: f64 = 0.0;
    let mut sps_ema: f32 = 0.0;
    let mut render_fps_ema: f32 = 0.0;
    let mut stream_kbps_ema: f32 = 0.0;
    let mut last_frame_at = Instant::now() - Duration::from_secs(1);
    let mut frame_due = Instant::now();
    let mut last_telemetry_sent = Instant::now() - Duration::from_secs(1);
    let mut last_gini_poll = Instant::now() - Duration::from_secs(5);
    let mut last_field_gini: f32 = 0.0;

    // Butterfly experiments: the second world, and the paused world downloaded once for
    // previews and the fork.
    let mut experiment: Option<LiveExperiment> = None;
    let mut snapshot: Option<Arc<EngineState>> = None;
    let mut next_experiment_id: u32 = 1;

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
                WorkerCommand::Snapshot { reply_tx } => {
                    let writer: SnapshotWriter =
                        Box::new(capture_checkpoint(&engine, &gpu.info.name, &renderer.shader_hash()));
                    let _ = reply_tx.send(writer);
                }
                WorkerCommand::CaptureScene { request, reply_tx } => {
                    let scene = capture_scene(
                        &request,
                        &gpu,
                        &engine,
                        &renderer,
                        &experiment,
                        &run_start,
                        camera,
                        &render_cfg,
                        &config,
                    );
                    let _ = reply_tx.send(scene);
                }
                WorkerCommand::Client { msg, reply_tx } => {
                    if !keeps_snapshot(&msg) {
                        snapshot = None;
                    }
                    if matches!(msg, ClientMessage::Rewind | ClientMessage::ForkReplay | ClientMessage::ForkEnd { .. } | ClientMessage::ForkLoad { .. } | ClientMessage::ForkOpenTry { .. }) {
                        step_accum = 0.0;
                        field_auto_range = FieldAutoRange::default();
                        last_telemetry_sent = Instant::now() - Duration::from_secs(1);
                        last_gini_poll = last_telemetry_sent;
                    }
                    if matches!(msg, ClientMessage::LoadJob { .. } | ClientMessage::BreedSpecimen { .. })
                        && let Some(live) = experiment.take()
                    {
                        // A new world ends the experiment.
                        if let Err(e) = live.exp.end(&mut engine, Keep::Original) {
                            warn!(gpu = gpu_id, "Ending the experiment failed: {e:#}");
                        }
                        config = engine.config().clone();
                    }
                    let reply = match msg {
                        ClientMessage::ForkPreview { .. }
                        | ClientMessage::ForkCreate { .. }
                        | ClientMessage::ForkReplay
                        | ClientMessage::ForkEnd { .. }
                        | ClientMessage::ForkView { .. }
                        | ClientMessage::ForkHistory
                        | ClientMessage::ForkSave { .. }
                        | ClientMessage::ForkLoad { .. }
                        | ClientMessage::ForkOpenTry { .. } => handle_fork_command(msg, &mut Lab {
                            gpu: &gpu,
                            engine: &mut engine,
                            renderer: &renderer,
                            config: &mut config,
                            camera: &mut camera,
                            render_cfg: &mut render_cfg,
                            paused: &mut paused,
                            step_once: &mut step_once,
                            force_render: &mut force_render,
                            run_start: &mut run_start,
                            experiment: &mut experiment,
                            snapshot: &mut snapshot,
                            next_id: &mut next_experiment_id,
                            checkpoints_dir: &checkpoints_dir,
                        }),
                        ClientMessage::InspectPixel { px, py } => Some(inspect(
                            px,
                            py,
                            &engine,
                            &mut renderer,
                            &experiment,
                            &camera,
                            &render_cfg,
                            (stream_w, stream_h),
                        )),
                        ClientMessage::Rewind if experiment.is_some() => Some(ServerMessage::Status {
                            ok: false,
                            message: "During an experiment, use Replay or Try another change".into(),
                        }),
                        ClientMessage::UpdatePhysics { .. } if experiment.is_some() => {
                            warn!(gpu = gpu_id, "Physics stay locked during an experiment");
                            None
                        }
                        msg => handle_client_command(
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
                        &videos_dir,
                        &mut run_start,
                        &mut force_render,
                        &network,
                        ),
                    };
                    if let (Some(tx), Some(resp)) = (reply_tx, reply) {
                        let _ = tx.send(resp);
                    }
                }
            }
        }
        if shutdown {
            info!(gpu = gpu_id, "GPU worker shutting down");
            gate.h264.shutdown();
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

        match &mut experiment {
            Some(live) => live.exp.step(&mut engine, steps_this_iter),
            None => engine.step_with_rewind(steps_this_iter),
        }
        if steps_this_iter > 0 {
            snapshot = None;
            if dt > 1e-6 {
                let inst = steps_this_iter as f32 / dt as f32;
                sps_ema = sps_ema * 0.88 + inst * 0.12;
            }
        } else if paused {
            sps_ema *= 0.85;
        }

        // 3. Zero-overhead streaming gate: ONLY render & encode when at least one browser
        //    client is attached AND has < 2 frames in flight (ACK-gated!), and only encode in
        //    the codecs such viewers receive.
        let viewers = active_viewers.load(Ordering::Relaxed);
        let ready_jpeg = gate.ready_jpeg.load(Ordering::Relaxed);
        let ready_h264 = gate.ready_h264.load(Ordering::Relaxed);
        let frame_interval = Duration::from_secs_f64(1.0 / (target_fps.clamp(5, 60) as f64));
        if viewers > 0 && ready_jpeg + ready_h264 > 0 && (force_render || Instant::now() >= frame_due) {
            let frame_dt = last_frame_at.elapsed().as_secs_f32().max(1e-4);
            last_frame_at = Instant::now();
            // Due times advance by whole intervals, so the time a frame takes to render does not
            // lower the rate. After falling behind, start over instead of catching up.
            let late = last_frame_at.duration_since(frame_due);
            frame_due = if late < frame_interval {
                frame_due + frame_interval
            } else {
                last_frame_at + frame_interval
            };
            let quality = pinned_quality.unwrap_or(adaptive_quality).clamp(70, 96);

            let res = engine.resources();
            if let Err(e) = field_auto_range.update(&renderer, &res, &mut render_cfg) {
                warn!(gpu = gpu_id, "Field range error: {e}");
            }
            match render_live(
                &mut renderer,
                &engine,
                &experiment,
                &camera,
                &render_cfg,
                (stream_w, stream_h),
            ) {
                Ok((rgba, width, layout)) => {
                    let inst_fps = (1.0 / frame_dt).min(target_fps as f32 * 1.5);
                    render_fps_ema = render_fps_ema * 0.82 + inst_fps * 0.18;
                    if ready_jpeg > 0 {
                        match encode_rgba(&rgba, width, stream_h, quality) {
                            Err(e) => warn!(gpu = gpu_id, "JPEG encode error: {e}"),
                            Ok(jpeg) => {
                                let byte_len = jpeg.len();
                                let frame = Arc::new(EncodedFrame {
                                    tick: engine.tick(),
                                    width,
                                    height: stream_h,
                                    layout,
                                    codec: StreamCodec::Jpeg,
                                    keyframe: true,
                                    data: jpeg,
                                });
                                let _ = frame_tx.send(frame);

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
                            }
                        }
                    }
                    if ready_h264 > 0 {
                        // An adaptive JPEG quality is no measure for H.264; it gets the default.
                        let quality = pinned_quality.unwrap_or(88).clamp(70, 96);
                        gate.h264.submit(h264::Job {
                            rgba,
                            width,
                            height: stream_h,
                            fps: target_fps,
                            bitrate_bps: h264::bitrate_bps(width, stream_h, target_fps, quality),
                            tick: engine.tick(),
                            layout,
                        });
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
            let (last_stats, experiment_telemetry) = match &mut experiment {
                Some(live) => {
                    let (sample, a, b) = live.exp.sample(&engine);
                    live.exp.history.record(sample);
                    let max = config.max_cells;
                    live.capacity_hit |= a.live_count >= max
                        || b.live_count >= max
                        || a.births_refused() > 0
                        || b.births_refused() > 0;
                    let fork_tick = live.exp.fork_tick();
                    let telemetry = ExperimentTelemetry {
                        id: live.id,
                        fork_tick,
                        elapsed: sample.tick.wrapping_sub(fork_tick),
                        main_pop: a.live_count,
                        fork_pop: b.live_count,
                        description: live.exp.record.describe(),
                        record: live.exp.record,
                        view: live.view,
                        max_cells: max,
                        capacity_warning: live.capacity_hit,
                        history_len: live.exp.history.samples().len() as u32,
                    };
                    (a, Some(telemetry))
                }
                None => (engine.read_stats(), None),
            };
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
                kills: last_stats.kills_this_tick,
                pellets_eaten: last_stats.pellets_eaten,
                deaths: last_stats.deaths_this_tick,
                steps_per_sec: sps_ema,
                target_steps_per_sec: target_sps,
                render_fps: render_fps_ema,
                jpeg_quality: pinned_quality.unwrap_or(adaptive_quality),
                stream_kbps: stream_kbps_ema,
                h264_available: gate.h264.available(),
                h264_kbps: gate.h264.bitrate_kbps(),
                field_gini: last_field_gini,
                mean_speed,
                mean_energy,
                non_finite_count: last_stats.non_finite_count,
                paused,
                rewind_tick: engine.rewind_tick(),
                camera,
                render_style: RenderStyleSnapshot::from(&render_cfg),
                physics: PhysicsSnapshot::from(&config),
                experiment: experiment_telemetry,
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

// Allow existing archive-root filenames and only the fixed per-run founder path.
fn bank_path(archive: &Path, id: &str) -> Result<PathBuf> {
    if let Some(run) = id
        .strip_prefix("runs/")
        .and_then(|s| s.strip_suffix("/founders.flgb"))
    {
        anyhow::ensure!(
            run.strip_prefix("exp-")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())),
            "Invalid founder bank id"
        );
    } else {
        anyhow::ensure!(
            !id.contains(['/', '\\']) && Path::new(id).file_name() == Some(id.as_ref()),
            "Invalid genome bank name"
        );
    }
    Ok(archive.join(id))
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
    videos_dir: &Path,
    run_start: &mut RunStart,
    force_render: &mut bool,
    network: &NetworkArgs,
) -> Option<ServerMessage> {
    match msg {
        // The WebSocket session handles these.
        ClientMessage::FrameAck { .. } | ClientMessage::StreamKeyframe => None,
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
            codec: _,
        } => {
            if let Some(w) = width {
                *stream_w = w.clamp(256, MAX_STREAM_SIDE) & !1;
            }
            if let Some(h) = height {
                *stream_h = h.clamp(256, MAX_STREAM_SIDE) & !1;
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
        ClientMessage::Rewind => {
            if !engine.rewind_once() {
                return Some(ServerMessage::Status {
                    ok: false,
                    message: "No earlier snapshot available".into(),
                });
            }
            *config = engine.config().clone();
            *paused = true;
            *step_once = false;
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
            chirality_scale,
            lenia_strength,
            oasis_power,
            food_particles,
            food_spawn_rate,
            food_background_rate,
            food_energy,
            replace_energy,
            food_spawn,
            food_oasis_count,
            food_oasis_radius,
            food_oasis_speed,
            food_oasis_lifetime,
            predation,
            predation_ratio,
            predation_efficiency,
            adhesion,
            adhesion_strength,
            adhesion_base,
            adhesion_range,
            adhesion_repulsion,
            adhesion_polarity,
            cost_adhesion,
            contact_inhibition,
            adhesion_complement,
            ambient_energy,
            mutations_per_genome,
        } => {
            if let Some(v) = sensor_frame {
                config.sensor_frame = v;
            }
            if let Some(v) = motor_strength {
                config.motor_strength = v.clamp(0.0, 2.0);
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
            if let Some(v) = food_particles {
                config.food_particles = v;
            }
            if let Some(v) = food_spawn_rate {
                config.food_spawn_rate = v.clamp(0.0, 1.0);
            }
            if let Some(v) = food_background_rate {
                config.food_background_rate = v.clamp(0.0, 1.0);
            }
            if let Some(v) = food_energy {
                config.food_energy = v.clamp(0.1, 5.0);
            }
            if let Some(v) = replace_energy {
                config.replace_energy = v;
            }
            if let Some(v) = food_spawn {
                config.food_spawn = v;
            }
            if let Some(v) = food_oasis_count {
                config.food_oasis_count = v.clamp(1, 8);
            }
            if let Some(v) = food_oasis_radius {
                config.food_oasis_radius = v.clamp(2.0, 50.0);
            }
            if let Some(v) = food_oasis_speed {
                config.food_oasis_speed = v.clamp(0.0, 2.0);
            }
            if let Some(v) = food_oasis_lifetime {
                config.food_oasis_lifetime = v.clamp(1, 100_000);
            }
            if let Some(v) = predation {
                config.predation = v;
            }
            if let Some(v) = predation_ratio {
                config.predation_ratio = v.clamp(1.01, 10.0);
            }
            if let Some(v) = predation_efficiency {
                config.predation_efficiency = v.clamp(0.0, 1.0);
            }
            if let Some(v) = adhesion {
                config.adhesion = v;
            }
            if let Some(v) = adhesion_strength {
                config.adhesion_strength = v.clamp(0.0, 2.0);
            }
            if let Some(v) = adhesion_base {
                config.adhesion_base = v.clamp(-1.0, 1.0);
            }
            if let Some(v) = adhesion_range {
                config.adhesion_range = v.clamp(1.1, 2.0);
            }
            if let Some(v) = adhesion_repulsion {
                config.adhesion_repulsion = v.clamp(0.1, 8.0);
            }
            if let Some(v) = adhesion_polarity {
                config.adhesion_polarity = v.clamp(0.0, 1.0);
            }
            if let Some(v) = cost_adhesion {
                config.cost_adhesion = v.clamp(0.0, 0.1);
            }
            if let Some(v) = contact_inhibition {
                config.contact_inhibition = v.clamp(0.0, 16.0);
            }
            if let Some(v) = adhesion_complement {
                config.adhesion_complement = v;
            }
            if let Some(v) = ambient_energy {
                config.ambient_energy = v.clamp(0.0, 0.1);
            }
            if let Some(v) = mutations_per_genome {
                config.mutations_per_genome = v.clamp(0.0, 5.0);
            }
            engine.update_config(config.clone());
            None
        }
        ClientMessage::LoadJob {
            preset,
            seed,
            checkpoint_id,
            config: inline_cfg,
            genome_bank_id,
            initial_state_hash,
            rnn_hidden,
            physics,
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
                        *run_start = RunStart::Checkpoint(full_path);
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
                    cfg.validate().map(|_| cfg)
                } else {
                    let preset_name = preset.unwrap_or_else(|| "search".to_string());
                    let network = match rnn_hidden {
                        // The server's fan-in was chosen for the server's size.
                        Some(hidden) if network.rnn_hidden != Some(hidden) => &NetworkArgs {
                            rnn_hidden,
                            rnn_fan_in: None,
                            dense: network.dense,
                        },
                        _ => network,
                    };
                    resolve_preset(&preset_name, seed).and_then(|mut cfg| {
                        if let Some(p) = &physics {
                            p.apply_to(&mut cfg);
                        }
                        network.apply(cfg)
                    })
                };
                let launch = target_cfg_res.and_then(|cfg| {
                    let mut genomes = Vec::new();
                    let mut genome_bank = None;
                    if let Some(id) = genome_bank_id.filter(|s| !s.is_empty()) {
                        let path = bank_path(archive_dir, &id)?;
                        genomes = load_genome_bank(&path)
                            .with_context(|| format!("Cannot load genome bank {id}"))?
                            .1;
                        let shape = cfg.rnn_shape()?;
                        anyhow::ensure!(!genomes.is_empty(), "Empty genome bank {id}");
                        anyhow::ensure!(
                            genomes.iter().all(|g| g.shape == shape),
                            "Genome bank {id} does not match {shape}"
                        );
                        genome_bank = Some(path);
                    }
                    engine.reset(cfg.clone())?;
                    *run_start = RunStart::Launch { config: Box::new(cfg.clone()), genome_bank };
                    *config = cfg;
                    *camera = CameraState::centered(config.grid_size);
                    *force_render = true;
                    let mut bank_note = String::new();
                    if !genomes.is_empty() {
                        let n = seed_engine_from_genome_bank(engine, &genomes)?;
                        bank_note = format!(" + {n} bank cells");
                    }
                    if let Some(expected) = initial_state_hash {
                        let actual = blake3::Hash::from_bytes(engine.compute_state_hash());
                        if actual.to_hex().as_str() != expected {
                            *paused = true;
                            *step_once = false;
                            anyhow::bail!(
                                "Replay paused: tick 0 differs from the archived initial state"
                            );
                        }
                    }
                    Ok(bank_note)
                });
                match launch {
                    Ok(bank_note) => Some(ServerMessage::Status {
                        ok: true,
                        message: format!(
                            "Launched '{}' (seed {}, G={}, {} neurons){bank_note}",
                            config.preset_name, config.seed, config.grid_size, config.rnn_hidden
                        ),
                    }),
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
                // Nothing else can recreate this world, so keep it for videos from its start.
                let state = TempFile::new(videos_dir, "state");
                save_checkpoint(engine, &gpu.info.name, &renderer.shader_hash(), state.path())?;
                *run_start = RunStart::State(Arc::new(state));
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
                .map(|s| sanitize_name(&s))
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
        // Answered by the worker loop, which knows about experiments.
        ClientMessage::InspectPixel { .. }
        | ClientMessage::ForkPreview { .. }
        | ClientMessage::ForkCreate { .. }
        | ClientMessage::ForkReplay
        | ClientMessage::ForkEnd { .. }
        | ClientMessage::ForkView { .. }
        | ClientMessage::ForkHistory
        | ClientMessage::ForkSave { .. }
        | ClientMessage::ForkLoad { .. }
        | ClientMessage::ForkOpenTry { .. } => None,
    }
}

/// Commands that leave the world exactly as it is, so a downloaded copy stays valid.
fn keeps_snapshot(msg: &ClientMessage) -> bool {
    matches!(
        msg,
        ClientMessage::FrameAck { .. }
            | ClientMessage::StreamKeyframe
            | ClientMessage::CameraSet { .. }
            | ClientMessage::ViewportSet { .. }
            | ClientMessage::RenderStyle { .. }
            | ClientMessage::SimControl { .. }
            | ClientMessage::SaveCheckpoint { .. }
            | ClientMessage::InspectPixel { .. }
            | ClientMessage::ForkPreview { .. }
            | ClientMessage::ForkCreate { .. }
            | ClientMessage::ForkView { .. }
            | ClientMessage::ForkHistory
            | ClientMessage::ForkSave { .. }
    )
}

/// The streamed picture: one world, or both side by side at half the width each.
fn render_live(
    renderer: &mut SimRenderer,
    engine: &SimEngine,
    experiment: &Option<LiveExperiment>,
    camera: &CameraState,
    render_cfg: &RenderConfig,
    (width, height): (u16, u16),
) -> Result<(Vec<u8>, u16, FrameLayout)> {
    let (w, h) = (u32::from(width), u32::from(height));
    let layout = layout_of(experiment);
    let Some(live) = experiment else {
        return Ok((renderer.render_to_rgba8(&engine.resources(), camera, render_cfg, w, h)?, width, layout));
    };
    let fork = &live.exp.fork;
    match layout {
        FrameLayout::SideBySide => {
            let half = w / 2;
            let left = renderer.render_to_rgba8(&engine.resources(), camera, render_cfg, half, h)?;
            let right = renderer.render_to_rgba8(&fork.resources(), camera, render_cfg, half, h)?;
            let row = half as usize * 4;
            let mut rgba = Vec::with_capacity(left.len() * 2);
            for (a, b) in left.chunks_exact(row).zip(right.chunks_exact(row)) {
                rgba.extend_from_slice(a);
                rgba.extend_from_slice(b);
            }
            Ok((rgba, (half * 2) as u16, layout))
        }
        FrameLayout::Fork => {
            Ok((renderer.render_to_rgba8(&fork.resources(), camera, render_cfg, w, h)?, width, layout))
        }
        FrameLayout::Main => {
            Ok((renderer.render_to_rgba8(&engine.resources(), camera, render_cfg, w, h)?, width, layout))
        }
    }
}

/// The cell under a pixel of the streamed frame, in whichever world that pixel shows.
#[allow(clippy::too_many_arguments)]
fn inspect(
    px: u32,
    py: u32,
    engine: &SimEngine,
    renderer: &mut SimRenderer,
    experiment: &Option<LiveExperiment>,
    camera: &CameraState,
    render_cfg: &RenderConfig,
    (stream_w, stream_h): (u16, u16),
) -> ServerMessage {
    let (w, h) = (u32::from(stream_w), u32::from(stream_h));
    let (world, pane_w, px) = match layout_of(experiment) {
        FrameLayout::Main => (World::Main, w, px),
        FrameLayout::Fork => (World::Fork, w, px),
        FrameLayout::SideBySide if px < w / 2 => (World::Main, w / 2, px),
        FrameLayout::SideBySide => (World::Fork, w / 2, px - w / 2),
    };
    let target = match (world, experiment) {
        (World::Fork, Some(live)) => &live.exp.fork,
        _ => engine,
    };
    // Ensure the Voronoi pick uses the same pane size the browser displays.
    renderer.resize(pane_w, h);
    let res = target.resources();
    let (px, py) = (px.min(pane_w.saturating_sub(1)), py.min(h.saturating_sub(1)));
    let info: Option<CellInspectInfo> = renderer
        .pick_slot_at_pixel(&res, camera, render_cfg, px, py)
        .and_then(|slot| target.inspect_cell(slot));
    match info {
        Some(cell) => ServerMessage::from_inspect(&cell, target.tick(), world),
        None => ServerMessage::Status { ok: true, message: "No cell under cursor".to_string() },
    }
}

/// The world or worlds a video job starts from.
#[allow(clippy::too_many_arguments)]
fn capture_scene(
    request: &VideoRequest,
    gpu: &GpuContext,
    engine: &SimEngine,
    renderer: &SimRenderer,
    experiment: &Option<LiveExperiment>,
    run_start: &RunStart,
    camera: CameraState,
    render_cfg: &RenderConfig,
    config: &SimConfig,
) -> Result<Scene> {
    let render_hash = renderer.shader_hash();
    let writer = |world: &SimEngine| -> SnapshotWriter {
        Box::new(capture_checkpoint(world, &gpu.info.name, &render_hash))
    };
    let live = experiment.as_ref();
    let with_fork = live.filter(|_| request.uses_fork());
    let (source, fork) = match request.start() {
        VideoStart::RunStart => {
            ensure!(
                request.world == VideoWorld::Main,
                "Only the original world has a start of run: start at the fork point instead"
            );
            (SceneSource::Start(run_start.clone()), None)
        }
        VideoStart::Now => (
            SceneSource::Now(writer(engine)),
            with_fork.map(|l| ForkSource::Now(writer(&l.exp.fork))),
        ),
        VideoStart::ForkPoint => {
            let l = live.context("There is no experiment, so there is no fork point")?;
            let origin = state_checkpoint_writer(
                l.exp.origin().clone(),
                l.exp.config().clone(),
                engine.shader_hash(),
                &gpu.info.name,
                &render_hash,
            );
            (SceneSource::Now(Box::new(origin)), with_fork.map(|_| ForkSource::Apply))
        }
    };
    ensure!(
        request.world == VideoWorld::Main || fork.is_some(),
        "There is no altered world: fork the world first"
    );
    let experiment_video = live.filter(|_| request.start() != VideoStart::RunStart);
    Ok(Scene {
        source,
        fork,
        record: experiment_video.map(|l| l.exp.record),
        fork_tick: experiment_video.map(|l| l.exp.fork_tick()),
        camera,
        style: render_cfg.clone(),
        config: config.clone(),
    })
}

/// What fork commands may change in the worker.
struct Lab<'a> {
    gpu: &'a GpuContext,
    engine: &'a mut SimEngine,
    renderer: &'a SimRenderer,
    config: &'a mut SimConfig,
    camera: &'a mut CameraState,
    render_cfg: &'a mut RenderConfig,
    paused: &'a mut bool,
    step_once: &'a mut bool,
    force_render: &'a mut bool,
    run_start: &'a mut RunStart,
    experiment: &'a mut Option<LiveExperiment>,
    snapshot: &'a mut Option<Arc<EngineState>>,
    next_id: &'a mut u32,
    checkpoints_dir: &'a Path,
}

impl Lab<'_> {
    /// The world as it is now, downloaded at most once while it stands still.
    fn current_state(&mut self) -> Arc<EngineState> {
        let tick = self.engine.tick();
        match self.snapshot {
            Some(state) if state.tick == tick => state.clone(),
            _ => self.snapshot.insert(Arc::new(self.engine.download_state())).clone(),
        }
    }

    fn new_id(&mut self) -> u32 {
        let id = *self.next_id;
        *self.next_id += 1;
        id
    }

    /// Forks the world; wgpu reports a full GPU by panicking, which must not end the worker.
    fn fork(&mut self, state: Arc<EngineState>, target: &Target, action: sim_core::butterfly::Intervention) -> Result<Experiment> {
        catch_unwind(AssertUnwindSafe(|| Experiment::create(self.engine, state, target, action)))
            .unwrap_or_else(|_| Err(anyhow!("the GPU has no room for a second world")))
    }

    fn start(&mut self, exp: Experiment, view: ForkView) {
        *self.config = self.engine.config().clone();
        let id = self.new_id();
        *self.experiment = Some(LiveExperiment { exp, id, view, capacity_hit: false });
        *self.snapshot = None;
        *self.force_render = true;
    }
}

fn handle_fork_command(msg: ClientMessage, lab: &mut Lab) -> Option<ServerMessage> {
    let status = |result: Result<String>| {
        Some(match result {
            Ok(message) => ServerMessage::Status { ok: true, message },
            Err(e) => ServerMessage::Status { ok: false, message: format!("{e:#}") },
        })
    };
    match msg {
        ClientMessage::ForkPreview { target, intervention } => {
            let result = (|| {
                ensure!(lab.experiment.is_none(), "An experiment is running: end it first");
                let state = lab.current_state();
                preview(&state, lab.engine.config(), &target, intervention)
            })();
            Some(match result {
                Ok(record) => ServerMessage::ForkPreview {
                    ok: true,
                    description: record.describe(),
                    record: Some(record),
                },
                Err(e) => ServerMessage::ForkPreview {
                    ok: false,
                    record: None,
                    description: format!("{e:#}"),
                },
            })
        }
        ClientMessage::ForkCreate { target, intervention } => status((|| {
            ensure!(lab.experiment.is_none(), "An experiment is running: end it first");
            let state = lab.current_state();
            let exp = lab.fork(state, &target, intervention).context("Fork failed")?;
            let message = format!("Forked at tick {}: {}", exp.fork_tick(), exp.record.describe());
            lab.start(exp, ForkView::Both);
            *lab.paused = false;
            *lab.step_once = false;
            Ok(message)
        })()),
        ClientMessage::ForkReplay => status((|| {
            let live = lab.experiment.as_mut().context("There is no experiment")?;
            live.exp.replay(lab.engine)?;
            live.capacity_hit = false;
            live.id = *lab.next_id;
            *lab.next_id += 1;
            *lab.force_render = true;
            Ok(format!("Replaying from tick {}", live.exp.fork_tick()))
        })()),
        ClientMessage::ForkEnd { keep } => status((|| {
            let live = lab.experiment.take().context("There is no experiment")?;
            let record = live.exp.record;
            let config = live.exp.config().clone();
            let origin = live.exp.end(lab.engine, keep)?;
            *lab.config = lab.engine.config().clone();
            *lab.force_render = true;
            Ok(match keep {
                Keep::Original => "Continuing the original world".to_owned(),
                Keep::Altered => {
                    *lab.run_start = RunStart::Fork { origin, record, config: Box::new(config) };
                    "Continuing the altered world".to_owned()
                }
                Keep::ForkPoint => {
                    *lab.snapshot = Some(origin);
                    *lab.paused = true;
                    *lab.step_once = false;
                    format!("Back at the fork point, tick {}", record.tick)
                }
            })
        })()),
        ClientMessage::ForkView { view } => {
            if let Some(live) = lab.experiment {
                live.view = view;
                *lab.force_render = true;
            }
            None
        }
        ClientMessage::ForkHistory => Some(match lab.experiment.as_ref() {
            Some(live) => ServerMessage::ForkHistory {
                id: live.id,
                fork_tick: live.exp.fork_tick(),
                samples: live.exp.history.samples().to_vec(),
            },
            None => ServerMessage::ForkHistory { id: 0, fork_tick: 0, samples: Vec::new() },
        }),
        ClientMessage::ForkSave { name } => status((|| {
            let live = lab.experiment.as_ref().context("There is no experiment to save")?;
            let exp = &live.exp;
            let config = exp.config();
            let render_hash = lab.renderer.shader_hash();
            let file = ExperimentFile {
                version: 0,
                preset_name: config.preset_name.clone(),
                seed: config.seed,
                fork_tick: exp.fork_tick(),
                description: exp.record.describe(),
                record: exp.record,
                config: exp.config().clone(),
                elapsed: lab.engine.tick().wrapping_sub(exp.fork_tick()),
                camera: *lab.camera,
                render_style: lab.render_cfg.clone(),
                view: live.view,
                gpu: lab.gpu.info.name.clone(),
                compute_shader_hash: lab.engine.shader_hash(),
                render_shader_hash: render_hash.clone(),
                saved_unix_ms: 0,
            };
            let write = state_checkpoint_writer(
                exp.origin().clone(),
                config.clone(),
                lab.engine.shader_hash(),
                &lab.gpu.info.name,
                &render_hash,
            );
            let id = fork::save(lab.checkpoints_dir, name.as_deref(), file, |p| write(p).map(|_| ()))?;
            Ok(format!("Saved experiment {id}"))
        })()),
        ClientMessage::ForkLoad { id } => status((|| {
            let (origin, file) = fork::open(lab.checkpoints_dir, &id)?;
            let r = file.record;
            open_fork_point(lab, origin, r, file.view)?;
            *lab.camera = file.camera;
            lab.camera.wrap(lab.engine.config().grid_size);
            *lab.render_cfg = file.render_style;
            Ok(format!(
                "Opened {id} at its fork point, tick {}: {} (it was saved after {} ticks)",
                r.tick, file.description, file.elapsed
            ))
        })()),
        ClientMessage::ForkOpenTry { run, index } => status((|| {
            let dir = crate::tries_runs::run_dir(lab.checkpoints_dir, &run)?;
            let (origin, line) = crate::tries::find_try(&dir, index)?;
            let r = line.record.with_context(|| format!("Try #{index} could not be made"))?;
            open_fork_point(lab, origin, r, ForkView::Both)?;
            // Keep the zoom, and look at the change.
            let [cx, cy] = r.focus();
            lab.camera.cx = cx;
            lab.camera.cy = cy;
            lab.camera.wrap(lab.engine.config().grid_size);
            Ok(format!(
                "Opened try #{index} of {run} at its fork point, tick {}: {}",
                r.tick, line.description
            ))
        })()),
        _ => None,
    }
}

/// Loads a fork-point checkpoint into the live world and forks it again with `r`, paused.
/// Fails if `r` no longer resolves to the same change.
fn open_fork_point(lab: &mut Lab, origin: PathBuf, r: InterventionRecord, view: ForkView) -> Result<()> {
    if let Some(live) = lab.experiment.take() {
        live.exp.end(lab.engine, Keep::Original)?;
        *lab.config = lab.engine.config().clone();
    }
    let meta = load_checkpoint(lab.engine, &origin)?;
    *lab.config = meta.config.clone();
    *lab.run_start = RunStart::Checkpoint(origin);
    *lab.snapshot = None;
    let state = lab.current_state();
    let target = Target { tick: r.tick, slot: r.slot, cell_id: r.cell_id };
    let exp = lab.fork(state, &target, r.action)?;
    if exp.record != r {
        let _ = exp.end(lab.engine, Keep::Original);
        bail!("The saved intervention no longer resolves to the same change");
    }
    lab.start(exp, view);
    *lab.paused = true;
    *lab.step_once = false;
    Ok(())
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn only_run_founders_and_root_banks_are_resolved() {
        let archive = Path::new("archive");
        for id in ["genome_bank.flgb", "runs/exp-00045/founders.flgb"] {
            assert_eq!(bank_path(archive, id).unwrap(), archive.join(id));
        }
        for id in [
            "../other.flgb",
            "runs/exp-1/../founders.flgb",
            "runs/exp-/founders.flgb",
            "runs/exp-1/genomes.flgb",
            "/founders.flgb",
            r"..\other.flgb",
        ] {
            assert!(bank_path(archive, id).is_err());
        }
    }
}
