use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use sim_core::checkpoint::capture_checkpoint;
use sim_core::config::{CameraState, RenderConfig, SimConfig};
use sim_core::{
    CellInspectInfo, CraftingTree, EvalMapExtractor, FieldAutoRange, GpuContext, SimEngine,
    SimRenderer, SimStats, export_specimen, load_checkpoint, load_genome_bank, save_checkpoint,
    seed_engine_from_genome_bank, transplant_specimen,
};
use tokio::sync::{broadcast, mpsc, oneshot};
use tracing::{error, info, warn};

use crate::jpeg::encode_rgba;
use crate::protocol::{
    ClientMessage, EnergyLedger, GpuWorkerSummary, MaterialsTelemetry, NetworkArgs,
    PhysicsSnapshot, RenderStyleSnapshot, ServerMessage, resolve_preset,
};
use crate::video::{scale_config_to_hero, specimen_ring_centers};
use crate::videos::{RunStart, Scene, SceneSource, TempFile};

/// Streamed picture until a viewer asks for another size.
const STREAM_SIZE: (u16, u16) = (1280, 720);
/// Largest side of the streamed picture (4K).
const MAX_STREAM_SIDE: u16 = 3840;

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
    /// Hands over the world for an offline video, as it is now or as the run began.
    CaptureScene {
        from_start: bool,
        reply_tx: oneshot::Sender<Scene>,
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
    /// `CraftingTree` message of the running world; `None` without materials.
    pub latest_crafting_tree: Arc<RwLock<Option<ServerMessage>>>,
    pub active_viewers: Arc<AtomicUsize>,
    pub ready_viewers: Arc<AtomicUsize>,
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
        let latest_crafting_tree: Arc<RwLock<Option<ServerMessage>>> = Arc::new(RwLock::new(None));
        let latest_tree_w = latest_crafting_tree.clone();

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
                    latest_tree_w,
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
            latest_crafting_tree,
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

    pub fn latest_crafting_tree(&self) -> Option<ServerMessage> {
        self.latest_crafting_tree.read().unwrap().clone()
    }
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
    latest_tree_lock: Arc<RwLock<Option<ServerMessage>>>,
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
    publish_crafting_tree(&engine, &latest_tree_lock, &telemetry_tx);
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
                    let res = eval_extractor.extract(&engine).map(|em| {
                        last_field_gini = em.metrics.field_gini;
                        em.to_bytes()
                    });
                    let _ = reply_tx.send(res);
                }
                WorkerCommand::CaptureScene {
                    from_start,
                    reply_tx,
                } => {
                    let source = if from_start {
                        SceneSource::Start(run_start.clone())
                    } else {
                        SceneSource::Now(Box::new(capture_checkpoint(
                            &engine,
                            &gpu.info.name,
                            &renderer.shader_hash(),
                        )))
                    };
                    let _ = reply_tx.send(Scene {
                        source,
                        camera,
                        style: render_cfg.clone(),
                        config: config.clone(),
                    });
                }
                WorkerCommand::Client { msg, reply_tx } => {
                    if matches!(msg, ClientMessage::Rewind) {
                        step_accum = 0.0;
                        field_auto_range = FieldAutoRange::default();
                        last_telemetry_sent = Instant::now() - Duration::from_secs(1);
                        last_gini_poll = last_telemetry_sent;
                    }
                    let new_world = matches!(
                        msg,
                        ClientMessage::LoadJob { .. } | ClientMessage::BreedSpecimen { .. }
                    );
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
                        &videos_dir,
                        &mut run_start,
                        &mut force_render,
                        &network,
                    );
                    if let (Some(tx), Some(resp)) = (reply_tx, reply) {
                        let _ = tx.send(resp);
                    }
                    if new_world {
                        publish_crafting_tree(&engine, &latest_tree_lock, &telemetry_tx);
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

        engine.step_with_rewind(steps_this_iter);
        if steps_this_iter > 0 {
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
        if viewers > 0 && ready > 0 && (force_render || Instant::now() >= frame_due) {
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
            match renderer.render_to_rgba8(
                &res,
                &camera,
                &render_cfg,
                stream_w as u32,
                stream_h as u32,
            ) {
                Ok(rgba) => {
                    match encode_rgba(&rgba, stream_w, stream_h, quality) {
                        Err(e) => warn!(gpu = gpu_id, "JPEG encode error: {e}"),
                        Ok(jpeg) => {
                            let byte_len = jpeg.len();
                            let frame = Arc::new(EncodedFrame {
                                tick: engine.tick(),
                                width: stream_w,
                                height: stream_h,
                                jpeg,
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
                        }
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
                kills: last_stats.kills_this_tick,
                pellets_eaten: last_stats.pellets_eaten,
                deaths: last_stats.deaths_this_tick,
                steps_per_sec: sps_ema,
                target_steps_per_sec: target_sps,
                render_fps: render_fps_ema,
                jpeg_quality: pinned_quality.unwrap_or(adaptive_quality),
                stream_kbps: stream_kbps_ema,
                field_gini: last_field_gini,
                mean_speed,
                mean_energy,
                non_finite_count: last_stats.non_finite_count,
                paused,
                rewind_tick: engine.rewind_tick(),
                camera,
                render_style: RenderStyleSnapshot::from(&render_cfg),
                physics: PhysicsSnapshot::from(&config),
                materials_config: config.materials.clone(),
                materials: materials_telemetry(&engine),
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

/// Sends the running world's crafting tree to every viewer and keeps it for those that connect later.
fn publish_crafting_tree(
    engine: &SimEngine,
    latest: &RwLock<Option<ServerMessage>>,
    telemetry_tx: &broadcast::Sender<ServerMessage>,
) {
    // The engine retains the tree loaded from a checkpoint, so this publishes the stored records.
    let tree = engine.crafting_tree().cloned();
    let msg = ServerMessage::CraftingTree {
        preview: false,
        tree: tree.clone(),
    };
    *latest.write().unwrap() = tree.is_some().then(|| msg.clone());
    let _ = telemetry_tx.send(msg);
}

/// Materials part of the telemetry (materials_plan.md 8.4, 8.10); `None` without materials.
/// Recounts the stock and the capability counts, so it is only called on sampling ticks.
fn materials_telemetry(engine: &SimEngine) -> Option<MaterialsTelemetry> {
    let tree = engine.crafting_tree()?;
    let snapshot = engine.read_materials()?;
    let (s, counters) = (&snapshot.stats, &snapshot.counters);
    let units = |v: u32| v as f32 / sim_core::crafting::COUNTER_AMOUNT_SCALE;
    let energy = |v: u32| v as f32 / sim_core::crafting::MATERIAL_ENERGY_SCALE;
    Some(MaterialsTelemetry {
        held: counters.iter().map(|c| units(c.held)).collect(),
        ground: counters.iter().map(|c| units(c.ground)).collect(),
        crafted: counters.iter().map(|c| c.crafted_total).collect(),
        capable: counters.iter().map(|c| c.capable).collect(),
        first_tick: counters
            .iter()
            .map(|c| (c.first_tick != sim_core::crafting::NEVER).then_some(c.first_tick))
            .collect(),
        crafts_per_tick: s.crafts_this_tick as f32,
        handovers_per_tick: s.items_given as f32,
        handovers_kin_per_tick: s.items_given_kin as f32,
        material_energy_share: s.material_energy_share(),
        supply_factor: s.supply_factor,
        deepest_tier: snapshot.deepest_tier(tree),
        discovered: snapshot.discovered(),
        ledger: Some(EnergyLedger {
            field_injected: energy(s.ledger_field_injected),
            pellets_spawned: energy(s.ledger_pellets_spawned),
            material_bonus: energy(s.material_energy_fixed),
            uptake: energy(s.ledger_uptake),
            meals: energy(s.ledger_meals),
            predation: energy(s.ledger_predation),
            lysis: energy(s.ledger_lysis),
            cost_basal: energy(s.ledger_cost_basal),
            cost_enzyme: energy(s.ledger_cost_enzyme),
            cost_motor: energy(s.ledger_cost_motor),
            cost_emit: energy(s.ledger_cost_emit),
            cost_adhesion: energy(s.ledger_cost_adhesion),
            cost_divide: energy(s.ledger_cost_divide),
            cost_craft: energy(s.ledger_cost_craft),
            field_decay: energy(s.ledger_field_decay),
            pellet_decay: energy(s.ledger_pellet_decay),
        }),
    })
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
            materials_view,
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
            materials_view.apply_to(render_cfg);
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
            if let Some(v) = ambient_energy {
                config.ambient_energy = v.clamp(0.0, 0.1);
            }
            if let Some(v) = mutations_per_genome {
                config.mutations_per_genome = v.clamp(0.0, 5.0);
            }
            engine.update_config(config.clone());
            None
        }
        ClientMessage::UpdateMaterials(update) => {
            update.apply_to(&mut config.materials);
            // Rewrites the material uniforms (craft costs, deposit sites, rates).
            engine.update_config(config.clone());
            None
        }
        ClientMessage::PreviewCraftingTree { materials, seed } => {
            Some(match materials.validate() {
                Ok(()) => ServerMessage::CraftingTree {
                    preview: true,
                    tree: Some(CraftingTree::generate(
                        materials.resolved_seed(seed.unwrap_or(config.seed)),
                        &materials,
                    )),
                },
                Err(e) => ServerMessage::Status {
                    ok: false,
                    message: format!("Invalid materials settings: {e}"),
                },
            })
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
            materials,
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
                        if let Some(m) = &materials {
                            cfg.materials = m.clone();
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
                            genomes.iter().all(|g| g.shape.can_zero_pad_to(shape)),
                            "Genome bank {id} cannot be zero-padded to {shape}"
                        );
                        genome_bank = Some(path);
                    }
                    engine.reset(cfg.clone())?;
                    *run_start = RunStart::Launch {
                        config: Box::new(cfg.clone()),
                        genome_bank,
                    };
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
                let tmp_specimen =
                    checkpoints_dir.join(format!(".breed_{}.flsp", std::process::id()));
                let extracted = export_specimen(engine, bbox_min, bbox_max, &tmp_specimen)?;

                let h_grid = hero_grid_size.unwrap_or(1024).clamp(512, 1024);
                let h_pop = hero_target_pop
                    .unwrap_or(1_000_000)
                    .clamp(100_000, 3_000_000);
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
                save_checkpoint(
                    engine,
                    &gpu.info.name,
                    &renderer.shader_hash(),
                    state.path(),
                )?;
                *run_start = RunStart::State(Arc::new(state));
                Ok(format!(
                    "Bred specimen ({extracted} cells x {} = {placed}) into {}² Hero ({} target pop)",
                    centers.len(),
                    config.grid_size,
                    config.target_pop
                ))
            })();
            match res {
                Ok(msg) => Some(ServerMessage::Status {
                    ok: true,
                    message: msg,
                }),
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
