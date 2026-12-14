mod comparison;
mod experiment;
mod fork;
mod h264;
mod jpeg;
mod marks;
mod protocol;
mod sweep;
mod synthetic;
mod tries;
mod tries_runs;
mod video;
mod videos;
mod worker;

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::Router;
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post, put};
use clap::{Parser, Subcommand, ValueEnum};
use futures_util::{SinkExt, StreamExt};
use sim_core::GpuContext;
use sim_core::config::RenderMode;
use tokio::sync::oneshot;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};
use tracing::{info, warn};

use crate::protocol::{
    ClientMessage, NetworkArgs, ServerMessage, StreamCodec, builtin_presets, list_checkpoints,
    pack_binary_frame, resolve_preset,
};
use crate::marks::{Mark, MarksStore};
use crate::tries_runs::{ContinueRequest, TriesManager, TriesRequest};
use crate::sweep::{Steer, StopRequest, SweepManager, SweepRequest};
use crate::synthetic::{generate_synthetic_suite, render_crops_batch};
use crate::video::{
    BreedHeroArgs, ForkArgs, HeadlessRunArgs, RenderVideoArgs, breed_hero_cli, export_specimen_cli,
    export_video, run_headless_trial,
};
use crate::videos::{VideoManager, VideoRequest};
use crate::worker::{EncodedFrame, GpuWorkerHandle, WorkerCommand};

#[derive(Parser, Debug)]
#[command(
    name = "sim-server",
    about = "Flutterfly multi-GPU WebGPU server, headless runner, and supersampled video exporter"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliRenderMode {
    StainedGlass,
    VoronoiDome,
    Brightfield,
    Adhesion,
    Stress,
}

impl From<CliRenderMode> for RenderMode {
    fn from(m: CliRenderMode) -> Self {
        match m {
            CliRenderMode::StainedGlass => RenderMode::StainedGlass,
            CliRenderMode::VoronoiDome => RenderMode::VoronoiDome,
            CliRenderMode::Brightfield => RenderMode::Brightfield,
            CliRenderMode::Adhesion => RenderMode::Adhesion,
            CliRenderMode::Stress => RenderMode::Stress,
        }
    }
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Measure how a single-cell edit spreads from a reproducible fork.
    ButterflyExperiment(experiment::Args),
    /// Fork one world N times, change a random cell in a random way each time, and rank how far
    /// the futures diverge.
    RandomTries(tries::Args),
    /// List detected hardware WebGPU/Vulkan adapters.
    ListGpus,

    /// Run multi-GPU live simulation + ACK-gated WebSocket streaming server.
    Serve {
        /// Comma-separated GPU indices (e.g. `0,1,2`) or `auto` for all discrete GPUs.
        #[arg(long, default_value = "auto")]
        gpus: String,

        /// HTTP/WebSocket bind address (use 0.0.0.0:8080 for LAN/Tailscale).
        #[arg(long, default_value = "0.0.0.0:8080")]
        bind: SocketAddr,

        /// Initial preset (`search`, `clonal`, `hero_1m`, `dense_2m`, or JSON path).
        #[arg(long, default_value = "search")]
        preset: String,

        #[command(flatten)]
        network: NetworkArgs,

        /// Base random seed (each GPU worker adds its gpu_id if multiple GPUs are started).
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Default target simulation steps/sec per worker.
        #[arg(long, default_value_t = 64.0)]
        target_sps: f32,

        /// Directory for saving & listing `.flf` checkpoints.
        #[arg(long, default_value = "./checkpoints")]
        checkpoints_dir: PathBuf,

        /// Discovery archive directory containing `archive.json` + thumbnails/crops for the 2D scatter atlas.
        #[arg(long, default_value = "./archive")]
        archive_dir: PathBuf,

        /// Directory for videos rendered from the dashboard.
        #[arg(long, default_value = "./videos")]
        videos_dir: PathBuf,

        /// Static web dashboard build directory (`dashboard/dist`).
        #[arg(long)]
        dashboard_dir: Option<PathBuf>,

        /// Launcher the dashboard starts sweeps with (default: `run_eval.sh` next to the server).
        #[arg(long)]
        eval_launcher: Option<PathBuf>,
    },

    /// Export a 2x supersampled H.264 BT.709 MP4 video via ffmpeg.
    Render {
        /// Preset name, JSON config path, or `.flf` checkpoint path.
        #[arg(long, default_value = "clonal")]
        input: String,

        /// Optional seed override (ignored when loading a `.flf` checkpoint).
        #[arg(long)]
        seed: Option<u64>,

        /// Output `.mp4` path.
        #[arg(long)]
        output: PathBuf,

        /// Hardware GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: usize,

        /// Warmup ticks before frame 0.
        #[arg(long, default_value_t = 1000)]
        warmup_ticks: u32,

        /// Number of output video frames.
        #[arg(long, default_value_t = 180)]
        frames: u32,

        /// Simulation ticks advanced between consecutive video frames.
        #[arg(long, default_value_t = 4)]
        ticks_per_frame: u32,

        /// Output video framerate.
        #[arg(long, default_value_t = 60)]
        fps: u32,

        /// Output video width.
        #[arg(long, default_value_t = 1920)]
        width: u32,

        /// Output video height.
        #[arg(long, default_value_t = 1080)]
        height: u32,

        /// Disable 2x supersampling (default: enabled).
        #[arg(long, default_value_t = false)]
        no_supersample: bool,

        /// Optional initial camera center X in world coordinates (defaults to grid_size / 2).
        #[arg(long)]
        cx: Option<f32>,

        /// Optional initial camera center Y in world coordinates (defaults to grid_size / 2).
        #[arg(long)]
        cy: Option<f32>,

        /// Starting zoom factor (ignored when `--storyboard` is provided).
        #[arg(long, default_value_t = 1.0)]
        zoom_start: f32,

        /// Ending zoom factor (ignored when `--storyboard` is provided).
        #[arg(long, default_value_t = 12.0)]
        zoom_end: f32,

        /// Shading mode (ignored when `--storyboard` is provided).
        #[arg(long, value_enum, default_value_t = CliRenderMode::StainedGlass)]
        mode: CliRenderMode,

        /// Disable log-field contours (ignored when `--storyboard` is provided).
        #[arg(long, default_value_t = false)]
        no_contours: bool,

        /// Smoothly track the local foreground organism centroid near `(cx, cy)` across frames.
        #[arg(long, default_value_t = false)]
        follow_roi: bool,

        /// Optional multi-keyframe camera & shader choreography JSON (`storyboard.json`).
        #[arg(long)]
        storyboard: Option<PathBuf>,

        /// libx264 CRF quality (lower = higher quality).
        #[arg(long, default_value_t = 16)]
        crf: u32,

        /// libx264 encoder speed preset (`fast`, `medium`, `slow`).
        #[arg(long, default_value = "medium")]
        x264_preset: String,

        #[command(flatten)]
        fork: ForkArgs,
    },

    /// Extract a single organism specimen around `(cx, cy, radius)` from a `.flf` checkpoint into `.flsp`.
    ExportSpecimen {
        /// Source `.flf` checkpoint path.
        #[arg(long)]
        checkpoint: PathBuf,

        /// Organism center X in world coordinates.
        #[arg(long)]
        cx: f32,

        /// Organism center Y in world coordinates.
        #[arg(long)]
        cy: f32,

        /// Bounding radius in world texels.
        #[arg(long)]
        radius: f32,

        /// Output `.flsp` specimen path.
        #[arg(long)]
        output: PathBuf,

        /// Hardware GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: usize,
    },

    /// Transplant a winning `.flsp` specimen into a scaled `1024²` Hero (`1M–3M`) world and save `.flf`.
    BreedHero {
        /// Source `.flsp` specimen file.
        #[arg(long)]
        specimen: PathBuf,

        /// Base preset name, JSON config path, or source `.flf` checkpoint to scale physics from.
        #[arg(long, default_value = "clonal")]
        config: String,

        /// Output Hero `.flf` checkpoint path.
        #[arg(long)]
        output: PathBuf,

        /// Optional preview PNG path rendered at 6x zoom centered on the primary bred organism.
        #[arg(long)]
        preview_png: Option<PathBuf>,

        /// Hardware GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: usize,

        /// Hero world grid resolution (default 1024).
        #[arg(long, default_value_t = 1024)]
        grid_size: u32,

        /// Hero target population (1000000 for Hero 1M, up to 3000000 for Dense Hero 3M).
        #[arg(long, default_value_t = 1_000_000)]
        target_pop: u32,

        /// Number of clonal specimen copies transplanted into the hero world.
        #[arg(long, default_value_t = 4)]
        copies: u32,

        /// Optional seed override for the hero world.
        #[arg(long)]
        seed: Option<u64>,

        /// Warmup ticks run after transplanting so organisms settle and build morphogen halos.
        #[arg(long, default_value_t = 120)]
        warmup_ticks: u32,

        /// Optional `.flgb` elite genome bank for background ecosystem cells.
        #[arg(long)]
        genome_bank: Option<PathBuf>,
    },

    /// Run a headless seeded trial and dump 256x256 `.flm` eval maps + `metrics.jsonl`.
    Run {
        /// Preset name or JSON config path.
        #[arg(long, default_value = "search")]
        preset: String,

        #[command(flatten)]
        network: NetworkArgs,

        /// Optional seed override.
        #[arg(long)]
        seed: Option<u64>,

        /// Hardware GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: usize,

        /// Total ticks to simulate.
        #[arg(long, default_value_t = 2000)]
        ticks: u32,

        /// Dump a 256x256 `.flm` eval map every N ticks.
        #[arg(long, default_value_t = 200)]
        eval_interval: u32,

        /// Dump a 384x384 1x macro PNG every N ticks for Open-Endedness trajectory embeddings (0 = off).
        #[arg(long, default_value_t = 0)]
        macro_interval: u32,

        /// Output directory (e.g. `/dev/shm/run_001`).
        #[arg(long)]
        out_dir: PathBuf,

        /// Also save final `.flf` checkpoint.
        #[arg(long, default_value_t = false)]
        save_checkpoint: bool,

        /// Keep rolling `.flf` checkpoints from the last N eval intervals (for 4-frame organism motion strips).
        #[arg(long, default_value_t = 0)]
        keep_last_checkpoints: usize,

        /// Only capture the final N planned evals, compressing in parallel with simulation.
        /// Interrupted trials may have fewer or no checkpoints.
        #[arg(long)]
        tail_checkpoints: bool,

        /// Also save final 1x macro PNG preview.
        #[arg(long, default_value_t = false)]
        save_preview_png: bool,

        /// Optional `.flgb` genome bank used to seed this run.
        #[arg(long)]
        genome_bank: Option<PathBuf>,

        /// Optional path to export elite `.flgb` genomes at end of run.
        #[arg(long)]
        export_genome_bank: Option<PathBuf>,

        /// Max genomes to export when `--export-genome-bank` is set.
        #[arg(long, default_value_t = 1000)]
        export_genome_count: usize,

        /// Also keep a checkpoint of this tick, as `mid_tNNNNNN.flf` in the output directory.
        #[arg(long)]
        keep_checkpoint_at: Option<u32>,

        /// Render the whole world at the end into an NxN `final_hires.jpg` (0 = off).
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(0..=8192))]
        final_image_size: u32,

        /// Early-stop fraction of target_pop after tick 500 (0 = disabled).
        #[arg(long, default_value_t = 0.05)]
        early_stop_pop_frac: f32,
    },

    /// Tissue metrics of a checkpoint, or of two of the same run, as JSON on stdout (CPU only):
    /// bodies of bonded cells, adhesion types and compartments in them, surface vs. interior,
    /// and with two checkpoints how cells and bodies moved. `--summary` prints a flat digest.
    /// Options: `[later.flf] [--summary] [--out x.json] [--png prefix] [--png-size N]
    /// [--crop cx,cy,size] [--thresholds contact,0,0.25,0.5] [--png-threshold T]
    /// [--body-range MIN,MAX]`; definitions in `sim_core::tissue`.
    #[command(disable_help_flag = true)]
    TissueMetrics {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        args: Vec<String>,
    },

    /// Render a batch of zoomed organism crops from one or more `.flf` checkpoints.
    RenderCrops {
        /// Optional default `.flf` checkpoint path when crop entries omit `checkpoint`.
        #[arg(long)]
        checkpoint: Option<PathBuf>,

        /// JSON file containing a list of crop specs `{ cx, cy, zoom, width, height, contours, mode, out }`.
        #[arg(long)]
        crops: PathBuf,

        /// Hardware GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: usize,
    },

    /// Generate synthetic Voronoi butterfly targets, negative distractors, and a 4-snapshot moving
    /// FLM1 + checkpoint sequence rendered through our own `voronoi_splat` + `voronoi_shade` shaders.
    RenderSynthetic {
        /// Output directory.
        #[arg(long)]
        out_dir: PathBuf,

        /// Hardware GPU index.
        #[arg(long, default_value_t = 0)]
        gpu: usize,

        /// Number of randomized synthetic butterfly target images to render.
        #[arg(long, default_value_t = 16)]
        count: usize,

        /// Crop width & height in pixels.
        #[arg(long, default_value_t = 384)]
        size: u32,
    },
}

struct AppState {
    workers: HashMap<usize, Arc<GpuWorkerHandle>>,
    gpu_order: Vec<usize>,
    checkpoints_dir: PathBuf,
    archive_dir: PathBuf,
    sweeps: Arc<SweepManager>,
    videos: Arc<VideoManager>,
    tries: Arc<TriesManager>,
    marks: Arc<MarksStore>,
}

fn parse_gpu_indices(spec: &str) -> Result<Vec<usize>> {
    let adapters = GpuContext::list_adapters();
    anyhow::ensure!(!adapters.is_empty(), "No WebGPU/Vulkan adapters found");

    if spec.eq_ignore_ascii_case("auto") {
        let discrete: Vec<usize> = adapters
            .iter()
            .filter(|a| a.device_type == "DiscreteGpu")
            .map(|a| a.index)
            .collect();
        if !discrete.is_empty() {
            return Ok(discrete);
        }
        return Ok(vec![0]);
    }

    let mut out = Vec::new();
    for tok in spec.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let idx: usize = trimmed
            .parse()
            .with_context(|| format!("Invalid GPU index '{trimmed}'"))?;
        anyhow::ensure!(
            idx < adapters.len(),
            "Requested GPU {idx}, but only {} adapter(s) detected: {:?}",
            adapters.len(),
            adapters
                .iter()
                .map(|a| format!("[{}] {}", a.index, a.name))
                .collect::<Vec<_>>()
        );
        if !out.contains(&idx) {
            out.push(idx);
        }
    }
    anyhow::ensure!(!out.is_empty(), "At least one GPU index must be specified");
    Ok(out)
}

fn detect_dashboard_dir(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    let candidates = [
        PathBuf::from("dashboard/dist"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dashboard/dist"),
    ];
    candidates.into_iter().find(|p| p.join("index.html").is_file())
}

async fn api_gpus(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let list: Vec<_> = state
        .gpu_order
        .iter()
        .filter_map(|id| state.workers.get(id).map(|w| w.summary()))
        .collect();
    axum::Json(list)
}

async fn api_presets() -> impl IntoResponse {
    axum::Json(builtin_presets())
}

async fn api_experiments(State(state): State<Arc<AppState>>) -> Response {
    let dir = state.checkpoints_dir.clone();
    match tokio::task::spawn_blocking(move || fork::list(&dir)).await {
        Ok(list) => axum::Json(list).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_checkpoints(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let dir = state.checkpoints_dir.clone();
    let list = tokio::task::spawn_blocking(move || list_checkpoints(&dir))
        .await
        .unwrap_or_default();
    axum::Json(list)
}

async fn api_archive(State(state): State<Arc<AppState>>) -> Response {
    let path = state.archive_dir.join("archive.json");
    match tokio::fs::read(&path).await {
        Ok(bytes) => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            bytes,
        )
            .into_response(),
        Err(_) => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            r#"{"entries":[],"updated_unix_ms":0,"target_name":"synthetic_voronoi_butterfly","total_evaluated":0}"#,
        )
            .into_response(),
    }
}

async fn api_archive_media(
    Path(rel_path): Path<String>,
    State(state): State<Arc<AppState>>,
) -> Response {
    // Reject path traversal cleanly
    let rel = std::path::Path::new(&rel_path);
    if rel.is_absolute()
        || rel
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir | std::path::Component::RootDir))
    {
        return (StatusCode::BAD_REQUEST, "Invalid media path").into_response();
    }
    let full = state.archive_dir.join(rel);
    match tokio::fs::read(&full).await {
        Ok(bytes) => {
            let mime = match full.extension().and_then(|e| e.to_str()) {
                Some("png") => "image/png",
                Some("jpg") | Some("jpeg") => "image/jpeg",
                Some("webp") => "image/webp",
                Some("json") => "application/json",
                _ => "application/octet-stream",
            };
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, HeaderValue::from_static(mime))],
                bytes,
            )
                .into_response()
        }
        Err(_) => (StatusCode::NOT_FOUND, "Archive media not found").into_response(),
    }
}

async fn api_marks(State(state): State<Arc<AppState>>) -> Response {
    let marks = state.marks.clone();
    match tokio::task::spawn_blocking(move || marks.all()).await {
        Ok(all) => axum::Json(all).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_mark_set(
    Path(id): Path<String>,
    State(state): State<Arc<AppState>>,
    axum::Json(mark): axum::Json<Mark>,
) -> Response {
    let marks = state.marks.clone();
    match tokio::task::spawn_blocking(move || marks.set(&id, mark)).await {
        Ok(Ok(all)) => axum::Json(all).into_response(),
        Ok(Err(e)) => api_error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

fn api_error(status: StatusCode, message: impl ToString) -> Response {
    (status, axum::Json(serde_json::json!({ "error": message.to_string() }))).into_response()
}

async fn api_tries(State(state): State<Arc<AppState>>) -> Response {
    let tries = state.tries.clone();
    match tokio::task::spawn_blocking(move || tries.list()).await {
        Ok(list) => axum::Json(list).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_tries_detail(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    let tries = state.tries.clone();
    match tokio::task::spawn_blocking(move || tries.detail(&id)).await {
        Ok(Ok(detail)) => axum::Json(detail).into_response(),
        Ok(Err(e)) => api_error(StatusCode::NOT_FOUND, format!("{e:#}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_tries_start(
    State(state): State<Arc<AppState>>,
    axum::Json(request): axum::Json<TriesRequest>,
) -> Response {
    match state.tries.start(request).await {
        Ok(_) => axum::Json(state.tries.list()).into_response(),
        Err(e) => api_error(StatusCode::CONFLICT, format!("{e:#}")),
    }
}

async fn api_tries_continue(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    axum::Json(request): axum::Json<ContinueRequest>,
) -> Response {
    match state.tries.continue_run(&id, request) {
        Ok(()) => axum::Json(state.tries.list()).into_response(),
        Err(e) => api_error(StatusCode::CONFLICT, format!("{e:#}")),
    }
}

async fn api_tries_stop(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    match state.tries.stop(&id) {
        Ok(()) => axum::Json(state.tries.list()).into_response(),
        Err(e) => api_error(StatusCode::CONFLICT, format!("{e:#}")),
    }
}

async fn api_tries_delete(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    match state.tries.delete(&id) {
        Ok(()) => axum::Json(state.tries.list()).into_response(),
        Err(e) => api_error(StatusCode::CONFLICT, format!("{e:#}")),
    }
}

async fn api_sweep(
    State(state): State<Arc<AppState>>,
) -> Response {
    let sweeps = state.sweeps.clone();
    match tokio::task::spawn_blocking(move || sweeps.status()).await {
        Ok(status) => axum::Json(status).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_sweep_space() -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        crate::sweep::SEARCH_RANGES,
    )
        .into_response()
}

async fn api_sweep_start(
    State(state): State<Arc<AppState>>,
    axum::Json(request): axum::Json<SweepRequest>,
) -> Response {
    match state.sweeps.start(request) {
        Ok(()) => axum::Json(state.sweeps.status()).into_response(),
        Err(e) => api_error(StatusCode::CONFLICT, format!("{e:#}")),
    }
}

async fn api_sweep_stop(
    State(state): State<Arc<AppState>>,
    request: Option<axum::Json<StopRequest>>,
) -> Response {
    let force = request.is_some_and(|r| r.force);
    match state.sweeps.stop(force) {
        Ok(()) => axum::Json(state.sweeps.status()).into_response(),
        Err(e) => api_error(StatusCode::CONFLICT, format!("{e:#}")),
    }
}

async fn api_sweep_steer(
    State(state): State<Arc<AppState>>,
    axum::Json(steer): axum::Json<Steer>,
) -> Response {
    match state.sweeps.steer(&steer) {
        Ok(()) => axum::Json(state.sweeps.status()).into_response(),
        Err(e) => api_error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn api_videos(State(state): State<Arc<AppState>>) -> Response {
    let videos = state.videos.clone();
    match tokio::task::spawn_blocking(move || videos.status()).await {
        Ok(status) => axum::Json(status).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_video_start(
    State(state): State<Arc<AppState>>,
    axum::Json(request): axum::Json<VideoRequest>,
) -> Response {
    if let Err(e) = request.validate() {
        return api_error(StatusCode::BAD_REQUEST, e);
    }
    let Some(worker) = state.workers.get(&request.gpu_id) else {
        return api_error(StatusCode::NOT_FOUND, format!("Unknown GPU {}", request.gpu_id));
    };
    let (reply_tx, reply_rx) = oneshot::channel();
    let capture = Box::new(request.clone());
    let _ = worker.cmd_tx.send(WorkerCommand::CaptureScene { request: capture, reply_tx });
    let scene = match reply_rx.await {
        Ok(Ok(scene)) => scene,
        Ok(Err(e)) => return api_error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "GPU worker offline"),
    };
    let videos = state.videos.clone();
    let started = tokio::task::spawn_blocking(move || {
        videos.start(request, scene)?;
        anyhow::Ok(videos.status())
    });
    match started.await {
        Ok(Ok(status)) => axum::Json(status).into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api_video_cancel(Path(id): Path<u32>, State(state): State<Arc<AppState>>) -> Response {
    state.videos.cancel(id);
    axum::Json(state.videos.status()).into_response()
}

async fn api_video_delete(Path(name): Path<String>, State(state): State<Arc<AppState>>) -> Response {
    match state.videos.delete(&name) {
        Ok(()) => axum::Json(state.videos.status()).into_response(),
        Err(e) => api_error(StatusCode::NOT_FOUND, format!("{e:#}")),
    }
}

async fn api_eval_map(
    Path(gpu_id): Path<usize>,
    State(state): State<Arc<AppState>>,
) -> Response {
    let Some(worker) = state.workers.get(&gpu_id) else {
        return (StatusCode::NOT_FOUND, format!("Unknown GPU worker {gpu_id}")).into_response();
    };
    let (tx, rx) = oneshot::channel();
    if worker
        .cmd_tx
        .send(WorkerCommand::ExtractEvalMap { reply_tx: tx })
        .is_err()
    {
        return (StatusCode::SERVICE_UNAVAILABLE, "GPU worker offline").into_response();
    }
    match rx.await {
        Ok(Ok(bytes)) => (
            StatusCode::OK,
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            )],
            bytes,
        )
            .into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, "Eval map channel closed").into_response(),
    }
}

async fn ws_gpu(
    Path(gpu_id): Path<usize>,
    State(state): State<Arc<AppState>>,
    ws: WebSocketUpgrade,
) -> Response {
    let Some(worker) = state.workers.get(&gpu_id).cloned() else {
        return (StatusCode::NOT_FOUND, format!("Unknown GPU worker {gpu_id}")).into_response();
    };
    ws.on_upgrade(move |socket| handle_ws_session(socket, worker))
}

/// H.264 viewers may fall this far behind before they drop frames until the next keyframe. The
/// worker stops rendering for a viewer at 2 in flight; the slack covers a frame already on its
/// way, which a JPEG viewer simply skips but an H.264 viewer could only skip with a keyframe.
const H264_MAX_IN_FLIGHT: u32 = 4;

/// One viewer's place in the worker's per-codec ready counts.
struct ViewerSlot {
    worker: Arc<GpuWorkerHandle>,
    counted: Option<StreamCodec>,
}

impl ViewerSlot {
    fn set(&mut self, ready: Option<StreamCodec>) {
        if self.counted == ready {
            return;
        }
        if let Some(c) = self.counted {
            self.counter(c).fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(c) = ready {
            self.counter(c).fetch_add(1, Ordering::Relaxed);
        }
        self.counted = ready;
    }

    fn counter(&self, codec: StreamCodec) -> &std::sync::atomic::AtomicUsize {
        match codec {
            StreamCodec::Jpeg => &self.worker.ready_jpeg,
            StreamCodec::H264 => &self.worker.ready_h264,
        }
    }
}

impl Drop for ViewerSlot {
    fn drop(&mut self) {
        self.set(None);
    }
}

/// One viewer's frame flow: ACK window, codec, and whether its H.264 decoder needs a keyframe.
struct ViewerStream {
    slot: ViewerSlot,
    /// What the viewer asked for.
    wants: StreamCodec,
    /// What it gets: JPEG while this GPU has no H.264 encoder.
    codec: StreamCodec,
    need_keyframe: bool,
    next_seq: u32,
    last_sent_seq: u32,
    last_acked_seq: u32,
    last_send_time: Instant,
}

impl ViewerStream {
    fn in_flight(&self) -> u32 {
        self.last_sent_seq.saturating_sub(self.last_acked_seq)
    }

    fn want_keyframe(&mut self) {
        self.need_keyframe = true;
        self.slot.worker.h264.request_keyframe();
    }

    /// Brings codec and ready count up to date after anything changed.
    fn refresh(&mut self) {
        let worker = &self.slot.worker;
        let codec = if self.wants == StreamCodec::H264 && worker.h264.available() {
            StreamCodec::H264
        } else {
            StreamCodec::Jpeg
        };
        if codec != self.codec {
            self.codec = codec;
            if codec == StreamCodec::H264 {
                self.want_keyframe();
            }
            let _ = self.slot.worker.cmd_tx.send(WorkerCommand::ForceFrame);
        }
        let ready = self.in_flight() < 2;
        self.slot.set(ready.then_some(self.codec));
    }

    /// Whether to send this frame, given what the viewer can decode and how far behind it is.
    fn accept(&mut self, frame: &EncodedFrame) -> bool {
        if frame.codec != self.codec {
            return false;
        }
        match self.codec {
            StreamCodec::Jpeg => self.in_flight() < 2,
            StreamCodec::H264 => {
                if self.in_flight() >= H264_MAX_IN_FLIGHT {
                    // Skipping a frame breaks the chain of references.
                    self.want_keyframe();
                    false
                } else if self.need_keyframe && !frame.keyframe {
                    self.slot.worker.h264.request_keyframe();
                    false
                } else {
                    self.need_keyframe = false;
                    true
                }
            }
        }
    }
}

/// Manages one browser client's bidirectional WebSocket session with strict ACK backpressure
/// (max 2 frames in flight per spec.md Section 6).
async fn handle_ws_session(socket: WebSocket, worker: Arc<GpuWorkerHandle>) {
    let (mut ws_tx, mut ws_rx) = socket.split();
    let mut frame_rx = worker.frame_tx.subscribe();
    let mut telemetry_rx = worker.telemetry_tx.subscribe();

    worker.active_viewers.fetch_add(1, Ordering::Relaxed);
    let mut view = ViewerStream {
        slot: ViewerSlot { worker: worker.clone(), counted: None },
        wants: StreamCodec::Jpeg,
        codec: StreamCodec::Jpeg,
        need_keyframe: true,
        next_seq: 1,
        last_sent_seq: 0,
        last_acked_seq: 0,
        last_send_time: Instant::now(),
    };
    view.refresh();
    let _ = worker.cmd_tx.send(WorkerCommand::ForceFrame);

    // Immediately send latest telemetry snapshot on connect so UI populates without delay.
    if let Some(msg) = worker.latest_telemetry() {
        if let Ok(text) = serde_json::to_string(&msg) {
            let _ = ws_tx.send(Message::Text(text.into())).await;
        }
    }

    let mut stall_check = tokio::time::interval(Duration::from_millis(500));

    loop {
        tokio::select! {
            // 1. Incoming JSON commands & frame ACKs from browser
            incoming = ws_rx.next() => {
                let Some(Ok(msg)) = incoming else {
                    break;
                };
                match msg {
                    Message::Text(text) => {
                        match serde_json::from_str::<ClientMessage>(&text) {
                            Ok(ClientMessage::FrameAck { seq }) => {
                                if seq > view.last_acked_seq {
                                    view.last_acked_seq = seq;
                                }
                                view.refresh();
                            }
                            Ok(ClientMessage::StreamKeyframe) => {
                                if view.codec == StreamCodec::H264 {
                                    view.want_keyframe();
                                }
                            }
                            Ok(cmd) => {
                                if let ClientMessage::ViewportSet { codec: Some(codec), .. } = &cmd {
                                    view.wants = *codec;
                                    view.refresh();
                                }
                                if cmd.needs_reply() {
                                    let (reply_tx, reply_rx) = oneshot::channel();
                                    let _ = worker.cmd_tx.send(WorkerCommand::Client {
                                        msg: cmd,
                                        reply_tx: Some(reply_tx),
                                    });
                                    if let Ok(resp) = reply_rx.await {
                                        if let Ok(json) = serde_json::to_string(&resp) {
                                            if ws_tx.send(Message::Text(json.into())).await.is_err() {
                                                break;
                                            }
                                        }
                                    }
                                } else {
                                    let _ = worker.cmd_tx.send(WorkerCommand::Client {
                                        msg: cmd,
                                        reply_tx: None,
                                    });
                                }
                            }
                            Err(e) => {
                                let err_msg = ServerMessage::Status {
                                    ok: false,
                                    message: format!("Invalid command JSON: {e}"),
                                };
                                if let Ok(json) = serde_json::to_string(&err_msg) {
                                    let _ = ws_tx.send(Message::Text(json.into())).await;
                                }
                            }
                        }
                    }
                    Message::Close(_) => break,
                    Message::Ping(payload) => {
                        if ws_tx.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }

            // 2. Outgoing Channel 2 binary frames (strict max 2 in flight!)
            frame_res = frame_rx.recv() => {
                match frame_res {
                    Ok(frame) => {
                        if !view.accept(&frame) {
                            continue;
                        }
                        let seq = view.next_seq;
                        view.next_seq = view.next_seq.wrapping_add(1).max(1);
                        let payload = pack_binary_frame(
                            frame.tick,
                            seq,
                            frame.width,
                            frame.height,
                            frame.layout,
                            frame.codec,
                            frame.keyframe,
                            &frame.data,
                        );
                        if ws_tx.send(Message::Binary(Bytes::from(payload))).await.is_err() {
                            break;
                        }
                        view.last_sent_seq = seq;
                        view.last_send_time = Instant::now();
                        view.refresh();
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        // Frames were lost, so an H.264 decoder has to start over.
                        if view.codec == StreamCodec::H264 {
                            view.want_keyframe();
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }

            // 3. Outgoing Channel 1 JSON telemetry
            tele_res = telemetry_rx.recv() => {
                match tele_res {
                    Ok(msg) => {
                        if let Ok(json) = serde_json::to_string(&msg) {
                            if ws_tx.send(Message::Text(json.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }

            // 4. Safety recovery if a browser tab throttled background JS timers and dropped an
            //    ACK. Also notices the H.264 encoder becoming ready or failing.
            _ = stall_check.tick() => {
                if view.in_flight() >= 2 && view.last_send_time.elapsed() > Duration::from_secs(3) {
                    view.last_acked_seq = view.last_sent_seq.saturating_sub(1);
                }
                view.refresh();
            }
        }
    }

    drop(view);
    worker.active_viewers.fetch_sub(1, Ordering::Relaxed);
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,naga=warn,wgpu_core=warn,wgpu_hal=warn")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::ButterflyExperiment(args) => experiment::run(args),
        Commands::RandomTries(args) => tries::run(args),
        Commands::ListGpus => {
            for info in GpuContext::list_adapters() {
                println!(
                    "[{}] {} ({}, {}, driver {}) max_storage={} MiB",
                    info.index,
                    info.name,
                    info.backend,
                    info.device_type,
                    info.driver_info,
                    info.max_storage_buffer_binding_size / (1024 * 1024),
                );
            }
            Ok(())
        }
        Commands::Render {
            input,
            seed,
            output,
            gpu,
            warmup_ticks,
            frames,
            ticks_per_frame,
            fps,
            width,
            height,
            no_supersample,
            cx,
            cy,
            zoom_start,
            zoom_end,
            mode,
            no_contours,
            follow_roi,
            storyboard,
            crf,
            x264_preset,
            fork,
        } => export_video(RenderVideoArgs {
            input,
            seed,
            output,
            gpu,
            warmup_ticks,
            frames,
            ticks_per_frame,
            fps,
            width,
            height,
            supersample: !no_supersample,
            cx,
            cy,
            zoom_start,
            zoom_end,
            mode: mode.into(),
            contours: !no_contours,
            follow_roi,
            storyboard,
            crf,
            x264_preset,
            fork,
        }),
        Commands::ExportSpecimen {
            checkpoint,
            cx,
            cy,
            radius,
            output,
            gpu,
        } => {
            export_specimen_cli(&checkpoint, cx, cy, radius, &output, gpu)?;
            Ok(())
        }
        Commands::BreedHero {
            specimen,
            config,
            output,
            preview_png,
            gpu,
            grid_size,
            target_pop,
            copies,
            seed,
            warmup_ticks,
            genome_bank,
        } => {
            breed_hero_cli(BreedHeroArgs {
                specimen,
                base_config: config,
                output_checkpoint: output,
                preview_png,
                gpu,
                grid_size,
                target_pop,
                copies,
                seed,
                warmup_ticks,
                genome_bank,
            })?;
            Ok(())
        }
        Commands::Run {
            preset,
            network,
            seed,
            gpu,
            ticks,
            eval_interval,
            macro_interval,
            out_dir,
            save_checkpoint,
            keep_last_checkpoints,
            tail_checkpoints,
            save_preview_png,
            genome_bank,
            export_genome_bank,
            export_genome_count,
            early_stop_pop_frac,
            keep_checkpoint_at,
            final_image_size,
        } => run_headless_trial(HeadlessRunArgs {
            preset,
            network,
            seed,
            gpu,
            ticks,
            eval_interval,
            macro_interval,
            out_dir,
            save_checkpoint,
            keep_last_checkpoints,
            tail_checkpoints,
            save_preview_png,
            genome_bank,
            export_genome_bank,
            export_genome_count,
            early_stop_pop_frac,
            keep_checkpoint_at,
            final_image_size,
        }),
        Commands::TissueMetrics { args } => sim_core::tissue::cli(args),
        Commands::RenderCrops {
            checkpoint,
            crops,
            gpu,
        } => {
            render_crops_batch(checkpoint.as_deref(), &crops, gpu)?;
            Ok(())
        }
        Commands::RenderSynthetic {
            out_dir,
            gpu,
            count,
            size,
        } => generate_synthetic_suite(&out_dir, gpu, count, size),
        Commands::Serve {
            gpus,
            bind,
            preset,
            network,
            seed,
            target_sps,
            checkpoints_dir,
            archive_dir,
            videos_dir,
            dashboard_dir,
            eval_launcher,
        } => {
            std::fs::create_dir_all(&checkpoints_dir)?;
            let videos = Arc::new(VideoManager::new(videos_dir.clone())?);
            let gpu_indices = parse_gpu_indices(&gpus)?;
            let mut workers = HashMap::new();
            for &gpu_id in &gpu_indices {
                let cfg = network.apply(resolve_preset(
                    &preset,
                    Some(seed.wrapping_add(gpu_id as u64)),
                )?)?;
                let handle = Arc::new(GpuWorkerHandle::spawn(
                    gpu_id,
                    cfg,
                    checkpoints_dir.clone(),
                    archive_dir.clone(),
                    videos_dir.clone(),
                    target_sps,
                )?);
                workers.insert(gpu_id, handle);
            }

            let adapters: Vec<(usize, String)> = GpuContext::list_adapters()
                .into_iter()
                .map(|a| (a.index, a.name))
                .collect();
            let sweeps = Arc::new(SweepManager::new(
                archive_dir.clone(),
                checkpoints_dir.clone(),
                eval_launcher,
                network,
                adapters.clone(),
                workers.clone(),
            ));
            let tries = Arc::new(TriesManager::new(checkpoints_dir.clone(), workers.clone(), adapters));
            let marks = Arc::new(MarksStore::new(archive_dir.clone()));
            let state = Arc::new(AppState {
                workers,
                gpu_order: gpu_indices.clone(),
                checkpoints_dir,
                archive_dir,
                sweeps,
                videos,
                tries,
                marks,
            });

            let mut app = Router::new()
                .route("/api/gpus", get(api_gpus))
                .route("/api/presets", get(api_presets))
                .route("/api/checkpoints", get(api_checkpoints))
                .route("/api/experiments", get(api_experiments))
                .route("/api/tries", get(api_tries).post(api_tries_start))
                .route("/api/tries/{id}", get(api_tries_detail).delete(api_tries_delete))
                .route("/api/tries/{id}/stop", post(api_tries_stop))
                .route("/api/tries/{id}/continue", post(api_tries_continue))
                .route("/api/archive", get(api_archive))
                .route("/api/archive/media/{*path}", get(api_archive_media))
                .route("/api/archive/marks", get(api_marks))
                .route("/api/archive/marks/{id}", put(api_mark_set))
                .route("/api/sweep", get(api_sweep))
                .route("/api/sweep/space", get(api_sweep_space))
                .route("/api/sweep/start", post(api_sweep_start))
                .route("/api/sweep/stop", post(api_sweep_stop))
                .route("/api/sweep/steer", put(api_sweep_steer))
                .route("/api/videos", get(api_videos).post(api_video_start))
                .route("/api/videos/{name}", delete(api_video_delete))
                .route("/api/videos/jobs/{id}", delete(api_video_cancel))
                // Answers range requests, which browsers need to seek.
                .nest_service("/api/videos/file", ServeDir::new(&videos_dir))
                .route("/api/gpu/{id}/eval-map", get(api_eval_map))
                .route("/ws/gpu/{id}", get(ws_gpu))
                .layer(CorsLayer::permissive())
                .with_state(state.clone());

            if let Some(dist_dir) = detect_dashboard_dir(dashboard_dir) {
                info!(dir = ?dist_dir, "Serving static dashboard UI");
                let index_html = dist_dir.join("index.html");
                let serve_dir = ServeDir::new(&dist_dir).fallback(ServeFile::new(index_html));
                app = app.fallback_service(serve_dir);
            } else {
                warn!("No dashboard/dist directory found — serving API/WebSocket endpoints only");
            }

            let listener = tokio::net::TcpListener::bind(bind)
                .await
                .with_context(|| format!("Failed to bind HTTP/WS server on {bind}"))?;
            info!(
                addr = %bind,
                gpus = ?gpu_indices,
                "Flutterfly sim-server listening"
            );

            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = tokio::signal::ctrl_c().await;
                    info!("Received Ctrl-C, shutting down GPU workers");
                    // The sweep has its own process group, so the terminal's Ctrl-C misses it.
                    if state.sweeps.is_running() {
                        if let Err(e) = state.sweeps.stop(false) {
                            warn!("Could not stop the running sweep: {e:#}");
                        }
                    }
                    state.tries.stop_any();
                    for worker in state.workers.values() {
                        let _ = worker.cmd_tx.send(WorkerCommand::Shutdown);
                    }
                })
                .await?;

            Ok(())
        }
    }
}
