//! Renders videos of live worlds for the dashboard and keeps them in a folder for download.
//!
//! A video is rendered offline from a snapshot (or a replay) on its own GPU device, one at a time,
//! while the live world carries on. Files under construction have names starting with `.tmp-`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sim_core::butterfly::InterventionRecord;
use sim_core::config::{CameraState, RenderConfig, SimConfig};
use sim_core::experiment::altered_state;
use sim_core::{
    CheckpointMeta, EngineState, EvalMapExtractor, GpuContext, SimEngine, SimRenderer,
    load_checkpoint, load_genome_bank, read_checkpoint_meta, seed_engine_from_genome_bank,
};
use tracing::{info, warn};

use crate::comparison::{Composition, Output, Overlays, Shoot, shoot};
use crate::protocol::World;
use crate::video::{Mp4Encoder, follow_organism};

const X264_PRESET: &str = "medium";
const TEMP_PREFIX: &str = ".tmp-";

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoQuality {
    Compact,
    #[default]
    High,
    /// Close to lossless, for editing: too much data for many players.
    Master,
}

impl VideoQuality {
    fn crf(self) -> u32 {
        match self {
            Self::Compact => 24,
            Self::High => 20,
            Self::Master => 16,
        }
    }
}

/// Where a video begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoStart {
    Now,
    /// Tick 0 of the run, or the checkpoint it was loaded from. Original world only.
    RunStart,
    /// The moment of the intervention of the running experiment.
    ForkPoint,
}

/// Which world or worlds of an experiment a video shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoWorld {
    /// The world, or the original of an experiment.
    #[default]
    Main,
    Fork,
    SideBySide,
    /// Two synchronized full-resolution files, one per world.
    Separate,
}

impl VideoWorld {
    fn label(self) -> &'static str {
        match self {
            Self::Main => "original",
            Self::Fork => "altered",
            Self::SideBySide => "side by side",
            Self::Separate => "original + altered",
        }
    }
}

/// What the dashboard asks for; the camera and the look are those of the live view.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoRequest {
    pub gpu_id: usize,
    /// Start at tick 0 of the run (or at the checkpoint it was loaded from) instead of now.
    /// Ignored when `start` is given.
    #[serde(default)]
    pub from_start: bool,
    #[serde(default)]
    pub start: Option<VideoStart>,
    #[serde(default)]
    pub world: VideoWorld,
    /// Defaults to labels, tick, populations, highlight and caption for side-by-side videos,
    /// and to none for single worlds.
    #[serde(default)]
    pub overlays: Option<Overlays>,
    /// Which world `follow` tracks; the camera stays shared.
    #[serde(default)]
    pub follow_world: World,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub seconds: u32,
    pub ticks_per_frame: u32,
    #[serde(default)]
    pub quality: VideoQuality,
    /// Keep the organism at the centre of the view in the picture.
    #[serde(default)]
    pub follow: bool,
}

impl VideoRequest {
    pub fn validate(&self) -> Result<()> {
        for side in [self.width, self.height] {
            ensure!(
                (256..=3840).contains(&side) && side % 2 == 0,
                "video sides must be even and within 256..3840, got {side}"
            );
        }
        ensure!((10..=60).contains(&self.fps), "fps must be within 10..60");
        ensure!((1..=600).contains(&self.seconds), "seconds must be within 1..600");
        ensure!(
            (1..=256).contains(&self.ticks_per_frame),
            "ticks_per_frame must be within 1..256"
        );
        Ok(())
    }

    fn frames(&self) -> u32 {
        self.seconds * self.fps
    }

    pub fn start(&self) -> VideoStart {
        self.start.unwrap_or(if self.from_start { VideoStart::RunStart } else { VideoStart::Now })
    }

    pub fn overlays(&self) -> Overlays {
        self.overlays.unwrap_or(match self.world {
            VideoWorld::SideBySide => Overlays::comparison(self.start() == VideoStart::ForkPoint),
            _ => Overlays::default(),
        })
    }

    /// Whether the video simulates the altered world, if there is one.
    pub fn uses_fork(&self) -> bool {
        self.world != VideoWorld::Main
            || self.overlays().needs_populations()
            || (self.follow && self.follow_world == World::Fork)
    }
}

/// A file that is deleted with its last owner.
pub struct TempFile(PathBuf);

impl TempFile {
    pub fn new(dir: &Path, extension: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(dir.join(format!("{TEMP_PREFIX}{}-{n}.{extension}", std::process::id())))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// How a run began, so that it can be replayed.
#[derive(Clone)]
pub enum RunStart {
    Launch { config: Box<SimConfig>, genome_bank: Option<PathBuf> },
    Checkpoint(PathBuf),
    State(Arc<TempFile>),
    /// The altered world of an experiment that became the world: its fork point.
    Fork { origin: Arc<EngineState>, record: InterventionRecord, config: Box<SimConfig> },
}

pub type SnapshotWriter = Box<dyn FnOnce(&Path) -> Result<CheckpointMeta> + Send>;

pub enum SceneSource {
    /// The live world, downloaded from the GPU but not yet on disk.
    Now(SnapshotWriter),
    Start(RunStart),
}

/// Where the altered world of a video comes from.
pub enum ForkSource {
    Now(SnapshotWriter),
    /// The main world's start with the intervention applied.
    Apply,
}

/// Everything a worker knows about the world it shows, taken between two ticks.
pub struct Scene {
    pub source: SceneSource,
    pub fork: Option<ForkSource>,
    pub record: Option<InterventionRecord>,
    pub fork_tick: Option<u32>,
    pub camera: CameraState,
    pub style: RenderConfig,
    pub config: SimConfig,
}

/// Saved next to each video as `<name>.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct VideoInfo {
    preset_name: String,
    seed: u64,
    width: u32,
    height: u32,
    fps: u32,
    seconds: u32,
    start_tick: u32,
    end_tick: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    world: Option<String>,
    /// The intervention of the experiment the video shows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fork_tick: Option<u32>,
    /// The other file of a pair of synchronized videos.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pair: Option<String>,
}

#[derive(Serialize)]
struct VideoEntry {
    name: String,
    bytes: u64,
    created_unix_ms: u64,
    info: Option<VideoInfo>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum JobState {
    Queued,
    Rendering,
    Cancelling,
    Failed,
}

#[derive(Clone, Serialize)]
struct Job {
    id: u32,
    gpu_id: usize,
    label: String,
    state: JobState,
    frame: u32,
    frames: u32,
    /// Seconds spent rendering so far.
    elapsed_s: f32,
    error: Option<String>,
}

#[derive(Serialize)]
pub struct VideoStatus {
    jobs: Vec<Job>,
    videos: Vec<VideoEntry>,
}

enum ForkStart {
    State(Arc<TempFile>),
    Apply,
}

struct Order {
    id: u32,
    request: VideoRequest,
    start: RunStart,
    fork: Option<ForkStart>,
    record: Option<InterventionRecord>,
    fork_tick: Option<u32>,
    camera: CameraState,
    style: RenderConfig,
}

#[derive(Default)]
struct Jobs(Mutex<Vec<Job>>);

impl Jobs {
    fn lock(&self) -> MutexGuard<'_, Vec<Job>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// False once the job was cancelled or removed.
    fn advance(&self, id: u32, frame: u32, elapsed_s: f32) -> bool {
        let mut jobs = self.lock();
        let Some(job) = jobs.iter_mut().find(|j| j.id == id) else {
            return false;
        };
        if job.state == JobState::Cancelling {
            return false;
        }
        job.state = JobState::Rendering;
        job.frame = frame;
        job.elapsed_s = elapsed_s;
        true
    }
}

pub struct VideoManager {
    dir: PathBuf,
    jobs: Arc<Jobs>,
    next_id: AtomicU32,
    queue: mpsc::Sender<Order>,
}

impl VideoManager {
    pub fn new(dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {dir:?}"))?;
        remove_leftovers(&dir);
        let jobs = Arc::new(Jobs::default());
        let (queue, orders) = mpsc::channel::<Order>();
        let (thread_dir, thread_jobs) = (dir.clone(), jobs.clone());
        std::thread::Builder::new()
            .name("flutterfly-videos".into())
            .spawn(move || {
                for order in orders {
                    run_order(&thread_dir, &thread_jobs, order);
                }
            })?;
        Ok(Self { dir, jobs, next_id: AtomicU32::new(1), queue })
    }

    /// Queues a video. Writes the snapshot to disk first, so call it off the async threads.
    pub fn start(&self, request: VideoRequest, scene: Scene) -> Result<()> {
        request.validate()?;
        let snapshot = |write: SnapshotWriter| -> Result<Arc<TempFile>> {
            let file = TempFile::new(&self.dir, "state");
            write(file.path())?;
            Ok(Arc::new(file))
        };
        let start = match scene.source {
            SceneSource::Start(start) => start,
            SceneSource::Now(write) => RunStart::State(snapshot(write)?),
        };
        let fork = match scene.fork {
            None => None,
            Some(ForkSource::Apply) => Some(ForkStart::Apply),
            Some(ForkSource::Now(write)) => Some(ForkStart::State(snapshot(write)?)),
        };
        ensure!(
            fork.is_some() || request.world == VideoWorld::Main,
            "There is no altered world: fork the world first"
        );
        let mut label = format!("{} · seed {}", scene.config.preset_name, scene.config.seed);
        if let Some(record) = &scene.record {
            label += &format!(" · {} · {}", request.world.label(), record.describe());
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        self.jobs.lock().push(Job {
            id,
            gpu_id: request.gpu_id,
            label,
            state: JobState::Queued,
            frame: 0,
            frames: request.frames(),
            elapsed_s: 0.0,
            error: None,
        });
        let order = Order {
            id,
            request,
            start,
            fork,
            record: scene.record,
            fork_tick: scene.fork_tick,
            camera: scene.camera,
            style: scene.style,
        };
        self.queue.send(order).ok().context("The video renderer has stopped")
    }

    /// Cancels a waiting or running job, or dismisses a failed one.
    pub fn cancel(&self, id: u32) {
        self.jobs.lock().retain_mut(|job| {
            let keep = job.id != id || matches!(job.state, JobState::Rendering | JobState::Cancelling);
            if keep && job.id == id {
                job.state = JobState::Cancelling;
            }
            keep
        });
    }

    pub fn delete(&self, name: &str) -> Result<()> {
        ensure!(is_video_name(name), "'{name}' is not a video name");
        let path = self.dir.join(name);
        std::fs::remove_file(&path).with_context(|| format!("deleting {name}"))?;
        let _ = std::fs::remove_file(path.with_extension("json"));
        Ok(())
    }

    pub fn status(&self) -> VideoStatus {
        // Jobs first: a video finishing in between then shows up twice rather than not at all.
        let jobs = self.jobs.lock().clone();
        VideoStatus { jobs, videos: list_videos(&self.dir) }
    }
}

fn is_video_name(name: &str) -> bool {
    name.ends_with(".mp4") && !name.starts_with('.') && !name.contains(['/', '\\', ':'])
}

fn list_videos(dir: &Path) -> Vec<VideoEntry> {
    let mut videos: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok().filter(|n| is_video_name(n))?;
            let meta = entry.metadata().ok()?;
            let info = std::fs::read(entry.path().with_extension("json")).ok();
            let created = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
            Some(VideoEntry {
                name,
                bytes: meta.len(),
                created_unix_ms: created.as_millis() as u64,
                info: info.and_then(|bytes| serde_json::from_slice(&bytes).ok()),
            })
        })
        .collect();
    videos.sort_by(|a, b| b.created_unix_ms.cmp(&a.created_unix_ms));
    videos
}

/// Deletes what a server that was killed while rendering left behind.
fn remove_leftovers(dir: &Path) {
    let day_ago = SystemTime::now() - Duration::from_secs(24 * 3600);
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(rest) = name.to_str().and_then(|n| n.strip_prefix(TEMP_PREFIX)) else {
            continue;
        };
        // Another server may be using the same folder right now.
        let abandoned = if cfg!(target_os = "linux") {
            let pid = rest.split('-').next().unwrap_or_default();
            pid == std::process::id().to_string() || !Path::new("/proc").join(pid).exists()
        } else {
            entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < day_ago)
        };
        if abandoned {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn run_order(dir: &Path, jobs: &Jobs, order: Order) {
    let id = order.id;
    if !jobs.advance(id, 0, 0.0) {
        return; // cancelled while it was waiting
    }
    // wgpu reports running out of GPU memory by panicking.
    let result = catch_unwind(AssertUnwindSafe(|| render(dir, jobs, order))).unwrap_or_else(|panic| {
        let text = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown reason");
        Err(anyhow::anyhow!("The renderer crashed: {text}"))
    });
    let mut jobs = jobs.lock();
    match result {
        Err(e) if jobs.iter().any(|j| j.id == id && j.state != JobState::Cancelling) => {
            warn!("Video {id} failed: {e:#}");
            if let Some(job) = jobs.iter_mut().find(|j| j.id == id) {
                job.state = JobState::Failed;
                job.error = Some(format!("{e:#}"));
            }
        }
        _ => jobs.retain(|j| j.id != id),
    }
}

fn open_world(gpu: &GpuContext, start: &RunStart) -> Result<SimEngine> {
    let new_engine = |config| SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config);
    let path = match start {
        RunStart::Launch { config, genome_bank } => {
            let mut engine = new_engine((**config).clone())?;
            if let Some(path) = genome_bank {
                seed_engine_from_genome_bank(&mut engine, &load_genome_bank(path)?.1)?;
            }
            return Ok(engine);
        }
        RunStart::Checkpoint(path) => path.as_path(),
        RunStart::State(file) => file.path(),
        RunStart::Fork { origin, record, config } => {
            let mut engine = new_engine((**config).clone())?;
            engine.upload_state(&altered_state(origin, record)?)?;
            return Ok(engine);
        }
    };
    let mut engine = new_engine(read_checkpoint_meta(path)?.config)?;
    load_checkpoint(&mut engine, path)?;
    Ok(engine)
}

/// Returns early without a video when the job is cancelled.
fn render(dir: &Path, jobs: &Jobs, order: Order) -> Result<()> {
    let Order { id, request, start, fork, record, fork_tick, mut camera, mut style } = order;
    let (width, height, frames) = (request.width, request.height, request.frames());
    let t0 = Instant::now();

    let gpu = GpuContext::new_headless(request.gpu_id)?;
    let mut main = open_world(&gpu, &start)?;
    drop(start); // a snapshot is no longer needed on disk
    let from_fork_point = matches!(fork, Some(ForkStart::Apply));
    let mut fork = match fork {
        None => None,
        Some(ForkStart::State(file)) => Some(open_world(&gpu, &RunStart::State(file))?),
        Some(ForkStart::Apply) => {
            let record = record.as_ref().context("a fork-point video needs its intervention")?;
            let altered = altered_state(&main.download_state(), record)?;
            let mut engine =
                SimEngine::new(gpu.device.clone(), gpu.queue.clone(), main.config().clone())?;
            engine.upload_state(&altered)?;
            Some(engine)
        }
    };
    let mut renderer = SimRenderer::new(
        gpu.device.clone(),
        gpu.queue.clone(),
        wgpu::TextureFormat::Rgba8Unorm,
        16, // only the offscreen targets are used
        16,
    )?;
    let mut tracker = request
        .follow
        .then(|| EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone()))
        .transpose()?;

    let start_tick = main.tick();
    let overlays = request.overlays();
    let compositions: &[Composition] = match request.world {
        VideoWorld::Main => &[Composition::Main],
        VideoWorld::Fork => &[Composition::Fork],
        VideoWorld::SideBySide => &[Composition::SideBySide],
        VideoWorld::Separate => &[Composition::Main, Composition::Fork],
    };
    let files: Vec<TempFile> = compositions.iter().map(|_| TempFile::new(dir, "mp4")).collect();
    let mut outputs = compositions
        .iter()
        .zip(&files)
        .map(|(&composition, file)| {
            let encoder = Mp4Encoder::start(
                file.path(),
                (width, height),
                request.fps,
                request.quality.crf(),
                X264_PRESET,
            )?;
            Ok(Output { composition, overlays, encoder })
        })
        .collect::<Result<Vec<_>>>()?;
    let follow_fork = request.follow_world == World::Fork;
    let mut direct = |_frame: u32,
                      main: &SimEngine,
                      fork: Option<&SimEngine>,
                      camera: &mut CameraState,
                      _style: &mut RenderConfig| {
        if let Some(tracker) = &mut tracker {
            let world = if follow_fork { fork.context("no altered world to follow")? } else { main };
            let target = (camera.cx, camera.cy);
            (camera.cx, camera.cy) = follow_organism(tracker, world, target, camera.zoom);
        }
        Ok(())
    };
    let mut progress = |frame: u32| jobs.advance(id, frame, t0.elapsed().as_secs_f32());
    let finished = shoot(
        Shoot {
            main: &mut main,
            fork: fork.as_mut(),
            renderer: &mut renderer,
            outputs: &mut outputs,
            frames,
            ticks_per_frame: request.ticks_per_frame,
            fps: request.fps,
            size: (width, height),
            supersample: true,
            record,
            fork_tick,
            from_fork_point,
        },
        &mut camera,
        &mut style,
        &mut direct,
        &mut progress,
    )?;
    if !finished || !jobs.advance(id, frames, t0.elapsed().as_secs_f32()) {
        return Ok(());
    }
    drop(outputs);

    let config = main.config();
    let world = (fork.is_some() || record.is_some()).then(|| request.world.label().to_owned());
    let info = VideoInfo {
        preset_name: config.preset_name.clone(),
        seed: config.seed,
        width,
        height,
        fps: request.fps,
        seconds: request.seconds,
        start_tick,
        end_tick: main.tick(),
        world,
        description: record.as_ref().map(InterventionRecord::describe),
        fork_tick,
        pair: None,
    };
    let suffixes: &[&str] = match request.world {
        VideoWorld::Separate => &["_original", "_altered"],
        _ => &[""],
    };
    let paths = free_paths(dir, &info, suffixes);
    for (i, (file, path)) in files.iter().zip(&paths).enumerate() {
        let mut info = info.clone();
        if paths.len() == 2 {
            info.world = Some(["original", "altered"][i].to_owned());
            info.pair = paths[1 - i].file_name().map(|n| n.to_string_lossy().into_owned());
        }
        std::fs::write(path.with_extension("json"), serde_json::to_vec_pretty(&info)?)?;
        std::fs::rename(file.path(), path).with_context(|| format!("saving {path:?}"))?;
    }
    info!(videos = ?paths, frames, elapsed_s = t0.elapsed().as_secs_f32(), "Rendered video");
    Ok(())
}

/// Free names for one video, or for a pair that shares a base name.
fn free_paths(dir: &Path, info: &VideoInfo, suffixes: &[&str]) -> Vec<PathBuf> {
    let preset: String = info
        .preset_name
        .chars()
        .take(60)
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
        .collect();
    let base = format!(
        "{preset}_s{}_t{}-{}_{}p{}",
        info.seed, info.start_tick, info.end_tick, info.height, info.fps
    );
    (1..)
        .map(|n| {
            let base = if n == 1 { base.clone() } else { format!("{base}_{n}") };
            suffixes.iter().map(|s| dir.join(format!("{base}{s}.mp4"))).collect::<Vec<_>>()
        })
        .find(|paths| paths.iter().all(|p| !p.exists()))
        .expect("some number is free")
}

#[cfg(test)]
fn free_path(dir: &Path, info: &VideoInfo) -> PathBuf {
    free_paths(dir, info, &[""]).remove(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_video_names_are_accepted() {
        assert!(is_video_name("clonal_s42_t0-1800_2160p60.mp4"));
        for name in ["../a.mp4", "a/b.mp4", r"..\a.mp4", ".tmp-1-2.mp4", "C:a.mp4", "a.json", ".mp4"] {
            assert!(!is_video_name(name), "{name}");
        }
    }

    #[test]
    fn temp_files_vanish_with_their_owner_and_names_never_collide() {
        let dir = std::env::temp_dir().join(format!("flutterfly-videos-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let temp = TempFile::new(&dir, "mp4");
        std::fs::write(temp.path(), "x").unwrap();
        assert!(list_videos(&dir).is_empty(), "unfinished videos are not listed");
        let path = temp.path().to_owned();
        drop(temp);
        assert!(!path.exists());

        let info = VideoInfo {
            preset_name: "../we ird".into(),
            seed: 1,
            width: 1920,
            height: 1080,
            fps: 60,
            seconds: 1,
            start_tick: 0,
            end_tick: 59,
            world: None,
            description: None,
            fork_tick: None,
            pair: None,
        };
        let first = free_path(&dir, &info);
        assert_eq!(first.parent(), Some(dir.as_path()));
        std::fs::write(&first, "video").unwrap();
        assert_ne!(free_path(&dir, &info), first);
        assert_eq!(list_videos(&dir).len(), 1);
        let pair = free_paths(&dir, &info, &["_original", "_altered"]);
        assert!(pair.iter().all(|p| !p.exists()) && pair[0] != pair[1]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
