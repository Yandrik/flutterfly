//! Starts, stops and steers discovery sweeps (`flutterfly-eval sweep`) for the dashboard.
//!
//! A sweep is the same process `run_eval.sh` starts from a terminal, writing to the archive this
//! server shows. Steering is a `steer.json` in the archive directory, which a running sweep reads
//! before each trial; its progress comes back through `sweep_status.json`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tracing::{info, warn};

use crate::protocol::{ClientMessage, NetworkArgs};
use crate::worker::{GpuWorkerHandle, WorkerCommand};

const STEER_FILE: &str = "steer.json";
/// The ranges of the sweep started last, which it reads at its start (`--ranges`).
const RANGES_FILE: &str = "sweep_ranges.json";
/// Every lever a sweep searches, with default ranges and limits; shared with the evaluator.
pub const SEARCH_RANGES: &str =
    include_str!("../../../evaluator/src/flutterfly_eval/search_ranges.json");
/// Where cells get energy: the dissolved field, pellets alone, or both.
const ENERGY_SOURCES: [&str; 3] = ["fields", "food", "mix"];
const STATUS_FILE: &str = "sweep_status.json";
const LOG_LINES: usize = 400;
/// World presets of `run_eval.sh`: name, grid size, target population, clonal founders.
const WORLDS: [(&str, u32, u32, u32); 6] = [
    ("256k", 640, 256_000, 38_000),
    ("512k", 896, 512_000, 77_000),
    ("1m", 1280, 1_000_000, 150_000),
    ("1m-big", 1536, 1_000_000, 150_000),
    ("2m", 1792, 2_000_000, 300_000),
    ("2m-big", 2176, 2_000_000, 300_000),
];
/// Hard fixed-slot capacity of `SimConfig::validate`.
const MAX_CELLS: u32 = 4_194_304;
/// Largest grid the dashboard offers.
const MAX_GRID: u32 = 4096;
/// `rnn_hidden` of the presets.
const DEFAULT_NEURONS: u32 = 8;
/// Largest `rnn_hidden` (`MAX_RNN_HIDDEN` in sim-core's `rnn.rs`).
const MAX_NEURONS: u32 = 256;
/// Most full checkpoints a sweep may keep (about 45 MB each for the small default worlds).
const MAX_KEPT_CHECKPOINTS: u32 = 10_000;
/// Ticks per trial the dashboard allows.
const MIN_TICKS: u32 = 600;
const MAX_TICKS: u32 = 200_000;
/// Largest final image of a trial.
const MAX_FINAL_IMAGE: u32 = 8192;

/// A world size of the dashboard's own, instead of a preset.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldSize {
    pub grid_size: u32,
    pub min_target_pop: u32,
    pub max_target_pop: u32,
    /// Fixed cell slots of every trial; none sizes them to each trial's target (about 1.28x).
    #[serde(default)]
    pub max_cells: Option<u32>,
}

impl WorldSize {
    fn validate(&self) -> Result<()> {
        ensure!(
            (128..=MAX_GRID).contains(&self.grid_size) && self.grid_size % 8 == 0,
            "the grid size must be a multiple of 8 within 128..{MAX_GRID}"
        );
        ensure!(
            1000 <= self.min_target_pop
                && self.min_target_pop <= self.max_target_pop
                && self.max_target_pop <= MAX_CELLS,
            "the target population must lie within 1000..{MAX_CELLS}, low before high"
        );
        if let Some(cap) = self.max_cells {
            ensure!(
                (1024..=MAX_CELLS).contains(&cap),
                "the cell cap must be within 1024..{MAX_CELLS}"
            );
            ensure!(
                cap >= self.max_target_pop,
                "the cell cap ({cap}) is below the largest target population ({})",
                self.max_target_pop
            );
        }
        Ok(())
    }

    /// Clonal founders as in the presets: 15% of the target population.
    fn founders(&self) -> u32 {
        (self.max_target_pop as f64 * 0.15).round().max(1000.0) as u32
    }
}

/// What the dashboard may ask for. Everything else about a sweep keeps its default.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepRequest {
    pub trials: u32,
    pub gpus: Vec<usize>,
    #[serde(default = "one")]
    pub workers_per_gpu: u32,
    /// Short trials (`run_eval.sh --fast`).
    #[serde(default)]
    pub fast: bool,
    /// World size preset of `run_eval.sh`, e.g. `1m`; none searches the default small worlds.
    #[serde(default)]
    pub world: Option<String>,
    /// A custom world size, instead of `world`.
    #[serde(default)]
    pub size: Option<WorldSize>,
    /// Pause the live worlds on the sweep's GPUs until it ends.
    #[serde(default)]
    pub pause_live: bool,
    /// `fields`, `food` or `mix`; none keeps the field-only default.
    #[serde(default)]
    pub energy: Option<String>,
    /// Search ranges replacing the defaults of `search_ranges.json`, checked against its limits.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ranges: BTreeMap<String, Value>,
    /// Ticks per trial, instead of `fast`; none keeps the default (4000).
    #[serde(default)]
    pub ticks: Option<u32>,
    /// Hidden neurons per cell; none uses the network of this server's live worlds.
    #[serde(default)]
    pub neurons: Option<u32>,
    /// Entries that keep their full checkpoint (`--max-checkpoints`); none keeps the default.
    #[serde(default)]
    pub max_checkpoints: Option<u32>,
    /// Edge of the final high-resolution image of each trial, 0 for none; none keeps the default.
    #[serde(default)]
    pub final_image_size: Option<u32>,
    /// Share of the run after which a second checkpoint is kept, 0 for none; none keeps the default.
    #[serde(default)]
    pub mid_checkpoint: Option<f64>,
}

#[derive(Deserialize)]
struct RangeOption {
    value: Value,
}

#[derive(Deserialize)]
struct RangeSpec {
    key: String,
    kind: String,
    #[serde(default)]
    options: Vec<RangeOption>,
    #[serde(default)]
    limits: Option<(f64, f64)>,
}

#[derive(Deserialize)]
struct RangeSpecs {
    params: Vec<RangeSpec>,
    #[serde(default)]
    materials_params: Vec<RangeSpec>,
}

fn range_specs() -> &'static [RangeSpec] {
    static SPECS: std::sync::OnceLock<Vec<RangeSpec>> = std::sync::OnceLock::new();
    SPECS.get_or_init(|| {
        let mut specs =
            serde_json::from_str::<RangeSpecs>(SEARCH_RANGES).expect("search_ranges.json is valid");
        specs.params.append(&mut specs.materials_params);
        specs.params
    })
}

/// Mirrors `validate_range` in the evaluator's `search_space.py`.
fn validate_range(key: &str, value: &Value) -> Result<()> {
    let spec = range_specs()
        .iter()
        .find(|s| s.key == key)
        .with_context(|| format!("'{key}' is not a searched parameter"))?;
    let items = value
        .as_array()
        .filter(|a| !a.is_empty())
        .with_context(|| format!("the range of {key} must be a non-empty list"))?;
    if spec.kind == "choice" {
        for item in items {
            ensure!(
                spec.options.iter().any(|o| &o.value == item),
                "{key} has no option {item}"
            );
        }
        return Ok(());
    }
    let max_len = if spec.kind == "chirality" { 3 } else { 2 };
    ensure!(
        (2..=max_len).contains(&items.len()),
        "the range of {key} must be [low, high]"
    );
    let numbers: Vec<f64> = items
        .iter()
        .map(|v| v.as_f64().filter(|n| n.is_finite()))
        .collect::<Option<_>>()
        .with_context(|| format!("the range of {key} must hold finite numbers"))?;
    let (lo, hi) = (numbers[0], numbers[1]);
    let (min, max) = spec.limits.context("range spec without limits")?;
    ensure!(
        min <= lo && lo <= hi && hi <= max,
        "{key} needs {min} <= low <= high <= {max}, got {lo}..{hi}"
    );
    if spec.kind.starts_with("int") {
        ensure!(
            lo.fract() == 0.0 && hi.fract() == 0.0,
            "the range of {key} must hold whole numbers"
        );
    }
    if let Some(&share) = numbers.get(2) {
        ensure!(
            (0.0..=1.0).contains(&share),
            "the zero share of {key} must be within 0..1"
        );
    }
    Ok(())
}

fn one() -> u32 {
    1
}

/// Eval map and overview image intervals for a trial of `ticks`: as `--fast` for short trials,
/// the defaults at 4000 ticks, and always about five overview images, which the novelty
/// embedding compares.
fn trial_intervals(ticks: u32) -> (u32, u32) {
    let eval = if ticks < 2000 { 100 } else { 200 };
    let overview = ((ticks as f64 / 5.0 / eval as f64).round() as u32).max(2) * eval;
    (eval, overview)
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct StopRequest {
    /// Kill instead of asking the sweep to finish cleanly.
    #[serde(default)]
    pub force: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lifeform: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub butterfly: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organism: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oe: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oe_share: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub craft: Option<f64>,
}

/// Mirrors `flutterfly_eval.steering.Steering`, which checks the file again when it reads it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Steer {
    #[serde(default)]
    pub objective: Option<ObjectiveSpec>,
    #[serde(default)]
    pub parents: Vec<String>,
    #[serde(default)]
    pub boost: BTreeMap<String, f64>,
    #[serde(default)]
    pub ban: Vec<String>,
    /// Entries whose checkpoints are never deleted to make room.
    #[serde(default)]
    pub keep: Vec<String>,
    #[serde(default)]
    pub explore_fraction: Option<f64>,
    #[serde(default)]
    pub mutation_strength: Option<f64>,
    #[serde(default)]
    pub resources: Option<f64>,
    #[serde(default)]
    pub pop_min: Option<u64>,
    #[serde(default)]
    pub pop_max: Option<u64>,
    #[serde(default)]
    pub pop_goal: Option<u64>,
}

fn within(name: &str, value: Option<f64>, low: f64, high: f64) -> Result<()> {
    if let Some(v) = value {
        ensure!(
            v.is_finite() && (low..=high).contains(&v),
            "{name} must be within {low}..{high}, got {v}"
        );
    }
    Ok(())
}

fn exp_id(id: &str) -> Result<()> {
    let ok = !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    ensure!(ok, "'{id}' is not an experiment id");
    Ok(())
}

impl Steer {
    pub fn validate(&self) -> Result<()> {
        if let Some(o) = &self.objective {
            ensure!(
                !o.name.is_empty() && o.name.len() <= 32,
                "objective needs a short name"
            );
            within("objective lifeform", o.lifeform, 0.0, 10.0)?;
            within("objective butterfly", o.butterfly, 0.0, 10.0)?;
            within("objective organism", o.organism, 0.0, 10.0)?;
            within("objective oe", o.oe, 0.0, 10.0)?;
            within("objective oe_share", o.oe_share, 0.0, 1.0)?;
            within("objective craft", o.craft, 0.0, 10.0)?;
        }
        ensure!(
            self.parents.len() + self.ban.len() + self.keep.len() + self.boost.len() <= 4096,
            "too many steered entries"
        );
        let ids = self.parents.iter().chain(&self.ban).chain(&self.keep);
        for id in ids.chain(self.boost.keys()) {
            exp_id(id)?;
        }
        for (id, value) in &self.boost {
            within(&format!("boost of {id}"), Some(*value), -5.0, 5.0)?;
        }
        within("explore_fraction", self.explore_fraction, 0.0, 1.0)?;
        within("mutation_strength", self.mutation_strength, 0.01, 1.0)?;
        within("resources", self.resources, 0.0, 100.0)?;
        for (name, value) in [
            ("pop_min", self.pop_min),
            ("pop_max", self.pop_max),
            ("pop_goal", self.pop_goal),
        ] {
            ensure!(value.is_none_or(|v| v <= 1 << 31), "{name} is too large");
        }
        if let (Some(low), Some(high)) = (self.pop_min, self.pop_max) {
            ensure!(
                low <= high,
                "pop_min ({low}) must not exceed pop_max ({high})"
            );
        }
        Ok(())
    }
}

struct Run {
    pid: u32,
    request: SweepRequest,
    started_unix_ms: u64,
    /// `Some` once the process ended; the inner value is its exit code, if it had one.
    exit: Option<Option<i32>>,
    stop_requested: bool,
    /// Live worlds this sweep paused and resumes when it ends.
    paused_gpus: Vec<usize>,
}

#[derive(Default)]
struct Inner {
    /// The sweep started from here that is running, or the last one that ran.
    run: Option<Run>,
    log: VecDeque<String>,
}

pub struct SweepManager {
    archive_dir: PathBuf,
    checkpoints_dir: PathBuf,
    launcher: Option<PathBuf>,
    network: NetworkArgs,
    adapters: Vec<(usize, String)>,
    workers: HashMap<usize, Arc<GpuWorkerHandle>>,
    inner: Mutex<Inner>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn find_launcher(explicit: Option<PathBuf>) -> Option<PathBuf> {
    let candidates = match explicit {
        Some(path) => vec![path],
        None => vec![
            PathBuf::from("run_eval.sh"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../run_eval.sh"),
        ],
    };
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .and_then(|p| p.canonicalize().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_follow_the_shared_spec() {
        assert!(range_specs().len() > 40);
        assert!(validate_range("motor_strength", &json!([0.1, 0.3])).is_ok());
        assert!(validate_range("motor_strength", &json!([0.3, 0.1])).is_err());
        assert!(validate_range("motor_strength", &json!([0.1, 5.0])).is_err());
        assert!(validate_range("chirality_scale", &json!([-0.5, 0.5, 0.2])).is_ok());
        assert!(validate_range("chirality_scale", &json!([-0.5, 0.5, 2.0])).is_err());
        assert!(validate_range("predation", &json!([true, false])).is_ok());
        assert!(validate_range("predation", &json!([1])).is_err());
        assert!(validate_range("food_oasis_count", &json!([1.5, 3])).is_err());
        assert!(validate_range("seed", &json!([1, 2])).is_err());
        assert!(validate_range("sensor_frame", &json!([])).is_err());
        assert!(validate_range("materials.max_tier", &json!([2, 8])).is_ok());
        assert!(validate_range("materials.num_minerals", &json!([0, 8])).is_err());
    }

    #[test]
    fn trial_intervals_match_the_presets() {
        assert_eq!(trial_intervals(800), (100, 200));
        assert_eq!(trial_intervals(4000), (200, 800));
        assert_eq!(trial_intervals(20_000), (200, 4000));
        assert_eq!(trial_intervals(600), (100, 200));
    }

    #[test]
    fn objective_accepts_range_checked_craft_weight_and_rejects_unknown_fields() {
        let parse = |value| serde_json::from_value::<ObjectiveSpec>(value);
        let valid: ObjectiveSpec = parse(json!({"name":"crafter", "craft":10.0})).unwrap();
        assert!(
            Steer {
                objective: Some(valid),
                ..Steer::default()
            }
            .validate()
            .is_ok()
        );
        let out_of_range: ObjectiveSpec = parse(json!({"name":"crafter", "craft":10.1})).unwrap();
        assert!(
            Steer {
                objective: Some(out_of_range),
                ..Steer::default()
            }
            .validate()
            .is_err()
        );
        assert!(parse(json!({"name":"crafter", "typo":1.0})).is_err());
    }

    #[test]
    fn custom_world_sizes_are_checked() {
        let size = |grid, lo, hi, cap| WorldSize {
            grid_size: grid,
            min_target_pop: lo,
            max_target_pop: hi,
            max_cells: cap,
        };
        assert!(size(1024, 100_000, 400_000, None).validate().is_ok());
        assert!(
            size(1024, 100_000, 400_000, Some(500_000))
                .validate()
                .is_ok()
        );
        assert!(
            size(1024, 100_000, 400_000, Some(300_000))
                .validate()
                .is_err()
        );
        assert!(size(1020, 100_000, 400_000, None).validate().is_err());
        assert!(size(1024, 400_000, 100_000, None).validate().is_err());
        assert!(size(1024, 100_000, 5_000_000, None).validate().is_err());
        assert_eq!(size(1280, 1_000_000, 1_000_000, None).founders(), 150_000);
    }
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn process_alive(pid: u64) -> bool {
    cfg!(target_os = "linux") && Path::new(&format!("/proc/{pid}")).exists()
}

impl SweepManager {
    pub fn new(
        archive_dir: PathBuf,
        checkpoints_dir: PathBuf,
        launcher: Option<PathBuf>,
        network: NetworkArgs,
        adapters: Vec<(usize, String)>,
        workers: HashMap<usize, Arc<GpuWorkerHandle>>,
    ) -> Self {
        let launcher = if cfg!(unix) {
            find_launcher(launcher)
        } else {
            None
        };
        if launcher.is_none() {
            warn!("run_eval.sh not found: sweeps cannot be started from the dashboard");
        }
        Self {
            archive_dir,
            checkpoints_dir,
            launcher,
            network,
            adapters,
            workers,
            inner: Mutex::default(),
        }
    }

    pub fn status(&self) -> Value {
        let progress = read_json(&self.archive_dir.join(STATUS_FILE));
        let inner = self.inner.lock().unwrap();
        let run = inner.run.as_ref();
        let running = run.is_some_and(|r| r.exit.is_none());
        let reported_pid = progress
            .as_ref()
            .filter(|p| p["state"] == "running")
            .and_then(|p| p["pid"].as_u64());
        // A sweep started from a terminal on this archive: it can be steered, but not stopped here.
        let external = !running && reported_pid.is_some_and(process_alive);
        // Before the sweep's own first report, the file still describes the previous sweep.
        let fresh = match run {
            Some(r) if running => progress
                .as_ref()
                .is_some_and(|p| p["started_unix_ms"].as_u64() >= Some(r.started_unix_ms)),
            _ => true,
        };
        json!({
            "available": self.launcher.is_some(),
            "running": running,
            "external": external,
            "stopping": running && run.is_some_and(|r| r.stop_requested),
            "pid": run.map(|r| r.pid),
            "started_unix_ms": run.map(|r| r.started_unix_ms),
            "exit_code": run.and_then(|r| r.exit).flatten(),
            "ended": run.is_some_and(|r| r.exit.is_some()),
            "request": run.map(|r| &r.request),
            "progress": if fresh { progress } else { None },
            "steer": read_json(&self.archive_dir.join(STEER_FILE)).unwrap_or_else(|| json!({})),
            "gpus": self.adapters.iter().map(|(index, name)| json!({
                "index": index,
                "name": name,
                "live": self.workers.contains_key(index),
            })).collect::<Vec<_>>(),
            // The network a sweep searches unless it asks for another size.
            "neurons": self.network.rnn_hidden.unwrap_or(DEFAULT_NEURONS),
            "worlds": WORLDS.iter().map(|(name, grid, target, _)| json!({
                "name": name,
                "grid_size": grid,
                "target_pop": target,
            })).collect::<Vec<_>>(),
            "log": inner.log.iter().collect::<Vec<_>>(),
        })
    }

    pub fn steer(&self, steer: &Steer) -> Result<()> {
        steer.validate()?;
        std::fs::create_dir_all(&self.archive_dir)?;
        let path = self.archive_dir.join(STEER_FILE);
        // Renamed into place: a running sweep may read the file at any time.
        let partial = self.archive_dir.join(format!(".{STEER_FILE}.tmp"));
        std::fs::write(&partial, serde_json::to_vec_pretty(steer)?)?;
        std::fs::rename(&partial, &path).with_context(|| format!("writing {path:?}"))?;
        Ok(())
    }

    fn validate(&self, request: &mut SweepRequest) -> Result<()> {
        ensure!(
            (1..=1_000_000).contains(&request.trials),
            "trials must be within 1..1000000"
        );
        ensure!(
            (1..=16).contains(&request.workers_per_gpu),
            "workers_per_gpu must be within 1..16"
        );
        request.gpus.sort_unstable();
        request.gpus.dedup();
        ensure!(!request.gpus.is_empty(), "choose at least one GPU");
        for gpu in &request.gpus {
            ensure!(
                self.adapters.iter().any(|(index, _)| index == gpu),
                "there is no GPU {gpu}"
            );
        }
        if let Some(world) = &request.world {
            ensure!(
                WORLDS.iter().any(|(name, ..)| name == world),
                "unknown world preset '{world}'"
            );
        }
        if let Some(size) = &request.size {
            ensure!(
                request.world.is_none(),
                "choose a world preset or a custom size, not both"
            );
            size.validate()?;
        }
        if let Some(energy) = &request.energy {
            ensure!(
                ENERGY_SOURCES.contains(&energy.as_str()),
                "unknown energy source '{energy}'"
            );
        }
        for (key, value) in &request.ranges {
            validate_range(key, value)?;
        }
        if let Some(ticks) = request.ticks {
            ensure!(
                !request.fast,
                "choose fast trials or a number of ticks, not both"
            );
            ensure!(
                (MIN_TICKS..=MAX_TICKS).contains(&ticks),
                "ticks must be within {MIN_TICKS}..{MAX_TICKS}"
            );
        }
        if let Some(n) = request.neurons {
            ensure!(
                (8..=MAX_NEURONS).contains(&n) && n % 8 == 0,
                "neurons must be a multiple of 8 within 8..{MAX_NEURONS}"
            );
        }
        if let Some(n) = request.max_checkpoints {
            ensure!(
                (1..=MAX_KEPT_CHECKPOINTS).contains(&n),
                "checkpoints to keep must be within 1..{MAX_KEPT_CHECKPOINTS}"
            );
        }
        if let Some(size) = request.final_image_size {
            ensure!(
                size == 0 || ((256..=MAX_FINAL_IMAGE).contains(&size) && size % 8 == 0),
                "the final image size must be 0 or a multiple of 8 within 256..{MAX_FINAL_IMAGE}"
            );
        }
        within("mid_checkpoint", request.mid_checkpoint, 0.0, 0.95)?;
        Ok(())
    }

    fn set_paused(&self, gpus: &[usize], paused: bool) {
        for gpu in gpus {
            if let Some(worker) = self.workers.get(gpu) {
                let msg = ClientMessage::SimControl {
                    paused: Some(paused),
                    target_steps_per_sec: None,
                    step_once: None,
                };
                let _ = worker.cmd_tx.send(WorkerCommand::Client {
                    msg,
                    reply_tx: None,
                });
            }
        }
    }

    #[cfg(unix)]
    pub fn start(self: &Arc<Self>, mut request: SweepRequest) -> Result<()> {
        let launcher = self
            .launcher
            .clone()
            .context("run_eval.sh was not found next to the server")?;
        self.validate(&mut request)?;

        let mut inner = self.inner.lock().unwrap();
        ensure!(
            !inner.run.as_ref().is_some_and(|r| r.exit.is_none()),
            "a sweep is already running"
        );
        let reported = read_json(&self.archive_dir.join(STATUS_FILE));
        let external = reported
            .filter(|p| p["state"] == "running")
            .and_then(|p| p["pid"].as_u64())
            .is_some_and(process_alive);
        ensure!(
            !external,
            "another sweep is already writing to this archive"
        );

        std::fs::create_dir_all(&self.archive_dir)?;
        std::fs::create_dir_all(&self.checkpoints_dir)?;
        let archive = self.archive_dir.canonicalize()?;
        let checkpoints = self.checkpoints_dir.canonicalize()?;
        // Trials are numbered per archive, so every archive needs its own work folder.
        let label: String = archive
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '.' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        let tag = blake3::hash(archive.to_string_lossy().as_bytes()).to_hex();

        let mut args: Vec<String> = vec![
            "--trials".into(),
            request.trials.to_string(),
            "--gpus".into(),
            request
                .gpus
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            "--workers-per-gpu".into(),
            request.workers_per_gpu.to_string(),
            "--sim-server".into(),
            std::env::current_exe()?.to_string_lossy().into_owned(),
        ];
        if request.fast {
            args.push("--fast".into());
        }
        if let Some(ticks) = request.ticks {
            let (eval, overview) = trial_intervals(ticks);
            args.extend([
                "--ticks".into(),
                ticks.to_string(),
                "--eval-interval".into(),
                eval.to_string(),
                "--macro-interval".into(),
                overview.to_string(),
            ]);
        }
        if let Some(world) = &request.world {
            args.push(format!("--{world}"));
        }
        if let Some(size) = &request.size {
            args.extend([
                "--grid-size".into(),
                size.grid_size.to_string(),
                "--min-target-pop".into(),
                size.min_target_pop.to_string(),
                "--max-target-pop".into(),
                size.max_target_pop.to_string(),
                "--clonal-founders".into(),
                size.founders().to_string(),
            ]);
            if let Some(cap) = size.max_cells {
                args.extend(["--max-cells".into(), cap.to_string()]);
            }
        }
        // By default the same network as the live worlds, so archive entries replay and breed
        // here. Loading a checkpoint of another size resizes the world to it.
        let own_size = request
            .neurons
            .is_none_or(|n| self.network.rnn_hidden == Some(n));
        if let Some(hidden) = request.neurons.or(self.network.rnn_hidden) {
            args.extend(["--set".into(), format!("rnn_hidden={hidden}")]);
        }
        // The server's fan-in was chosen for the server's size.
        if let Some(fan_in) = self.network.rnn_fan_in.filter(|_| own_size) {
            args.extend(["--set".into(), format!("rnn_fan_in={fan_in}")]);
        }
        if let Some(n) = request.max_checkpoints {
            args.extend(["--max-checkpoints".into(), n.to_string()]);
        }
        if let Some(size) = request.final_image_size {
            args.extend(["--final-image-size".into(), size.to_string()]);
        }
        if let Some(share) = request.mid_checkpoint {
            args.extend(["--mid-checkpoint".into(), share.to_string()]);
        }
        if self.network.dense {
            args.push("--dense".into());
        }
        let (food, replace) = match request.energy.as_deref() {
            Some("food") => (true, true),
            Some("mix") => (true, false),
            _ => (false, false),
        };
        args.extend([
            "--set".into(),
            format!("food_particles={food}"),
            "--set".into(),
            format!("replace_energy={replace}"),
        ]);
        let ranges_path = archive.join(RANGES_FILE);
        std::fs::write(&ranges_path, serde_json::to_vec_pretty(&request.ranges)?)
            .context("could not write the search ranges")?;
        args.extend([
            "--ranges".into(),
            ranges_path.to_string_lossy().into_owned(),
        ]);
        let asks_for_materials = request
            .ranges
            .keys()
            .any(|key| key.starts_with("materials."));
        let crafter_objective = read_json(&archive.join(STEER_FILE))
            .and_then(|steer| steer.get("objective").cloned())
            .is_some_and(|objective| {
                objective.get("name").and_then(Value::as_str) == Some("crafter")
                    || objective
                        .get("craft")
                        .and_then(Value::as_f64)
                        .is_some_and(|w| w > 0.0)
            });
        if asks_for_materials || crafter_objective {
            args.push("--materials".into());
        }

        let mut command = tokio::process::Command::new("bash");
        command
            .arg(&launcher)
            .args(&args)
            .current_dir(launcher.parent().unwrap_or(Path::new(".")))
            .env("FLUTTERFLY_ARCHIVE_DIR", &archive)
            .env("FLUTTERFLY_CHECKPOINTS_DIR", &checkpoints)
            .env(
                "FLUTTERFLY_WORK_DIR",
                format!("/dev/shm/flutterfly_work-{label}-{}", &tag[..8]),
            )
            // This server is the simulator the sweep runs, and it must not be rebuilt under it.
            .env("FLUTTERFLY_SKIP_BUILD", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Its own group: a kill reaches uv, Python and the trials, and the terminal's Ctrl-C
            // reaches none of them behind the server's back.
            .process_group(0);
        let mut child = command.spawn().context("could not start run_eval.sh")?;
        let pid = child.id().context("the sweep ended at once")?;

        let paused_gpus: Vec<usize> = if request.pause_live {
            request
                .gpus
                .iter()
                .copied()
                .filter(|gpu| self.workers.get(gpu).is_some_and(|w| !w.summary().paused))
                .collect()
        } else {
            Vec::new()
        };
        self.set_paused(&paused_gpus, true);

        info!(pid, ?args, "Started a sweep from the dashboard");
        inner.log.clear();
        inner
            .log
            .push_back(format!("$ run_eval.sh {}", args.join(" ")));
        inner.run = Some(Run {
            pid,
            request,
            started_unix_ms: now_ms(),
            exit: None,
            stop_requested: false,
            paused_gpus,
        });
        drop(inner);

        if let Some(out) = child.stdout.take() {
            tokio::spawn(self.clone().collect(out));
        }
        if let Some(err) = child.stderr.take() {
            tokio::spawn(self.clone().collect(err));
        }
        let manager = self.clone();
        tokio::spawn(async move {
            let status = child.wait().await;
            let code = status.as_ref().ok().and_then(|s| s.code());
            let mut inner = manager.inner.lock().unwrap();
            let line = match (&status, code) {
                (Err(error), _) => format!("The sweep could not be waited for: {error}"),
                (_, Some(0)) => "The sweep finished.".to_string(),
                (_, Some(130)) => "The sweep was stopped.".to_string(),
                (_, Some(code)) => format!("The sweep ended with exit code {code}."),
                (_, None) => "The sweep was killed.".to_string(),
            };
            manager.push_line(&mut inner, line);
            let paused = match inner.run.as_mut() {
                Some(run) if run.pid == pid => {
                    run.exit = Some(code);
                    std::mem::take(&mut run.paused_gpus)
                }
                _ => Vec::new(),
            };
            drop(inner);
            manager.set_paused(&paused, false);
            info!(pid, ?code, "The dashboard's sweep ended");
        });
        Ok(())
    }

    #[cfg(not(unix))]
    pub fn start(self: &Arc<Self>, _request: SweepRequest) -> Result<()> {
        bail!("sweeps can only be started from the dashboard on Linux and macOS")
    }

    /// Asks the sweep to finish its bookkeeping and exit, like Ctrl-C in a terminal.
    pub fn stop(&self, force: bool) -> Result<()> {
        let mut inner = self.inner.lock().unwrap();
        let Some(run) = inner.run.as_mut().filter(|r| r.exit.is_none()) else {
            bail!("no sweep started from the dashboard is running");
        };
        run.stop_requested = true;
        // `uv run` passes an interrupt on to Python, which then ends its trials itself. Signalling
        // the whole group would interrupt Python twice and abort that shutdown. A kill has to
        // reach the group (the negative id), as nothing is left to pass it on.
        let (signal, target) = if force {
            ("-KILL", format!("-{}", run.pid))
        } else {
            ("-INT", run.pid.to_string())
        };
        let done = std::process::Command::new("kill")
            .args([signal, "--", &target])
            .status()
            .context("could not run kill")?;
        ensure!(done.success(), "the sweep could not be signalled");
        let line = if force {
            "Killing the sweep…"
        } else {
            "Stopping the sweep…"
        };
        self.push_line(&mut inner, line.to_string());
        Ok(())
    }

    pub fn is_running(&self) -> bool {
        let inner = self.inner.lock().unwrap();
        inner.run.as_ref().is_some_and(|r| r.exit.is_none())
    }

    fn push_line(&self, inner: &mut Inner, line: String) {
        if inner.log.len() >= LOG_LINES {
            inner.log.pop_front();
        }
        inner.log.push_back(line);
    }

    async fn collect(self: Arc<Self>, stream: impl AsyncRead + Unpin) {
        let mut lines = BufReader::new(stream).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            // Progress bars redraw one line with carriage returns; keep its last state.
            let line = line
                .rsplit('\r')
                .next()
                .unwrap_or_default()
                .trim_end()
                .to_string();
            if !line.is_empty() {
                let mut inner = self.inner.lock().unwrap();
                self.push_line(&mut inner, line);
            }
        }
    }
}
