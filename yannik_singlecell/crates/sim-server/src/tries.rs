//! `random-tries`: one world forked N times, each try changing a random cell in a random way.
//!
//! The world is warmed up once. Every try starts from that same fork state, makes its change and
//! runs to each measuring point, where it is compared with the unchanged world. As in the
//! dashboard, the altered world takes the unchanged world's food supply after every tick in place
//! of its own thermostat's, so a change spreads from its cell instead of reaching everywhere. Try `i` depends only on the seed, the fork state
//! and the kinds, so the results do not depend on how many workers ran them or in which order.
//!
//! The output folder holds:
//! - `run.json`: the settings, the fork tick and hash, and the config;
//! - `origin.flf`: the world at the fork, like a saved experiment's;
//! - `tries.jsonl`: one line per finished try, written as tries finish. Running the command again
//!   on the folder continues the run, and a larger `--tries` adds tries;
//! - `summary.json`: rankings and divergence by kind and size of change.
//!
//! The most divergent tries are also saved as dashboard experiments.

use crate::experiment::{Difference, difference, warm_up};
use crate::fork::{self, ExperimentFile};
use crate::protocol::{ForkView, sanitize_name};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sim_core::butterfly::{InterventionRecord, Intervention, RandomTries, Target, TryKind, resolve};
use sim_core::checkpoint::state_checkpoint_writer;
use sim_core::config::{CameraState, RenderConfig};
use sim_core::experiment::altered_state;
use sim_core::{
    EngineState, EvalMap, EvalMapExtractor, GpuContext, SimConfig, SimEngine, SimRenderer,
    SimStats, read_checkpoint_state,
};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(crate) const RUN: &str = "run.json";
pub(crate) const ORIGIN: &str = "origin.flf";
pub(crate) const TRIES: &str = "tries.jsonl";
const SUMMARY: &str = "summary.json";
const VERSION: u32 = 1;
const DEFAULT_SAMPLES: [u32; 3] = [100, 500, 2000];

#[derive(Debug, clap::Args)]
pub struct Args {
    /// Output folder. A run already there is continued; its settings cannot change.
    #[arg(long)]
    output: PathBuf,
    /// Preset name, JSON config, or .flf checkpoint to fork. Not needed to continue a run.
    #[arg(long)]
    input: Option<String>,
    /// Ticks before the fork (default 400 for presets and configs, 0 for checkpoints).
    #[arg(long)]
    warmup: Option<u32>,
    /// Number of tries. Continuing a run with a larger number adds tries.
    #[arg(long)]
    tries: Option<u32>,
    /// Increasing tick offsets from the fork at which tries are measured (default 100,500,2000).
    #[arg(long, value_delimiter = ',')]
    samples: Option<Vec<u32>>,
    /// Seed of the random choices (default 1).
    #[arg(long)]
    seed: Option<u64>,
    /// Kinds of change to choose from (default all): nudge, move, rotate, weight, adhesion, kill,
    /// clone. Adhesion is left out when contact adhesion is off, clone when the world is full.
    #[arg(long, value_delimiter = ',')]
    kinds: Option<Vec<TryKind>>,
    /// GPU indices to run on.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    gpus: Vec<usize>,
    /// Tries running at the same time on each GPU.
    #[arg(long, default_value_t = 1)]
    workers_per_gpu: u32,
    /// Save this many of the most divergent tries as dashboard experiments.
    #[arg(long, default_value_t = 10)]
    save_top: usize,
    /// Where the dashboard keeps checkpoints; experiments go to its `experiments/` folder.
    #[arg(long, default_value = "./checkpoints")]
    checkpoints_dir: PathBuf,
}

/// The settings of a run, fixed when it starts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct RunFile {
    pub version: u32,
    pub input: String,
    pub warmup: u32,
    pub tries: u32,
    pub seed: u64,
    pub samples: Vec<u32>,
    /// The kinds asked for; `kinds_used` leaves out those that cannot apply.
    pub kinds: Vec<TryKind>,
    pub kinds_used: Vec<TryKind>,
    pub fork_tick: u32,
    pub fork_live: u32,
    /// Hash of the fork state on the GPU.
    pub fork_hash: String,
    /// The config every world runs with.
    pub config: SimConfig,
    pub gpu: String,
    pub compute_shader_hash: String,
    pub created_unix_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct TrySample {
    pub offset: u32,
    pub live: u32,
    pub refused_total: u64,
    /// The state is bit-identical to the unchanged world's.
    pub identical: bool,
    pub difference: Difference,
}

/// One finished try, as a line of `tries.jsonl`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct TryLine {
    pub index: u32,
    pub target: Target,
    pub action: Intervention,
    pub kind: TryKind,
    pub description: String,
    /// The exact change, or `None` when it could not be made.
    pub record: Option<InterventionRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    pub samples: Vec<TrySample>,
    /// Regional density difference at the last measuring point reached; higher is more divergent.
    pub score: Option<f64>,
    /// First measuring point at which the world had become identical to the unchanged one again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absorbed_at: Option<u32>,
    /// First measuring point at which the altered world had no live cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extinct_at: Option<u32>,
    pub capacity_limited: bool,
    pub gpu: usize,
    pub seconds: f64,
}

impl TryLine {
    pub fn population_delta(&self) -> i64 {
        self.samples.last().map_or(0, |s| s.difference.population_delta)
    }
}

/// The unchanged world at every measuring point, on one GPU.
struct Control {
    /// Its food supply on every tick up to each measuring point from the one before.
    supply: Vec<Vec<SimStats>>,
    maps: Vec<EvalMap>,
    hashes: Vec<[u8; 32]>,
    refused: Vec<u64>,
}

/// What every worker shares.
struct Shared<'a> {
    run: &'a RunFile,
    origin: &'a EngineState,
    tries: &'a RandomTries,
    done: &'a HashSet<u32>,
    next: AtomicU32,
    stop: AtomicBool,
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn hex(hash: [u8; 32]) -> String {
    blake3::Hash::from_bytes(hash).to_hex().to_string()
}

pub fn run(mut args: Args) -> Result<()> {
    let mut seen = HashSet::new();
    args.gpus.retain(|g| seen.insert(*g));
    ensure!(!args.gpus.is_empty(), "choose at least one GPU");
    ensure!(
        (1..=32).contains(&args.workers_per_gpu),
        "--workers-per-gpu must be within 1..32"
    );
    let first_gpu = GpuContext::new_headless(args.gpus[0])?;
    let (mut run, origin) = if args.output.join(RUN).exists() {
        continue_run(&args, &first_gpu)?
    } else {
        start_run(&args, &first_gpu)?
    };
    if let Some(tries) = args.tries
        && tries != run.tries
    {
        ensure!(tries > run.tries, "the run already has {} tries; it can only grow", run.tries);
        run.tries = tries;
        write_json(&args.output.join(RUN), &run)?;
    }
    let tries = RandomTries::new(&origin, &run.config, run.seed, &run.kinds)?;
    ensure!(tries.kinds() == run.kinds_used, "the kinds that apply to the fork changed");

    let tries_path = args.output.join(TRIES);
    let mut lines = read_lines(&tries_path)?;
    let done: HashSet<u32> = lines.iter().map(|l| l.index).collect();
    let todo = (0..run.tries).filter(|i| !done.contains(i)).count() as u32;
    println!(
        "{}: fork at tick {} with {} cells, {} tries ({} done), measured at +{}",
        run.input,
        run.fork_tick,
        run.fork_live,
        run.tries,
        run.tries - todo,
        run.samples.iter().map(u32::to_string).collect::<Vec<_>>().join(", +"),
    );

    let mut controls = Vec::new();
    if todo > 0 {
        controls = run_tries(&args, first_gpu, &run, &origin, &tries, &done, todo, &tries_path, &mut lines)?;
    }
    lines.retain(|l| l.index < run.tries);
    lines.sort_by_key(|l| l.index);
    let saved = save_top(&args, &run, &lines)?;
    let summary = summarize(&run, &lines, &saved, &controls);
    write_json(&args.output.join(SUMMARY), &summary)?;
    print_summary(&summary);
    println!("Wrote {}", args.output.join(SUMMARY).display());
    Ok(())
}

/// Warms up the input, writes `origin.flf` and `run.json`.
fn start_run(args: &Args, gpu: &GpuContext) -> Result<(RunFile, EngineState)> {
    let input = args.input.clone().context("--input is needed to start a run")?;
    let tries = args.tries.context("--tries is needed to start a run")?;
    let samples = args.samples.clone().unwrap_or(DEFAULT_SAMPLES.to_vec());
    ensure!(
        !samples.is_empty() && samples[0] > 0 && samples.windows(2).all(|p| p[0] < p[1]),
        "samples must be strictly increasing positive offsets"
    );
    if args.output.exists() {
        ensure!(
            std::fs::read_dir(&args.output)?.next().is_none(),
            "{} exists but holds no run; choose a new or empty folder",
            args.output.display()
        );
    }
    let (engine, warmup) = warm_up(gpu, &input, args.warmup)?;
    let origin = engine.download_state();
    let config = engine.config().clone();
    let kinds = args.kinds.clone().unwrap_or(TryKind::ALL.to_vec());
    let seed = args.seed.unwrap_or(1);
    let kinds_used = RandomTries::new(&origin, &config, seed, &kinds)?.kinds().to_vec();
    let mut fork = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), config.clone())?;
    fork.upload_state(&origin)?;
    let run = RunFile {
        version: VERSION,
        input,
        warmup,
        tries,
        seed,
        samples,
        kinds,
        kinds_used,
        fork_tick: origin.tick,
        fork_live: origin.stats.live_count,
        fork_hash: hex(fork.compute_state_hash()),
        config,
        gpu: gpu.info.name.clone(),
        compute_shader_hash: engine.shader_hash(),
        created_unix_ms: now_ms(),
    };
    drop(fork);
    std::fs::create_dir_all(&args.output)?;
    let write = state_checkpoint_writer(
        Arc::new(origin.clone()),
        run.config.clone(),
        engine.shader_hash(),
        &gpu.info.name,
        &SimRenderer::embedded_shader_hash(),
    );
    let tmp = args.output.join(format!(".{ORIGIN}.tmp"));
    write(&tmp)?;
    std::fs::rename(&tmp, args.output.join(ORIGIN))?;
    write_json(&args.output.join(RUN), &run)?;
    Ok((run, origin))
}

/// Reads a run back and checks that the fork is still the same, and that no setting changed.
fn continue_run(args: &Args, gpu: &GpuContext) -> Result<(RunFile, EngineState)> {
    let run: RunFile = serde_json::from_slice(&std::fs::read(args.output.join(RUN))?)
        .context("unreadable run.json")?;
    ensure!(run.version <= VERSION, "the run needs a newer sim-server");
    let mut changed = Vec::new();
    if args.input.as_ref().is_some_and(|i| *i != run.input) {
        changed.push("--input");
    }
    if args.warmup.is_some_and(|w| w != run.warmup) {
        changed.push("--warmup");
    }
    if args.samples.as_ref().is_some_and(|s| *s != run.samples) {
        changed.push("--samples");
    }
    if args.seed.is_some_and(|s| s != run.seed) {
        changed.push("--seed");
    }
    if args.kinds.as_ref().is_some_and(|k| *k != run.kinds) {
        changed.push("--kinds");
    }
    if !changed.is_empty() {
        bail!(
            "{} differs from the run in {}; leave it out to continue, or choose a new folder",
            changed.join(", "),
            args.output.display()
        );
    }
    // The run's own config is the one tries use; the checkpoint only has to hold the same state.
    let (_, origin) = read_checkpoint_state(&args.output.join(ORIGIN))?;
    ensure!(origin.tick == run.fork_tick, "origin.flf no longer matches run.json");
    let mut fork = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), run.config.clone())?;
    fork.upload_state(&origin)?;
    ensure!(
        hex(fork.compute_state_hash()) == run.fork_hash,
        "origin.flf no longer matches run.json"
    );
    if fork.shader_hash() != run.compute_shader_hash {
        eprintln!(
            "Warning: the simulation shaders changed since the run started. New tries are not \
             comparable with earlier ones."
        );
    }
    Ok((run, origin))
}

/// The finished tries of a run. A line cut off by an interrupted run is ignored, and so is a last
/// line still being written.
pub(crate) fn read_lines(path: &Path) -> Result<Vec<TryLine>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let complete = text.rfind('\n').map_or("", |end| &text[..end]);
    let mut seen = HashSet::new();
    let mut lines = Vec::new();
    for line in complete.lines().filter(|l| !l.is_empty()) {
        match serde_json::from_str::<TryLine>(line) {
            Ok(l) if seen.insert(l.index) => lines.push(l),
            Ok(_) => {}
            Err(_) => eprintln!("Ignoring an unfinished line in {}", path.display()),
        }
    }
    Ok(lines)
}

/// The fork point of the run in `dir` and its try `index`.
pub(crate) fn find_try(dir: &Path, index: u32) -> Result<(PathBuf, TryLine)> {
    let line = read_lines(&dir.join(TRIES))?
        .into_iter()
        .find(|l| l.index == index)
        .with_context(|| format!("try #{index} has not finished"))?;
    Ok((dir.join(ORIGIN), line))
}

/// Runs the remaining tries on every GPU and appends them to `tries.jsonl` as they finish.
#[allow(clippy::too_many_arguments)]
fn run_tries(
    args: &Args,
    first_gpu: GpuContext,
    run: &RunFile,
    origin: &EngineState,
    tries: &RandomTries,
    done: &HashSet<u32>,
    todo: u32,
    path: &Path,
    lines: &mut Vec<TryLine>,
) -> Result<Vec<serde_json::Value>> {
    let shared = Shared { run, origin, tries, done, next: AtomicU32::new(0), stop: AtomicBool::new(false) };
    let mut file = std::fs::OpenOptions::new().create(true).append(true).read(true).open(path)?;
    // An interrupted run can leave half a line behind: start on a new line.
    if file.metadata()?.len() > 0 {
        use std::io::{Read, Seek, SeekFrom};
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        file.read_exact(&mut last)?;
        if last[0] != b'\n' {
            file.write_all(b"\n")?;
        }
    }
    let mut first_gpu = Some(first_gpu);
    let started = Instant::now();
    std::thread::scope(|scope| -> Result<Vec<serde_json::Value>> {
        // Controls first, one per GPU at the same time, so tries compare with their own GPU.
        let handles: Vec<_> = args
            .gpus
            .iter()
            .enumerate()
            .map(|(i, &gpu)| {
                let ctx = if i == 0 { first_gpu.take() } else { None };
                let shared = &shared;
                scope.spawn(move || -> Result<(GpuContext, Control)> {
                    let ctx = match ctx {
                        Some(ctx) => ctx,
                        None => GpuContext::new_headless(gpu)?,
                    };
                    let control = control(&ctx, shared)?;
                    Ok((ctx, control))
                })
            })
            .collect();
        let mut gpus = Vec::new();
        for (handle, &index) in handles.into_iter().zip(&args.gpus) {
            let (ctx, control) = handle.join().expect("control thread panicked")?;
            gpus.push((index, ctx, Arc::new(control)));
        }
        let reference = gpus[0].2.hashes.clone();
        let mut report = Vec::new();
        for (index, ctx, control) in &gpus {
            let matches = control.hashes == reference;
            if !matches {
                eprintln!(
                    "Warning: the unchanged world on GPU {index} ({}) differs from GPU {}. Each \
                     try is compared with the unchanged world of its own GPU.",
                    ctx.info.name, gpus[0].0
                );
            }
            if let Some(at) = control.refused.iter().position(|&r| r > 0) {
                eprintln!(
                    "Warning: the unchanged world on GPU {index} reached its {} cell slots before \
                     +{}. Refused births couple distant regions; tries are marked capacity_limited.",
                    run.config.max_cells, run.samples[at]
                );
            }
            report.push(json!({
                "gpu": index,
                "name": ctx.info.name,
                "matches_first_gpu": matches,
                "samples": run.samples.iter().enumerate().map(|(i, offset)| json!({
                    "offset": offset,
                    "live": control.maps[i].metrics.live_count,
                    "refused_total": control.refused[i],
                    "hash": hex(control.hashes[i]),
                })).collect::<Vec<_>>(),
            }));
        }
        let workers = gpus.len() as u32 * args.workers_per_gpu;
        println!(
            "Unchanged world ready in {:.1}s; running {todo} tries on {workers} worker{}",
            started.elapsed().as_secs_f64(),
            if workers == 1 { "" } else { "s" }
        );

        let (tx, rx) = mpsc::channel::<Result<TryLine>>();
        let mut contexts = Vec::new();
        for (index, ctx, control) in gpus {
            contexts.push((index, ctx, control.clone()));
            for _ in 1..args.workers_per_gpu {
                contexts.push((index, GpuContext::new_headless(index)?, control.clone()));
            }
        }
        for (index, ctx, control) in contexts {
            let tx = tx.clone();
            let shared = &shared;
            scope.spawn(move || {
                if let Err(e) = worker(index, &ctx, &control, shared, &tx) {
                    shared.stop.store(true, Ordering::Relaxed);
                    let _ = tx.send(Err(e));
                }
            });
        }
        drop(tx);
        let tries_start = Instant::now();
        let mut finished = 0u32;
        let mut first_error = None;
        for line in rx {
            let line = match line {
                Ok(line) => line,
                Err(e) => {
                    first_error.get_or_insert(e);
                    continue;
                }
            };
            serde_json::to_writer(&mut file, &line)?;
            file.write_all(b"\n")?;
            file.flush()?;
            finished += 1;
            let rate = f64::from(finished) / tries_start.elapsed().as_secs_f64().max(1e-9);
            let eta = f64::from(todo - finished) / rate;
            let outcome = match (&line.skipped, line.extinct_at, line.absorbed_at, line.score) {
                (Some(why), ..) => format!("skipped: {why}"),
                (_, Some(at), ..) => format!("died out by +{at}"),
                (_, _, Some(at), _) => format!("absorbed by +{at}"),
                (.., Some(score)) => format!("score {score:.4}, population {:+}", line.population_delta()),
                _ => String::new(),
            };
            println!(
                "[{finished:>w$}/{todo}] #{:<5} {:52} {outcome}  ({:.1} tries/min, {} left)",
                line.index,
                line.description,
                rate * 60.0,
                duration(eta),
                w = todo.to_string().len(),
            );
            lines.push(line);
        }
        match first_error {
            Some(e) => Err(e),
            None => Ok(report),
        }
    })
}

fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

/// Runs the unchanged world to every measuring point, recording its food supply, and a copy that
/// follows that supply as the tries do, checking that they stay identical. Keeps the maps.
fn control(gpu: &GpuContext, shared: &Shared) -> Result<Control> {
    let new = || -> Result<SimEngine> {
        let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), shared.run.config.clone())?;
        engine.upload_state(shared.origin)?;
        Ok(engine)
    };
    let (mut a, mut b) = (new()?, new()?);
    let mut extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
    let hash = hex(a.compute_state_hash());
    ensure!(
        hash == shared.run.fork_hash,
        "GPU {} does not reproduce the fork state",
        gpu.info.name
    );
    let mut control = Control { supply: Vec::new(), maps: Vec::new(), hashes: Vec::new(), refused: Vec::new() };
    let (mut previous, mut refused) = (0, 0);
    for &offset in &shared.run.samples {
        let (left, supply) = a.step_recording_stats(offset - previous);
        let right = b.step_supplied_counting_refusals(&supply);
        let hash = a.compute_state_hash();
        ensure!(
            left == right && hash == b.compute_state_hash(),
            "the unchanged world does not replay exactly on GPU {} at +{offset}",
            gpu.info.name
        );
        refused += left;
        let map = extractor.extract(&a)?;
        ensure!(map.metrics.non_finite_count == 0, "non-finite unchanged world at +{offset}");
        control.supply.push(supply);
        control.maps.push(map);
        control.hashes.push(hash);
        control.refused.push(refused);
        previous = offset;
    }
    Ok(control)
}

fn worker(
    gpu_index: usize,
    gpu: &GpuContext,
    control: &Control,
    shared: &Shared,
    tx: &mpsc::Sender<Result<TryLine>>,
) -> Result<()> {
    let run = shared.run;
    let mut engine = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), run.config.clone())?;
    let mut extractor = EvalMapExtractor::new(gpu.device.clone(), gpu.queue.clone())?;
    while !shared.stop.load(Ordering::Relaxed) {
        let index = shared.next.fetch_add(1, Ordering::Relaxed);
        if index >= run.tries {
            break;
        }
        if shared.done.contains(&index) {
            continue;
        }
        let line = one_try(index, gpu_index, &mut engine, &mut extractor, control, shared)?;
        if tx.send(Ok(line)).is_err() {
            break;
        }
    }
    Ok(())
}

fn one_try(
    index: u32,
    gpu: usize,
    engine: &mut SimEngine,
    extractor: &mut EvalMapExtractor,
    control: &Control,
    shared: &Shared,
) -> Result<TryLine> {
    let start = Instant::now();
    let run = shared.run;
    let (target, action) = shared.tries.get(shared.origin, &run.config, index)?;
    let mut line = TryLine {
        index,
        target,
        action,
        kind: TryKind::of(&action),
        description: String::new(),
        record: None,
        skipped: None,
        samples: Vec::new(),
        score: None,
        absorbed_at: None,
        extinct_at: None,
        capacity_limited: false,
        gpu,
        seconds: 0.0,
    };
    let record = match resolve(shared.origin, &run.config, &target, action) {
        Ok(record) => record,
        Err(e) => {
            line.description = format!("{} (not possible)", line.kind.name());
            line.skipped = Some(e.to_string());
            line.seconds = start.elapsed().as_secs_f64();
            return Ok(line);
        }
    };
    line.description = record.describe();
    line.record = Some(record);
    engine.upload_state(&altered_state(shared.origin, &record)?)?;
    let mut refused = 0;
    for (i, &offset) in run.samples.iter().enumerate() {
        refused += engine.step_supplied_counting_refusals(&control.supply[i]);
        let identical = engine.compute_state_hash() == control.hashes[i];
        let map = extractor.extract(engine)?;
        ensure!(map.metrics.non_finite_count == 0, "non-finite world in try {index} at +{offset}");
        let diff = difference(&control.maps[i], &map, record.position);
        line.score = Some(diff.regional_density_l1);
        line.samples.push(TrySample {
            offset,
            live: map.metrics.live_count,
            refused_total: refused,
            identical,
            difference: diff,
        });
        line.capacity_limited = refused > 0 || control.refused[i] > 0;
        // Identical worlds stay identical (they get the same food), and an empty one stays empty.
        if identical {
            line.absorbed_at = Some(offset);
            break;
        }
        if map.metrics.live_count == 0 {
            line.extinct_at = Some(offset);
            break;
        }
    }
    line.seconds = start.elapsed().as_secs_f64();
    Ok(line)
}

/// Most divergent first: by score, then by the population difference, then by index.
pub(crate) fn ranked(lines: &[TryLine]) -> Vec<&TryLine> {
    let mut ranked: Vec<_> = lines.iter().filter(|l| l.score.is_some()).collect();
    ranked.sort_by(|a, b| {
        b.score
            .unwrap_or(0.0)
            .total_cmp(&a.score.unwrap_or(0.0))
            .then(b.population_delta().abs().cmp(&a.population_delta().abs()))
            .then(a.index.cmp(&b.index))
    });
    ranked
}

/// Saves the most divergent tries as dashboard experiments; returns try index → experiment id.
fn save_top(args: &Args, run: &RunFile, lines: &[TryLine]) -> Result<BTreeMap<u32, String>> {
    let mut saved = BTreeMap::new();
    if args.save_top == 0 {
        return Ok(saved);
    }
    let origin = args.output.join(ORIGIN);
    let folder = args
        .output
        .file_name()
        .map(|n| sanitize_name(&n.to_string_lossy()))
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "tries".into());
    let mut written = 0;
    for line in ranked(lines).into_iter().filter(|l| l.absorbed_at.is_none()).take(args.save_top) {
        let Some(record) = line.record else { continue };
        let id = format!("{folder}_try{:05}", line.index);
        if fork::open(&args.checkpoints_dir, &id).is_ok() {
            saved.insert(line.index, id);
            continue;
        }
        let [cx, cy] = record.focus();
        let file = ExperimentFile {
            version: 0,
            preset_name: run.config.preset_name.clone(),
            seed: run.config.seed,
            fork_tick: run.fork_tick,
            description: line.description.clone(),
            record,
            config: run.config.clone(),
            elapsed: line.samples.last().map_or(0, |s| s.offset),
            camera: CameraState { cx, cy, zoom: 1.0 },
            render_style: RenderConfig::default(),
            view: ForkView::Both,
            gpu: run.gpu.clone(),
            compute_shader_hash: run.compute_shader_hash.clone(),
            render_shader_hash: SimRenderer::embedded_shader_hash(),
            saved_unix_ms: 0,
        };
        // Every saved try shares the fork point: link it instead of copying where possible.
        let id = fork::save(&args.checkpoints_dir, Some(&id), file, |path| {
            std::fs::hard_link(&origin, path)
                .or_else(|_| std::fs::copy(&origin, path).map(|_| ()))
                .with_context(|| format!("copying {} to {}", origin.display(), path.display()))
        })?;
        saved.insert(line.index, id);
        written += 1;
    }
    if written > 0 {
        println!(
            "Saved {written} tries as experiments in {}",
            args.checkpoints_dir.join("experiments").display()
        );
    }
    Ok(saved)
}

/// The size of a change, in buckets that grow tenfold or so, for comparing kinds.
fn size_bucket(action: &Intervention) -> &'static str {
    match *action {
        Intervention::Nudge { dx, dy } => match dx.hypot(dy) * 100.0 {
            d if d < 1.0 => "0.1–1%",
            d if d < 10.0 => "1–10%",
            _ => "10–100%",
        },
        Intervention::Move { .. } => "1–20 diameters",
        Intervention::Rotate { degrees } => match degrees.abs() {
            d if d < 1.0 => "0.1–1°",
            d if d < 10.0 => "1–10°",
            _ => "10–30°",
        },
        Intervention::MutateWeight { delta, .. } | Intervention::MutateAdhesion { delta, .. } => {
            match delta.unsigned_abs() {
                1..=2 => "±1–2",
                3..=4 => "±3–4",
                _ => "±5–8",
            }
        }
        Intervention::Kill | Intervention::Clone { .. } => "",
    }
}

pub(crate) fn stats(lines: &[&TryLine]) -> serde_json::Value {
    let mut scores: Vec<f64> = lines.iter().filter_map(|l| l.score).collect();
    scores.sort_by(f64::total_cmp);
    let mean = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
    let median = match scores.len() {
        0 => 0.0,
        n if n % 2 == 1 => scores[n / 2],
        n => (scores[n / 2 - 1] + scores[n / 2]) / 2.0,
    };
    json!({
        "count": lines.len(),
        "measured": scores.len(),
        "mean_score": mean,
        "median_score": median,
        "max_score": scores.last().copied().unwrap_or(0.0),
        "absorbed": lines.iter().filter(|l| l.absorbed_at.is_some()).count(),
        "extinct": lines.iter().filter(|l| l.extinct_at.is_some()).count(),
        "skipped": lines.iter().filter(|l| l.skipped.is_some()).count(),
    })
}

fn summarize(
    run: &RunFile,
    lines: &[TryLine],
    saved: &BTreeMap<u32, String>,
    controls: &[serde_json::Value],
) -> serde_json::Value {
    let entry = |l: &TryLine| {
        json!({
            "index": l.index,
            "description": l.description,
            "score": l.score,
            "population_delta": l.population_delta(),
            "absorbed_at": l.absorbed_at,
            "extinct_at": l.extinct_at,
            "capacity_limited": l.capacity_limited,
            "saved_as": saved.get(&l.index),
        })
    };
    let ranked = ranked(lines);
    let by_kind: Vec<_> = TryKind::ALL
        .iter()
        .filter_map(|&kind| {
            let of: Vec<_> = lines.iter().filter(|l| l.kind == kind).collect();
            (!of.is_empty()).then(|| {
                let mut s = stats(&of);
                s["kind"] = json!(kind);
                s
            })
        })
        .collect();
    let mut by_size: BTreeMap<(TryKind, &str), Vec<&TryLine>> = BTreeMap::new();
    for l in lines.iter().filter(|l| !size_bucket(&l.action).is_empty()) {
        by_size.entry((l.kind, size_bucket(&l.action))).or_default().push(l);
    }
    let by_size: Vec<_> = by_size
        .into_iter()
        .map(|((kind, size), of)| {
            let mut s = stats(&of);
            s["kind"] = json!(kind);
            s["size"] = json!(size);
            s
        })
        .collect();
    let all: Vec<_> = lines.iter().collect();
    json!({
        "input": run.input,
        "fork_tick": run.fork_tick,
        "fork_live": run.fork_live,
        "seed": run.seed,
        "samples": run.samples,
        "kinds": run.kinds_used,
        "tries": run.tries,
        "finished": lines.len(),
        "score": "regional_density_l1 at the last measuring point reached",
        "overall": stats(&all),
        "by_kind": by_kind,
        "by_size": by_size,
        "most_divergent": ranked.iter().take(20).map(|l| entry(l)).collect::<Vec<_>>(),
        "least_divergent": ranked.iter().rev().take(20).map(|l| entry(l)).collect::<Vec<_>>(),
        "controls": controls,
    })
}

fn print_summary(summary: &serde_json::Value) {
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(0.0);
    let n = |v: &serde_json::Value| v.as_u64().unwrap_or(0);
    println!();
    println!("{:<9} {:>6} {:>8} {:>8} {:>8} {:>9} {:>8}", "kind", "tries", "mean", "median", "max", "absorbed", "extinct");
    for k in summary["by_kind"].as_array().into_iter().flatten() {
        println!(
            "{:<9} {:>6} {:>8.4} {:>8.4} {:>8.4} {:>9} {:>8}",
            k["kind"].as_str().unwrap_or(""),
            n(&k["count"]),
            f(&k["mean_score"]),
            f(&k["median_score"]),
            f(&k["max_score"]),
            n(&k["absorbed"]),
            n(&k["extinct"]),
        );
    }
    println!();
    println!("Most divergent:");
    for t in summary["most_divergent"].as_array().into_iter().flatten().take(10) {
        println!(
            "  #{:<5} {:8.4}  {:+6}  {}{}",
            n(&t["index"]),
            f(&t["score"]),
            t["population_delta"].as_i64().unwrap_or(0),
            t["description"].as_str().unwrap_or(""),
            t["saved_as"].as_str().map(|id| format!("  → {id}")).unwrap_or_default(),
        );
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sim_core::experiment::Experiment;
    use sim_core::load_checkpoint;

    fn args(dir: &Path, name: &str, input: Option<&Path>, tries: u32, workers: u32) -> Args {
        Args {
            output: dir.join(name),
            input: input.map(|p| p.display().to_string()),
            warmup: input.map(|_| 40),
            tries: Some(tries),
            samples: input.map(|_| vec![20, 60]),
            seed: None,
            kinds: None,
            gpus: vec![0],
            workers_per_gpu: workers,
            save_top: 2,
            checkpoints_dir: dir.join("checkpoints"),
        }
    }

    /// Lines without what depends on the machine, in try order.
    fn results(dir: &Path, name: &str) -> Vec<serde_json::Value> {
        let mut lines = read_lines(&dir.join(name).join(TRIES)).unwrap();
        lines.sort_by_key(|l| l.index);
        lines
            .into_iter()
            .map(|l| {
                let mut v = serde_json::to_value(l).unwrap();
                v.as_object_mut().unwrap().retain(|k, _| k != "seconds" && k != "gpu");
                v
            })
            .collect()
    }

    #[test]
    fn tries_do_not_depend_on_workers_and_continue_and_reopen_exactly() {
        if GpuContext::new_headless(0).is_err() {
            eprintln!("no GPU, skipping");
            return;
        }
        let dir = std::env::temp_dir().join(format!("flutterfly-tries-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = SimConfig {
            grid_size: 136,
            max_cells: 4096,
            initial_pop: 1500,
            target_pop: 2000,
            adhesion: true,
            ..SimConfig::search_default()
        };
        let input = dir.join("small.json");
        std::fs::write(&input, serde_json::to_vec(&cfg).unwrap()).unwrap();

        run(args(&dir, "one", Some(&input), 8, 1)).unwrap();
        // Three workers, interrupted after five tries and continued without repeating settings.
        run(args(&dir, "three", Some(&input), 5, 3)).unwrap();
        run(args(&dir, "three", None, 8, 3)).unwrap();
        let one = results(&dir, "one");
        assert_eq!(one.len(), 8);
        assert_eq!(one, results(&dir, "three"));

        let mut changed = args(&dir, "one", None, 8, 1);
        changed.seed = Some(2);
        assert!(run(changed).is_err(), "a continued run keeps its seed");
        assert!(run(args(&dir, "one", None, 4, 1)).is_err(), "a run cannot shrink");

        // The saved tries open in the dashboard as the same change: it loads the fork point and
        // forks it again.
        let summary: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("one").join(SUMMARY)).unwrap()).unwrap();
        let saved: Vec<_> = summary["most_divergent"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["saved_as"].as_str())
            .collect();
        assert_eq!(saved.len(), 2);
        let gpu = GpuContext::new_headless(0).unwrap();
        for id in saved {
            let (origin, file) = fork::open(&dir.join("checkpoints"), id).unwrap();
            let mut main = SimEngine::new(gpu.device.clone(), gpu.queue.clone(), cfg.clone()).unwrap();
            load_checkpoint(&mut main, &origin).unwrap();
            let state = Arc::new(main.download_state());
            let r = file.record;
            let target = Target { tick: r.tick, slot: r.slot, cell_id: r.cell_id };
            let exp = Experiment::create(&mut main, state, &target, r.action).unwrap();
            assert_eq!(exp.record, r);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
