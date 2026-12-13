//! Random-tries runs started from the dashboard.
//!
//! A run forks a GPU's live world as it is now: the server writes a snapshot and starts its own
//! binary as `random-tries` on it, in the background. Runs live in `<checkpoints>/tries/<id>/`
//! (see [`crate::tries`] for the files). One run goes at a time; it can pause the live world on
//! its GPU while it runs, be stopped, and be continued with more tries later.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sim_core::butterfly::TryKind;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::oneshot;
use tracing::{info, warn};

use crate::protocol::{ClientMessage, sanitize_name};
use crate::tries::{self, RunFile, TryLine};
use crate::worker::{GpuWorkerHandle, WorkerCommand};

const DIR: &str = "tries";
const LOG_LINES: usize = 40;

/// The folder of run `id`, or an error if `id` is not a plain run name.
pub fn run_dir(checkpoints: &Path, id: &str) -> Result<PathBuf> {
    ensure!(
        !id.is_empty() && !id.starts_with('.') && sanitize_name(id) == id,
        "'{id}' is not a run name"
    );
    Ok(checkpoints.join(DIR).join(id))
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn yes() -> bool {
    true
}

/// `POST /api/tries`: a new run on a GPU's live world.
#[derive(Clone, Debug, Deserialize)]
pub struct TriesRequest {
    /// The GPU whose live world is forked.
    pub gpu_id: usize,
    /// The GPUs the tries run on (default: `gpu_id`). Every GPU should be the same model: tries
    /// are compared with the unchanged world of the GPU they ran on.
    #[serde(default)]
    pub gpus: Option<Vec<usize>>,
    pub tries: u32,
    /// Measuring points, ticks after the fork.
    pub samples: Vec<u32>,
    #[serde(default)]
    pub kinds: Option<Vec<TryKind>>,
    #[serde(default = "one")]
    pub workers_per_gpu: u32,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "yes")]
    pub pause_live: bool,
    #[serde(default)]
    pub name: Option<String>,
}

fn one() -> u32 {
    1
}

/// `POST /api/tries/{id}/continue`: more tries for a run.
#[derive(Clone, Debug, Deserialize)]
pub struct ContinueRequest {
    pub gpu_id: usize,
    #[serde(default)]
    pub gpus: Option<Vec<usize>>,
    pub tries: u32,
    #[serde(default = "one")]
    pub workers_per_gpu: u32,
    #[serde(default = "yes")]
    pub pause_live: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    /// Snapshotting the world and measuring the unchanged world.
    Starting,
    Running,
    Stopping,
    Stopped,
    Done,
    Failed,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunEntry {
    pub id: String,
    pub preset_name: Option<String>,
    pub fork_tick: Option<u32>,
    pub fork_live: Option<u32>,
    pub tries: u32,
    pub done: usize,
    pub samples: Vec<u32>,
    pub kinds: Vec<TryKind>,
    pub created_unix_ms: u64,
    pub state: RunState,
    /// Why a run failed, or what it is doing.
    pub message: Option<String>,
    pub tries_per_min: Option<f64>,
    pub eta_s: Option<f64>,
    /// The GPUs the running run uses.
    pub gpus: Vec<usize>,
    /// What the running run warned about, e.g. GPUs that do not compute alike.
    pub warnings: Vec<String>,
}

/// One try for the ranking, without the per-sample detail.
#[derive(Clone, Debug, Serialize)]
pub struct TryResult {
    pub index: u32,
    pub kind: TryKind,
    pub description: String,
    pub score: Option<f64>,
    pub population_delta: i64,
    pub absorbed_at: Option<u32>,
    pub extinct_at: Option<u32>,
    pub capacity_limited: bool,
    pub skipped: Option<String>,
}

impl From<&TryLine> for TryResult {
    fn from(l: &TryLine) -> Self {
        Self {
            index: l.index,
            kind: l.kind,
            description: l.description.clone(),
            score: l.score,
            population_delta: l.population_delta(),
            absorbed_at: l.absorbed_at,
            extinct_at: l.extinct_at,
            capacity_limited: l.capacity_limited,
            skipped: l.skipped.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RunDetail {
    pub run: RunEntry,
    /// Most divergent first; tries that could not be made last.
    pub results: Vec<TryResult>,
    pub by_kind: Vec<Value>,
}

/// A GPU of this machine that runs can use.
#[derive(Clone, Debug, Serialize)]
pub struct GpuChoice {
    pub index: usize,
    pub name: String,
    /// It runs a live world, which a run can pause.
    pub live: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunList {
    pub runs: Vec<RunEntry>,
    pub gpus: Vec<GpuChoice>,
}

/// The run started from here that is running, or the last one that ran.
struct Job {
    id: String,
    pid: u32,
    gpus: Vec<usize>,
    tries: u32,
    started_unix_ms: u64,
    done_at_start: usize,
    /// `Some` once the process ended, with its exit code if it had one.
    exit: Option<Option<i32>>,
    stopping: bool,
    /// The live worlds this run paused and resumes when it ends.
    paused_gpus: Vec<usize>,
    log: VecDeque<String>,
    /// Warnings stay when progress lines push them out of `log`.
    warnings: Vec<String>,
}

impl Job {
    fn running(&self) -> bool {
        self.exit.is_none()
    }

    /// The last error the run printed.
    fn error(&self) -> Option<String> {
        self.log
            .iter()
            .rev()
            .find(|l| l.starts_with("Error"))
            .or(self.log.back())
            .cloned()
    }
}

pub struct TriesManager {
    checkpoints: PathBuf,
    workers: HashMap<usize, Arc<GpuWorkerHandle>>,
    /// Every GPU of the machine, live world or not: a run opens its GPUs itself.
    adapters: Vec<(usize, String)>,
    job: Mutex<Option<Job>>,
}

impl TriesManager {
    pub fn new(
        checkpoints: PathBuf,
        workers: HashMap<usize, Arc<GpuWorkerHandle>>,
        adapters: Vec<(usize, String)>,
    ) -> Self {
        Self { checkpoints, workers, adapters, job: Mutex::default() }
    }

    fn root(&self) -> PathBuf {
        self.checkpoints.join(DIR)
    }

    fn validate(tries: u32, workers: u32) -> Result<()> {
        ensure!((1..=100_000).contains(&tries), "tries must be within 1..100000");
        ensure!((1..=16).contains(&workers), "workers per GPU must be within 1..16");
        Ok(())
    }

    fn worker(&self, gpu: usize) -> Result<&Arc<GpuWorkerHandle>> {
        self.workers.get(&gpu).with_context(|| format!("GPU {gpu} has no live world"))
    }

    /// The GPUs to run on, sorted and without repeats; each must be a GPU of this machine.
    fn gpus(&self, gpus: Option<&[usize]>, source: usize) -> Result<Vec<usize>> {
        let mut gpus = gpus.map_or_else(|| vec![source], <[usize]>::to_vec);
        gpus.sort_unstable();
        gpus.dedup();
        ensure!(!gpus.is_empty(), "choose at least one GPU");
        for &gpu in &gpus {
            ensure!(self.adapters.iter().any(|(i, _)| *i == gpu), "there is no GPU {gpu}");
        }
        Ok(gpus)
    }

    fn ensure_idle(&self) -> Result<()> {
        let job = self.job.lock().unwrap();
        ensure!(
            !job.as_ref().is_some_and(Job::running),
            "random tries are already running; stop them first"
        );
        Ok(())
    }

    /// Snapshots the live world of the request's GPU and starts a run on it.
    pub async fn start(self: &Arc<Self>, request: TriesRequest) -> Result<String> {
        Self::validate(request.tries, request.workers_per_gpu)?;
        let s = &request.samples;
        ensure!(
            !s.is_empty() && s[0] > 0 && s.windows(2).all(|p| p[0] < p[1]) && s[s.len() - 1] <= 1_000_000,
            "measuring points must increase, from 1 to 1000000 ticks"
        );
        ensure!(!request.kinds.as_ref().is_some_and(Vec::is_empty), "choose at least one kind of change");
        self.ensure_idle()?;
        let worker = self.worker(request.gpu_id)?;
        let gpus = self.gpus(request.gpus.as_deref(), request.gpu_id)?;

        let (reply_tx, reply_rx) = oneshot::channel();
        worker
            .cmd_tx
            .send(WorkerCommand::Snapshot { reply_tx })
            .map_err(|_| anyhow::anyhow!("the GPU worker has stopped"))?;
        let writer = reply_rx.await.context("the GPU worker did not answer")?;
        let root = self.root();
        std::fs::create_dir_all(&root)?;
        let input = root.join(format!(".input-{}.flf", now_ms()));
        let path = input.clone();
        let meta = tokio::task::spawn_blocking(move || writer(&path)).await??;

        let base = request
            .name
            .as_deref()
            .map(sanitize_name)
            .filter(|n| !n.is_empty() && !n.starts_with('.'))
            .unwrap_or_else(|| sanitize_name(&format!("{}_t{}", meta.preset_name, meta.tick)));
        let id = (1..)
            .map(|n| if n == 1 { base.clone() } else { format!("{base}_{n}") })
            .find(|id| !root.join(id).exists())
            .expect("some number is free");

        let mut args = vec![
            "--input".into(),
            input.to_string_lossy().into_owned(),
            "--samples".into(),
            join(&request.samples),
        ];
        if let Some(kinds) = &request.kinds {
            args.extend(["--kinds".into(), kinds.iter().map(|k| k.name()).collect::<Vec<_>>().join(",")]);
        }
        if let Some(seed) = request.seed {
            args.extend(["--seed".into(), seed.to_string()]);
        }
        let started = self.spawn(
            &id,
            gpus,
            request.tries,
            request.workers_per_gpu,
            request.pause_live,
            args,
            Some(input.clone()),
        );
        if started.is_err() {
            let _ = std::fs::remove_file(&input);
        }
        started.map(|()| id)
    }

    /// Adds tries to a run that is not running.
    pub fn continue_run(self: &Arc<Self>, id: &str, request: ContinueRequest) -> Result<()> {
        Self::validate(request.tries, request.workers_per_gpu)?;
        self.ensure_idle()?;
        let gpus = self.gpus(request.gpus.as_deref(), request.gpu_id)?;
        let dir = run_dir(&self.checkpoints, id)?;
        let run = read_run(&dir).with_context(|| format!("no run '{id}'"))?;
        ensure!(request.tries >= run.tries, "the run already has {} tries", run.tries);
        self.spawn(id, gpus, request.tries, request.workers_per_gpu, request.pause_live, Vec::new(), None)
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        self: &Arc<Self>,
        id: &str,
        gpus: Vec<usize>,
        tries: u32,
        workers: u32,
        pause_live: bool,
        mut args: Vec<String>,
        input: Option<PathBuf>,
    ) -> Result<()> {
        let mut job = self.job.lock().unwrap();
        ensure!(!job.as_ref().is_some_and(Job::running), "random tries are already running");
        let dir = run_dir(&self.checkpoints, id)?;
        args.extend([
            "--output".into(),
            dir.to_string_lossy().into_owned(),
            "--tries".into(),
            tries.to_string(),
            "--gpus".into(),
            gpus.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
            "--workers-per-gpu".into(),
            workers.to_string(),
            "--save-top".into(),
            "0".into(),
            "--checkpoints-dir".into(),
            self.checkpoints.to_string_lossy().into_owned(),
        ]);
        let mut command = tokio::process::Command::new(std::env::current_exe()?);
        command
            .arg("random-tries")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("RUST_LOG", "warn");
        // Its own group, so the terminal's Ctrl-C does not reach it behind the server's back.
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command.spawn().context("could not start random-tries")?;
        let pid = child.id().context("random-tries ended at once")?;

        let paused_gpus: Vec<usize> = gpus
            .iter()
            .copied()
            .filter(|g| pause_live && self.workers.get(g).is_some_and(|w| !w.summary().paused))
            .collect();
        for &gpu in &paused_gpus {
            self.set_paused(gpu, true);
        }
        info!(pid, ?args, "Started random tries from the dashboard");
        let done_at_start = count_done(&dir, tries);
        *job = Some(Job {
            id: id.to_owned(),
            pid,
            gpus,
            tries,
            started_unix_ms: now_ms(),
            done_at_start,
            exit: None,
            stopping: false,
            paused_gpus,
            log: VecDeque::new(),
            warnings: Vec::new(),
        });
        drop(job);

        if let Some(out) = child.stdout.take() {
            tokio::spawn(self.clone().collect(out, pid));
        }
        if let Some(err) = child.stderr.take() {
            tokio::spawn(self.clone().collect(err, pid));
        }
        let manager = self.clone();
        tokio::spawn(async move {
            let status = child.wait().await;
            let code = status.ok().and_then(|s| s.code());
            if let Some(input) = input {
                // The run keeps its own copy of the fork point.
                let _ = std::fs::remove_file(input);
            }
            let paused = {
                let mut job = manager.job.lock().unwrap();
                match job.as_mut() {
                    Some(j) if j.pid == pid => {
                        j.exit = Some(code);
                        std::mem::take(&mut j.paused_gpus)
                    }
                    _ => Vec::new(),
                }
            };
            for gpu in paused {
                manager.set_paused(gpu, false);
            }
            info!(pid, ?code, "Random tries ended");
        });
        Ok(())
    }

    fn set_paused(&self, gpu: usize, paused: bool) {
        if let Some(worker) = self.workers.get(&gpu) {
            let msg = ClientMessage::SimControl {
                paused: Some(paused),
                target_steps_per_sec: None,
                step_once: None,
            };
            let _ = worker.cmd_tx.send(WorkerCommand::Client { msg, reply_tx: None });
        }
    }

    async fn collect(self: Arc<Self>, stream: impl AsyncRead + Unpin, pid: u32) {
        let mut lines = BufReader::new(stream).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let line = line.trim_end().to_owned();
            if line.is_empty() {
                continue;
            }
            let mut job = self.job.lock().unwrap();
            if let Some(j) = job.as_mut().filter(|j| j.pid == pid) {
                if line.starts_with("Warning") && !j.warnings.contains(&line) {
                    j.warnings.push(line.clone());
                }
                if j.log.len() >= LOG_LINES {
                    j.log.pop_front();
                }
                j.log.push_back(line);
            }
        }
    }

    /// Stops the running run. Finished tries stay; it can be continued later.
    pub fn stop(&self, id: &str) -> Result<()> {
        let mut job = self.job.lock().unwrap();
        let Some(j) = job.as_mut().filter(|j| j.running() && j.id == id) else {
            bail!("'{id}' is not running");
        };
        j.stopping = true;
        #[cfg(unix)]
        {
            let done = std::process::Command::new("kill")
                .args(["-TERM", "--", &format!("-{}", j.pid)])
                .status()
                .context("could not run kill")?;
            ensure!(done.success(), "random-tries could not be stopped");
            Ok(())
        }
        #[cfg(not(unix))]
        bail!("stopping random tries needs Linux or macOS")
    }

    /// Stops whatever runs, for shutdown.
    pub fn stop_any(&self) {
        let id = self.job.lock().unwrap().as_ref().filter(|j| j.running()).map(|j| j.id.clone());
        if let Some(id) = id
            && let Err(e) = self.stop(&id)
        {
            warn!("Stopping random tries failed: {e:#}");
        }
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let dir = run_dir(&self.checkpoints, id)?;
        let mut job = self.job.lock().unwrap();
        ensure!(
            !job.as_ref().is_some_and(|j| j.running() && j.id == id),
            "'{id}' is running; stop it first"
        );
        let ours = job.as_ref().is_some_and(|j| j.id == id);
        ensure!(ours || dir.join(tries::RUN).is_file(), "no run '{id}'");
        if ours {
            *job = None;
        }
        if dir.exists() {
            std::fs::remove_dir_all(&dir).with_context(|| format!("deleting {}", dir.display()))?;
        }
        Ok(())
    }

    pub fn list(&self) -> RunList {
        let job = self.job.lock().unwrap();
        let mut runs: Vec<RunEntry> = std::fs::read_dir(self.root())
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let id = e.file_name().into_string().ok()?;
                let dir = run_dir(&self.checkpoints, &id).ok()?;
                let run = read_run(&dir).ok();
                let ours = job.as_ref().filter(|j| j.id == id);
                if run.is_none() {
                    return None;
                }
                let done = count_done(&dir, run.as_ref().map_or(u32::MAX, |r| r.tries));
                Some(entry(id, run.as_ref(), done, ours))
            })
            .collect();
        // A run that is starting, or failed before writing anything, is still worth showing.
        if let Some(j) = job.as_ref()
            && (j.running() || (!j.stopping && j.exit.is_some_and(|c| c != Some(0))))
            && !runs.iter().any(|r| r.id == j.id)
        {
            runs.push(entry(j.id.clone(), None, 0, Some(j)));
        }
        runs.sort_by(|a, b| b.created_unix_ms.cmp(&a.created_unix_ms));
        let gpus = self
            .adapters
            .iter()
            .map(|(index, name)| GpuChoice {
                index: *index,
                name: name.clone(),
                live: self.workers.contains_key(index),
            })
            .collect();
        RunList { runs, gpus }
    }

    pub fn detail(&self, id: &str) -> Result<RunDetail> {
        let dir = run_dir(&self.checkpoints, id)?;
        let run = read_run(&dir).with_context(|| format!("no results for '{id}' yet"))?;
        let mut lines = tries::read_lines(&dir.join(tries::TRIES))?;
        lines.retain(|l| l.index < run.tries);
        let job = self.job.lock().unwrap();
        let entry = entry(id.to_owned(), Some(&run), lines.len(), job.as_ref().filter(|j| j.id == id));
        drop(job);
        let ranked = tries::ranked(&lines);
        let mut results: Vec<TryResult> = ranked.iter().map(|l| TryResult::from(*l)).collect();
        results.extend(lines.iter().filter(|l| l.score.is_none()).map(TryResult::from));
        let by_kind = TryKind::ALL
            .iter()
            .filter_map(|&kind| {
                let of: Vec<_> = lines.iter().filter(|l| l.kind == kind).collect();
                (!of.is_empty()).then(|| {
                    let mut s = tries::stats(&of);
                    s["kind"] = serde_json::json!(kind);
                    s
                })
            })
            .collect();
        Ok(RunDetail { run: entry, results, by_kind })
    }
}

fn join(values: &[u32]) -> String {
    values.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn read_run(dir: &Path) -> Result<RunFile> {
    Ok(serde_json::from_slice(&std::fs::read(dir.join(tries::RUN))?)?)
}

/// Finished tries, counted by line: cheap enough to poll.
fn count_done(dir: &Path, tries: u32) -> usize {
    std::fs::read(dir.join(tries::TRIES))
        .map(|b| b.iter().filter(|&&c| c == b'\n').count())
        .unwrap_or(0)
        .min(tries as usize)
}

fn entry(id: String, run: Option<&RunFile>, done: usize, job: Option<&Job>) -> RunEntry {
    let tries = job.map_or(run.map_or(0, |r| r.tries), |j| j.tries);
    let running = job.is_some_and(Job::running);
    let state = match job {
        Some(j) if j.running() && j.stopping => RunState::Stopping,
        Some(j) if j.running() && run.is_none() => RunState::Starting,
        Some(j) if j.running() && done == j.done_at_start => RunState::Starting,
        Some(j) if j.running() => RunState::Running,
        Some(j) if !j.stopping && j.exit.is_some_and(|c| c != Some(0)) => RunState::Failed,
        _ if done >= tries as usize && tries > 0 => RunState::Done,
        _ => RunState::Stopped,
    };
    let (mut rate, mut eta) = (None, None);
    if let Some(j) = job.filter(|_| running) {
        let new = done.saturating_sub(j.done_at_start);
        let minutes = (now_ms().saturating_sub(j.started_unix_ms)) as f64 / 60_000.0;
        if new > 0 && minutes > 0.0 {
            let per_min = new as f64 / minutes;
            rate = Some(per_min);
            eta = Some(tries.saturating_sub(done as u32) as f64 / per_min * 60.0);
        }
    }
    let message = match state {
        RunState::Failed => job.and_then(Job::error),
        RunState::Starting => Some("Measuring the unchanged world…".to_owned()),
        _ => None,
    };
    RunEntry {
        id,
        preset_name: run.map(|r| r.config.preset_name.clone()),
        fork_tick: run.map(|r| r.fork_tick),
        fork_live: run.map(|r| r.fork_live),
        tries,
        done,
        samples: run.map(|r| r.samples.clone()).unwrap_or_default(),
        kinds: run.map(|r| r.kinds_used.clone()).unwrap_or_default(),
        created_unix_ms: run.map_or(job.map_or(0, |j| j.started_unix_ms), |r| r.created_unix_ms),
        state,
        message,
        tries_per_min: rate,
        eta_s: eta,
        gpus: job.filter(|_| running).map_or_else(Vec::new, |j| j.gpus.clone()),
        warnings: job.map_or_else(Vec::new, |j| j.warnings.clone()),
    }
}
