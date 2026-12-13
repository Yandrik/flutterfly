"""Multi-GPU discovery sweep: propose, simulate, gate, track, score, archive (spec.md section 7)."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
import signal
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import (
    GENOME_BANK,
    Archive,
    ArchiveEntry,
    _replace,
    compose_motion_strip,
    exclusive_sweep,
    media_url,
    now_ms,
)
from .embedder import Embedder, TargetBank, build_butterfly_target_bank, compute_open_endedness
from .flm import Tier0Config, Tier0Verdict, check_tier0, load_flm, load_flm_sequence
from .roi import RoiConfig, track_rois
from .scoring import ScoredROI, score_rois
from .search_space import Proposal, SearchSpace, propose_config
from .sim import SimError, SimServer, read_container_meta
from .steering import (
    DEFAULT_OBJECTIVE,
    NO_STEERING,
    STEER_FILE,
    Objective,
    Steering,
    SteeringFile,
    resource_overrides,
)

log = logging.getLogger(__name__)

#: A worker whose trials keep crashing has a broken GPU or binary; stop instead of spinning.
MAX_CONSECUTIVE_FAILURES = 3
#: Progress of the running sweep, next to `archive.json`. `sim-server` serves it to the dashboard.
STATUS_FILE = "sweep_status.json"


@dataclass(frozen=True)
class SweepConfig:
    archive_dir: Path
    checkpoints_dir: Path
    work_dir: Path
    gpus: Sequence[int] = (0,)
    workers_per_gpu: int = 1
    trials: int = 100
    ticks: int = 4000
    eval_interval: int = 200
    macro_interval: int = 800
    explore_trials: int = 32
    base_seed: int = 0
    #: Full checkpoints are kept for this many of the best active entries.
    max_checkpoints: int = 12
    novelty_threshold: float = 0.08
    #: Newest eval maps given to the tracker.
    track_window: int = 8
    max_rois: int = 4
    roi: RoiConfig = field(default_factory=RoiConfig)
    search_space: SearchSpace = field(default_factory=SearchSpace)
    #: What to optimize, unless `steer.json` in the archive directory names another objective.
    objective: Objective = DEFAULT_OBJECTIVE

    def __post_init__(self) -> None:
        if not self.gpus:
            raise ValueError("gpus must not be empty")
        if self.workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be >= 1, got {self.workers_per_gpu}")


class OnlineGate:
    """Ends hopeless runs early: two failed Tier-0 verdicts in a row after a grace period.

    `sim-server` already aborts on non-finite and extinct worlds by itself.
    """

    def __init__(
        self, run_dir: Path, grace_ticks: int = 1000, config: Tier0Config = Tier0Config()
    ):
        self.run_dir = run_dir
        self.grace_ticks = grace_ticks
        self.config = config
        self.verdict: Tier0Verdict | None = None
        self._seen = 0
        self._strikes = 0

    def __call__(self) -> bool:
        paths = sorted(self.run_dir.glob("eval_t*.flm"))
        if len(paths) < 2 or len(paths) == self._seen:
            return False
        self._seen = len(paths)
        maps = [load_flm(p) for p in paths[-2:]]
        if maps[-1].tick < self.grace_ticks:
            return False
        verdict = check_tier0(maps, self.config)
        self._strikes = 0 if verdict else self._strikes + 1
        if self._strikes >= 2:
            self.verdict = verdict
            return True
        return False


def _init_analysis_worker() -> None:
    # Let the parent coordinate Ctrl-C, including shutdown of live sim-server processes.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _track_files(paths: list[Path], roi: RoiConfig, top_k: int):
    # Read in the subprocess instead of sending megabytes of arrays through a pipe.
    return track_rois([load_flm(path) for path in paths], roi, top_k=top_k)


class Sweep:
    def __init__(self, config: SweepConfig, sim: SimServer, embedder: Embedder):
        self.config = config
        self.sim = sim
        self.embedder = embedder
        self.archive = Archive(
            config.archive_dir, embedder.name, config.novelty_threshold, objective=config.objective
        )
        self.bank: TargetBank | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started = 0
        self._finished = 0
        self._failed = 0
        self._out_of_range = 0
        self._running: dict[str, dict] = {}
        self._started_ms = now_ms()
        self._steer_file = SteeringFile(config.archive_dir / STEER_FILE)
        self._steering: Steering = NO_STEERING
        ids = [int(e.exp_id.rsplit("-", 1)[1]) for e in self.archive.entries]
        self._next_index = max([self.archive.total_evaluated, *ids]) + 1

    def run(self) -> bool:
        """Runs all trials. Returns False if it was interrupted."""
        cfg = self.config
        with exclusive_sweep(cfg.archive_dir):
            targets = cfg.archive_dir / "targets"
            self.sim.render_synthetic(targets, gpu=cfg.gpus[0])
            self.bank = build_butterfly_target_bank(targets, self.embedder)
            self.archive.configure_calibration(self.embedder, self.bank)
            with self._lock:
                self._apply_steering()
                self.archive.save()
                self._write_status("running")
            start = time.monotonic()
            slots = [gpu for _ in range(cfg.workers_per_gpu) for gpu in cfg.gpus]
            log.info(
                "Starting sweep: %d trials across %d worker(s) on GPU(s) %s "
                "(grid=%d, target_pop=%s)",
                cfg.trials,
                len(slots),
                ",".join(map(str, cfg.gpus)),
                cfg.search_space.grid_size,
                (
                    f"{cfg.search_space.min_target_pop}"
                    if cfg.search_space.min_target_pop == cfg.search_space.max_target_pop
                    else f"{cfg.search_space.min_target_pop}..{cfg.search_space.max_target_pop}"
                ),
            )
            # Python tracking loops contend on the GIL across GPUs. Spawn clean CPU workers
            # without forking a live torch/GPU runtime. One trial can simply run inline.
            count = min(len(slots), cfg.trials, os.cpu_count() or 1)
            analysis = (
                ProcessPoolExecutor(
                    count,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_analysis_worker,
                )
                if count > 1
                else nullcontext()
            )
            state = "failed"
            try:
                with (
                    analysis as cpu,
                    ThreadPoolExecutor(len(slots), thread_name_prefix="gpu") as pool,
                ):
                    workers = [pool.submit(self._worker, gpu, cpu) for gpu in slots]
                    # Futures rather than `Thread.join`: on Python 3.12 an interrupted join marks
                    # the running thread as finished, and its simulation would outlive this process.
                    try:
                        wait(workers)
                    except KeyboardInterrupt:
                        log.warning("Interrupted: stopping the running trials")
                        self._stop.set()
                        wait(workers)
                for worker in workers:
                    worker.result()  # Raises what a worker did not expect.
                state = "interrupted" if self._stop.is_set() else "finished"
            finally:
                # Also after a crash, so the dashboard does not show a sweep that is gone.
                self._write_status(state)
            archive = self.archive
            log.info(
                "Sweep finished in %.0f s: %d evaluated, %d stopped early, %d admitted, %d active",
                time.monotonic() - start,
                archive.total_evaluated,
                archive.total_early_stopped,
                archive.total_admitted,
                len(archive.active()),
            )
            return not self._stop.is_set()

    def _next_proposal(self) -> Proposal | None:
        with self._lock:
            if self._stop.is_set() or self._started >= self.config.trials:
                return None
            self._started += 1
            index = self._next_index
            self._next_index += 1
            steering = self._apply_steering()
            by_id = {e.exp_id: e for e in self.archive.entries}
            # A pinned parent may be retired, but it needs a config to mutate.
            pinned = [by_id[p] for p in steering.parents if p in by_id and by_id[p].config]
            extra = {}
            if steering.explore_fraction is not None:
                extra["explore_fraction"] = steering.explore_fraction
            if steering.mutation_strength is not None:
                extra["mutation_strength"] = steering.mutation_strength
            space = self.config.search_space
            if steering.resources is not None:
                pinned_supply = resource_overrides(steering.resources)
                space = replace(space, overrides={**space.overrides, **pinned_supply})
            return propose_config(
                index,
                self.archive.active(),
                base_seed=self.config.base_seed,
                explore_trials=self.config.explore_trials,
                space=space,
                objective=self.archive.objective,
                score=self.archive.selection_of,
                pinned=pinned,
                **extra,
            )

    # -- steering and progress -------------------------------------------------------------------

    def _apply_steering(self) -> Steering:
        """Takes over `steer.json` if it changed. The caller holds the lock."""
        steering = self._steer_file.read()
        if steering is self._steering:
            return steering
        self._steering = steering
        archive = self.archive
        archive.objective = steering.objective or self.config.objective
        archive.boosts = dict(steering.boost)
        archive.pop_goal = steering.pop_goal
        retired = archive.retire(steering.ban)
        if retired:
            archive.save()
        log.info(
            "Steering: objective=%s (butterfly=%g organism=%g oe=%g oe_share=%g) parents=%s "
            "boosted=%d retired=%s explore=%s mutation=%s resources=%s pop=%s..%s goal=%s",
            archive.objective.name,
            archive.objective.butterfly,
            archive.objective.organism,
            archive.objective.oe,
            archive.objective.oe_share,
            ",".join(steering.parents) or "-",
            len(steering.boost),
            ",".join(retired) or "-",
            steering.explore_fraction,
            steering.mutation_strength,
            steering.resources,
            steering.pop_min,
            steering.pop_max,
            steering.pop_goal,
        )
        return steering

    def _write_status(self, state: str) -> None:
        """Publishes progress for the dashboard. The caller holds the lock while trials run."""
        payload = {
            "state": state,
            "pid": os.getpid(),
            "started_unix_ms": self._started_ms,
            "updated_unix_ms": now_ms(),
            "trials": self.config.trials,
            "started": self._started,
            "finished": self._finished,
            "failed": self._failed,
            "out_of_range": self._out_of_range,
            "ticks": self.config.ticks,
            "gpus": list(self.config.gpus),
            "workers_per_gpu": self.config.workers_per_gpu,
            "objective": asdict(self.archive.objective),
            "steering": self._steering.to_json(),
            "running": list(self._running.values()),
        }
        try:
            self.config.archive_dir.mkdir(parents=True, exist_ok=True)
            _replace(self.config.archive_dir / STATUS_FILE, json.dumps(payload).encode())
        except OSError as error:
            log.warning("Could not write %s: %s", STATUS_FILE, error)

    def _track(self, proposal: Proposal, gpu: int | None, *, failed: bool = False) -> None:
        """Records a trial as started on `gpu`, or as over when `gpu` is None."""
        with self._lock:
            if gpu is None:
                if self._running.pop(proposal.exp_id, None) is not None:
                    self._finished += 1
                    self._failed += failed
            else:
                self._running[proposal.exp_id] = {
                    "exp_id": proposal.exp_id,
                    "gpu": gpu,
                    "generation": proposal.generation,
                    "parent_exp_id": proposal.parent_exp_id,
                    "started_unix_ms": now_ms(),
                }
            self._write_status("running")

    def _worker(self, gpu: int, cpu: ProcessPoolExecutor | None) -> None:
        failures = 0
        while (proposal := self._next_proposal()) is not None:
            work = self.config.work_dir / proposal.exp_id
            shutil.rmtree(work, ignore_errors=True)
            self._track(proposal, gpu)
            failed = False
            try:
                self._trial(proposal, gpu, work, cpu)
                failures = 0
            except (SimError, OSError, ValueError) as error:
                failed = True
                if self._stop.is_set():
                    return
                failures += 1
                log.error("%s failed on GPU %d: %s", proposal.exp_id, gpu, error)
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    log.error("GPU %d: %d failures in a row, giving up on it", gpu, failures)
                    return
            finally:
                shutil.rmtree(work, ignore_errors=True)
                self._track(proposal, None, failed=failed)

    # -- one trial -------------------------------------------------------------------------------

    def _trial(
        self, proposal: Proposal, gpu: int, work: Path, cpu: ProcessPoolExecutor | None
    ) -> None:
        cfg = self.config
        start = time.monotonic()
        run_dir = work / "run"
        run_dir.mkdir(parents=True)
        config_path = work / "proposal.json"
        config_path.write_text(json.dumps(proposal.config))
        parent_bank = None
        if proposal.inherit_genomes:
            path = cfg.archive_dir / "runs" / proposal.parent_exp_id / "genomes.flgb"
            parent_bank = path if path.exists() else None

        # The population range of the moment this trial started applies to it until its end.
        with self._lock:
            pop_min, pop_max = self._steering.pop_min, self._steering.pop_max
        tier0 = Tier0Config()
        target = float(proposal.config["target_pop"])
        if pop_min is not None and target > 0:
            # A steered minimum replaces the "extinct" share of the simulator's own target, so
            # scarce worlds that settle far below that target are not stopped as dead.
            tier0 = replace(tier0, min_pop_fraction=pop_min / target)
        gate = OnlineGate(run_dir, config=tier0)
        self.sim.run_trial(
            config_path,
            run_dir,
            gpu=gpu,
            ticks=cfg.ticks,
            eval_interval=cfg.eval_interval,
            macro_interval=cfg.macro_interval,
            genome_bank=parent_bank,
            export_genome_bank=work / "genomes.flgb",
            should_stop=lambda: self._stop.is_set() or gate(),
        )
        if self._stop.is_set():
            return

        simulated = time.monotonic()
        maps = load_flm_sequence(run_dir)
        verdict = gate.verdict if gate.verdict is not None else check_tier0(maps, tier0)
        if not verdict:
            with self._lock:
                self.archive.record_early_stop()
                self.archive.save()
            log.info(
                "%s gpu%d stopped at tick %d: %s (%s) [%.0f s]",
                proposal.exp_id,
                gpu,
                maps[-1].tick if maps else 0,
                verdict.code,
                verdict.reason,
                time.monotonic() - start,
            )
            return

        live = maps[-1].metrics.live_count
        if (pop_min is not None and live < pop_min) or (pop_max is not None and live > pop_max):
            with self._lock:
                self._out_of_range += 1
                self.archive.record_out_of_range()
                self.archive.save()
            log.info(
                "%s gpu%d left out: %d live cells, wanted %s..%s [%.0f s]",
                proposal.exp_id, gpu, live, pop_min, pop_max, time.monotonic() - start,
            )  # fmt: skip
            return

        checkpoints = {int(p.stem.split("_t")[1]): p for p in run_dir.glob("ckpt_t*.flf")}
        window = maps[-cfg.track_window :]
        if cpu is None:
            rois = track_rois(window, cfg.roi, top_k=cfg.max_rois)
        else:
            paths = [run_dir / f"eval_t{m.tick:06}.flm" for m in window]
            rois = cpu.submit(_track_files, paths, cfg.roi, cfg.max_rois).result()
        tracked = time.monotonic()
        scored = score_rois(
            rois, checkpoints, self.sim, self.embedder, self.bank, work / "crops", gpu, cpu=cpu
        )
        macro_paths = sorted(run_dir.glob("macro_t*.png"))
        if not macro_paths or not checkpoints:
            raise SimError("the run finished without macro images or checkpoints")
        macros = []
        for path in macro_paths:
            with Image.open(path) as image:
                macros.append(image.convert("RGB"))
        trajectory = self.embedder.embed_images(macros)
        scored_at = time.monotonic()

        with self._lock:
            self._archive_trial(
                proposal, maps[-1], scored, trajectory, macro_paths[-1],
                checkpoints[max(checkpoints)], work / "genomes.flgb", gpu, start,
            )  # fmt: skip

        log.info(
            "%s timing: sim %.2fs, gate+track %.2fs, crops+score %.2fs, archive incl. wait %.2fs",
            proposal.exp_id, simulated - start, tracked - simulated, scored_at - tracked,
            time.monotonic() - scored_at,
        )

    def _archive_trial(
        self, proposal: Proposal, last, scored: list[ScoredROI], trajectory: np.ndarray,
        macro: Path, checkpoint: Path, genomes: Path, gpu: int, start: float,
    ) -> None:  # fmt: skip
        archive = self.archive
        best = max(
            scored,
            key=lambda s: (
                archive.objective.selection(s.butterfly_score, s.organism_score),
                s.butterfly_score,
                s.organism_score,
                s.target_cal,
                s.symmetry,
            ),
            default=None,
        )
        oe = compute_open_endedness(trajectory, archive.embeddings)
        meta = read_container_meta(checkpoint)
        media = f"runs/{proposal.exp_id}"
        best_roi = None
        if best is not None:
            best_roi = best.roi.to_json() | {
                "crop_isolation": round(best.isolation, 4),
                "raw_symmetry": round(best.raw_symmetry, 4),
                "organism_score": round(best.organism_score, 4),
                "target_cal": round(best.target_cal, 4),
            }
        entry = ArchiveEntry(
            exp_id=proposal.exp_id,
            generation=proposal.generation,
            parent_exp_id=proposal.parent_exp_id,
            preset_name=proposal.config["preset_name"],
            seed=proposal.config["seed"],
            tick=last.tick,
            grid_size=last.grid_size,
            adapter_name=meta["adapter_name"],
            shader_hash=meta["compute_shader_hash"],
            organism_score=best.organism_score if best else 0.0,
            target_sim=best.target_sim if best else 0.0,
            target_cal=best.target_cal if best else 0.0,
            symmetry_score=best.symmetry if best else 0.0,
            oe_score=oe.score,
            oe_trend=oe.trend,
            oe_lag=oe.lag,
            oe_pop=oe.pop,
            oe_self=oe.self_delta,
            live_count=last.metrics.live_count,
            target_pop=last.metrics.target_pop,
            field_gini=last.metrics.field_gini,
            mean_speed=last.metrics.mean_speed,
            roi_count=len(scored),
            best_roi=best_roi,
            thumb_url=media_url(f"{media}/macro_final.png"),
            best_crop_url=media_url(f"{media}/best_crop.png") if best else None,
            motion_strip_url=media_url(f"{media}/motion_strip.png") if best else None,
            config=proposal.config,
        )
        admission = archive.submit(entry, trajectory[-1])
        if admission.admitted:
            # Files first: every URL in archive.json must resolve.
            out = self.config.archive_dir / media
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(macro, out / "macro_final.png")
            if best:
                best.best_crop.save(out / "best_crop.png")
                compose_motion_strip(best.crops, best.ticks).save(out / "motion_strip.png")
            if genomes.exists():
                shutil.copyfile(genomes, out / "genomes.flgb")
            self._update_elites(entry, checkpoint)
        archive.save()
        log.info(
            "%s gpu%d %s%s dist=%.3f butterfly=%.2f (cal=%.2f sym=%.2f org=%.2f) oe=%.3f rois=%d [%.0f s]",
            proposal.exp_id,
            gpu,
            admission.reason,
            f" {admission.replaced}" if admission.replaced else "",
            admission.min_distance,
            entry.butterfly_score,
            entry.target_cal,
            entry.symmetry_score,
            entry.organism_score,
            entry.oe_score,
            len(scored),
            time.monotonic() - start,
        )

    def _update_elites(self, entry: ArchiveEntry, checkpoint: Path) -> None:
        """Keeps full checkpoints for the best active entries and publishes the best genomes."""
        cfg, active = self.config, self.archive.active()
        winners = sorted(active, key=self.archive.merit_of, reverse=True)[: cfg.max_checkpoints]
        keep = {e.exp_id for e in winners}
        if entry.exp_id in keep:
            cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
            name = f"{entry.exp_id}_t{entry.tick:06}.flf"
            # Renamed into place, because sim-server may list this directory at any time.
            partial = cfg.checkpoints_dir / f".{name}.tmp"
            shutil.copyfile(checkpoint, partial)
            partial.replace(cfg.checkpoints_dir / name)
            entry.checkpoint_id = name
        for known in self.archive.entries:
            if known.checkpoint_id and known.exp_id not in keep:
                (cfg.checkpoints_dir / known.checkpoint_id).unlink(missing_ok=True)
                known.checkpoint_id = None

        leader = max(active, key=self.archive.rank_key)
        source = cfg.archive_dir / "runs" / leader.exp_id / "genomes.flgb"
        if source.exists():
            partial = cfg.archive_dir / f".{GENOME_BANK}.tmp"
            shutil.copyfile(source, partial)
            partial.replace(cfg.archive_dir / GENOME_BANK)
