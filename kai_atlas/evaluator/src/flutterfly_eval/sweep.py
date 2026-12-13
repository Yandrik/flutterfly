"""Multi-GPU discovery sweep: propose, simulate, gate, track, score, archive (spec.md section 7)."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import random
import shutil
import signal
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import (
    BEST_GENOME,
    ORGANISM_MERIT_WEIGHT,
    Archive,
    ArchiveEntry,
    compose_motion_strip,
    entry_rank_key,
    exclusive_sweep,
    media_url,
)
from .atlas import Atlas, record_world
from .behavior import Behavior, measure_behavior, with_copies
from .embedder import Embedder, TargetBank, build_butterfly_target_bank, compute_open_endedness
from .flm import Tier0Verdict, check_tier0, load_flm, load_flm_sequence
from .genome import WorldGenome, crossover_genomes, numpy_rng_from_python
from .roi import RoiConfig, track_rois
from .scoring import ScoredROI, score_rois
from .search_space import Proposal, SearchSpace, propose_config
from .sim import SimError, SimServer, read_container_meta

log = logging.getLogger(__name__)

#: A worker whose trials keep crashing has a broken GPU or binary; stop instead of spinning.
MAX_CONSECUTIVE_FAILURES = 3


@dataclass(frozen=True)
class SweepConfig:
    archive_dir: Path
    checkpoints_dir: Path
    work_dir: Path
    gpus: Sequence[int] = (0,)
    workers_per_gpu: int = 1
    trials: int = 100
    ticks: int = 1600
    eval_interval: int = 160
    macro_interval: int = 400
    explore_trials: int = 32
    base_seed: int = 0
    #: Full checkpoints are kept for this many of the best active entries.
    max_checkpoints: int = 12
    novelty_threshold: float = 0.08
    #: Newest eval maps given to the tracker.
    track_window: int = 8
    max_rois: int = 4
    #: Record every trial's structures in the Genome Atlas (`<archive_dir>/atlas`).
    atlas: bool = True
    #: Most structures per trial described for the atlas (the best `max_rois` are also scored).
    atlas_structures: int = 32
    roi: RoiConfig = field(default_factory=RoiConfig)
    search_space: SearchSpace = field(default_factory=SearchSpace)

    def __post_init__(self) -> None:
        if not self.gpus:
            raise ValueError("gpus must not be empty")
        if self.workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be >= 1, got {self.workers_per_gpu}")


class OnlineGate:
    """Ends hopeless runs early: two failed Tier-0 verdicts in a row after a grace period.

    `sim-server` already aborts on non-finite and extinct worlds by itself.
    """

    def __init__(self, run_dir: Path, grace_ticks: int = 480):
        self.run_dir = run_dir
        self.grace_ticks = grace_ticks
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
        verdict = check_tier0(maps)
        self._strikes = 0 if verdict else self._strikes + 1
        if self._strikes >= 2:
            self.verdict = verdict
            return True
        return False


def _init_analysis_worker() -> None:
    # Let the parent coordinate Ctrl-C, including shutdown of live sim-server processes.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _track_and_describe(maps, roi: RoiConfig, top_k: int, describe: bool, cell_diameter: float):
    """Tracked structures, best first, and their behaviour descriptors (None if not wanted)."""
    rois = track_rois(maps, roi, top_k=top_k)
    if not describe:
        return rois, [None] * len(rois)
    return rois, with_copies([measure_behavior(maps, r, cell_diameter) for r in rois])


def _track_files(
    paths: list[Path], roi: RoiConfig, top_k: int, describe: bool, cell_diameter: float
):
    # Read in the subprocess instead of sending megabytes of arrays through a pipe.
    maps = [load_flm(path) for path in paths]
    return _track_and_describe(maps, roi, top_k, describe, cell_diameter)


class Sweep:
    def __init__(self, config: SweepConfig, sim: SimServer, embedder: Embedder):
        self.config = config
        self.sim = sim
        self.embedder = embedder
        self.archive = Archive(config.archive_dir, embedder.name, config.novelty_threshold)
        self.atlas = Atlas.for_archive(config.archive_dir) if config.atlas else None
        self.bank: TargetBank | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._started = 0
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
            self.archive.save()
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
            with analysis as cpu, ThreadPoolExecutor(len(slots), thread_name_prefix="gpu") as pool:
                workers = [pool.submit(self._worker, gpu, cpu) for gpu in slots]
                # Futures rather than `Thread.join`: on Python 3.12 an interrupted join marks the
                # running thread as finished, and its simulation would outlive this process.
                try:
                    wait(workers)
                except KeyboardInterrupt:
                    log.warning("Interrupted: stopping the running trials")
                    self._stop.set()
                    wait(workers)
            for worker in workers:
                worker.result()  # Raises what a worker did not expect.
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
            return propose_config(
                index,
                self.archive.active(),
                base_seed=self.config.base_seed,
                explore_trials=self.config.explore_trials,
                space=self.config.search_space,
            )

    def _worker(self, gpu: int, cpu: ProcessPoolExecutor | None) -> None:
        failures = 0
        while (proposal := self._next_proposal()) is not None:
            work = self.config.work_dir / proposal.exp_id
            shutil.rmtree(work, ignore_errors=True)
            try:
                self._trial(proposal, gpu, work, cpu)
                failures = 0
            except (SimError, OSError, ValueError) as error:
                if self._stop.is_set():
                    return
                failures += 1
                log.error("%s failed on GPU %d: %s", proposal.exp_id, gpu, error)
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    log.error("GPU %d: %d failures in a row, giving up on it", gpu, failures)
                    return
            finally:
                shutil.rmtree(work, ignore_errors=True)

    # -- one trial -------------------------------------------------------------------------------

    def _prepare_genome(self, proposal: Proposal, work: Path) -> Path | None:
        """Builds an offspring `genome.json` from archived parent(s), or None for Gen-0 seed init."""
        if proposal.genome_op == "random" or not proposal.parent_exp_id:
            return None
        parent_path = self.config.archive_dir / "runs" / proposal.parent_exp_id / "genome.json"
        if not parent_path.exists():
            return None
        parent_genome = WorldGenome.load(parent_path)
        np_rng = numpy_rng_from_python(random.Random(f"{self.config.base_seed}:{proposal.exp_id}:dna"))
        if proposal.genome_op == "crossover" and proposal.parent_b_exp_id:
            mate_path = self.config.archive_dir / "runs" / proposal.parent_b_exp_id / "genome.json"
            if mate_path.exists():
                mate = WorldGenome.load(mate_path)
                if mate.shape == parent_genome.shape:
                    child = crossover_genomes(parent_genome, mate, np_rng).mutate(
                        np_rng, sigma=0.06, frac=0.15, macro_prob=0.0
                    )
                else:
                    child = parent_genome.mutate(np_rng)
            else:
                child = parent_genome.mutate(np_rng)
        else:
            child = parent_genome.mutate(np_rng)
        out = work / "genome.json"
        child.save(out)
        return out

    def _trial(
        self, proposal: Proposal, gpu: int, work: Path, cpu: ProcessPoolExecutor | None
    ) -> None:
        cfg = self.config
        start = time.monotonic()
        run_dir = work / "run"
        run_dir.mkdir(parents=True)
        config_path = work / "proposal.json"
        config_path.write_text(json.dumps(proposal.config))
        genome_in = self._prepare_genome(proposal, work)
        genome_out = work / "genome_out.json" if genome_in is None else genome_in

        grace = min(480, max(cfg.eval_interval * 2, cfg.ticks // 3))
        gate = OnlineGate(run_dir, grace_ticks=grace)
        self.sim.run_trial(
            config_path,
            run_dir,
            gpu=gpu,
            ticks=cfg.ticks,
            eval_interval=cfg.eval_interval,
            macro_interval=cfg.macro_interval,
            genome=genome_in,
            export_genome=None if genome_in is not None else genome_out,
            should_stop=lambda: self._stop.is_set() or gate(),
        )
        if self._stop.is_set():
            return

        simulated = time.monotonic()
        maps = load_flm_sequence(run_dir)
        verdict = gate.verdict if gate.verdict is not None else check_tier0(maps)
        if not verdict:
            with self._lock:
                self.archive.record_early_stop()
                self.archive.save()
                self._record_atlas(
                    proposal, "early_stopped", maps[-1].tick if maps else 0, genome_out, [], []
                )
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

        checkpoints = {int(p.stem.split("_t")[1]): p for p in run_dir.glob("ckpt_t*.flf")}
        window = maps[-cfg.track_window :]
        describe = self.atlas is not None
        top_k = max(cfg.max_rois, cfg.atlas_structures) if describe else cfg.max_rois
        cell_diameter = float(proposal.config.get("cell_diameter_texels", 1.0))
        if cpu is None:
            rois, behaviors = _track_and_describe(window, cfg.roi, top_k, describe, cell_diameter)
        else:
            paths = [run_dir / f"eval_t{m.tick:06}.flm" for m in window]
            rois, behaviors = cpu.submit(
                _track_files, paths, cfg.roi, top_k, describe, cell_diameter
            ).result()
        tracked = time.monotonic()
        # Tracks come best first, so the scored ones are the same as without the atlas.
        scored = score_rois(
            rois[: cfg.max_rois], checkpoints, self.sim, self.embedder, self.bank,
            work / "crops", gpu, cpu=cpu,
        )  # fmt: skip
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
                checkpoints[max(checkpoints)], genome_out, gpu, start,
            )  # fmt: skip
            meta = read_container_meta(checkpoints[max(checkpoints)])
            self._record_atlas(
                proposal, "evaluated", maps[-1].tick, genome_out,
                list(zip(rois, behaviors, strict=True)), scored,
                shader_hash=str(meta.get("compute_shader_hash", "")),
                adapter_name=str(meta.get("adapter_name", "")),
            )  # fmt: skip

        log.info(
            "%s timing: sim %.2fs, gate+track %.2fs, crops+score %.2fs, archive incl. wait %.2fs",
            proposal.exp_id, simulated - start, tracked - simulated, scored_at - tracked,
            time.monotonic() - scored_at,
        )

    def _archive_trial(
        self, proposal: Proposal, last, scored: list[ScoredROI], trajectory: np.ndarray,
        macro: Path, checkpoint: Path, genome_path: Path, gpu: int, start: float,
    ) -> None:  # fmt: skip
        archive = self.archive
        best = max(
            scored,
            key=lambda s: (
                s.butterfly_score + ORGANISM_MERIT_WEIGHT * s.organism_score,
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
        has_genome = genome_path.exists()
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
            genome_hash=str(meta.get("genome_hash", "")),
            genome_url=media_url(f"{media}/genome.json") if has_genome else None,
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
            if has_genome:
                shutil.copyfile(genome_path, out / "genome.json")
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

    def _record_atlas(
        self, proposal: Proposal, status: str, ticks: int, genome_path: Path,
        structures: list[tuple[object, Behavior | None]], scored: list[ScoredROI],
        *, shader_hash: str = "", adapter_name: str = "",
    ) -> None:  # fmt: skip
        """Adds the trial and its described structures to the atlas. Never fails the trial."""
        if self.atlas is None or not genome_path.exists():
            return
        try:
            dna = WorldGenome.load(genome_path)
            runs = self.config.archive_dir / "runs"
            lineage = tuple(
                WorldGenome.load(path).digest()
                if exp_id and (path := runs / exp_id / "genome.json").exists()
                else None
                for exp_id in (proposal.parent_exp_id, proposal.parent_b_exp_id)
            )
            by_roi = {id(s.roi): s for s in scored}
            observations = []
            for roi, behavior in structures:
                if behavior is None:
                    continue
                s = by_roi.get(id(roi))
                track = roi.to_json()
                if s is not None:
                    track |= {"symmetry": round(s.symmetry, 4), "target_cal": round(s.target_cal, 4)}
                observations.append((
                    behavior, track, s.butterfly_score if s else None,
                    s.organism_score if s else None,
                ))  # fmt: skip
            record_world(
                self.atlas, proposal.exp_id, proposal.config, {1: dna}, observations,
                status=status, ticks=ticks, shader_hash=shader_hash, adapter_name=adapter_name,
                lineage={1: (*lineage, proposal.genome_op)},
            )  # fmt: skip
        except Exception:  # The atlas is a side record: the sweep goes on.
            log.exception("%s: could not record the trial in the atlas", proposal.exp_id)

    def _update_elites(self, entry: ArchiveEntry, checkpoint: Path) -> None:
        """Keeps full checkpoints for the best active entries and publishes the leader's DNA."""
        cfg, active = self.config, self.archive.active()
        winners = sorted(active, key=lambda e: e.merit, reverse=True)[: cfg.max_checkpoints]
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

        leader = max(active, key=entry_rank_key)
        source = cfg.archive_dir / "runs" / leader.exp_id / "genome.json"
        if source.exists():
            partial = cfg.archive_dir / f".{BEST_GENOME}.tmp"
            shutil.copyfile(source, partial)
            partial.replace(cfg.archive_dir / BEST_GENOME)
