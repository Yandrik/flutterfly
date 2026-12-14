"""Multi-GPU Behavior-First discovery sweep with Look+Motion novelty & adjacent-idea DNA merging.

100% local GPU/CPU execution — zero VLM calls in Tier 1 / discovery:
propose (Sobol + elite mutation + adjacent-idea DNA merges) -> simulate -> Tier-0 gate ->
lawn-aware Behavior-First lifeform tracking (6-10 snapshots + fission detection) ->
local CLIP/SigLIP secondary butterfly scoring + Look+Motion macro embeddings ->
organism-mask DNA harvesting (`.flf` -> `.flgb`) -> Dual-Lens novelty archive.
"""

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
    LIFEFORM_PASS,
    Archive,
    ArchiveEntry,
    _replace,
    compose_motion_strip,
    exclusive_sweep,
    media_url,
    now_ms,
)
from .dna_lab import (
    harvest_organism_dna,
    load_genome_bank,
    merge_hungarian_crossover,
    organism_mask,
    merge_symbiotic_dna,
    save_genome_bank,
)
from .embedder import (
    Embedder,
    TargetBank,
    build_butterfly_target_bank,
    compute_open_endedness,
    embed_look_and_motion,
)
from .flm import Tier0Config, Tier0Verdict, check_tier0, load_flm, load_flm_sequence
from .roi import RoiConfig, track_rois
from .scoring import ScoredROI, score_rois
from .search_space import Proposal, SearchSpace, network_shape, propose_config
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
ORGANISM_DNA_NAME = "organism_dna.flgb"
TRIAL_LOG = "trials.jsonl"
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
    #: Entries that keep their full checkpoints, besides those steering keeps: active entries by
    #: merit first, then retired ones. A checkpoint of the small default worlds is about 45 MB.
    max_checkpoints: int = 100
    #: Share of the run after which a second checkpoint is kept for the same entries (0 = none).
    mid_checkpoint: float = 0.5
    #: Edge of the high-resolution final image saved for admitted entries (0 = none).
    final_image_size: int = 4096
    novelty_threshold: float = 0.08
    #: Newest eval maps given to the tracker (6-10 snapshots for robust persistence & fission).
    track_window: int = 10
    max_rois: int = 4
    #: Share of evolutionary proposals that merge DNA from adjacent niches in embedding space.
    merge_fraction: float = 0.35
    #: Weight of temporal frame-difference motion embeddings in Look+Motion macro trajectories.
    motion_weight: float = 0.35
    roi: RoiConfig = field(default_factory=RoiConfig)
    search_space: SearchSpace = field(default_factory=SearchSpace)
    #: What to optimize, unless `steer.json` in the archive directory names another objective.
    objective: Objective = DEFAULT_OBJECTIVE
    #: Tags given to every entry this sweep adds (`--tags`).
    run_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.gpus:
            raise ValueError("gpus must not be empty")
        if self.workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be >= 1, got {self.workers_per_gpu}")
        if self.max_checkpoints < 0:
            raise ValueError(f"max_checkpoints must be >= 0, got {self.max_checkpoints}")
        if not 0.0 <= self.mid_checkpoint < 1.0:
            raise ValueError(f"mid_checkpoint must be within 0..1, got {self.mid_checkpoint}")
        if not 0 <= self.final_image_size <= 8192:
            raise ValueError(f"final_image_size must be within 0..8192, got {self.final_image_size}")

    @property
    def mid_tick(self) -> int | None:
        """Tick of the mid-run checkpoint, or None for none."""
        tick = round(self.ticks * self.mid_checkpoint)
        return tick if 0 < tick < self.ticks else None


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
    signal.signal(signal.SIGINT, signal.SIG_IGN)


#: Same-network parents a sweep needs before it breeds only from those.
MIN_SAME_NETWORK = 4


def _same_network(
    active: list[ArchiveEntry], embeddings: np.ndarray, space: SearchSpace
) -> tuple[list[ArchiveEntry], np.ndarray]:
    """The active entries with the network size this sweep searches, once there are enough.

    Genomes only fit worlds of their own network shape, so parents of another size pass on their
    physics but no DNA. An archive that holds several sizes breeds each sweep from its own.
    """
    shape = network_shape(space.overrides)
    same = [i for i, e in enumerate(active) if network_shape(e.config) == shape]
    if len(same) < MIN_SAME_NETWORK or len(same) == len(active):
        return active, embeddings
    aligned = len(embeddings) == len(active)
    return [active[i] for i in same], embeddings[same] if aligned else embeddings


def _track_files(paths: list[Path], roi: RoiConfig, top_k: int):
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
                "Starting Behavior-First sweep: %d trials across %d worker(s) on GPU(s) %s "
                "(grid=%d, target_pop=%s, window=%d, merge=%.0f%%)",
                cfg.trials,
                len(slots),
                ",".join(map(str, cfg.gpus)),
                cfg.search_space.grid_size,
                (
                    f"{cfg.search_space.min_target_pop}"
                    if cfg.search_space.min_target_pop == cfg.search_space.max_target_pop
                    else f"{cfg.search_space.min_target_pop}..{cfg.search_space.max_target_pop}"
                ),
                cfg.track_window,
                100.0 * cfg.merge_fraction,
            )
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
            active, active_embs = self.archive.active_with_embeddings()
            active, active_embs = _same_network(active, active_embs, space)
            return propose_config(
                index,
                active,
                base_seed=self.config.base_seed,
                explore_trials=self.config.explore_trials,
                merge_fraction=self.config.merge_fraction,
                embeddings=active_embs if len(active_embs) == len(active) else None,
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
            "Steering: objective=%s (lifeform=%g butterfly=%g organism=%g oe=%g oe_share=%g) "
            "parents=%s boosted=%d retired=%s explore=%s mutation=%s resources=%s pop=%s..%s "
            "goal=%s",
            archive.objective.name,
            archive.objective.lifeform,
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
            "run_tags": list(self.config.run_tags),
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

    # -- DNA bank preparation --------------------------------------------------------------------

    def _dna_path_for(self, exp_id: str | None) -> Path | None:
        if not exp_id:
            return None
        run_dir = self.config.archive_dir / "runs" / exp_id
        for name in (ORGANISM_DNA_NAME, "genomes.flgb"):
            cand = run_dir / name
            if cand.exists():
                return cand
        return None

    def _prepare_seed_bank(self, proposal: Proposal, work: Path) -> Path | None:
        """Builds the founder `.flgb` bank: single-parent DNA or adjacent-idea DNA merge."""
        if not proposal.inherit_genomes:
            return None
        parent_path = self._dna_path_for(proposal.parent_exp_id)
        if parent_path is None:
            return None

        op = proposal.dna_merge_op
        if op == "inherit" or not proposal.partner_exp_ids:
            return parent_path

        partner_paths = [
            p for pid in proposal.partner_exp_ids if (p := self._dna_path_for(pid)) is not None
        ]
        if not partner_paths:
            return parent_path

        merged_path = work / "merged_seed.flgb"
        try:
            parent_bank = load_genome_bank(parent_path)
            partner_banks = [load_genome_bank(p) for p in partner_paths]
            compatible = [b for b in partner_banks if b.shape == parent_bank.shape]
            if not compatible:
                return parent_path
            if op == "hungarian_crossover":
                child_bank, stats = merge_hungarian_crossover(
                    parent_bank,
                    compatible[0],
                    seed=proposal.config["seed"],
                )
                save_genome_bank(merged_path, child_bank)
                log.debug(
                    "%s hungarian crossover (%s x %s): %d hybrids, align_cost=%.3f",
                    proposal.exp_id,
                    proposal.parent_exp_id,
                    proposal.partner_exp_ids[0],
                    stats.hybrid_count,
                    stats.mean_alignment_cost,
                )
                return merged_path
            if op == "symbiotic_merge":
                child_bank = merge_symbiotic_dna(
                    [parent_bank, *compatible[:3]],
                    seed=proposal.config["seed"],
                )
                save_genome_bank(merged_path, child_bank)
                log.debug(
                    "%s symbiotic co-seeding (%s + %s): %d genomes",
                    proposal.exp_id,
                    proposal.parent_exp_id,
                    ",".join(proposal.partner_exp_ids),
                    len(child_bank.entries),
                )
                return merged_path
        except (ValueError, RuntimeError, OSError) as err:
            # Stub banks (e.g. unit tests) or incompatible shapes fall back safely to parent bank.
            log.debug("%s DNA merge fallback to parent bank (%s)", proposal.exp_id, err)
        return parent_path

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
        seed_bank = self._prepare_seed_bank(proposal, work)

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
            genome_bank=seed_bank,
            export_genome_bank=work / "genomes.flgb",
            keep_checkpoint_at=cfg.mid_tick,
            # Long runs of big worlds take longer than the default limit made for 4000 ticks.
            timeout=1800.0 * max(1.0, cfg.ticks / 4000),
            final_image_size=cfg.final_image_size,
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
                self._log_trial(proposal, outcome=verdict.code, tick=maps[-1].tick if maps else 0)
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
                self._log_trial(proposal, outcome="out_of_range", tick=maps[-1].tick, live_count=live)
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
        trajectory, _ = embed_look_and_motion(
            self.embedder, macros, motion_weight=cfg.motion_weight
        )

        mid = sorted(run_dir.glob("mid_t*.flf"))
        hires = run_dir / "final_hires.jpg"

        # Harvest targeted organism-mask DNA directly from the final `.flf` checkpoint.
        last_ckpt = checkpoints[max(checkpoints)]
        organism_dna = work / ORGANISM_DNA_NAME
        if scored:
            # Only organisms that pass as lifeforms donate DNA; the best one always does.
            ranked = sorted(scored, key=lambda x: x.lifeform_score, reverse=True)
            donors = [s for s in ranked[:2] if s.lifeform_score >= LIFEFORM_PASS] or ranked[:1]
            top_masks = [organism_mask(s.roi, maps[-1].width) for s in donors]
            try:
                harvest_organism_dna(last_ckpt, top_masks, output_path=organism_dna)
            except (ValueError, RuntimeError, OSError) as err:
                log.debug("%s organism DNA harvest skipped (%s)", proposal.exp_id, err)

        tissue = self._measure_tissue(proposal, mid[-1] if mid else None, last_ckpt)
        scored_at = time.monotonic()

        with self._lock:
            self._archive_trial(
                proposal,
                maps[-1],
                scored,
                trajectory,
                macro_paths[-1],
                last_ckpt,
                seed_bank,
                work / "genomes.flgb",
                organism_dna if organism_dna.exists() else None,
                gpu,
                start,
                mid_checkpoint=mid[-1] if mid else None,
                hires=hires if hires.exists() else None,
                tissue=tissue,
            )

        log.info(
            "%s timing: sim %.2fs, gate+track %.2fs, crops+score %.2fs, archive incl. wait %.2fs",
            proposal.exp_id,
            simulated - start,
            tracked - simulated,
            scored_at - tracked,
            time.monotonic() - scored_at,
        )

    def _measure_tissue(
        self, proposal: Proposal, mid: Path | None, last: Path
    ) -> dict | None:
        """Tissue metrics of the run (reported, not scored); None if they cannot be measured,
        for instance by a `sim-server` built before the `tissue-metrics` command."""
        measure = getattr(self.sim, "tissue_metrics", None)
        if measure is None:
            return None
        try:
            return measure(last) if mid is None else measure(mid, last)
        except SimError as err:
            log.debug("%s tissue metrics skipped (%s)", proposal.exp_id, err)
            return None

    def _archive_trial(
        self,
        proposal: Proposal,
        last,
        scored: list[ScoredROI],
        trajectory: np.ndarray,
        macro: Path,
        checkpoint: Path,
        seed_bank: Path | None,
        genomes: Path,
        organism_dna: Path | None,
        gpu: int,
        start: float,
        *,
        mid_checkpoint: Path | None = None,
        hires: Path | None = None,
        tissue: dict | None = None,
    ) -> None:
        archive = self.archive
        # The run is represented by the organism its objective rates highest. By default that
        # is the best lifeform, and the butterfly tag only breaks exact ties.
        best = max(
            scored,
            key=lambda s: (
                archive.objective.selection(s.lifeform_score, s.butterfly_score, s.organism_score),
                s.lifeform_score,
                s.butterfly_score,
            ),
            default=None,
        )
        # Handle legacy archives whose stored embedding dim differs from Look+Motion dim gracefully.
        arch_embs = archive.embeddings
        if len(arch_embs) and arch_embs.shape[1] != trajectory.shape[1]:
            arch_embs = None
        oe = compute_open_endedness(trajectory, arch_embs)
        meta = read_container_meta(checkpoint)
        media = f"runs/{proposal.exp_id}"
        best_roi = None
        if best is not None:
            best_roi = best.roi.to_json() | {
                "crop_isolation": round(best.isolation, 4),
                "raw_symmetry": round(best.raw_symmetry, 4),
                "symmetry_stability": round(best.symmetry_stability, 4),
                "organism_score": round(best.organism_score, 4),
                "lifeform_score": round(best.lifeform_score, 4),
                "target_cal": round(best.target_cal, 4),
                "butterfly_frames": len(best.crops),
            }
        dna_parents = [
            p for p in (proposal.parent_exp_id, *proposal.partner_exp_ids) if p is not None
        ]
        hash_path = checkpoint.parent / "initial_state_hash.txt"
        entry = ArchiveEntry(
            used_founder_bank=seed_bank is not None,
            initial_state_hash=hash_path.read_text().strip() if hash_path.exists() else None,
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
            lifeform_score=best.lifeform_score if best else 0.0,
            lifeform_breakdown=best.roi.lifeform_breakdown.to_json() if best else None,
            dna_parents=dna_parents,
            dna_merge_op=proposal.dna_merge_op if proposal.dna_merge_op != "none" else None,
            tissue=tissue,
            run_tags=list(self.config.run_tags),
        )
        admission = archive.submit(entry, trajectory[-1])
        if admission.admitted:
            out = self.config.archive_dir / media
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(macro, out / "macro_final.png")
            if best:
                best.best_crop.save(out / "best_crop.png")
                compose_motion_strip(best.crops, best.ticks).save(out / "motion_strip.png")
            # Save the actual input, including merge fallbacks, before trial cleanup.
            if seed_bank is not None:
                shutil.copyfile(seed_bank, out / "founders.flgb")
            if genomes.exists():
                shutil.copyfile(genomes, out / "genomes.flgb")
            if organism_dna is not None and organism_dna.exists():
                shutil.copyfile(organism_dna, out / ORGANISM_DNA_NAME)
            if hires is not None:
                shutil.copyfile(hires, out / "final_hires.jpg")
                entry.hires_url = media_url(f"{media}/final_hires.jpg")
            self._update_elites(entry, checkpoint, mid_checkpoint)
        archive.save()
        self._log_trial(
            proposal,
            outcome=admission.reason,
            tick=last.tick,
            lifeform_score=round(entry.lifeform_score, 4),
            butterfly_score=round(entry.butterfly_score, 4),
            oe_score=round(entry.oe_score, 4),
            roi_count=len(scored),
            live_count=last.metrics.live_count,
            lifeform_breakdown=entry.lifeform_breakdown,
        )
        log.info(
            "%s gpu%d %s%s op=%s dist=%.3f lifeform=%.2f butterfly=%.2f (cal=%.2f sym=%.2f) oe=%.3f rois=%d [%.0f s]",
            proposal.exp_id,
            gpu,
            admission.reason,
            f" {admission.replaced}" if admission.replaced else "",
            proposal.dna_merge_op,
            admission.min_distance,
            entry.lifeform_score,
            entry.butterfly_score,
            entry.target_cal,
            entry.symmetry_score,
            entry.oe_score,
            len(scored),
            time.monotonic() - start,
        )

    def _log_trial(self, proposal: Proposal, **fields: object) -> None:
        """Appends one line to `trials.jsonl`: every trial, also rejected and stopped ones.

        `archive.json` holds only admitted entries, so this is the record that shows how
        DNA-merge offspring score against their parents.
        """
        row = {
            "exp_id": proposal.exp_id,
            "generation": proposal.generation,
            "preset_name": proposal.config["preset_name"],
            "dna_merge_op": proposal.dna_merge_op,
            "parent_exp_id": proposal.parent_exp_id,
            "partner_exp_ids": list(proposal.partner_exp_ids),
            **fields,
        }
        with (self.config.archive_dir / TRIAL_LOG).open("a") as file:
            file.write(json.dumps(row) + "\n")

    def _checkpoint_keepers(self, entry: ArchiveEntry) -> set[str]:
        """Entries whose checkpoints stay: those steering keeps, then up to `max_checkpoints`
        others, active ones by merit before retired ones by merit.

        Only `entry` and entries that still have a checkpoint compete: a deleted one is gone.
        """
        archive = self.archive
        kept = set(self._steering.keep)
        candidates = [
            e
            for e in archive.entries
            if e.exp_id not in kept and (e is entry or e.checkpoint_id or e.mid_checkpoint_id)
        ]
        candidates.sort(key=lambda e: (e.status == "active", archive.merit_of(e)), reverse=True)
        return kept | {e.exp_id for e in candidates[: self.config.max_checkpoints]}

    def _store_checkpoint(self, source: Path, name: str) -> str:
        directory = self.config.checkpoints_dir
        directory.mkdir(parents=True, exist_ok=True)
        partial = directory / f".{name}.tmp"
        shutil.copyfile(source, partial)
        partial.replace(directory / name)
        return name

    def _update_elites(
        self, entry: ArchiveEntry, checkpoint: Path, mid_checkpoint: Path | None = None
    ) -> None:
        """Keeps full checkpoints for the best entries and publishes the best DNA bank."""
        cfg, active = self.config, self.archive.active()
        keep = self._checkpoint_keepers(entry)
        if entry.exp_id in keep:
            entry.checkpoint_id = self._store_checkpoint(
                checkpoint, f"{entry.exp_id}_t{entry.tick:06}.flf"
            )
            if mid_checkpoint is not None:
                tick = int(mid_checkpoint.stem.rsplit("_t", 1)[1])
                entry.mid_checkpoint_id = self._store_checkpoint(
                    mid_checkpoint, f"{entry.exp_id}_t{tick:06}.flf"
                )
                entry.mid_tick = tick
        for known in self.archive.entries:
            if known.exp_id in keep:
                continue
            for name in (known.checkpoint_id, known.mid_checkpoint_id):
                if name:
                    (cfg.checkpoints_dir / name).unlink(missing_ok=True)
            known.checkpoint_id = known.mid_checkpoint_id = known.mid_tick = None

        leader = max(active, key=self.archive.rank_key)
        run_dir = cfg.archive_dir / "runs" / leader.exp_id
        source = run_dir / ORGANISM_DNA_NAME
        if not source.exists():
            source = run_dir / "genomes.flgb"
        if source.exists():
            partial = cfg.archive_dir / f".{GENOME_BANK}.tmp"
            shutil.copyfile(source, partial)
            partial.replace(cfg.archive_dir / GENOME_BANK)
