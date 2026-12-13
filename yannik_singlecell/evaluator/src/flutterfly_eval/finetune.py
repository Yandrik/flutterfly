"""Dedicated DNA Training / Finetuning Engine (`flutterfly-eval finetune`).

Locks a world's physics config (with optional scarcity curriculum ramps across generations),
starts from 1 or more harvested `.flgb` organism DNA packs, and runs outer evolutionary
generations combining Hungarian-aligned neural crossover, symbiotic co-seeding, targeted weight
mutation, organism-mask DNA harvesting, and elite selection — 100% locally on GPU/CPU with zero
VLM calls.

Optimizes either `lifeform` (Behavior-First biological richness) or `butterfly` (local CLIP/SigLIP
+ motion-aligned bilateral symmetry, ALWAYS gated on `lifeform_score` so dead/static artifacts
cannot win).
"""

from __future__ import annotations

import copy
import json
import logging
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import compose_motion_strip
from .dna_lab import (
    GenomeBank,
    harvest_organism_dna,
    load_genome_bank,
    merge_hungarian_crossover,
    merge_symbiotic_dna,
    mutate_genome_bank,
    organism_mask,
    save_genome_bank,
)
from .embedder import (
    Embedder,
    TargetBank,
    build_butterfly_target_bank,
    compute_open_endedness,
    embed_look_and_motion,
)
from .flm import check_tier0, load_flm_sequence
from .lifeform import find_lifeforms
from .scoring import ScoredROI, score_rois
from .search_space import validate_sim_override
from .sim import SimError, SimServer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CurriculumKnob:
    """Linearly ramps a physics lever from `start` at gen 0 to `end` at gen `generations - 1`."""

    key: str
    start: float
    end: float
    is_int: bool = False

    def value_at(self, generation: int, total_generations: int) -> float | int:
        if total_generations <= 1:
            val = self.end
        else:
            t = max(0.0, min(1.0, generation / float(total_generations - 1)))
            val = self.start + t * (self.end - self.start)
        return int(round(val)) if self.is_int else float(f"{val:.6g}")


def parse_curriculum(text: str) -> CurriculumKnob:
    """Parses `KEY:START:END` (e.g. `ambient_energy:0.012:0.005` or `cost_basal:0.008:0.015`)."""
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(f"expected KEY:START:END for --curriculum, got {text!r}")
    key, raw_start, raw_end = (p.strip() for p in parts)
    if not key:
        raise ValueError(f"empty key in --curriculum {text!r}")
    try:
        start = float(raw_start)
        end = float(raw_end)
    except ValueError as err:
        raise ValueError(f"non-numeric start/end in --curriculum {text!r}") from err
    is_int = ("." not in raw_start and "e" not in raw_start.lower()) and (
        "." not in raw_end and "e" not in raw_end.lower()
    )
    # Validate both endpoints against SimConfig schema (allowing unknown A/B/C knobs).
    validate_sim_override(key, int(round(start)) if is_int else start, allow_unknown=True)
    validate_sim_override(key, int(round(end)) if is_int else end, allow_unknown=True)
    return CurriculumKnob(key=key, start=start, end=end, is_int=is_int)


def compute_finetune_fitness(
    lifeform_score: float,
    butterfly_score: float,
    oe_score: float,
    *,
    objective: str = "lifeform",
    min_lifeform_gate: float = 0.25,
) -> float:
    """Finetuning fitness: `lifeform` primary, or `butterfly` ALWAYS gated on `lifeform_score`."""
    lf = max(0.0, float(lifeform_score))
    bf = max(0.0, float(butterfly_score))
    oe = max(0.0, float(oe_score))
    if objective == "lifeform":
        return float(lf + 0.12 * oe + 0.05 * bf)
    if objective == "butterfly":
        gate = float(np.clip(lf / max(min_lifeform_gate, 1e-6), 0.0, 1.0))
        return float(gate * (0.65 * bf + 0.35 * lf + 0.05 * oe))
    raise ValueError(f"unknown objective {objective!r}; expected 'lifeform' or 'butterfly'")


def breed_next_generation(
    elites: Sequence[GenomeBank],
    population: int,
    *,
    mutation_rate: float = 0.05,
    mutation_sigma_i8: float = 3.0,
    max_genomes: int = 512,
    seed: int = 0,
) -> list[tuple[str, GenomeBank]]:
    """Breeds `population` candidate DNA banks from the previous generation's elite banks.

    Combines elitism (slot 0 preserves the top champion), Hungarian-aligned neural crossover,
    symbiotic ecological co-seeding, and multi-scale targeted weight mutations.
    """
    if not elites:
        raise ValueError("breed_next_generation requires at least one elite bank")
    if population < 1:
        raise ValueError(f"population must be >= 1, got {population}")

    candidates: list[tuple[str, GenomeBank]] = [("elite_0", copy.deepcopy(elites[0]))]
    if len(candidates) >= population:
        return candidates[:population]

    # If multiple elites exist, breed Hungarian-aligned crossover + symbiotic co-seeding first.
    if len(elites) >= 2:
        for i in range(len(elites)):
            for j in range(i + 1, len(elites)):
                if len(candidates) >= population:
                    break
                child, _ = merge_hungarian_crossover(
                    elites[i],
                    elites[j],
                    max_genomes=max_genomes,
                    mutation_rate=mutation_rate * 0.8,
                    mutation_sigma_i8=mutation_sigma_i8,
                    seed=seed * 997 + i * 31 + j,
                )
                candidates.append((f"xover_{i}_{j}", child))
            if len(candidates) >= population:
                break

        if len(candidates) < population:
            symb = merge_symbiotic_dna(
                list(elites[:4]),
                max_genomes=max_genomes,
                seed=seed * 733 + 11,
            )
            candidates.append(("symbiotic", symb))

    # Fill remaining slots with targeted weight + trait mutations across fine/medium/bold scales.
    scales = (0.5, 1.0, 1.8, 0.75, 1.35, 2.2)
    idx = 0
    while len(candidates) < population:
        parent = elites[idx % len(elites)]
        scale = scales[idx % len(scales)]
        mutated = mutate_genome_bank(
            parent,
            mutation_rate=min(0.45, mutation_rate * scale),
            mutation_sigma_i8=max(1.0, mutation_sigma_i8 * (0.7 + 0.3 * scale)),
            trait_mutation_sigma=0.025 * scale,
            elite_keep_fraction=0.12,
            crossover_fraction=0.20 if len(parent.entries) >= 2 else 0.0,
            max_genomes=max_genomes,
            seed=seed * 1009 + idx * 17 + 3,
        )
        candidates.append((f"mut_e{idx % len(elites)}_{scale:.2g}x", mutated))
        idx += 1

    return candidates[:population]


@dataclass(frozen=True)
class FinetuneConfig:
    base_config: dict
    seed_dna_paths: tuple[Path, ...]
    out_dir: Path
    work_dir: Path
    gpus: Sequence[int] = (0,)
    generations: int = 5
    population: int = 6
    elites: int = 2
    ticks: int = 4000
    eval_interval: int = 200
    macro_interval: int = 800
    objective: str = "lifeform"
    min_lifeform_gate: float = 0.25
    curriculum: tuple[CurriculumKnob, ...] = ()
    mutation_rate: float = 0.05
    mutation_sigma_i8: float = 3.0
    max_genomes: int = 512
    track_window: int = 10
    base_seed: int = 0
    #: Worlds (seeds) each candidate is run in per generation; its fitness is the mean over them.
    eval_seeds: int = 3

    def __post_init__(self) -> None:
        if not self.seed_dna_paths:
            raise ValueError("at least one --seed-dna .flgb file is required")
        if self.objective not in ("lifeform", "butterfly"):
            raise ValueError(f"objective must be 'lifeform' or 'butterfly', got {self.objective!r}")
        if self.generations < 1 or self.population < 1 or self.elites < 1 or self.eval_seeds < 1:
            raise ValueError("generations, population, elites and eval_seeds must be >= 1")
        if not self.gpus:
            raise ValueError("gpus must not be empty")


@dataclass
class CandidateOutcome:
    generation: int
    candidate_idx: int
    label: str
    seed: int
    fitness: float
    lifeform_score: float
    butterfly_score: float
    oe_score: float
    live_count: int
    roi_count: int
    tier0_code: str
    harvested_bank: GenomeBank | None = None
    best_roi: dict | None = None
    macro_path: Path | None = None
    best_crop: Image.Image | None = None
    motion_strip: Image.Image | None = None
    #: Per-world values behind the means in `fitness` and `lifeform_score`.
    replicate_fitness: list[float] = field(default_factory=list)
    replicate_lifeform: list[float] = field(default_factory=list)

    def summary_json(self) -> dict:
        return {
            "generation": self.generation,
            "candidate_idx": self.candidate_idx,
            "label": self.label,
            "seed": self.seed,
            "fitness": round(self.fitness, 4),
            "lifeform_score": round(self.lifeform_score, 4),
            "replicate_fitness": self.replicate_fitness,
            "replicate_lifeform": self.replicate_lifeform,
            "butterfly_score": round(self.butterfly_score, 4),
            "oe_score": round(self.oe_score, 4),
            "live_count": self.live_count,
            "roi_count": self.roi_count,
            "tier0_code": self.tier0_code,
            "best_roi": self.best_roi,
        }


@dataclass(frozen=True)
class FinetuneResult:
    best_dna_path: Path
    history_path: Path
    best_fitness: float
    best_lifeform_score: float
    best_butterfly_score: float
    generations_completed: int
    history: list[dict] = field(default_factory=list)


class Finetuner:
    """Outer evolutionary DNA optimizer on a locked (or curriculum-ramped) world physics config."""

    def __init__(self, config: FinetuneConfig, sim: SimServer, embedder: Embedder):
        self.config = config
        self.sim = sim
        self.embedder = embedder
        self.bank: TargetBank | None = None

    def _generation_config(self, gen: int, cand_idx: int, seed: int) -> dict:
        cfg = copy.deepcopy(self.config.base_config)
        for knob in self.config.curriculum:
            cfg[knob.key] = knob.value_at(gen, self.config.generations)
        cfg["seed"] = seed
        cfg["preset_name"] = f"ft_g{gen:02d}_c{cand_idx:02d}"
        return cfg

    def _eval_candidate(
        self,
        gen: int,
        cand_idx: int,
        label: str,
        cand_bank: GenomeBank,
        gpu: int,
        gen_work: Path,
    ) -> CandidateOutcome:
        """Mean over `eval_seeds` worlds; DNA and pictures come from the best of those worlds.

        One world is a noisy sample: the same DNA scores very differently from seed to seed. Every
        candidate of a generation is therefore run in the same worlds, and ranked by its mean.
        """
        runs = [
            self._eval_replicate(gen, cand_idx, rep, label, cand_bank, gpu, gen_work)
            for rep in range(self.config.eval_seeds)
        ]
        best = max(runs, key=lambda o: (o.fitness, o.lifeform_score))
        best.replicate_fitness = [round(o.fitness, 4) for o in runs]
        best.replicate_lifeform = [round(o.lifeform_score, 4) for o in runs]
        best.fitness = float(np.mean([o.fitness for o in runs]))
        best.lifeform_score = float(np.mean([o.lifeform_score for o in runs]))
        best.butterfly_score = float(np.mean([o.butterfly_score for o in runs]))
        best.oe_score = float(np.mean([o.oe_score for o in runs]))
        return best

    def _eval_replicate(
        self,
        gen: int,
        cand_idx: int,
        rep: int,
        label: str,
        cand_bank: GenomeBank,
        gpu: int,
        gen_work: Path,
    ) -> CandidateOutcome:
        cfg = self.config
        # The seed depends on the generation and the replicate, not on the candidate.
        seed = (cfg.base_seed * 10_000 + gen * 100 + rep + 1) & 0x7FFF_FFFF
        cand_dir = gen_work / f"c{cand_idx:02d}" / f"r{rep}"
        run_dir = cand_dir / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_bank_path = cand_dir / "seed.flgb"
        save_genome_bank(seed_bank_path, cand_bank)

        world_cfg = self._generation_config(gen, cand_idx, seed)
        config_path = cand_dir / "config.json"
        config_path.write_text(json.dumps(world_cfg))
        exported_bank_path = cand_dir / "exported.flgb"

        try:
            self.sim.run_trial(
                config_path,
                run_dir,
                gpu=gpu,
                ticks=cfg.ticks,
                eval_interval=cfg.eval_interval,
                macro_interval=cfg.macro_interval,
                genome_bank=seed_bank_path,
                export_genome_bank=exported_bank_path,
            )
        except SimError as err:
            log.warning("gen %d cand %d (%s) sim error: %s", gen, cand_idx, label, err)
            return CandidateOutcome(
                gen, cand_idx, label, seed, 0.0, 0.0, 0.0, 0.0, 0, 0, "sim_error", cand_bank
            )

        maps = load_flm_sequence(run_dir)
        verdict = check_tier0(maps)
        live_count = maps[-1].metrics.live_count if maps else 0
        if not verdict:
            return CandidateOutcome(
                gen, cand_idx, label, seed, 0.0, 0.0, 0.0, 0.0, live_count, 0, verdict.code, cand_bank
            )

        checkpoints = {int(p.stem.split("_t")[1]): p for p in run_dir.glob("ckpt_t*.flf")}
        window = maps[-cfg.track_window :]
        rois = find_lifeforms(window, top_k=4)
        scored: list[ScoredROI] = []
        if rois and checkpoints and self.bank is not None:
            scored = score_rois(
                rois, checkpoints, self.sim, self.embedder, self.bank, cand_dir / "crops", gpu
            )

        macro_paths = sorted(run_dir.glob("macro_t*.png"))
        oe_score = 0.0
        if macro_paths:
            macros = []
            for p in macro_paths:
                with Image.open(p) as im:
                    macros.append(im.convert("RGB"))
            traj, _ = embed_look_and_motion(self.embedder, macros)
            oe_score = compute_open_endedness(traj).score

        best = max(
            scored,
            key=lambda s: compute_finetune_fitness(
                s.lifeform_score,
                s.butterfly_score,
                oe_score,
                objective=cfg.objective,
                min_lifeform_gate=cfg.min_lifeform_gate,
            ),
            default=None,
        )
        lf_score = best.lifeform_score if best else (rois[0].lifeform_score if rois else 0.0)
        bf_score = best.butterfly_score if best else 0.0
        fitness = compute_finetune_fitness(
            lf_score,
            bf_score,
            oe_score,
            objective=cfg.objective,
            min_lifeform_gate=cfg.min_lifeform_gate,
        )

        # Harvest organism-mask DNA from the top organism(s)' final checkpoint if available.
        harvested: GenomeBank | None = None
        if checkpoints and rois:
            last_ckpt = checkpoints[max(checkpoints)]
            rois = sorted(rois, key=lambda r: r.lifeform_score, reverse=True)
            masks = [organism_mask(r, maps[-1].width) for r in rois[:2]]
            try:
                res = harvest_organism_dna(last_ckpt, masks, max_genomes=cfg.max_genomes)
                harvested = res.bank
            except (ValueError, RuntimeError, OSError):
                harvested = None
        if harvested is None and exported_bank_path.exists():
            try:
                harvested = load_genome_bank(exported_bank_path)
            except (ValueError, RuntimeError, OSError):
                harvested = None
        if harvested is None:
            harvested = cand_bank

        best_crop = best.best_crop.copy() if best else None
        strip = compose_motion_strip(best.crops, best.ticks) if best else None
        best_roi_json = best.roi.to_json() if best else (rois[0].to_json() if rois else None)
        return CandidateOutcome(
            generation=gen,
            candidate_idx=cand_idx,
            label=label,
            seed=seed,
            fitness=fitness,
            lifeform_score=lf_score,
            butterfly_score=bf_score,
            oe_score=oe_score,
            live_count=live_count,
            roi_count=len(rois),
            tier0_code="passed",
            harvested_bank=harvested,
            best_roi=best_roi_json,
            macro_path=macro_paths[-1] if macro_paths else None,
            best_crop=best_crop,
            motion_strip=strip,
        )

    def run(self) -> FinetuneResult:
        cfg = self.config
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        cfg.work_dir.mkdir(parents=True, exist_ok=True)

        targets_dir = cfg.out_dir / "targets"
        self.sim.render_synthetic(targets_dir, gpu=cfg.gpus[0])
        self.bank = build_butterfly_target_bank(targets_dir, self.embedder)

        seed_banks = [load_genome_bank(p) for p in cfg.seed_dna_paths]
        elite_banks: list[GenomeBank] = list(seed_banks)
        best_overall: CandidateOutcome | None = None
        best_overall_bank: GenomeBank = seed_banks[0]
        history: list[dict] = []

        start = time.monotonic()
        for gen in range(cfg.generations):
            gen_work = cfg.work_dir / f"gen_{gen:02d}"
            shutil.rmtree(gen_work, ignore_errors=True)
            gen_work.mkdir(parents=True, exist_ok=True)

            candidates = breed_next_generation(
                elite_banks,
                cfg.population,
                mutation_rate=cfg.mutation_rate,
                mutation_sigma_i8=cfg.mutation_sigma_i8,
                max_genomes=cfg.max_genomes,
                seed=cfg.base_seed * 100 + gen,
            )

            outcomes: list[CandidateOutcome] = []
            if len(cfg.gpus) > 1 and len(candidates) > 1:
                with ThreadPoolExecutor(max_workers=len(cfg.gpus)) as pool:
                    futs = [
                        pool.submit(
                            self._eval_candidate,
                            gen,
                            idx,
                            label,
                            bank,
                            cfg.gpus[idx % len(cfg.gpus)],
                            gen_work,
                        )
                        for idx, (label, bank) in enumerate(candidates)
                    ]
                    outcomes = [f.result() for f in futs]
            else:
                for idx, (label, bank) in enumerate(candidates):
                    outcomes.append(
                        self._eval_candidate(gen, idx, label, bank, cfg.gpus[0], gen_work)
                    )

            outcomes.sort(key=lambda o: (o.fitness, o.lifeform_score, o.butterfly_score), reverse=True)
            gen_best = outcomes[0]
            if best_overall is None or gen_best.fitness >= best_overall.fitness:
                best_overall = gen_best
                if gen_best.harvested_bank is not None:
                    best_overall_bank = gen_best.harvested_bank

            # Save generation artifacts before cleaning scratch work dir.
            gen_dir = cfg.out_dir / f"gen_{gen:02d}"
            gen_dir.mkdir(parents=True, exist_ok=True)
            if gen_best.harvested_bank is not None:
                save_genome_bank(gen_dir / "best_dna.flgb", gen_best.harvested_bank)
            if gen_best.macro_path and gen_best.macro_path.exists():
                shutil.copyfile(gen_best.macro_path, gen_dir / "macro_final.png")
            if gen_best.best_crop is not None:
                gen_best.best_crop.save(gen_dir / "best_crop.png")
            if gen_best.motion_strip is not None:
                gen_best.motion_strip.save(gen_dir / "motion_strip.png")

            # Select top-E surviving elite banks (always retaining overall champion if all crashed).
            next_elites = [
                o.harvested_bank
                for o in outcomes[: cfg.elites]
                if o.harvested_bank is not None and o.tier0_code == "passed"
            ]
            elite_banks = next_elites if next_elites else [best_overall_bank]

            curriculum_vals = {
                k.key: k.value_at(gen, cfg.generations) for k in cfg.curriculum
            }
            gen_summary = {
                "generation": gen,
                "curriculum": curriculum_vals,
                "best_fitness": round(gen_best.fitness, 4),
                "best_lifeform_score": round(gen_best.lifeform_score, 4),
                "best_butterfly_score": round(gen_best.butterfly_score, 4),
                "best_label": gen_best.label,
                "candidates": [o.summary_json() for o in outcomes],
            }
            history.append(gen_summary)
            log.info(
                "finetune gen %d/%d best=%s fit=%.3f (lifeform=%.3f butterfly=%.3f oe=%.3f rois=%d) [%.0fs]",
                gen + 1,
                cfg.generations,
                gen_best.label,
                gen_best.fitness,
                gen_best.lifeform_score,
                gen_best.butterfly_score,
                gen_best.oe_score,
                gen_best.roi_count,
                time.monotonic() - start,
            )
            shutil.rmtree(gen_work, ignore_errors=True)

        best_dna_path = save_genome_bank(cfg.out_dir / "best_dna.flgb", best_overall_bank)
        history_path = cfg.out_dir / "finetune_history.json"
        history_path.write_text(
            json.dumps(
                {
                    "objective": cfg.objective,
                    "min_lifeform_gate": cfg.min_lifeform_gate,
                    "generations": cfg.generations,
                    "population": cfg.population,
                    "elites": cfg.elites,
                    "eval_seeds": cfg.eval_seeds,
                    "curriculum": [asdict(k) for k in cfg.curriculum],
                    "best_fitness": round(best_overall.fitness, 4) if best_overall else 0.0,
                    "best_lifeform_score": round(best_overall.lifeform_score, 4) if best_overall else 0.0,
                    "best_butterfly_score": round(best_overall.butterfly_score, 4) if best_overall else 0.0,
                    "history": history,
                },
                indent=1,
                allow_nan=False,
            )
        )
        return FinetuneResult(
            best_dna_path=best_dna_path,
            history_path=history_path,
            best_fitness=best_overall.fitness if best_overall else 0.0,
            best_lifeform_score=best_overall.lifeform_score if best_overall else 0.0,
            best_butterfly_score=best_overall.butterfly_score if best_overall else 0.0,
            generations_completed=len(history),
            history=history,
        )
