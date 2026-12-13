"""Renders tracked lifeforms along their path and computes secondary CLIP/SigLIP butterfly scores.

100% local GPU/CPU execution — zero VLM calls. Moving organisms are aligned strictly to their
tracked motion axis; slow/hovering organisms use a single fixed principal-inertia body axis
(never 8-angle symmetry cherry-picking!). Multi-frame symmetry stability is enforced so single
lucky frames cannot inflate `butterfly_score`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import (
    LIFEFORM_PASS,
    MIN_BUTTERFLY_FRAMES,
    compute_butterfly_score,
    compute_organism_score,
)
from .dna_lab import load_checkpoint_cells, young_cell_share
from .embedder import Embedder, TargetBank, calibrate_target_score, score_against_target
from .lifeform import with_young_cell_share
from .roi import OVERSCAN, TrackedROI
from .sim import CropRequest, SimServer
from .symmetry import (
    align_crop_to_motion,
    compute_bilateral_symmetry,
    compute_principal_axis_heading,
)

CROP_SIZE = 384
#: Rendered side length: the same scale as `CROP_SIZE` pixels of the final crop.
RENDER_SIZE = round(CROP_SIZE * OVERSCAN)


@dataclass
class ScoredROI:
    roi: TrackedROI
    ticks: list[int]
    #: Motion-aligned (or fixed principal-axis aligned when slow) crops, oldest first.
    crops: list[Image.Image]
    #: Multi-frame stability-weighted bilateral symmetry score.
    symmetry: float
    target_sim: float
    #: Pre-isolation multi-frame stable bilateral symmetry.
    raw_symmetry: float = 0.0
    #: Multi-frame symmetry stability factor in [0, 1] (penalizes single-frame symmetry spikes).
    symmetry_stability: float = 1.0
    #: Absolute calibrated target score: 0.0 = distractor ceiling, 1.0 = synthetic butterfly.
    target_cal: float = 0.0
    #: Mean crop isolation in [0, 1] (0 for full-frame wallpaper / soup).
    isolation: float = 1.0
    #: Primary Behavior-First biological richness score in [0, 1] (lawn-aware, NOT void-gated).
    lifeform_score: float = 0.0
    #: Legacy Stage-1 discrete organism quality score in [0, 1].
    organism_score: float = 0.0
    #: Secondary local CLIP/SigLIP + motion-aligned bilateral butterfly score in ~[0, 1+].
    butterfly_score: float = 0.0

    @property
    def best_crop(self) -> Image.Image:
        return self.crops[-1]


def _prepare_crop(task: tuple[Path, float]):
    path, heading = task
    with Image.open(path) as image:
        crop = align_crop_to_motion(image, heading, CROP_SIZE)
    return crop, compute_bilateral_symmetry(crop)


def aggregate_multiframe_symmetry(
    raw_scores: Sequence[float], isolations: Sequence[float]
) -> tuple[float, float, float]:
    """Aggregates per-frame bilateral symmetry requiring multi-frame consistency.

    Returns `(stable_raw_symmetry, stable_gated_symmetry, stability_factor)`.
    A single lucky symmetric frame among asymmetric frames gets strongly damped via both the
    median blend and the variance-based stability factor.
    """
    if not raw_scores:
        return 0.0, 0.0, 0.0
    arr = np.asarray(raw_scores, dtype=np.float64)
    iso_mean = float(np.mean(isolations)) if isolations else 1.0
    if len(arr) == 1:
        # Single frame cannot demonstrate temporal symmetry stability.
        raw = float(arr[0])
        stab = 0.75 if raw > 0.0 else 1.0
        stable_raw = raw * stab if raw > 0.0 else raw
        return stable_raw, max(0.0, stable_raw) * iso_mean if stable_raw > 0 else stable_raw * iso_mean, stab

    pos = np.maximum(arr, 0.0)
    mean_pos = float(pos.mean())
    median_pos = float(np.median(pos))
    std_raw = float(arr.std())
    if mean_pos <= 1e-6:
        mean_raw = float(arr.mean())
        return mean_raw, mean_raw * iso_mean, 1.0

    consistency = float(np.clip(1.0 - std_raw / max(mean_pos + 0.08, 0.12), 0.15, 1.0))
    # Require that at least half the frames show positive symmetry (median_pos > 0).
    robust_pos = 0.55 * mean_pos + 0.45 * median_pos
    stable_raw = float(robust_pos * consistency)
    stable_gated = float(stable_raw * iso_mean)
    return stable_raw, stable_gated, consistency


def annotate_replication(
    rois: Sequence[TrackedROI], checkpoints: Mapping[int, Path], map_width: int = 256
) -> None:
    """Reads cell ages from the checkpoints and updates each organism's replication and score.

    Eval maps carry no ages, so the tracker alone cannot see births. For every tracked snapshot
    that still has a checkpoint, this counts the share of cells inside the body mask that were
    born since the previous snapshot; the median over snapshots becomes `young_cell_share`.
    """
    loaded: dict[int, object] = {}
    for roi in rois:
        shares: list[float] = []
        ticks = [tick for tick, _, _ in roi.trajectory]
        for k, (tick, mask) in enumerate(zip(ticks, roi.masks, strict=False)):
            if tick not in checkpoints or k == 0 or len(mask) == 0:
                continue
            if tick not in loaded:
                try:
                    loaded[tick] = load_checkpoint_cells(checkpoints[tick])
                except (ValueError, OSError, RuntimeError):
                    loaded[tick] = None
            if loaded[tick] is None:
                continue
            share, count = young_cell_share(loaded[tick], mask, map_width, ticks[k] - ticks[k - 1])
            if count:
                shares.append(share)
        if shares:
            roi.lifeform_breakdown = with_young_cell_share(
                roi.lifeform_breakdown, float(np.median(shares))
            )
            roi.lifeform_score = roi.lifeform_breakdown.lifeform_score


def score_rois(
    rois: Sequence[TrackedROI],
    checkpoints: Mapping[int, Path],
    sim: SimServer,
    embedder: Embedder,
    bank: TargetBank,
    work_dir: Path,
    gpu: int = 0,
    max_frames: int = 4,
    *,
    cpu: Executor | None = None,
) -> list[ScoredROI]:
    """Crops every lifeform at its newest `max_frames` checkpointed positions and scores it.

    - Primary score: `roi.lifeform_score` (from Behavior-First tracking).
    - Secondary butterfly lens: local CLIP/SigLIP synthetic butterfly target similarity +
      motion-aligned (or single fixed principal-axis aligned when slow) multi-frame stable
      bilateral symmetry. Never uses 8-angle per-frame symmetry cherry-picking.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    annotate_replication(rois, checkpoints)
    plan: list[tuple[TrackedROI, list[tuple[int, float, CropRequest]]]] = []
    for i, roi in enumerate(rois):
        frames = [
            (
                tick,
                heading,
                CropRequest(
                    checkpoints[tick],
                    cx,
                    cy,
                    roi.zoom,
                    work_dir / f"roi{i}_t{tick:06}.png",
                    RENDER_SIZE,
                ),
            )
            for (tick, cx, cy), heading in zip(roi.trajectory, roi.headings, strict=True)
            if tick in checkpoints
        ][-max_frames:]
        if frames:
            plan.append((roi, frames))
    if not plan:
        return []
    sim.render_crops([f[2] for _, frames in plan for f in frames], work_dir / "crops.json", gpu)

    # For slow/hovering organisms, pick ONE fixed principal-inertia axis from the newest frame
    # instead of cherry-picking 8 symmetry angles per frame.
    tasks: list[tuple[Path, float]] = []
    for roi, frames in plan:
        slow = roi.displacement < 0.5 * roi.radius
        fixed_heading: float | None = None
        if slow:
            with Image.open(frames[-1][2].out) as ref_img:
                fixed_heading = compute_principal_axis_heading(ref_img)
        for _, heading, request in frames:
            tasks.append((request.out, fixed_heading if fixed_heading is not None else heading))

    prepare = cpu.map if cpu is not None else map
    prepared = list(prepare(_prepare_crop, tasks))
    embeddings = iter(embedder.embed_images([crop for crop, _ in prepared]))
    out: list[ScoredROI] = []
    offset = 0
    for roi, frames in plan:
        group = prepared[offset : offset + len(frames)]
        offset += len(frames)
        row = [crop for crop, _ in group]
        sym_metrics = [metrics for _, metrics in group]
        isolations = [m.isolation for m in sym_metrics]
        raw_scores = [m.raw_score for m in sym_metrics]
        stable_raw_sym, stable_sym, sym_stability = aggregate_multiframe_symmetry(
            raw_scores, isolations
        )
        isolation = float(np.mean(isolations))
        # The lower quartile over snapshots: the organism has to look the part in nearly every
        # snapshot, so one or two lucky frames out of four do not carry the score.
        sims = [score_against_target(next(embeddings), bank) for _ in row]
        target_sim = float(np.quantile(sims, 0.25))
        target_cal = calibrate_target_score(target_sim, bank)
        org_score = compute_organism_score(roi.score, isolation)
        bf_score = compute_butterfly_score(target_cal, stable_raw_sym, isolation)
        if len(row) < MIN_BUTTERFLY_FRAMES or roi.lifeform_score < LIFEFORM_PASS:
            bf_score = 0.0
        out.append(
            ScoredROI(
                roi=roi,
                ticks=[f[0] for f in frames],
                crops=row,
                symmetry=stable_sym,
                raw_symmetry=stable_raw_sym,
                symmetry_stability=sym_stability,
                target_sim=target_sim,
                target_cal=target_cal,
                isolation=isolation,
                lifeform_score=roi.lifeform_score,
                organism_score=org_score,
                butterfly_score=bf_score,
            )
        )
    return out
