"""Renders a tracked organism along its path and scores it (shared by sweeps and the M3 gate)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import compute_butterfly_score, compute_organism_score
from .embedder import Embedder, TargetBank, calibrate_target_score, score_against_target
from .roi import OVERSCAN, TrackedROI
from .sim import CropRequest, SimServer
from .symmetry import align_crop_to_best_axis, align_crop_to_motion, compute_bilateral_symmetry

CROP_SIZE = 384
#: Rendered side length: the same scale as `CROP_SIZE` pixels of the final crop.
RENDER_SIZE = round(CROP_SIZE * OVERSCAN)


@dataclass
class ScoredROI:
    roi: TrackedROI
    ticks: list[int]
    #: Motion-aligned (or best-axis aligned when nearly stationary) crops, oldest first.
    crops: list[Image.Image]
    #: Means over the crops, so a single lucky frame cannot win.
    symmetry: float
    target_sim: float
    #: Pre-isolation bilateral symmetry so `compute_butterfly_score` applies isolation once.
    raw_symmetry: float = 0.0
    #: Absolute calibrated target score: 0.0 = distractor ceiling, 1.0 = synthetic butterfly.
    target_cal: float = 0.0
    #: Mean crop isolation in [0, 1] (0 for full-frame wallpaper / soup).
    isolation: float = 1.0
    #: Stage-1 discrete organism quality score in [0, 1].
    organism_score: float = 0.0
    #: Stage-2 calibrated butterfly score in ~[0, 1+].
    butterfly_score: float = 0.0

    @property
    def best_crop(self) -> Image.Image:
        return self.crops[-1]


def score_rois(
    rois: Sequence[TrackedROI],
    checkpoints: Mapping[int, Path],
    sim: SimServer,
    embedder: Embedder,
    bank: TargetBank,
    work_dir: Path,
    gpu: int = 0,
    max_frames: int = 4,
) -> list[ScoredROI]:
    """Crops every organism at its newest `max_frames` checkpointed positions and scores it.

    Organisms without any checkpointed position are left out. Moving organisms align to their
    motion axis; slow/hovering organisms (`displacement < radius`) align to their strongest
    bilateral symmetry axis so stationary polyfit heading noise does not zero them out.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    plan: list[tuple[TrackedROI, list[tuple[int, float, CropRequest]]]] = []
    for i, roi in enumerate(rois):
        frames = [
            (tick, heading, CropRequest(
                checkpoints[tick], cx, cy, roi.zoom, work_dir / f"roi{i}_t{tick:06}.png",
                RENDER_SIZE,
            ))
            for (tick, cx, cy), heading in zip(roi.trajectory, roi.headings, strict=True)
            if tick in checkpoints
        ][-max_frames:]  # fmt: skip
        if frames:
            plan.append((roi, frames))
    if not plan:
        return []
    sim.render_crops([f[2] for _, frames in plan for f in frames], work_dir / "crops.json", gpu)

    aligned: list[list[Image.Image]] = []
    for roi, frames in plan:
        slow = roi.displacement < roi.radius
        row = []
        for _, heading, request in frames:
            with Image.open(request.out) as image:
                if slow:
                    crop, _ = align_crop_to_best_axis(image, CROP_SIZE)
                    row.append(crop)
                else:
                    row.append(align_crop_to_motion(image, heading, CROP_SIZE))
        aligned.append(row)
    embeddings = iter(embedder.embed_images([crop for row in aligned for crop in row]))
    out: list[ScoredROI] = []
    for (roi, frames), row in zip(plan, aligned, strict=True):
        sym_metrics = [compute_bilateral_symmetry(c) for c in row]
        symmetry = float(np.mean([m.score for m in sym_metrics]))
        raw_symmetry = float(np.mean([m.raw_score for m in sym_metrics]))
        isolation = float(np.mean([m.isolation for m in sym_metrics]))
        target_sim = float(np.mean([score_against_target(next(embeddings), bank) for _ in row]))
        target_cal = calibrate_target_score(target_sim, bank)
        org_score = compute_organism_score(roi.score, isolation)
        # Pass `raw_symmetry` so `isolation` is applied once rather than squared.
        bf_score = compute_butterfly_score(target_cal, raw_symmetry, isolation)
        out.append(
            ScoredROI(
                roi=roi,
                ticks=[f[0] for f in frames],
                crops=row,
                symmetry=symmetry,
                raw_symmetry=raw_symmetry,
                target_sim=target_sim,
                target_cal=target_cal,
                isolation=isolation,
                organism_score=org_score,
                butterfly_score=bf_score,
            )
        )
    return out
