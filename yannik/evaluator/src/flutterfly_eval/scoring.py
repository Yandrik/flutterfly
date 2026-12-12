"""Renders a tracked organism along its path and scores it (shared by sweeps and the M3 gate)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .embedder import Embedder, TargetBank, score_against_target
from .roi import OVERSCAN, TrackedROI
from .sim import CropRequest, SimServer
from .symmetry import align_crop_to_motion, compute_bilateral_symmetry

CROP_SIZE = 384
#: Rendered side length: the same scale as `CROP_SIZE` pixels of the final crop.
RENDER_SIZE = round(CROP_SIZE * OVERSCAN)


@dataclass
class ScoredROI:
    roi: TrackedROI
    ticks: list[int]
    #: Motion-aligned crops, oldest first.
    crops: list[Image.Image]
    #: Means over the crops, so a single lucky frame cannot win.
    symmetry: float
    target_sim: float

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

    Organisms without any checkpointed position are left out.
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
    for _, frames in plan:
        row = []
        for _, heading, request in frames:
            with Image.open(request.out) as image:
                row.append(align_crop_to_motion(image, heading, CROP_SIZE))
        aligned.append(row)
    embeddings = iter(embedder.embed_images([crop for row in aligned for crop in row]))
    return [
        ScoredROI(
            roi=roi,
            ticks=[f[0] for f in frames],
            crops=row,
            symmetry=float(np.mean([compute_bilateral_symmetry(c).score for c in row])),
            target_sim=float(np.mean([score_against_target(next(embeddings), bank) for _ in row])),
        )
        for (roi, frames), row in zip(plan, aligned, strict=True)
    ]
