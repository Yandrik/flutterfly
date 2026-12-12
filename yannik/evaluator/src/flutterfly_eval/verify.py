"""The Milestone 3 gate: the full scoring pipeline must find and prefer a synthetic butterfly."""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .archive import compose_motion_strip, compute_butterfly_score
from .embedder import (
    Embedder,
    build_butterfly_target_bank,
    calibrate_target_score,
    generate_failure_distractors,
    score_against_target,
)
from .flm import check_tier0, load_flm_sequence
from .roi import TrackedROI, track_rois, wrap_delta
from .scoring import score_rois
from .sim import SimServer
from .symmetry import align_crop_to_motion, compute_bilateral_symmetry

MAX_CENTROID_ERROR = 6.0
MAX_HEADING_ERROR_DEG = 12.0
MIN_SYMMETRY = 0.25
SYMMETRY_MARGIN = 0.15
#: Required `target_sim` lead over the best distractor.
TARGET_MARGIN = 0.05
MIN_BUTTERFLY_SCORE = 0.65
MAX_DISTRACTOR_BUTTERFLY_SCORE = 0.10


@dataclass(frozen=True)
class Check:
    name: str
    measured: str
    required: str
    passed: bool


def _load(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _centroid_error(roi: TrackedROI, truth: dict[int, list[float]], grid: float) -> float:
    """Largest distance to the true path, infinite unless every snapshot is covered."""
    path = {tick: (x, y) for tick, x, y in roi.trajectory}
    if path.keys() != truth.keys():
        return math.inf
    return max(
        math.hypot(wrap_delta(path[t][0] - x, grid), wrap_delta(path[t][1] - y, grid))
        for t, (x, y) in truth.items()
    )


def verify_synthetic(
    sim: SimServer, embedder: Embedder, out_dir: Path, gpu: int = 0
) -> list[Check]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Leftovers of an earlier suite must not be picked up by the globs below.
    for name in ("butterflies", "distractors", "sequence", "crops"):
        shutil.rmtree(out_dir / name, ignore_errors=True)
    sim.render_synthetic(out_dir, gpu=gpu)
    truth = json.loads((out_dir / "ground_truth.json").read_text())
    grid = float(truth["grid_size"])
    bank = build_butterfly_target_bank(out_dir, embedder)

    checks: list[Check] = []

    def check(name: str, measured: str, required: str, passed: bool) -> None:
        checks.append(Check(name, measured, required, bool(passed)))

    # 1. Tracking
    maps = load_flm_sequence(out_dir / "sequence")
    verdict = check_tier0(maps)
    check("Tier-0 gate", verdict.code or "passed", "passed", verdict.passed)
    rois = track_rois(maps)
    if not rois:
        check("tracked organisms", "0", ">= 1", False)
        return checks
    path = dict(zip(truth["sequence_ticks"], truth["butterfly_trajectory"], strict=True))
    butterfly = rois[0]
    error = _centroid_error(butterfly, path, grid)
    check(
        "top ROI centroid error", f"{error:.2f} texels", f"< {MAX_CENTROID_ERROR:g}",
        error < MAX_CENTROID_ERROR,
    )  # fmt: skip
    vx, vy = truth["butterfly_velocity"]
    off = math.degrees(abs(wrap_delta(butterfly.heading_rad - math.atan2(vy, vx), math.tau)))
    check(
        "top ROI heading error", f"{off:.2f} deg", f"< {MAX_HEADING_ERROR_DEG:g}",
        off < MAX_HEADING_ERROR_DEG,
    )  # fmt: skip
    cx, cy = truth["distractor_circle_center"]
    circles = [
        r
        for r in rois[1:]
        if math.hypot(wrap_delta(r.cx - cx, grid), wrap_delta(r.cy - cy, grid)) < r.radius
    ]
    circle_score = max((r.score for r in circles), default=0.0)
    check(
        "ROI score vs stationary circle",
        f"{butterfly.score:.3f} vs {circle_score:.3f}" + ("" if circles else " (rejected)"),
        "butterfly higher",
        butterfly.score > circle_score,
    )

    # 2. Symmetry of the tracked, motion-aligned crops
    checkpoints = {
        tick: out_dir / "sequence" / f"ckpt_t{tick:06}.flf" for tick in truth["sequence_ticks"]
    }
    scored = score_rois(
        [butterfly, *circles], checkpoints, sim, embedder, bank, out_dir / "crops", gpu
    )
    tracked, tracked_circles = scored[0], scored[1:]
    compose_motion_strip(tracked.crops, tracked.ticks).save(out_dir / "motion_strip.png")

    circle_images = [_load(out_dir / name) for name in truth["circle_distractors"]]
    noise_images = [_load(out_dir / name) for name in truth["noise_distractors"]]

    def any_heading(image: Image.Image) -> float:
        """Best score over eight headings: distractors have no direction, so grant them all."""
        turns = np.arange(8) * math.pi / 4.0
        return max(compute_bilateral_symmetry(align_crop_to_motion(image, t)).score for t in turns)

    circle_sym = max(*map(any_heading, circle_images), *(s.symmetry for s in tracked_circles))
    noise_sym = max(map(any_heading, noise_images))
    check(
        "S_sym(tracked butterfly)", f"{tracked.symmetry:.3f}", f"> {MIN_SYMMETRY}",
        tracked.symmetry > MIN_SYMMETRY,
    )  # fmt: skip
    for name, other in (("circle", circle_sym), ("noise", noise_sym)):
        check(
            f"S_sym vs best {name}", f"{tracked.symmetry:.3f} vs {other:.3f}",
            f"lead > {SYMMETRY_MARGIN}", tracked.symmetry > other + SYMMETRY_MARGIN,
        )  # fmt: skip

    # 3. Calibrated target similarity & held-out failure-distractor rejection
    def score_batch(images: list[Image.Image]) -> list[tuple[float, float, float]]:
        embs = embedder.embed_images(images)
        rows = []
        for img, emb in zip(images, embs, strict=True):
            margin = score_against_target(emb, bank)
            cal = calibrate_target_score(margin, bank)
            sym = compute_bilateral_symmetry(img)
            rows.append((margin, cal, compute_butterfly_score(cal, sym.raw_score, sym.isolation)))
        return rows

    circle_rows = score_batch(circle_images)
    noise_rows = score_batch(noise_images)
    circle_sims = [r[0] for r in circle_rows] + [s.target_sim for s in tracked_circles]
    for name, sims in (("circle", circle_sims), ("noise", [r[0] for r in noise_rows])):
        check(
            f"target_sim vs best {name}", f"{tracked.target_sim:.3f} vs {max(sims):.3f}",
            f"lead > {TARGET_MARGIN}", tracked.target_sim > max(sims) + TARGET_MARGIN,
        )  # fmt: skip

    check(
        "calibrated butterfly_score",
        f"{tracked.butterfly_score:.3f} (cal={tracked.target_cal:+.2f}, iso={tracked.isolation:.2f})",
        f"> {MIN_BUTTERFLY_SCORE}",
        tracked.butterfly_score > MIN_BUTTERFLY_SCORE,
    )

    # Use unseen seeds (`seed_offset=10_000`) so the check tests generalization, and check both
    # calibrated SigLIP score (non-vacuous even when isolation == 0) and final butterfly_score.
    held_out = generate_failure_distractors(seed_offset=10_000)
    held_out_rows = [r for imgs in held_out.values() for r in score_batch(imgs)]
    all_dist_rows = circle_rows + noise_rows + held_out_rows
    worst_distractor_cal = max(
        [r[1] for r in all_dist_rows] + [s.target_cal for s in tracked_circles],
        default=-1.0,
    )
    check(
        "max held-out distractor target_cal",
        f"{worst_distractor_cal:+.3f}",
        "<= 0.05",
        worst_distractor_cal <= 0.05,
    )
    worst_distractor_bf = max(
        [r[2] for r in all_dist_rows] + [s.butterfly_score for s in tracked_circles],
        default=0.0,
    )
    check(
        "max distractor butterfly_score",
        f"{worst_distractor_bf:.3f}",
        f"< {MAX_DISTRACTOR_BUTTERFLY_SCORE}",
        worst_distractor_bf < MAX_DISTRACTOR_BUTTERFLY_SCORE,
    )
    return checks


def format_checks(checks: list[Check], embedder_name: str) -> str:
    rows = [("check", "measured", "required", "")]
    rows += [(c.name, c.measured, c.required, "PASS" if c.passed else "FAIL") for c in checks]
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    lines = ["  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    good = sum(c.passed for c in checks)
    result = "PASS" if good == len(checks) else "FAIL"
    lines.append(f"\n{result}: {good}/{len(checks)} checks with {embedder_name}")
    return "\n".join(lines)
