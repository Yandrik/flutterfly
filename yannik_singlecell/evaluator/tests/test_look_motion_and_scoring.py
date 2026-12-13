"""Tests for Look+Motion macro embeddings, multi-frame symmetry stability, and Dual-Lens Archive."""

from __future__ import annotations

import numpy as np
from conftest import draw_butterfly, draw_circle, draw_noise
from PIL import Image, ImageDraw

from flutterfly_eval.archive import Archive, ArchiveEntry, butterfly_rank_key, lifeform_rank_key
from flutterfly_eval.embedder import (
    MockEmbedder,
    compute_open_endedness,
    embed_look_and_motion,
    make_motion_frame,
)
from flutterfly_eval.scoring import aggregate_multiframe_symmetry
from flutterfly_eval.symmetry import BACKGROUND, compute_principal_axis_heading


def _frame_with_dot(cx: int, cy: int, size: int = 128) -> Image.Image:
    im = Image.new("RGB", (size, size), BACKGROUND)
    d = ImageDraw.Draw(im)
    d.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=(220, 80, 240))
    return im


def test_look_and_motion_separates_living_dynamics_from_frozen_crystal():
    embedder = MockEmbedder()
    frozen = [_frame_with_dot(96, 64)] * 5
    migrating = [_frame_with_dot(24 + 18 * i, 64) for i in range(5)]
    # Notice migrating[-1] == frozen[-1] == dot at (96, 64): identical final static look!

    traj_frozen, e_frozen = embed_look_and_motion(embedder, frozen, motion_weight=0.35)
    traj_moving, e_moving = embed_look_and_motion(embedder, migrating, motion_weight=0.35)

    assert traj_frozen.shape == (5, 384)
    assert traj_moving.shape == (5, 384)
    assert float(e_frozen.max()) == 0.0
    assert float(e_moving.mean()) > 0.01

    # Frozen crystal has zero OE; migrating sequence has high OE.
    oe_frozen = compute_open_endedness(traj_frozen)
    oe_moving = compute_open_endedness(traj_moving)
    assert oe_frozen.score < 1e-5
    assert oe_moving.score > 0.05

    # Even though final static appearance is IDENTICAL, Look+Motion separates living vs frozen!
    dist = 1.0 - float(np.dot(traj_frozen[-1], traj_moving[-1]))
    assert dist > 0.08


def test_motion_frame_captures_leading_and_trailing_edges():
    a = _frame_with_dot(40, 64)
    b = _frame_with_dot(64, 64)
    m_img, energy = make_motion_frame(a, b)
    arr = np.asarray(m_img)
    assert energy > 0.01
    # Leading edge around x=64 is bright in R; trailing wake around x=40 is bright in B.
    assert arr[64, 64, 0] > 100 and arr[64, 64, 2] < 20
    assert arr[64, 40, 2] > 100 and arr[64, 40, 0] < 20


def test_multiframe_symmetry_stability_crushes_single_lucky_frame():
    consistent_raw, consistent_gated, stab_good = aggregate_multiframe_symmetry(
        [0.48, 0.50, 0.46, 0.49], [0.95, 0.96, 0.94, 0.95]
    )
    lucky_raw, lucky_gated, stab_bad = aggregate_multiframe_symmetry(
        [-0.02, 0.01, 0.48, 0.00], [0.95, 0.95, 0.95, 0.95]
    )
    assert stab_good > 0.92
    assert consistent_raw > 0.44 and consistent_gated > 0.42
    assert stab_bad < 0.35
    assert lucky_raw < 0.05 and lucky_gated < 0.05


def test_principal_axis_heading_is_deterministic_without_cherry_picking():
    im = Image.new("RGB", (192, 192), BACKGROUND)
    d = ImageDraw.Draw(im)
    d.ellipse([40, 80, 152, 112], fill=(230, 80, 200))
    h1 = compute_principal_axis_heading(im)
    h2 = compute_principal_axis_heading(im)
    assert h1 == h2
    # Horizontal ellipse -> major axis near 0 or pi.
    assert abs(np.sin(h1)) < 0.1
    # Noise/circle returns finite heading cleanly.
    assert np.isfinite(compute_principal_axis_heading(draw_noise(128)))
    assert np.isfinite(compute_principal_axis_heading(draw_circle(128)))
    assert np.isfinite(compute_principal_axis_heading(draw_butterfly(128)))


def test_dual_lens_archive_merit_and_leaderboards(tmp_path):
    archive = Archive(tmp_path, "mock")

    def vec(angle: float) -> np.ndarray:
        v = np.zeros(8, dtype=np.float32)
        v[:2] = np.cos(angle), np.sin(angle)
        return v

    # Entry A: rich multi-organ lifeform (non-butterfly), high lifeform_score + OE
    a = ArchiveEntry(
        "exp-00001",
        lifeform_score=0.82,
        target_cal=0.05,
        symmetry_score=0.05,
        oe_score=0.22,
        best_roi={"cx": 10.0, "score": 0.7, "crop_isolation": 0.6, "raw_symmetry": 0.05, "lifeform_score": 0.82},
    )
    # Entry B: modest lifeform with strong butterfly shape
    b = ArchiveEntry(
        "exp-00002",
        lifeform_score=0.45,
        target_cal=0.90,
        symmetry_score=0.55,
        oe_score=0.10,
        best_roi={"cx": 20.0, "score": 0.5, "crop_isolation": 0.95, "raw_symmetry": 0.55, "lifeform_score": 0.45},
    )
    # Entry C: weak 1-color blob
    c = ArchiveEntry(
        "exp-00003",
        lifeform_score=0.12,
        target_cal=0.0,
        symmetry_score=0.0,
        oe_score=0.04,
        best_roi={"cx": 30.0, "score": 0.2, "crop_isolation": 0.9, "raw_symmetry": 0.0, "lifeform_score": 0.12},
    )
    for i, e in enumerate((a, b, c)):
        archive.submit(e, vec(i * 0.9))

    # Primary Behavior-First leaderboard puts rich lifeform A first!
    lf_board = archive.leaderboard("lifeform")
    assert [e.exp_id for e in lf_board] == ["exp-00001", "exp-00002", "exp-00003"]
    assert lifeform_rank_key(a) > lifeform_rank_key(b) > lifeform_rank_key(c)

    # Secondary Butterfly Lens leaderboard puts butterfly B first!
    bf_board = archive.leaderboard("butterfly")
    assert bf_board[0].exp_id == "exp-00002"
    assert butterfly_rank_key(b) > butterfly_rank_key(a)

    # Rich lifeform A beats weak blob C on archive niche merit!
    assert a.merit > c.merit
