"""Unit tests for the Behavior-First Lifeform Finder (`lifeform.py` + upgraded `roi.py`)."""

from __future__ import annotations

import math

import numpy as np
from conftest import blob, world

from flutterfly_eval.lifeform import find_lifeforms
from flutterfly_eval.roi import RoiConfig, track_rois

TICKS_8 = tuple(200 * i for i in range(1, 9))  # 8 snapshots: 200..1600


def layered_organism(
    cx: float,
    cy: float,
    *,
    radius: float = 20.0,
    count: int = 1600,
    core_rgb: tuple[int, int, int] = (230, 30, 180),
    mantle_rgb: tuple[int, int, int] = (240, 230, 60),
    rim_rgb: tuple[int, int, int] = (40, 210, 240),
    lineage: int = 42,
    vx: float = 0.0,
    vy: float = 0.0,
    swirl: float = 0.0,
    seed: int = 0,
) -> list[dict]:
    """Builds a concentric 3-organ organism (core + mantle + outer rim) like reference images."""
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.random(count))
    ang = math.tau * rng.random(count)
    cells: list[dict] = []
    for ri, ai in zip(r, ang, strict=True):
        dx, dy = float(ri * math.cos(ai)), float(ri * math.sin(ai))
        frac = ri / radius
        rgb = core_rgb if frac < 0.45 else (mantle_rgb if frac < 0.72 else rim_rgb)
        # Optional internal rotational velocity swirl around centroid
        cvx = vx - swirl * (dy / max(radius, 1.0))
        cvy = vy + swirl * (dx / max(radius, 1.0))
        cells.append(
            {
                "x": cx + dx,
                "y": cy + dy,
                "vx": cvx,
                "vy": cvy,
                "rgb": rgb,
                "lineage": lineage,
            }
        )
    return cells


def test_lawn_aware_detects_multi_organ_organism_in_dense_microbial_lawn():
    """Like Screenshot 3: a multi-organ organism inside a dense red+green lawn is detected and scores high."""
    rng = np.random.default_rng(101)
    vx, vy = 0.08, 0.05
    maps = []
    for i, tick in enumerate(TICKS_8):
        # Dense background lawn (~30,000 red & green single cells scattered across 512x512)
        bg_xy = rng.random((30_000, 2)) * 512.0
        lawn = [
            {
                "x": float(x),
                "y": float(y),
                "vx": 0.0,
                "vy": 0.0,
                "rgb": (200, 25, 25) if (k % 2 == 0) else (25, 190, 35),
                "lineage": 1000 + (k % 5),
            }
            for k, (x, y) in enumerate(bg_xy)
        ]
        org = layered_organism(
            180.0 + vx * (tick - TICKS_8[0]),
            220.0 + vy * (tick - TICKS_8[0]),
            radius=22.0,
            count=2200,
            core_rgb=(170, 30, 240),
            mantle_rgb=(245, 245, 180),
            rim_rgb=(40, 230, 240),
            lineage=77,
            vx=vx,
            vy=vy,
            swirl=0.12,
            seed=i,
        )
        maps.append(world(lawn + org, tick))

    rois = find_lifeforms(maps)
    assert len(rois) >= 1
    top = rois[0]
    assert top.persistence >= 7
    assert top.dominant_lineage == 77
    assert top.lifeform_score > 0.50
    assert top.lifeform_breakdown.multi_organ_score > 0.50
    assert top.lifeform_breakdown.distinctness_score > 0.55
    assert top.lifeform_breakdown.color_contrast_vs_surround > 0.40
    assert top.lifeform_breakdown.lineage_contrast_vs_surround > 0.50


def test_relaxed_compactness_accepts_winged_and_filamentous_organisms():
    """Elongated crescent / winged / filamentous bodies survive the relaxed compactness gate."""
    vx, vy = 0.07, 0.02
    maps = []
    for i, tick in enumerate(TICKS_8):
        rng = np.random.default_rng(200 + i)
        cx = 200.0 + vx * (tick - TICKS_8[0])
        cy = 250.0 + vy * (tick - TICKS_8[0])
        cells: list[dict] = []
        # Slender winged / V-shaped filamentous body: extent ~80, true compactness ~0.25 (< 0.40 on all levels)
        ts = np.linspace(-1.0, 1.0, 420)
        for t_val in ts:
            dx = 76.0 * float(t_val) + float(rng.normal(0.0, 0.5))
            dy = 18.0 * abs(float(t_val)) - 9.0 + float(rng.normal(0.0, 0.6))
            rgb = (240, 60, 180) if abs(t_val) < 0.30 else (40, 220, 240)
            cells.append({"x": cx + dx, "y": cy + dy, "vx": vx, "vy": vy, "rgb": rgb, "lineage": 9})
        maps.append(world(cells, tick))

    rois = find_lifeforms(maps)
    assert len(rois) == 1
    assert rois[0].radius / rois[0].extent < 0.40  # would have been rejected by old min_compactness=0.4
    assert track_rois(maps, RoiConfig(min_compactness=0.40)) == []  # confirm old gate rejected it!
    assert rois[0].lifeform_score > 0.45
    assert rois[0].lifeform_breakdown.morphology_score > 0.40


def test_multi_organ_beats_uniform_blob_and_rainbow_confetti():
    """Spatially coherent multi-organ body >> uniform 1-color blob AND >> unstructured rainbow confetti."""
    vx, vy = 0.08, 0.04
    rng = np.random.default_rng(77)

    # 1. Multi-organ layered organism
    org_maps = [
        world(
            layered_organism(
                140 + vx * (t - TICKS_8[0]),
                140 + vy * (t - TICKS_8[0]),
                radius=20,
                count=1800,
                vx=vx,
                vy=vy,
                swirl=0.10,
                seed=i,
            ),
            t,
        )
        for i, t in enumerate(TICKS_8)
    ]

    # 2. Uniform 1-color blob (same trajectory, mass, velocity)
    uni_maps = [
        world(
            blob(
                140 + vx * (t - TICKS_8[0]),
                140 + vy * (t - TICKS_8[0]),
                radius=20,
                count=1800,
                colors=((220, 40, 40),),
                vx=vx,
                vy=vy,
                seed=i,
            ),
            t,
        )
        for i, t in enumerate(TICKS_8)
    ]

    # 3. Unstructured rainbow confetti (same trajectory, mass, velocity — random RGB per cell)
    conf_maps = []
    for i, t in enumerate(TICKS_8):
        base = blob(
            140 + vx * (t - TICKS_8[0]),
            140 + vy * (t - TICKS_8[0]),
            radius=20,
            count=2500,
            vx=vx,
            vy=vy,
            seed=i,
        )
        confetti = [c | {"rgb": tuple(int(v) for v in rng.integers(0, 256, 3))} for c in base]
        conf_maps.append(world(confetti, t))

    org_roi = find_lifeforms(org_maps)[0]
    uni_roi = find_lifeforms(uni_maps)[0]
    conf_roi = find_lifeforms(conf_maps)[0]

    assert org_roi.lifeform_breakdown.multi_organ_score > 0.70
    assert uni_roi.lifeform_breakdown.multi_organ_score < 0.05
    assert conf_roi.lifeform_breakdown.multi_organ_score < 0.08
    assert conf_roi.lifeform_breakdown.color_coherence < 0.25

    assert org_roi.lifeform_score > 0.60
    assert org_roi.lifeform_score > 3.0 * uni_roi.lifeform_score
    assert org_roi.lifeform_score > 3.0 * conf_roi.lifeform_score


def test_transient_three_frame_collision_scores_near_zero():
    """In an 8-snapshot window, a 3-frame collision scores near zero while an 8-frame organism scores high."""
    vx, vy = 0.07, 0.03
    maps = []
    for i, tick in enumerate(TICKS_8):
        cells = layered_organism(
            120 + vx * (tick - TICKS_8[0]),
            120 + vy * (tick - TICKS_8[0]),
            radius=18,
            count=1400,
            lineage=11,
            vx=vx,
            vy=vy,
            seed=i,
        )
        # Transient 3-frame clump appears only in the last 3 frames at (380, 380).
        if i >= 5:
            cells += layered_organism(
                380 + 0.04 * (tick - TICKS_8[5]),
                380,
                radius=18,
                count=1400,
                lineage=22,
                vx=0.04,
                vy=0.0,
                seed=50 + i,
            )
        maps.append(world(cells, tick))

    # `find_lifeforms` (min_persistence=5) rejects the 3-frame splash completely!
    strict_rois = find_lifeforms(maps)
    assert len(strict_rois) == 1
    assert strict_rois[0].dominant_lineage == 11
    assert strict_rois[0].lifeform_score > 0.55

    # Even with `min_persistence=3`, the 3-frame splash scores near zero (< 0.05) vs persistent organism.
    all_rois = track_rois(maps, RoiConfig(min_persistence=3))
    by_lin = {r.dominant_lineage: r for r in all_rois}
    assert 11 in by_lin and 22 in by_lin
    assert by_lin[22].lifeform_score < 0.05
    assert by_lin[11].lifeform_score > 10.0 * by_lin[22].lifeform_score


def _dividing(parent_cells: int, pieces: list[tuple[float, float, float, int]], *, split_at: int, lineage: int):
    """8 snapshots: one body at (250, 250) until `split_at`, then `pieces` of `(dx, dy, radius, cells)`
    that keep drifting apart along their offset."""
    maps = []
    for i, tick in enumerate(TICKS_8):
        if i < split_at:
            radius = 4.0 * math.sqrt(parent_cells / 80.0)
            cells = layered_organism(250, 250, radius=radius, count=parent_cells, lineage=lineage, seed=i)
        else:
            cells = []
            drift = 1.0 + 0.25 * (i - split_at)
            for k, (dx, dy, radius, count) in enumerate(pieces):
                cells += layered_organism(
                    250 + dx * drift, 250 + dy * drift, radius=radius, count=count,
                    lineage=lineage, seed=50 * k + i,
                )  # fmt: skip
        maps.append(world(cells, tick))
    return maps


def _fission_modes(maps) -> set[str]:
    rois = find_lifeforms(maps, min_persistence=4)
    return {ev["mode"] for r in rois for ev in r.lifeform_breakdown.fission_events}


def test_a_body_that_buds_or_splits_is_credited_with_fission():
    # Budding: 2400 cells -> 1750 stay, 650 leave from the parent's edge and drift away.
    bud = _dividing(2400, [(-6, 0, 18.7, 1750), (20, 0, 11.4, 650)], split_at=4, lineage=55)
    bud_rois = find_lifeforms(bud, min_persistence=4)
    events = [ev for r in bud_rois for ev in r.lifeform_breakdown.fission_events]
    assert {ev["mode"] for ev in events} == {"budding"}
    # The split is seen once the two no longer touch, a snapshot or two after it began.
    assert TICKS_8[4] <= events[0]["tick"] <= TICKS_8[6]
    assert events[0]["prev_tick"] == events[0]["tick"] - 200
    assert sorted(events[0]["child_masses"]) == [650.0, 1750.0]
    parent = max(bud_rois, key=lambda r: r.mass)
    assert parent.lifeform_breakdown.fission_count == 1
    # The same body without the split earns less replication credit.
    calm = [world(layered_organism(250, 250, radius=21.9, count=2400, lineage=55, seed=i), t)
            for i, t in enumerate(TICKS_8)]  # fmt: skip
    calm_roi = find_lifeforms(calm, min_persistence=4)[0]
    assert calm_roi.lifeform_breakdown.fission_count == 0
    assert (
        parent.lifeform_breakdown.replication_score
        > calm_roi.lifeform_breakdown.replication_score + 0.2
    )

    # An even split into two halves.
    halves = _dividing(2400, [(-14, 0, 15.5, 1200), (14, 0, 15.5, 1200)], split_at=4, lineage=88)
    assert _fission_modes(halves) == {"binary_fission"}


def test_what_only_looks_like_fission_is_not_counted():
    # Two bodies that were always there.
    apart = [
        world(
            layered_organism(150, 250, radius=20, count=2000, lineage=1, seed=i)
            + layered_organism(220, 250, radius=20, count=2000, lineage=1, seed=30 + i),
            tick,
        )
        for i, tick in enumerate(TICKS_8)
    ]
    assert _fission_modes(apart) == set()

    # A second body shows up next to the first, 60 texels from its center: not out of it.
    arrival = _dividing(2400, [(0, 0, 21.9, 2400), (60, 0, 11.4, 650)], split_at=4, lineage=3)
    assert _fission_modes(arrival) == set()

    # Mass is not conserved: the "daughter" is as heavy as the parent was.
    doubled = _dividing(2400, [(-10, 0, 21.9, 2400), (22, 0, 21.9, 2400)], split_at=4, lineage=4)
    assert _fission_modes(doubled) == set()

    # A split in the newest snapshot has no later snapshot to confirm it.
    late = _dividing(2400, [(-6, 0, 18.7, 1750), (20, 0, 11.4, 650)], split_at=7, lineage=5)
    assert _fission_modes(late) == set()

    # Clusters of a few hundred cells regroup all the time.
    small = _dividing(500, [(-4, 0, 8.5, 360), (10, 0, 5.3, 140)], split_at=4, lineage=6)
    assert _fission_modes(small) == set()


def cluster_soup(seed: int, *, clusters: int = 260, cells: int = 30, rgb=(60, 200, 90)) -> list[dict]:
    """Small clusters of touching cells scattered over the whole world, in new places per seed."""
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    for cx, cy in rng.uniform(0, 512, size=(clusters, 2)):
        r, a = 3.5 * np.sqrt(rng.random(cells)), math.tau * rng.random(cells)
        out += [
            {"x": cx + dx, "y": cy + dy, "rgb": rgb, "lineage": 9}
            for dx, dy in zip(r * np.cos(a), r * np.sin(a), strict=True)
        ]
    return out


def test_pieces_of_cell_soup_are_not_lifeforms():
    """Thresholded soup has compact components in every snapshot, but never the same ones."""
    soup = [world(cluster_soup(i), tick) for i, tick in enumerate(TICKS_8)]
    assert find_lifeforms(soup) == []

    # Soup whose clusters stay put passes the tracker, yet scores far below a real body in it:
    # it is no denser than the soup around it, and it is many pieces, not one.
    still = [world(cluster_soup(0), tick) for tick in TICKS_8]
    with_body = [
        world(cluster_soup(0) + layered_organism(250, 250, radius=22, count=2400, seed=i), tick)
        for i, tick in enumerate(TICKS_8)
    ]
    body = find_lifeforms(with_body)[0]
    assert math.hypot(body.cx - 250, body.cy - 250) < 6
    assert body.lifeform_breakdown.cohesion > 0.9
    assert body.lifeform_breakdown.density_saliency > 0.6
    best_soup = max((r.lifeform_score for r in find_lifeforms(still)), default=0.0)
    assert body.lifeform_score > 0.4 and best_soup < 0.25 * body.lifeform_score


def _shape(kind: str, rng: np.random.Generator, count: int = 1500) -> list[dict]:
    """`count` cells at (250, 250) arranged as a bar, a ring, a disc or a cross."""
    if kind == "bar":
        x, y = rng.uniform(-45, 45, count), rng.normal(0, 3.0, count)
    elif kind == "ring":
        a, r = rng.uniform(0, math.tau, count), rng.normal(26, 2.0, count)
        x, y = r * np.cos(a), r * np.sin(a)
    elif kind == "disc":
        a, r = rng.uniform(0, math.tau, count), 12 * np.sqrt(rng.random(count))
        x, y = r * np.cos(a), r * np.sin(a)
    else:
        u, v = rng.uniform(-36, 36, count), rng.normal(0, 3.0, count)
        flip = rng.random(count) < 0.5
        x, y = np.where(flip, u, v), np.where(flip, v, u)
    return [
        {"x": 250 + dx, "y": 250 + dy, "rgb": (240, 200, 40) if dx > 0 else (40, 120, 240), "lineage": 2}
        for dx, dy in zip(x, y, strict=True)
    ]


def test_a_track_that_changes_outline_every_snapshot_is_dropped():
    """Same place, same mass, but a different shape each time: not one body."""
    rng = np.random.default_rng(3)
    kinds = ("bar", "ring", "disc", "cross")
    changing = [world(_shape(kinds[i % 4], rng), tick) for i, tick in enumerate(TICKS_8)]
    assert find_lifeforms(changing) == []
    # The same bar in every snapshot is one body, and an elongated one.
    steady = [world(_shape("bar", rng), tick) for tick in TICKS_8]
    bar = find_lifeforms(steady)[0]
    assert bar.lifeform_breakdown.body_consistency > 0.6
    assert bar.lifeform_breakdown.morphology_score > 0.3


def test_layout_similarity_allows_turning_but_not_recoloring():
    from flutterfly_eval.lifeform import compute_layout_footprint, layout_similarity

    rng = np.random.default_rng(0)
    dx, dy = rng.normal(0, 6, 4000), rng.normal(0, 6, 4000)
    weight = np.ones(4000)

    def footprint(turn: float, swap: bool = False) -> np.ndarray:
        x = dx * math.cos(turn) - dy * math.sin(turn)
        y = dx * math.sin(turn) + dy * math.cos(turn)
        left = (dx < 0) != swap
        rgb = np.where(left[:, None], (230, 40, 40), (40, 60, 230)).astype(np.uint8)
        return compute_layout_footprint(rgb, weight, x, y, 8.0)

    base = footprint(0.0)
    assert layout_similarity(base, footprint(0.0)) > 0.95
    assert layout_similarity(base, footprint(math.pi / 2)) > 0.85  # turned by a quarter
    assert layout_similarity(base, footprint(0.0, swap=True)) > 0.85  # same as turned by a half
    plain = compute_layout_footprint(np.full((4000, 3), (40, 200, 60), np.uint8), weight, dx, dy, 8.0)
    assert layout_similarity(base, plain) < 0.3  # the organs are gone


def test_replication_needs_births_inside_a_body_that_keeps_its_mass():
    from flutterfly_eval.lifeform import LifeformBreakdown, replication_score, with_young_cell_share

    base = LifeformBreakdown(
        persistence_score=1.0, body_consistency=0.8, cohesion=1.0, body_mass=2000.0,
        body_stability_score=0.8, distinctness_score=0.8, multi_organ_score=0.6,
        agency_dynamics_score=0.4, morphology_score=0.4, mass_retention=1.0, lineage_continuity=1.0,
    )  # fmt: skip
    unknown = replication_score(base)
    inert = with_young_cell_share(base, 0.0)
    renewing = with_young_cell_share(base, 0.30)
    assert inert.replication_score == 0.0
    assert renewing.replication_score > 0.55 > unknown > inert.replication_score
    assert renewing.lifeform_score > inert.lifeform_score
    # Births do not help a body that is dissolving.
    from dataclasses import replace

    fading = with_young_cell_share(replace(base, mass_retention=0.0), 0.30)
    assert fading.replication_score < 0.5 * renewing.replication_score


def test_internal_curl_and_swirl_detected():
    """A rotating/swirling organism earns higher internal_curl & agency_dynamics than a static blob."""
    swirl_maps = [
        world(layered_organism(250, 250, radius=20, count=1600, swirl=0.25, seed=i), t)
        for i, t in enumerate(TICKS_8)
    ]
    still_maps = [
        world(layered_organism(250, 250, radius=20, count=1600, swirl=0.0, seed=i), t)
        for i, t in enumerate(TICKS_8)
    ]
    swirl_roi = find_lifeforms(swirl_maps)[0]
    still_roi = find_lifeforms(still_maps)[0]
    assert swirl_roi.lifeform_breakdown.internal_curl > 0.65
    assert still_roi.lifeform_breakdown.internal_curl < 0.05
    assert swirl_roi.lifeform_breakdown.agency_dynamics_score > still_roi.lifeform_breakdown.agency_dynamics_score + 0.15
