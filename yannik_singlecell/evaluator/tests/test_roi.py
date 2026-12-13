import math

import numpy as np
import pytest
from conftest import blob, world

from flutterfly_eval.archive import LIFEFORM_PASS

from flutterfly_eval.roi import (
    FRAME_MARGIN,
    OVERSCAN,
    RoiConfig,
    circular_centroid,
    count_color_regions,
    label_periodic,
    segment,
    track_rois,
    wrap_delta,
)

TICKS = (200, 350, 500, 650)


def swim(x, y, vx, vy, ticks=TICKS, **kwargs):
    """A moving blob: list of cells per tick."""
    return [
        blob(x + vx * (t - ticks[0]), y + vy * (t - ticks[0]), vx=vx, vy=vy, **kwargs)
        for t in ticks
    ]


def frames(*organisms, ticks=TICKS):
    return [
        world([c for organism in organisms for c in organism[i]], t) for i, t in enumerate(ticks)
    ]


def test_periodic_labels_join_across_every_edge_and_corner():
    mask = np.zeros((16, 16), bool)
    mask[0, 5] = mask[15, 6] = True  # diagonal across the y seam
    mask[8, 0] = mask[8, 15] = True  # straight across the x seam
    mask[0, 0] = mask[15, 15] = True  # corner to corner
    mask[4, 8] = True
    labels, count = label_periodic(mask)
    assert count == 4
    assert labels[0, 5] == labels[15, 6]
    assert labels[8, 0] == labels[8, 15]
    assert labels[0, 0] == labels[15, 15]
    assert len({labels[0, 5], labels[8, 0], labels[0, 0], labels[4, 8]}) == 4
    assert label_periodic(np.zeros((4, 4), bool))[1] == 0


def test_circular_centroid_is_exact_for_lopsided_weights():
    xs, ys = np.array([250.0, 254.0, 3.0]), np.array([10.0, 10.0, 12.0])
    cx, cy = circular_centroid(xs, ys, np.array([1.0, 1.0, 6.0]), 256, 256)
    assert cx == pytest.approx((250 + 254 + 6 * 259) / 8 % 256)
    assert cy == pytest.approx((10 + 10 + 72) / 8)


def test_organism_on_the_torus_corner_stays_whole():
    (part,) = segment(world(blob(2, 510)))
    assert math.hypot(wrap_delta(part.cx - 2, 512), wrap_delta(part.cy - 510, 512)) < 1.5
    assert part.mass == pytest.approx(600, abs=15)
    assert part.radius == pytest.approx(18, abs=2.5)
    assert part.extent < 24


def test_tracks_velocity_heading_and_position_across_the_seam():
    vx, vy = 0.22 * math.cos(-0.65), 0.22 * math.sin(-0.65)
    (roi,) = track_rois(frames(swim(470, 30, vx, vy)))
    assert roi.persistence == 4
    assert (roi.track_vx, roi.track_vy) == pytest.approx((vx, vy), abs=0.005)
    assert roi.heading_rad == pytest.approx(-0.65, abs=0.03)
    assert roi.displacement == pytest.approx(0.22 * 450, abs=1.5)
    for tick, x, y in roi.trajectory:
        assert 0 <= x < 512 and 0 <= y < 512
        assert abs(wrap_delta(x - 470 - vx * (tick - 200), 512)) < 1.5
        assert abs(wrap_delta(y - 30 - vy * (tick - 200), 512)) < 1.5
    # The final crop (view divided by the overscan) contains the whole organism with a margin.
    assert 512 / roi.zoom / OVERSCAN / 2 == pytest.approx(roi.extent * FRAME_MARGIN)


def test_headings_follow_a_curved_path():
    path = [(200, 200), (235, 200), (260, 225), (260, 260)]
    steps = [(35, 0), (25, 25), (0, 35), (0, 35)]
    maps = [
        world(blob(x, y, vx=dx / 150, vy=dy / 150), t)
        for (x, y), (dx, dy), t in zip(path, steps, TICKS, strict=True)
    ]
    (roi,) = track_rois(maps)
    assert roi.headings[0] == pytest.approx(0.0, abs=0.1)
    assert roi.headings[-1] == pytest.approx(math.pi / 2, abs=0.1)


def test_moving_organism_outranks_a_stationary_one():
    rois = track_rois(frames(swim(380, 380, 0, 0, seed=1), swim(100, 100, 0.15, 0.1)))
    assert len(rois) == 2
    assert rois[0].displacement > 50 and rois[0].score > 1.5 * rois[1].score


def test_coherence_gate_rejects():
    # A one-colored disc is listed, but far below the same disc with two organs and below the
    # line that makes a lifeform. `min_color_regions=2` hides it altogether.
    uniform = swim(150, 150, 0.1, 0.1, colors=((255, 0, 0),))
    good = swim(150, 150, 0.1, 0.1)
    (plain,), (organs,) = track_rois(frames(uniform)), track_rois(frames(good))
    assert plain.lifeform_score < LIFEFORM_PASS < 0.5 < organs.lifeform_score
    assert track_rois(frames(uniform), RoiConfig(min_color_regions=2)) == []

    mixed = [[c | {"lineage": 1 + i} for i, c in enumerate(cells)] for cells in good]
    assert track_rois(frames(mixed)) == []

    assert track_rois(frames(good)[:2]) == []  # two snapshots
    assert track_rois([*frames(good), world(blob(400, 400), 800)]) == []  # died out
    # Too large to be one body. Its one-colored density ripples are listed, near zero.
    thin = track_rois(frames(swim(150, 150, 0.1, 0.1, radius=100, count=20_000)))
    assert all(r.radius < 20 and r.lifeform_score < 0.3 * LIFEFORM_PASS for r in thin)

    handful = swim(150, 150, 0.1, 0.1, radius=5, count=40)
    assert track_rois(frames(handful)) == []
    assert track_rois(frames(handful), RoiConfig(min_mass=0))

    pulsing = [blob(150, 150, r, int(2 * r * r)) for r in (10, 30, 10, 30)]
    maps = [world(c, t) for c, t in zip(pulsing, TICKS, strict=True)]
    assert track_rois(maps, RoiConfig(max_area_ratio=20)) == []


def test_void_margin_separates_islands_from_bumps_in_a_carpet():
    xy = np.random.default_rng(3).random((150_000, 2)) * 512
    carpet = [{"x": x, "y": y, "lineage": 3} for x, y in xy]
    bump = blob(256, 256, count=2500)
    level = (1.0, 1.8)
    part = max(segment(world(carpet + bump), level=level), key=lambda c: c.mass)
    assert part.void_margin_ratio > 0.15
    assert part.void_empty_fraction < 0.20
    (island,) = segment(world(bump))
    assert island.void_margin_ratio < 0.01
    assert island.void_empty_fraction > 0.95
    assert part.void_margin_ratio > 10 * island.void_margin_ratio


def test_dense_carpet_bump_is_rejected_by_track_rois():
    """Strict void-only mode rejects carpet bumps, while lawn-aware mode requires distinct structure."""
    rng = np.random.default_rng(11)
    moving_bump = swim(200, 200, 0.12, 0.08, count=3500)
    carpet_frames = []
    for t, bump_cells in zip(TICKS, moving_bump, strict=True):
        xy = rng.random((120_000, 2)) * 512
        carpet = [{"x": x, "y": y, "lineage": 7, "rgb": (200, 20, 20)} for x, y in xy]
        carpet_frames.append(world(carpet + bump_cells, t))
    # Strict void-only mode (`lawn_aware=False`) rejects embedded carpet bumps.
    assert track_rois(carpet_frames, RoiConfig(lawn_aware=False, max_void_margin_ratio=1.0)) == []
    # Even in lawn-aware mode, a uniform same-color/same-lineage ripple in a dense carpet is rejected.
    same_bump = swim(200, 200, 0.12, 0.08, count=1200, colors=((200, 20, 20),), lineage=7)
    same_frames = []
    for t, bump_cells in zip(TICKS, same_bump, strict=True):
        xy = rng.random((120_000, 2)) * 512
        carpet = [{"x": x, "y": y, "lineage": 7, "rgb": (200, 20, 20)} for x, y in xy]
        same_frames.append(world(carpet + bump_cells, t))
    assert all(r.lifeform_score < LIFEFORM_PASS for r in track_rois(same_frames))
    assert track_rois(same_frames, RoiConfig(min_color_regions=2)) == []
    # The exact same organism floating in empty void is tracked cleanly.
    rois = track_rois(frames(moving_bump))
    assert len(rois) == 1 and rois[0].void_empty_fraction > 0.95


@pytest.mark.parametrize("grid", [512, 1024])
def test_void_empty_gate_is_grid_invariant_in_sparse_dust(grid):
    """5% per-texel dust keeps an organism tracked at both 512^2 and 1024^2."""
    rng = np.random.default_rng(17)
    scale = grid / 512.0
    moving = swim(
        200 * scale,
        200 * scale,
        0.12 * scale,
        0.08 * scale,
        radius=18.0 * scale,
        count=int(600 * scale * scale),
    )
    dust_count = int(0.05 * grid * grid)
    dust_frames = []
    for t, cells in zip(TICKS, moving, strict=True):
        xy = rng.random((dust_count, 2)) * grid
        dust = [{"x": x, "y": y, "lineage": 99, "rgb": (100, 100, 100)} for x, y in xy]
        dust_frames.append(world(dust + cells, t, grid=grid))
    rois = track_rois(dust_frames)
    assert len(rois) == 1
    assert rois[0].void_empty_fraction > 0.70


def test_color_regions():
    weights = np.ones(300)
    flat = np.tile([[200, 30, 30]], (300, 1))
    assert count_color_regions(flat, weights) == 1
    shaded = flat * np.linspace(0.6, 1.2, 300)[:, None]
    assert count_color_regions(shaded, weights) == 1
    two = flat.copy()
    two[:100] = (30, 200, 60)
    assert count_color_regions(two, weights) == 2
    two[:50] = (40, 60, 230)
    assert count_color_regions(two, weights) == 3
    speck = flat.copy()
    speck[:10] = (30, 200, 60)
    assert count_color_regions(speck, weights) == 1
    assert count_color_regions(np.zeros((0, 3)), np.zeros(0)) == 0


def test_confetti_is_one_region():
    """Random per-cell colors are not organs: spatial smoothing blends them."""
    rng = np.random.default_rng(1)
    cells = [c | {"rgb": tuple(rng.integers(0, 256, 3))} for c in blob(200, 200, 20, 4000)]
    (part,) = segment(world(cells))
    assert part.color_regions == 1


def test_a_one_colored_body_in_a_lawn_is_not_a_lifeform():
    """The lawn's cells inside the mask used to count as a second organ."""
    rng = np.random.default_rng(5)

    def in_lawn(body):
        maps = []
        for t, cells in zip(TICKS, body, strict=True):
            xy = rng.random((60_000, 2)) * 512
            lawn = [{"x": x, "y": y, "lineage": 7, "rgb": (40, 210, 40)} for x, y in xy]
            maps.append(world(lawn + cells, t))
        return maps

    for count in (800, 3000):  # as dense as the lawn's denser spots, and clearly denser
        (plain,) = track_rois(in_lawn(swim(200, 200, 0.12, 0.08, count=count, colors=((230, 30, 200),))))
        (organs,) = track_rois(in_lawn(swim(200, 200, 0.12, 0.08, count=count)))
        assert plain.color_regions == 1 and organs.color_regions == 2
        assert plain.lifeform_breakdown.multi_organ_score == 0.0
        assert plain.lifeform_score < LIFEFORM_PASS < 0.5 < organs.lifeform_score
