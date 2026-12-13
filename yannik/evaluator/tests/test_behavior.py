"""Behaviour descriptors and rule classes on synthetic eval-map sequences."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import blob, world

from flutterfly_eval.behavior import (
    Behavior,
    fit_oscillation,
    genome_purity,
    measure_behavior,
    profile_symmetry,
    with_copies,
)
from flutterfly_eval.roi import track_rois
from flutterfly_eval.taxonomy import CLASSES, classify, describe, labels

STEP = 160


def disc(cx, cy, radius=18.0, count=700, seed=0, inner=0.0, aspect=1.0, velocity=None, **kw):
    """Cells uniformly in an (elliptic, optionally hollow) disc; `velocity(dx, dy)` per cell."""
    rng = np.random.default_rng(seed)
    r = radius * np.sqrt(rng.uniform((inner / radius) ** 2, 1.0, count))
    a = math.tau * rng.random(count)
    cells = []
    for dx, dy in zip(r * np.cos(a) * aspect, r * np.sin(a) / aspect, strict=True):
        cell = {"x": cx + dx, "y": cy + dy, "rgb": (255, 0, 0) if dx > 0 else (0, 0, 255)}
        if velocity:
            cell["vx"], cell["vy"] = velocity(dx, dy)
        cells.append(cell | kw)
    return cells


def run(frames, step=STEP):
    maps = [world(cells, tick=(i + 1) * step) for i, cells in enumerate(frames)]
    rois = track_rois(maps, top_k=8)
    assert rois, "the tracker found no structure"
    return maps, rois, measure_behavior(maps, rois[0])


def present(b: Behavior) -> set[str]:
    return set(labels(b))


def test_static_disc_is_a_blob():
    _, _, b = run([disc(256, 256, seed=i) for i in range(8)])
    assert b.body_speed < 0.05
    assert b.elongation < 0.2
    assert b.hollowness < 0.3
    assert b.tissue_types == 2
    assert {"blob", "differentiated"} <= present(b)
    assert not present(b) & {"glider", "rotor", "pulsar", "vesicle", "filament"}


def test_straight_mover_is_a_glider():
    frames = [disc(100 + 16 * i, 256, seed=i, vx=0.1) for i in range(8)]
    b = run(frames)[2]
    assert b.speed == pytest.approx(10.0, rel=0.1)
    assert b.straightness > 0.9
    assert abs(b.turn_rate) < 0.1
    assert "glider" in present(b)
    assert "blob" not in present(b)


def test_spinning_disc_is_a_rotor():
    omega = 0.006  # rad per tick, clockwise on screen (+y down)
    frames = [
        disc(256, 256, seed=i, velocity=lambda dx, dy: (-omega * dy, omega * dx)) for i in range(8)
    ]
    _, _, b = run(frames)
    assert b.spin == pytest.approx(omega * 100, rel=0.15)
    assert "rotor" in present(b)
    assert "blob" not in present(b)
    reverse = [
        disc(256, 256, seed=i, velocity=lambda dx, dy: (omega * dy, -omega * dx)) for i in range(8)
    ]
    assert run(reverse)[2].spin < 0


def test_breathing_disc_is_a_pulsar():
    step, period = 80, 640
    frames = [
        disc(256, 256, radius=18 + 5 * math.sin(math.tau * (i + 1) * step / period), seed=i)
        for i in range(14)
    ]
    maps = [world(cells, tick=(i + 1) * step) for i, cells in enumerate(frames)]
    roi = track_rois(maps, top_k=1)[0]
    b = measure_behavior(maps, roi)
    assert b.pulse_period == pytest.approx(period, rel=0.15)
    assert b.pulse_power > 0.6
    assert "pulsar" in present(b)


def test_ring_is_a_vesicle():
    _, _, b = run([disc(256, 256, radius=26, inner=17, count=900, seed=i) for i in range(8)])
    assert b.hollowness > 0.6
    assert "vesicle" in present(b)


def test_rod_is_a_filament_with_a_mirror_axis():
    _, _, b = run([disc(256, 256, radius=16, aspect=2.0, seed=i) for i in range(8)])
    assert b.elongation > 0.85
    assert b.bilateral_sym > 0.8
    assert "filament" in present(b)


def test_profile_symmetry_of_shapes():
    theta = np.arange(64) / 64 * math.tau
    assert profile_symmetry(np.full(64, 10.0)) == (0, 0.0, 0.0, 0)
    lobes, _, radial, k = profile_symmetry(10 + 3 * np.cos(3 * theta))
    assert (lobes, k) == (3, 3)
    assert radial > 0.95
    # A one-sided bulge: mirror-symmetric, not rotationally symmetric.
    _, bilateral, radial, _ = profile_symmetry(10 + 3 * np.exp(np.cos(theta) * 2))
    assert bilateral > 0.95
    assert radial < 0.5


def test_oscillation_fit_ignores_noise_and_trends():
    rng = np.random.default_rng(1)
    ticks = np.arange(16) * 80.0
    assert fit_oscillation(ticks, 100 + rng.normal(0, 1, 16))[1] < 0.3
    assert fit_oscillation(ticks, 100 + 2 * ticks)[1] == 0.0
    period, power = fit_oscillation(ticks, 100 + 20 * np.sin(math.tau * ticks / 400))
    assert period == pytest.approx(400, rel=0.1)
    assert power > 0.9


def test_genome_purity_finds_the_majority():
    genome = np.array([1, 1, 2, 0, 2, 2])
    weight = np.array([1.0, 1.0, 1.0, 5.0, 1.0, 1.0])
    assert genome_purity(genome, weight) == (2, pytest.approx(0.6))
    assert genome_purity(np.zeros(3, int), np.ones(3)) == (0, 0.0)


def test_copies_count_lookalikes_of_the_same_genome():
    frames = [disc(100, 100, seed=i) + disc(400, 400, seed=i + 50) for i in range(8)]
    maps = [world(cells, tick=(i + 1) * STEP) for i, cells in enumerate(frames)]
    rois = track_rois(maps, top_k=8)
    assert len(rois) == 2
    behaviors = with_copies([measure_behavior(maps, r) for r in rois])
    assert [b.copies for b in behaviors] == [1, 1]


def test_classes_and_json_round_trip():
    _, _, b = run([disc(256, 256, seed=i) for i in range(8)])
    assert set(classify(b)) == set(CLASSES)
    restored = Behavior.from_json(b.to_json()).vector()
    assert restored == pytest.approx(b.vector(), rel=1e-3, abs=1e-4, nan_ok=True)
    assert np.isnan(b.vector()).sum() == 2  # fission and fusion are not measured yet
    assert describe({"glider": 0.9, "bilateral": 0.7}) == "bilateral glider"
    assert "butterfly" in labels(b, butterfly_score=0.9)
    chimera = Behavior.from_json(b.to_json() | {"genome_purity": 0.6})
    assert "chimera" in labels(chimera)


def test_blob_helper_structures_are_measured():
    # The colony fixture shared with test_roi: two colours, one lineage.
    maps = [world(blob(256, 256, seed=i), tick=(i + 1) * STEP) for i in range(6)]
    b = measure_behavior(maps, track_rois(maps, top_k=1)[0])
    assert b.genome == 1 and b.genome_purity == 1.0
    assert b.mass > 400
