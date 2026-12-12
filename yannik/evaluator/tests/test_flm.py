import json
import struct
from dataclasses import asdict, replace

import numpy as np
import pytest
from conftest import BINS, blob, world

from flutterfly_eval.flm import (
    FlmError,
    Tier0Metrics,
    check_tier0,
    gini_random,
    load_flm_sequence,
    parse_flm,
)


def soup(count: int, seed: int, tick: int = 200, **metrics):
    xy = np.random.default_rng(seed).random((count, 2)) * 512
    return world([{"x": x, "y": y} for x, y in xy], tick, **metrics)


def test_parses_the_documented_byte_layout():
    """Assembled by hand from `EvalMap::to_bytes` in eval_map.rs, on a non-square map."""
    w, h = 3, 2
    metrics = Tier0Metrics(tick=20, live_count=5, mean_speed=0.5, field_gini=0.25)
    meta = json.dumps(asdict(metrics)).encode()
    f32 = lambda start: struct.pack("<6f", *(start + i for i in range(6)))  # noqa: E731
    data = (
        b"FLM1" + struct.pack("<5I", w, h, 20, 512, len(meta)) + meta
        + f32(0) + struct.pack("<6I", 0, 0xFFFFFFFF, 2, 3, 4, 5) + f32(10) + f32(20)
        + bytes(range(18))
    )  # fmt: skip
    em = parse_flm(data)
    assert (em.width, em.height, em.tick, em.grid_size) == (3, 2, 20, 512)
    assert em.metrics == metrics
    # Bin (x, y) is at y * width + x.
    assert em.density[1, 2] == 5 and em.density.shape == (2, 3)
    assert em.dominant_lineage[0, 1] == 0xFFFFFFFF
    assert em.vx[0, 0] == 10 and em.vy[1, 0] == 23
    assert em.rgb[1, 0].tolist() == [9, 10, 11]
    assert parse_flm(em.to_bytes()).to_bytes() == em.to_bytes()


def test_rejects_damaged_files():
    data = world(blob(100, 100)).to_bytes()
    for bad in (data[:10], data[:-1], data + b"\0", b"FLM2" + data[4:]):
        with pytest.raises(FlmError):
            parse_flm(bad)


def test_null_metrics_are_non_finite():
    em = world(blob(100, 100))
    data = em.to_bytes().replace(b'"mean_speed":0.2', b'"mean_speed":null')
    data = data[:20] + struct.pack("<I", struct.unpack_from("<I", data, 20)[0] + 1) + data[24:]
    assert check_tier0([parse_flm(data)]).code == "non_finite"


def test_sequence_is_ordered_by_tick(tmp_path):
    for tick in (400, 200, 1_000_000):
        path = tmp_path / f"eval_t{tick:06}.flm"
        path.write_bytes(world(blob(99, 99), tick).to_bytes())
    assert [m.tick for m in load_flm_sequence(tmp_path)] == [200, 400, 1_000_000]


@pytest.mark.parametrize("count", [20_000, 250_000, 1_000_000])
def test_gini_baseline_matches_random_placement(count):
    density = np.bincount(
        np.random.default_rng(0).integers(0, BINS * BINS, count), minlength=BINS * BINS
    )
    x = np.sort(density)
    n = len(x)
    measured = ((2 * np.arange(1, n + 1) - n - 1) * x).sum() / (n * x.sum())
    assert gini_random(count / n) == pytest.approx(measured, abs=0.01)


def test_tier0_codes():
    good = [world(blob(100, 100), 200), world(blob(130, 100), 400)]
    assert check_tier0(good).passed
    last = good[-1]

    def code(**metrics):
        changed = replace(last, metrics=replace(last.metrics, **metrics))
        return check_tier0([good[0], changed]).code

    assert check_tier0([]).code == "no_data"
    assert code(non_finite_count=1) == "non_finite"
    assert code(target_pop=100_000) == "extinct"
    assert code(live_count=0, target_pop=0) == "extinct"
    assert code(mean_speed=0.001) == "static"
    assert code(polar_order=0.80, occupied_bin_fraction=0.35) == "flock"
    # A lone crisp organism swimming through empty void is not a global flock.
    assert code(polar_order=0.98, occupied_bin_fraction=0.02) == ""
    assert check_tier0([good[0], replace(good[0], tick=400)]).code == "frozen"


def test_polar_order_defaults_when_missing_from_legacy_flm():
    legacy = json.dumps({
        "tick": 100,
        "live_count": 50,
        "target_pop": 50,
        "births_accepted": 1,
        "deaths_this_tick": 1,
        "non_finite_count": 0,
        "mean_speed": 0.1,
        "mean_energy": 1.0,
        "field_gini": 0.4,
        "occupied_bin_fraction": 0.2,
        "unique_dominant_lineages": 1,
    })
    assert Tier0Metrics.from_json(legacy).polar_order == 0.0


def test_null_genome_neutral_turnover_control_rejected():
    """Empirically matches the Commit F null-genome GPU control (near-zero speed, gray clumps)."""
    rng = np.random.default_rng(7)
    # Neutral birth-death clumps across the torus, near-zero velocity, neutral gray.
    centers = rng.random((80, 2)) * 512
    cells = []
    for cx, cy in centers:
        for dx, dy in rng.normal(0.0, 4.0, (25, 2)):
            cells.append({"x": cx + dx, "y": cy + dy, "rgb": (115, 118, 122), "lineage": 1})
    m0 = world(cells, 200, mean_speed=0.0019, polar_order=0.009)
    m1 = world(cells, 400, mean_speed=0.0019, polar_order=0.009)
    verdict = check_tier0([m0, m1])
    assert not verdict.passed and verdict.code == "static"


@pytest.mark.parametrize("count", [1500, 60_000])
def test_soup_is_rejected_at_any_density_but_clusters_pass(count):
    """A sparse soup has a Gini near 1, far above any fixed threshold."""
    worlds = [soup(count, seed=s, tick=200 * (s + 1)) for s in range(2)]
    assert check_tier0(worlds).code == "soup"
    rest = [{"x": x, "y": y} for x, y in np.random.default_rng(5).random((count // 2, 2)) * 512]
    clustered = world(rest + blob(200, 200, 40, count // 2), 600)
    assert check_tier0([worlds[0], clustered]).passed
