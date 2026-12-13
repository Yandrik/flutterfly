"""Genome Atlas storage, reliability and export (no simulator)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from flutterfly_eval.atlas import Atlas, physics_hash, record_world, wilson_lower_bound
from flutterfly_eval.behavior import Behavior
from flutterfly_eval.genome import WorldGenome

CONFIG = {"seed": 1, "grid_size": 512, "target_pop": 100_000, "init_mode": "clonal",
          "turnover_rate": 0.012, "rnn_hidden": 16, "preset_name": "t"}  # fmt: skip


def behavior(**changes) -> Behavior:
    base = dict(
        genome=1, genome_purity=1.0, mass=600.0, radius=18.0, elongation=0.1, compactness=0.8,
        hollowness=0.0, lobes=0, bilateral_sym=0.0, radial_sym=0.0, radial_k=0, tissue_types=2,
        tissue_radial=0.0, tissue_polar=0.0, speed=0.0, body_speed=0.0, straightness=0.0,
        turn_rate=0.0, spin=0.0, area_cv=0.05, pulse_period=0.0, pulse_power=0.0, growth=0.0,
        lifetime=1000, persistence=8, isolation=0.9,
    )  # fmt: skip
    return Behavior(**(base | changes))


GLIDER = behavior(body_speed=0.5, speed=18.0, straightness=0.95)
BLOB = behavior()


def genome(seed: int) -> WorldGenome:
    return WorldGenome.random(np.random.default_rng(seed))


@pytest.fixture
def atlas(tmp_path):
    with Atlas.for_archive(tmp_path) as a:
        yield a


def world_run(atlas, exp_id, dna, seed, structures, status="evaluated", **config):
    cfg = CONFIG | {"seed": seed} | config
    return record_world(
        atlas, exp_id, cfg, {1: dna}, [(b, {"cx": 1.0}, None, 0.5) for b in structures],
        status=status, ticks=1600, shader_hash="abc",
    )  # fmt: skip


def test_physics_hash_ignores_conditions():
    other = CONFIG | {"seed": 9, "grid_size": 1024, "target_pop": 1, "preset_name": "x"}
    assert physics_hash(other) == physics_hash(CONFIG)
    assert physics_hash(CONFIG | {"turnover_rate": 0.02}) != physics_hash(CONFIG)


def test_wilson_bound_prefers_more_evidence():
    assert wilson_lower_bound(0, 0) == 0.0
    assert wilson_lower_bound(1, 1) < wilson_lower_bound(9, 10)
    assert wilson_lower_bound(3, 3) > 0.4


def test_genomes_are_stored_once_and_load_back(atlas):
    dna = genome(0)
    a = atlas.store_genome(dna)
    assert atlas.store_genome(dna) == a == dna.digest()
    assert atlas.load_genome(a).digest() == a
    assert atlas.counts()["genome"] == 1
    hidden = atlas.store_genome(genome(1), keep_weights=False)
    with pytest.raises(FileNotFoundError):
        atlas.load_genome(hidden)


def test_reliability_counts_seeds_and_early_stops(atlas):
    reliable, lucky = genome(1), genome(2)
    for seed in (1, 2, 3):
        world_run(atlas, f"r{seed}", reliable, seed, [GLIDER, BLOB])
    world_run(atlas, "l1", lucky, 1, [GLIDER])
    world_run(atlas, "l2", lucky, 2, [BLOB])
    world_run(atlas, "l3", lucky, 3, [], status="early_stopped")

    hits = atlas.query(["glider"])
    assert [(h.genome_hash, h.seeds_hit, h.seeds_tested) for h in hits] == [
        (reliable.digest(), 3, 3),
        (lucky.digest(), 1, 3),
    ]
    assert hits[0].reliability > hits[1].reliability
    assert atlas.query(["glider"], min_reliability=0.4) == hits[:1]
    # Both classes in the same structure, not across two.
    assert atlas.query(["glider", "blob"]) == []

    summary = {s.name: s for s in atlas.summary()}
    assert summary["glider"].observations == 4
    assert summary["glider"].recipes == 2
    assert summary["glider"].confirmed == 1
    assert summary["blob"].recipes == 2


def test_rerecording_a_trial_replaces_it(atlas):
    dna = genome(3)
    world_run(atlas, "x", dna, 1, [GLIDER, GLIDER])
    world_run(atlas, "x", dna, 1, [BLOB])
    assert atlas.counts()["observation"] == 1
    assert atlas.query(["glider"]) == []


def test_shared_worlds_and_chimeras_are_not_evidence(atlas):
    a, b = genome(4), genome(5)
    chimera = behavior(genome_purity=0.5, body_speed=0.5, straightness=0.95)
    record_world(
        atlas, "s", CONFIG | {"num_genomes": 2}, {1: a, 2: b},
        [(GLIDER, {}, None, None), (behavior(genome=2, body_speed=0.5, straightness=0.95), {},
          None, None), (chimera, {}, None, None)],
        status="evaluated", ticks=1600,
    )  # fmt: skip
    assert atlas.query(["glider"]) == []
    contexts = [atlas.observation(i)["context"] for i in (1, 2, 3)]
    assert contexts == ["shared", "shared", "chimera"]
    assert atlas.observation(3)["recipe_id"] is None
    assert atlas.observation(2)["slot"] == 2


def test_reclassify_rebuilds_labels(atlas):
    world_run(atlas, "g", genome(6), 1, [GLIDER])
    atlas._db.execute("DELETE FROM observation_class")
    assert atlas.query(["glider"]) == []
    assert atlas.reclassify() == 1
    assert len(atlas.query(["glider"])) == 1


def test_export_writes_a_runnable_recipe(atlas, tmp_path):
    dna = genome(7)
    world_run(atlas, "e1", dna, 5, [BLOB])
    world_run(atlas, "e2", dna, 6, [GLIDER], grid_size=1024)
    hit = atlas.query(["glider"])[0]
    genome_path, preset_path = atlas.export_recipe(
        hit.recipe_id, tmp_path / "out", obs_id=hit.best_obs_id
    )
    assert WorldGenome.load(genome_path).digest() == dna.digest()
    preset = json.loads(preset_path.read_text())
    # Conditions of the trial that showed the structure.
    assert preset["seed"] == 6 and preset["grid_size"] == 1024
    assert preset["turnover_rate"] == 0.012
    obs = atlas.observation(hit.best_obs_id)
    assert obs["descriptor"]["speed"] == 18.0
    assert "glider" in obs["classes"]
    with pytest.raises(KeyError):
        atlas.export_recipe(hit.recipe_id + 1, tmp_path / "x")


def test_observations_need_their_trial(atlas):
    with pytest.raises(KeyError):
        atlas.record_observation("missing", GLIDER, {})
