import json
import random

import pytest
from test_sweep import FakeSim, check_files, sweep_config

from flutterfly_eval import search_space as P
from flutterfly_eval import steering as S
from flutterfly_eval.archive import Archive, ArchiveEntry
from flutterfly_eval.embedder import MockEmbedder
from flutterfly_eval.sweep import STATUS_FILE, TRIAL_LOG, Sweep


def scored(i, lifeform=0.0, butterfly=0.0, organism=0.0, oe=0.0, live=1000, craft=0.0):
    config = P.propose_config(i, []).config
    return ArchiveEntry(
        f"exp-{i:05}", lifeform_score=lifeform, lifeform_breakdown={}, butterfly_score=butterfly,
        organism_score=organism, oe_score=oe, live_count=live, config=config, craft_score=craft,
    )  # fmt: skip


def test_default_objective_matches_the_entry_properties():
    entry = scored(1, lifeform=0.5, butterfly=0.4, organism=0.5, oe=0.3)
    assert S.DEFAULT_OBJECTIVE.selection_score(entry) == entry.selection_score == 0.5
    assert S.DEFAULT_OBJECTIVE.merit(entry) == entry.merit == pytest.approx(0.5 + 0.3 * 0.3)
    row = {"lifeform_score": 0.5, "lifeform_breakdown": {}, "butterfly_score": 0.4}
    assert S.DEFAULT_OBJECTIVE.rank_key(row)[0] == 0.5


def test_entries_from_before_the_lifeform_score_keep_their_old_fitness():
    old = ArchiveEntry("exp-00001", butterfly_score=0.4, organism_score=0.5)
    assert old.selection_score == pytest.approx(0.7)
    assert S.DEFAULT_OBJECTIVE.rank_key({"butterfly_score": 0.4, "organism_score": 0.5})[0] == (
        pytest.approx(0.7)
    )
    # A body the finder scored 0 stays at 0: its butterfly tag must not lift it.
    assert scored(2, butterfly=0.4, organism=0.5).selection_score == 0.0


def test_objectives_rank_differently():
    body = scored(1, lifeform=0.6)
    wings = scored(2, lifeform=0.3, butterfly=0.5)
    blob = scored(3, organism=0.9)
    restless = scored(4, oe=0.3)
    crafty = scored(5, lifeform=0.2, craft=1.0)
    best = {
        name: max((body, wings, blob, restless, crafty), key=objective.merit).exp_id
        for name, objective in S.OBJECTIVES.items()
    }
    assert best == {
        "lifeform": body.exp_id,
        "butterfly": wings.exp_id,
        "organism": blob.exp_id,
        "open_ended": restless.exp_id,
        "crafter": crafty.exp_id,
    }


def test_parse_steering():
    steering = S.parse_steering(
        {
            "objective": {"name": "organism", "butterfly": 0.2},
            "parents": ["exp-00002", "exp-00002", "exp-00009"],
            "boost": {"exp-00003": 0.5, "exp-00004": 0},
            "ban": ["exp-00009"],
            "explore_fraction": 0.5,
            "resources": 20,
            "pop_min": 100,
            "pop_goal": 0,
        }
    )
    assert steering.objective == S.Objective(
        "organism", lifeform=0.0, butterfly=0.2, organism=1.0, oe_share=0.4
    )
    # A custom objective from before the lifeform score keeps its meaning.
    assert S.parse_objective({"name": "custom", "butterfly": 1.0, "organism": 0.6}).lifeform == 0.0
    assert steering.parents == ("exp-00002",)  # deduplicated, and a banned entry is no parent
    assert steering.boost == {"exp-00003": 0.5}
    assert steering.pop_goal is None
    assert S.parse_steering(steering.to_json()) == steering
    assert S.parse_steering({}) == S.NO_STEERING
    assert S.parse_objective("open_ended") is not None


@pytest.mark.parametrize(
    "data",
    [
        [],
        {"objective": {"butterfly": -1}},
        {"objective": {"lifeform": 11}},
        {"objective": {"oe_share": 2}},
        {"parents": "exp-00001"},
        {"boost": {"exp-00001": 99}},
        {"explore_fraction": 1.5},
        {"resources": 101},
        {"pop_min": 10, "pop_max": 5},
    ],
)
def test_parse_steering_rejects(data):
    with pytest.raises(ValueError):
        S.parse_steering(data)


def test_resources_and_population_fit():
    scarce, default, rich = (S.resource_overrides(level) for level in (0, 50, 100))
    assert default == {"ambient_energy": 0.006, "oasis_power": 0.06}
    assert scarce["ambient_energy"] == pytest.approx(0.0006)
    assert rich["oasis_power"] == pytest.approx(0.6)
    # A pinned supply survives exploration and mutation, also without oases.
    space = P.SearchSpace(overrides=scarce)
    assert P.propose_config(3, [], space=space).config["ambient_energy"] == 0.0006

    assert S.population_fit(123, None) == 1.0
    assert S.population_fit(1000, 1000) == 1.0
    assert S.population_fit(500, 1000) == S.population_fit(2000, 1000) == 0.5
    assert S.population_fit(0, 1000) == 0.0


def test_steering_file_keeps_the_last_good_state(tmp_path):
    file = S.SteeringFile(tmp_path / S.STEER_FILE)
    assert file.read() is S.NO_STEERING
    file.path.write_text(json.dumps({"parents": ["exp-00001"]}))
    good = file.read()
    assert good.parents == ("exp-00001",) and file.read() is good
    file.path.write_text("{broken")
    assert file.read() is good
    file.path.unlink()
    assert file.read() is S.NO_STEERING


def test_pinned_parents_boosts_and_goal_steer_proposals(tmp_path):
    entries = [scored(i, lifeform=i / 10) for i in range(1, 9)]
    pinned = [entries[0]]
    children = [P.propose_config(i, entries, pinned=pinned, explore_fraction=0.0) for i in range(1, 30)]
    # Also inside the initial exploration phase, every child descends from the pinned entry.
    assert {c.parent_exp_id for c in children} == {entries[0].exp_id}
    assert all(c.generation == 1 for c in children)

    archive = Archive(tmp_path, "mock")
    archive.entries = entries
    archive.boosts = {entries[0].exp_id: 5.0}
    assert max(entries, key=archive.merit_of) is entries[0]
    rng = random.Random(1)
    picks = {
        P.select_parent(entries, rng, objective=S.Objective(oe_share=0.0), score=archive.selection_of).exp_id
        for _ in range(40)
    }
    assert entries[0].exp_id in picks

    archive.boosts = {}
    archive.pop_goal = 4000
    entries[2].live_count = 4000
    assert max(entries, key=archive.merit_of) is entries[2]
    assert archive.retire({entries[2].exp_id, "exp-99999"}) == [entries[2].exp_id]
    assert entries[2] not in archive.active()


def test_sweep_follows_steer_json(tmp_path):
    config, sim = sweep_config(tmp_path, trials=12), FakeSim()
    Sweep(config, sim, MockEmbedder()).run()
    data = check_files(config)
    assert data["objective"]["name"] == "lifeform"
    status = json.loads((config.archive_dir / STATUS_FILE).read_text())
    assert (status["state"], status["finished"], status["running"]) == ("finished", 12, [])

    active = [e["exp_id"] for e in data["entries"] if e["status"] == "active"]
    parent, banned = active[0], active[1]
    (config.archive_dir / S.STEER_FILE).write_text(
        json.dumps(
            {
                "objective": "organism",
                "parents": [parent],
                "ban": [banned],
                "explore_fraction": 0.0,
                "resources": 0,
            }
        )
    )
    sim.configs.clear()
    Sweep(config, sim, MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    by_id = {e["exp_id"]: e for e in data["entries"]}
    assert data["objective"]["name"] == "organism"
    assert by_id[banned]["status"] == "retired"
    assert all(c["ambient_energy"] == 0.0006 and c["oasis_power"] == 0.006 for c in sim.configs)
    # `trials.jsonl` also lists the trials that were rejected or stopped early.
    rows = [json.loads(line) for line in (config.archive_dir / TRIAL_LOG).read_text().splitlines()]
    new = [row for row in rows if int(row["exp_id"][4:]) > 12]
    assert len(new) == 12 and all(row["parent_exp_id"] == parent for row in new)


def test_population_range_keeps_trials_out_of_the_archive(tmp_path):
    config = sweep_config(tmp_path, trials=6)
    config.archive_dir.mkdir()
    (config.archive_dir / S.STEER_FILE).write_text(json.dumps({"pop_min": 10_000_000}))
    Sweep(config, FakeSim(), MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    assert data["entries"] == [] and data["total_evaluated"] == 6
    status = json.loads((config.archive_dir / STATUS_FILE).read_text())
    assert status["out_of_range"] + data["total_early_stopped"] == 6
