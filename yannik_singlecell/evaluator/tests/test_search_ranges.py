import json
import random

import pytest

from flutterfly_eval import cli
from flutterfly_eval import search_space as P


def test_spec_covers_known_fields_in_sobol_order():
    keys = [spec["key"] for spec in P.RANGE_SPECS]
    assert [p.name for p in P.PARAMS] == [*keys, "target_pop"]
    assert len(set(keys)) == len(keys)
    for spec in P.RANGE_SPECS:
        assert spec["key"] in P.SIM_CONFIG_FIELDS, spec["key"]
        if spec["kind"] == "choice":
            values = [o["value"] for o in spec["options"]]
            assert all(any(P._same(d, v) for v in values) for d in spec["default"])
        else:
            lo, hi = spec["limits"]
            assert lo <= spec["default"][0] <= spec["default"][1] <= hi, spec["key"]


def test_default_ranges_keep_the_previous_search():
    by_name = {p.name: p for p in P.PARAMS}
    assert by_name["motor_strength"].decode(0.0) == 0.08
    assert by_name["motor_strength"].decode(1.0) == 0.4
    assert by_name["num_oases"].decode(0.1) == 0 and by_name["num_oases"].decode(0.99) == 4
    assert by_name["init_mode"].decode(0.5) == "clonal"
    assert by_name["chirality_scale"].decode(0.5) == 0.0
    assert by_name["chirality_scale"].decode(0.0) == -0.6
    assert by_name["predation"].fixed and by_name["predation"].decode(0.9) is False


def test_custom_ranges_bound_exploration_and_mutation():
    space = P.SearchSpace(
        ranges={
            "motor_strength": [0.2, 0.25],
            "lenia_strength": [1.0, 1.0],
            "sensor_frame": ["cartesian"],
            "predation": [False, True],
            "chirality_scale": [0.0, 0.3, 0.0],
            "food_oasis_count": [3, 5],
        },
        overrides={"food_particles": True, "food_spawn": "moving"},
    )
    configs = [P.propose_config(i, [], space=space).config for i in range(1, 80)]
    rng = random.Random(3)
    configs += [P.mutate(c, rng, space=space) for c in configs]
    for c in configs:
        assert 0.2 <= c["motor_strength"] <= 0.25
        assert c["lenia_strength"] == 1.0
        assert c["sensor_frame"] == "cartesian"
        assert 0.0 <= c["chirality_scale"] <= 0.3
        assert c["food_oasis_count"] in (3, 4, 5) and isinstance(c["food_oasis_count"], int)
    assert {c["predation"] for c in configs} == {False, True}
    # No share at exactly zero: almost every world is chiral.
    assert sum(c["chirality_scale"] == 0 for c in configs) < 10


def test_mutation_pulls_older_parents_into_the_ranges():
    parent = P.propose_config(1, []).config
    parent["motor_strength"] = 0.9
    parent["sensor_frame"] = "polarity"
    for key in ("predation", "predation_ratio", "food_spawn_rate"):
        parent.pop(key, None)
    space = P.SearchSpace(ranges={"motor_strength": [0.1, 0.2], "sensor_frame": ["cartesian"]})
    child = P.mutate(parent, random.Random(0), space=space)
    assert child["motor_strength"] <= 0.2 and child["sensor_frame"] == "cartesian"
    assert child["predation"] is False and "predation_ratio" in child


def test_inactive_levers_do_not_use_up_mutations():
    space = P.SearchSpace()
    config = P.propose_config(1, [], space=space).config
    free = {p.name for p in space.free(config)}
    assert "food_spawn_rate" not in free and "predation_ratio" not in free
    assert "predation" not in free  # pinned off by its default range
    food = P.SearchSpace(overrides={"food_particles": True, "food_spawn": "uniform"})
    config = P.propose_config(1, [], space=food).config
    free = {p.name for p in food.free(config)}
    assert "food_spawn_rate" in free and "food_oasis_count" not in free


def test_ambient_floor_only_without_a_chosen_range():
    plain = [P.propose_config(i, []).config for i in range(1, 60)]
    assert all(c["ambient_energy"] >= P.MIN_AMBIENT_WITHOUT_OASES for c in plain if c["num_oases"] == 0)
    space = P.SearchSpace(ranges={"ambient_energy": [0.001, 0.002], "num_oases": [0]})
    for i in range(1, 20):
        assert P.propose_config(i, [], space=space).config["ambient_energy"] <= 0.002


@pytest.mark.parametrize(
    "key, value",
    [
        ("motor_strength", [0.3, 0.2]),
        ("motor_strength", [0.1, 2.0]),
        ("motor_strength", [0.1]),
        ("sensor_frame", []),
        ("sensor_frame", ["spherical"]),
        ("predation", [0]),
        ("food_oasis_count", [1.5, 3]),
        ("chirality_scale", [-0.5, 0.5, 2.0]),
        ("drag", ["a", 1]),
        ("seed", [1, 2]),
    ],
)
def test_invalid_ranges_are_rejected(key, value):
    with pytest.raises(ValueError):
        P.SearchSpace(ranges={key: value})


def test_cli_reads_ranges(tmp_path):
    path = tmp_path / "ranges.json"
    path.write_text(json.dumps({"drag": [0.6, 0.7], "predation": [True]}))
    args = cli.build_parser().parse_args(["sweep", "--ranges", str(path)])
    space = cli._build_search_space(args)
    assert space.ranges == {"drag": (0.6, 0.7), "predation": (True,)}
    config = P.propose_config(1, [], space=space).config
    assert 0.6 <= config["drag"] <= 0.7 and config["predation"] is True


def test_cli_reads_dashboard_exports(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "format": "flutterfly-sweep-settings",
                "version": 1,
                "energy": "mix",
                "ranges": {"drag": [0.6, 0.7]},
                "world": {"preset": "1m"},
            }
        )
    )
    args = cli.build_parser().parse_args(["sweep", "--ranges", str(path)])
    space = cli._build_search_space(args)
    assert space.ranges == {"drag": (0.6, 0.7)}
    assert space.overrides["food_particles"] is True
    assert space.overrides["replace_energy"] is False
    args = cli.build_parser().parse_args(
        ["sweep", "--ranges", str(path), "--set", "food_particles=false"]
    )
    assert cli._build_search_space(args).overrides["food_particles"] is False
