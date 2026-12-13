"""Minerals, materials & crafting: settings, metrics, the crafter objective and the archive."""

import hashlib
import json
import random
import re
import struct
from pathlib import Path

import numpy as np
import pytest
from test_sweep import FakeSim, check_files, sweep_config

from flutterfly_eval import cli
from flutterfly_eval import materials as M
from flutterfly_eval import search_space as P
from flutterfly_eval import steering as S
from flutterfly_eval.archive import Archive, ArchiveEntry
from flutterfly_eval.embedder import MockEmbedder
from flutterfly_eval.sweep import TRIAL_LOG, Sweep

CONFIG_RS = Path(__file__).resolve().parents[2] / "crates" / "sim-core" / "src" / "config.rs"

#: `MaterialsConfig::default()` as the simulator writes it (materials_plan.md 8.3).
MATERIALS_DEFAULT = {
    "enabled": False, "auto": False, "num_minerals": 8, "num_materials": 16,
    "recipe_seed": None, "arity_probs": [0.7, 0.25, 0.05], "arity_bonus": [1.1, 1.2, 1.3],
    "a_max": 2.0, "max_tier": 6, "tier_bias": 1.0, "lock_max_bits": 6,
    "lock_inherit_share": 0.5, "lock_forbid": True, "enzyme_founder_density": 0.2,
    "mineral_spawn_rate": 0.002, "deposit_count": 2, "deposit_radius": 4.0,
    "craft_cost_base": 0.05, "energy_per_unit": 1.0, "max_stack": 4, "share_enabled": True,
    "material_offset": 1.0, "offset_floor": 0.05, "enzyme_mutation_rate": 0.015625,
    "enzyme_cost": 0.0003,
}  # fmt: skip


def struct_fields(name: str) -> list[str]:
    text = CONFIG_RS.read_text()
    body = re.search(rf"pub struct {name} \{{(.*?)\n\}}", text, re.S).group(1)
    return re.findall(r"^\s*pub (\w+):", body, re.M)


# -- settings ------------------------------------------------------------------------------------


@pytest.mark.skipif(not CONFIG_RS.exists(), reason="needs the Rust sources next to the evaluator")
def test_schema_follows_config_rs():
    assert set(struct_fields("MaterialsConfig")) == P.MATERIAL_FIELDS == set(MATERIALS_DEFAULT)
    assert set(struct_fields("SimConfig")) == P.SIM_CONFIG_FIELDS | P._MANAGED_FIELDS


def test_materials_overrides_are_validated():
    assert P.parse_override("materials.mineral_spawn_rate=0.004") == (
        "materials.mineral_spawn_rate",
        0.004,
    )
    assert P.parse_override("materials.enabled=true", allow_unknown=False)[1] is True
    assert P.parse_override("materials.num_minerals=12", allow_unknown=False)[1] == 12
    assert P.parse_override("materials.recipe_seed=null", allow_unknown=False)[1] is None
    assert P.parse_override("materials.arity_probs=[1, 0, 0]", allow_unknown=False)[1] == [
        1.0, 0.0, 0.0,
    ]  # fmt: skip
    key, value = P.parse_override('materials={"enabled": true, "max_tier": 3}', allow_unknown=False)
    assert (key, value) == ("materials", {"enabled": True, "max_tier": 3})
    # Unknown sub-keys pass through like other unknown fields, unless the schema is strict.
    assert P.parse_override("materials.future_knob=2")[1] == 2
    with pytest.raises(ValueError, match="unknown MaterialsConfig field"):
        P.parse_override("materials.future_knob=2", allow_unknown=False)


@pytest.mark.parametrize(
    "text",
    [
        "materials.num_minerals=0",
        "materials.num_minerals=16",
        "materials.num_minerals=2.5",
        "materials.max_tier=9",
        "materials.lock_max_bits=33",
        "materials.energy_per_unit=0",
        "materials.energy_per_unit=11",
        "materials.enzyme_cost=0.02",
        "materials.a_max=0.5",
        "materials.mineral_spawn_rate=-1",
        "materials.enabled=1",
        "materials.recipe_seed=-1",
        "materials.arity_probs=[0, 0, 0]",
        "materials.arity_bonus=[1.0, 1.2, 1.3]",
        "materials.arity_bonus=[1.1, 1.2]",
        "materials=[1]",
        'materials={"max_tier": 0}',
    ],
)
def test_invalid_materials_overrides_are_rejected(text):
    with pytest.raises(ValueError):
        P.parse_override(text)


def test_strict_schema_accepts_a_materials_checkpoint_header(tmp_path):
    config = P.propose_config(1, []).config | {
        "food_background_rate": 0.00002,
        "materials": MATERIALS_DEFAULT | {"enabled": True, "num_minerals": 5},
    }
    meta = json.dumps({"config": config, "adapter_name": "Fake"}).encode()
    path = tmp_path / "world.flf"
    path.write_bytes(b"FLF1" + struct.pack("<I", len(meta)) + meta)
    structural, overrides = P.load_preset_overrides(path, allow_unknown=False)
    assert structural["grid_size"] == 512
    assert overrides["materials"]["num_minerals"] == 5
    space = P.SearchSpace(overrides=overrides, strict_schema=True)
    proposal = P.propose_config(1, [], space=space).config
    assert proposal["materials"]["enabled"] is True and proposal["materials"]["num_minerals"] == 5
    bad = config | {"materials": MATERIALS_DEFAULT | {"num_minerals": 99}}
    meta = json.dumps({"config": bad}).encode()
    path.write_bytes(b"FLF1" + struct.pack("<I", len(meta)) + meta)
    with pytest.raises(ValueError, match="num_minerals"):
        P.load_preset_overrides(path, allow_unknown=False)


#: Of configs proposed and mutated by the search space before materials existed (commit 8098afc).
NO_MATERIALS_DIGEST = "89179d068b4c092ce3dbc98f10d0f4062173212794d5a354ae3e7bf7cbe957a9"


def test_a_sweep_without_materials_is_unchanged():
    out = []
    spaces = (
        P.SearchSpace(),
        P.SearchSpace(
            ranges={"motor_strength": [0.1, 0.3], "predation": [True, False]},
            overrides={"food_particles": True, "food_spawn": "moving"},
        ),
    )
    for space in spaces:
        configs = [P.propose_config(i, [], space=space).config for i in range(1, 30)]
        active = [
            ArchiveEntry(f"exp-{i:05d}", lifeform_score=(i % 7) / 7, lifeform_breakdown={}, config=c)
            for i, c in enumerate(configs, 1)
        ]
        props = [P.propose_config(i, active, space=space, explore_trials=8) for i in range(30, 70)]
        rng = random.Random(5)
        muts = [P.mutate(c, rng, space=space) for c in configs]
        out.append([configs, [(p.config, p.parent_exp_id, p.dna_merge_op) for p in props], muts])
        assert not any("materials" in c for c in configs + muts)
    digest = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    assert digest == NO_MATERIALS_DIGEST
    assert P.SearchSpace().params is P.PARAMS
    assert all(p.requires != "materials" for p in P.PARAMS)


def test_materials_search_space():
    assert [s["key"] for s in P.MATERIAL_RANGE_SPECS] == [p.name for p in P.MATERIAL_PARAMS]
    assert {p.name for p in P.MATERIAL_PARAMS} == {
        "materials.num_minerals", "materials.max_tier", "materials.mineral_spawn_rate",
        "materials.craft_cost_base", "materials.energy_per_unit", "materials.enzyme_cost",
        "materials.lock_max_bits", "materials.enzyme_founder_density",
    }  # fmt: skip
    for spec in P.MATERIAL_RANGE_SPECS:
        sub = spec["key"].removeprefix("materials.")
        assert sub in P.MATERIAL_FIELDS and spec["requires"] == "materials"
        lo, hi = spec["limits"]
        assert lo <= spec["default"][0] <= spec["default"][1] <= hi
        # The limits are values the simulator accepts.
        for value in (lo, hi):
            P.validate_material_field(sub, int(value) if spec["kind"] == "int" else value)

    space = P.SearchSpace(materials=True, ranges={"materials.max_tier": [3, 4]})
    assert len(space.params) == len(P.PARAMS) + len(P.MATERIAL_PARAMS)
    configs = [P.propose_config(i, [], space=space).config for i in range(1, 40)]
    rng = random.Random(1)
    configs += [P.mutate(c, rng, space=space) for c in configs]
    for c in configs:
        m = c["materials"]
        assert m["enabled"] is True and "a_max" not in m
        assert 3 <= m["max_tier"] <= 4 and isinstance(m["max_tier"], int)
        assert 3 <= m["num_minerals"] <= 12
        assert 0.0005 <= m["mineral_spawn_rate"] <= 0.008
        assert not any(key.startswith("materials.") for key in c)
        for key, value in m.items():
            P.validate_material_field(key, value, allow_unknown=False)
    assert len({c["materials"]["num_minerals"] for c in configs}) > 3
    free = {p.name for p in space.free(configs[0])}
    assert "materials.craft_cost_base" in free

    # An older parent without materials is pulled into the materials space.
    plain = P.propose_config(1, []).config
    child = P.mutate(plain, random.Random(2), space=space)
    assert child["materials"]["enabled"] is True and "num_minerals" in child["materials"]


def test_materials_overrides_pin_levers():
    space = P.SearchSpace(
        materials=True,
        overrides={"materials.num_minerals": 4, "materials": {"craft_cost_base": 0.2}},
    )
    free = {p.name for p in space.free({"materials": {"enabled": True}})}
    assert "materials.num_minerals" not in free and "materials.craft_cost_base" not in free
    assert "materials.max_tier" in free
    rng = random.Random(0)
    configs = [P.propose_config(i, [], space=space).config for i in range(1, 10)]
    configs += [P.mutate(c, rng, space=space) for c in configs]
    assert all(c["materials"]["num_minerals"] == 4 for c in configs)
    assert all(c["materials"]["craft_cost_base"] == 0.2 for c in configs)
    # A pinned `enabled = false` keeps materials off, and their levers stay put.
    off = P.SearchSpace(materials=True, overrides={"materials.enabled": False})
    config = P.propose_config(1, [], space=off).config
    assert config["materials"]["enabled"] is False
    assert not any(p.requires == "materials" for p in off.free(config))


def test_materials_ranges_need_materials():
    assert P.validate_range("materials.max_tier", [2, 5]) == (2, 5)
    with pytest.raises(ValueError):
        P.validate_range("materials.max_tier", [0, 5])
    with pytest.raises(ValueError):
        P.validate_range("materials.a_max", [2, 2])
    with pytest.raises(ValueError, match="materials on"):
        P.SearchSpace(ranges={"materials.max_tier": [2, 5]})


def test_cli_turns_materials_on(tmp_path):
    def space(*flags):
        return cli._build_search_space(cli.build_parser().parse_args(["sweep", *flags]))

    assert space().materials is False
    assert space("--materials").materials is True
    assert space("--objective", "crafter").materials is True
    assert space("--objective", "crafter", "--no-materials").materials is False
    over = space("--set", "materials.mineral_spawn_rate=0.004")
    assert over.materials is False and over.overrides == {"materials.mineral_spawn_rate": 0.004}
    ranges = tmp_path / "ranges.json"
    ranges.write_text(json.dumps({"materials.num_minerals": [2, 4]}))
    assert space("--ranges", str(ranges)).ranges == {"materials.num_minerals": (2, 4)}
    assert space("--ranges", str(ranges)).materials is True
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {"format": "flutterfly-sweep-settings", "version": 1, "energy": "fields",
             "ranges": {"drag": [0.6, 0.7]}, "world": {}, "materials": True}
        )
    )  # fmt: skip
    assert space("--ranges", str(settings)).materials is True
    assert space("--ranges", str(settings), "--no-materials").materials is False


# -- metrics -------------------------------------------------------------------------------------

TREE = {
    "recipe_seed": 42,
    "items": [],
    "summary": {"num_minerals": 3, "num_materials": 4, "s_max": 3.0, "max_a_raw": 1.331,
                "a_max": 2.0, "deepest_tier": 3, "first_step_bonus": 1.5, "unused_minerals": 0},
}  # fmt: skip


def metrics_line(tick, **materials):
    base = {"tick": tick, "live_count": 1000, "target_pop": 1000, "births_accepted": 0,
            "deaths_this_tick": 0, "non_finite_count": 0, "mean_speed": 0.2, "mean_energy": 1.0,
            "field_gini": 0.3, "occupied_bin_fraction": 0.2, "unique_dominant_lineages": 3}  # fmt: skip
    return base | materials


def write_run(run_dir, lines, tree=TREE, torn=False):
    run_dir.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (run_dir / M.METRICS_FILE).write_text(text + ('{"tick": 9' if torn else ""))
    if tree is not None:
        (run_dir / M.TREE_FILE).write_text(json.dumps(tree))


def crafting_lines(ticks=(200, 400, 600, 800)):
    lines = []
    for i, tick in enumerate(ticks):
        lines.append(
            metrics_line(
                tick, materials_discovered=min(i, 3), max_tier_crafted=min(i, 2),
                material_energy_share=0.1 * i, crafts_per_tick=float(i), share_rate=0.01 * i,
                kin_share_fraction=0.5 if i else 0.0, craft_entropy=0.5 * i,
                enzyme_diversity=10 + i, specialist_count=i, supply_factor=1.0 - 0.1 * i,
                items_held=5.0 * i, items_ground=100.0, tree_s_max=3.0, tree_max_a_raw=1.331,
                tree_deepest_tier=3, tree_num_materials=4,
            )
        )  # fmt: skip
    return lines


def test_summary_of_a_crafting_run(tmp_path):
    lines = crafting_lines()
    lines[-1]["material_energy_share"] = None  # NaN in the simulator
    write_run(tmp_path, lines, torn=True)
    summary = M.summarize_run(tmp_path)
    assert summary.samples == 4
    assert (summary.materials_discovered, summary.max_tier_crafted) == (3, 2)
    # Rates: mean over the second half of the run (ticks 400..800); nulls are left out.
    assert summary.material_energy_share == pytest.approx((0.1 + 0.2) / 2)
    assert summary.crafts_per_tick == pytest.approx(2.0)
    assert summary.craft_entropy == pytest.approx(1.0)
    assert summary.kin_share_fraction == pytest.approx(0.5)
    assert summary.share_rate == pytest.approx(0.02)
    # States: the last line.
    assert (summary.enzyme_diversity, summary.specialist_count) == (13, 3)
    assert summary.items_held == 15.0 and summary.supply_factor == pytest.approx(0.7)
    assert summary.first_craft_tick == 400
    assert (summary.tree_s_max, summary.tree_deepest_tier, summary.tree_num_materials) == (3.0, 3, 4)
    assert summary.craft_score == pytest.approx(2 / 8 + 3 / 4)
    data = summary.to_json()
    assert data["craft_score"] == pytest.approx(1.0)
    assert M.summary_from_json(json.loads(json.dumps(data))) == summary
    assert M.craft_score_of(data) == pytest.approx(1.0)


def test_summary_without_materials_is_none(tmp_path):
    write_run(tmp_path, [metrics_line(200), metrics_line(400)], tree=None)
    assert M.summarize_run(tmp_path) is None
    assert M.summarize_run(tmp_path / "missing") is None
    assert M.entry_fields(None) == {
        "materials": None, "max_tier_crafted": None, "materials_discovered": None,
        "craft_score": 0.0,
    }  # fmt: skip
    assert M.craft_score_of(None) == 0.0


def test_summary_from_the_tree_alone(tmp_path):
    """A materials world whose metrics lines do not carry the materials keys (yet)."""
    write_run(tmp_path, [metrics_line(200)])
    summary = M.summarize_run(tmp_path)
    assert summary.samples == 0 and summary.max_tier_crafted == 0
    assert (summary.tree_s_max, summary.tree_num_materials) == (3.0, 4)
    assert summary.craft_score == 0.0
    assert M.entry_fields(summary)["max_tier_crafted"] == 0


def test_craft_score_math():
    assert M.MaterialsSummary().craft_score == 0.0
    full = M.MaterialsSummary(materials_discovered=16, max_tier_crafted=8, tree_num_materials=16)
    assert full.craft_score == 2.0
    # Never above the caps, and a tree without materials scores nothing for discoveries.
    over = M.MaterialsSummary(materials_discovered=20, max_tier_crafted=12, tree_num_materials=16)
    assert over.craft_score == 2.0
    assert M.MaterialsSummary(materials_discovered=3, tree_num_materials=0).craft_score == 0.0
    half = M.MaterialsSummary(materials_discovered=4, max_tier_crafted=4, tree_num_materials=16)
    assert half.craft_score == pytest.approx(0.5 + 0.25)


# -- objective -----------------------------------------------------------------------------------


def test_crafter_objective_math():
    crafter = S.OBJECTIVES["crafter"]
    assert (crafter.lifeform, crafter.craft) == (0.5, 1.0)
    entry = ArchiveEntry("exp-00001", lifeform_score=0.4, lifeform_breakdown={}, craft_score=0.75)
    assert crafter.selection_score(entry) == pytest.approx(0.5 * 0.4 + 0.75)
    assert crafter.merit(entry) == pytest.approx(0.5 * 0.4 + 0.75)
    row = {"lifeform_score": 0.4, "lifeform_breakdown": {}, "craft_score": 0.75}
    assert crafter.rank_key(row)[0] == pytest.approx(0.95)
    # Without materials (also rows from before them) the craft term is 0.
    plain = ArchiveEntry("exp-00002", lifeform_score=0.4, lifeform_breakdown={})
    assert crafter.selection_score(plain) == pytest.approx(0.2)
    assert crafter.selection_score({"lifeform_score": 0.4, "lifeform_breakdown": {}}) == (
        pytest.approx(0.2)
    )
    # The other objectives ignore crafting.
    for name in ("lifeform", "butterfly", "organism", "open_ended"):
        assert S.OBJECTIVES[name].craft == 0.0
        assert S.OBJECTIVES[name].merit(entry) == S.OBJECTIVES[name].merit(plain)
    assert crafter.selection(0.4, 0.0, 0.0, 0.75) == pytest.approx(0.95)
    assert crafter.selection(0.4, 0.0, 0.0) == pytest.approx(0.2)


def test_parse_craft_weights():
    assert S.parse_objective("crafter") == S.OBJECTIVES["crafter"]
    custom = S.parse_objective({"name": "mine", "lifeform": 1.0, "craft": 2.5})
    assert (custom.lifeform, custom.craft, custom.butterfly) == (1.0, 2.5, 0.0)
    assert S.parse_objective({"name": "crafter", "craft": 3}).lifeform == 0.5
    steering = S.parse_steering({"objective": "crafter"})
    assert steering.objective.name == "crafter" and steering.to_json()["objective"]["craft"] == 1.0
    for bad in ({"name": "x", "craft": 11}, {"name": "x", "craft": -1}, {"name": "x", "craft": "1"}):
        with pytest.raises(ValueError):
            S.parse_objective(bad)


# -- archive -------------------------------------------------------------------------------------


def test_archive_round_trip_of_materials(tmp_path):
    summary = M.MaterialsSummary(
        materials_discovered=3, max_tier_crafted=2, enzyme_diversity=13, tree_num_materials=4,
        tree_s_max=3.0, first_craft_tick=400, samples=4,
    )  # fmt: skip
    archive = Archive(tmp_path, "mock", objective=S.OBJECTIVES["crafter"])
    crafty = ArchiveEntry("exp-00001", lifeform_score=0.2, lifeform_breakdown={},
                          best_roi={}, **M.entry_fields(summary))  # fmt: skip
    plain = ArchiveEntry("exp-00002", lifeform_score=0.4, lifeform_breakdown={}, best_roi={})
    for i, e in enumerate((crafty, plain)):
        v = np.zeros(8, np.float32)
        v[i] = 1.0
        archive.submit(e, v)
    archive.save()
    data = json.loads((tmp_path / "archive.json").read_text())
    rows = {row["exp_id"]: row for row in data["entries"]}
    assert data["objective"]["name"] == "crafter" and data["objective"]["craft"] == 1.0
    assert rows["exp-00001"]["max_tier_crafted"] == 2
    assert rows["exp-00001"]["materials_discovered"] == 3
    assert rows["exp-00001"]["craft_score"] == pytest.approx(2 / 8 + 3 / 4)
    assert rows["exp-00001"]["materials"]["enzyme_diversity"] == 13
    assert rows["exp-00002"]["max_tier_crafted"] is None and rows["exp-00002"]["materials"] is None
    again = Archive(tmp_path, "mock", objective=S.OBJECTIVES["crafter"])
    assert again.entries == archive.entries
    by_id = {e.exp_id: e for e in again.entries}
    assert M.summary_from_json(by_id["exp-00001"].materials) == summary
    assert again.merit_of(by_id["exp-00001"]) > again.merit_of(by_id["exp-00002"])
    # Rows from before materials load with the defaults.
    for row in data["entries"]:
        for key in ("materials", "max_tier_crafted", "materials_discovered", "craft_score"):
            row.pop(key)
    (tmp_path / "archive.json").write_text(json.dumps(data))
    old = Archive(tmp_path, "mock")
    assert all(e.craft_score == 0.0 and e.materials is None for e in old.entries)


# -- whole sweeps --------------------------------------------------------------------------------


class CraftingSim(FakeSim):
    """Also writes the materials output of `sim-server run` for worlds with materials on."""

    def run_trial(self, config_path, out_dir, **kwargs):
        done = super().run_trial(config_path, out_dir, **kwargs)
        config = json.loads(config_path.read_text())
        if config.get("materials", {}).get("enabled"):
            ticks = range(kwargs["eval_interval"], kwargs["ticks"] + 1, kwargs["eval_interval"])
            write_run(out_dir, crafting_lines(ticks))
        return done


def test_crafter_sweep_end_to_end(tmp_path, monkeypatch):
    captured = []
    real = Sweep

    def make(config, sim, embedder):
        captured.append(config)
        return real(config, CraftingSim(), MockEmbedder())

    monkeypatch.setattr("flutterfly_eval.sweep.Sweep", make)
    monkeypatch.setattr("flutterfly_eval.embedder.create_embedder", lambda *a: MockEmbedder())
    monkeypatch.setattr(cli, "SimServer", lambda path: CraftingSim())
    rc = cli.main(
        [
            "sweep", "--objective", "crafter", "--gpus", "0,1", "--trials", "8",
            "--ticks", "1000", "--explore-trials", "4", "--max-checkpoints", "2",
            "--final-image-size", "0",
            "--archive-dir", str(tmp_path / "archive"),
            "--checkpoints-dir", str(tmp_path / "ckpt"),
            "--work-dir", str(tmp_path / "work"),
        ]
    )  # fmt: skip
    assert rc == 0
    config = captured.pop()
    assert config.objective.name == "crafter" and config.search_space.materials
    data = check_files(config)
    assert data["objective"]["name"] == "crafter"
    assert data["entries"]
    for row in data["entries"]:
        assert row["config"]["materials"]["enabled"] is True
        assert row["max_tier_crafted"] == 2 and row["materials_discovered"] == 3
        assert row["craft_score"] == pytest.approx(1.0)
        assert row["materials"]["tree_s_max"] == 3.0
    rows = [json.loads(line) for line in (config.archive_dir / TRIAL_LOG).read_text().splitlines()]
    assert any(row.get("craft_score") == pytest.approx(1.0) for row in rows)


def test_steer_json_selects_the_crafter_objective(tmp_path):
    config = sweep_config(tmp_path, trials=6)
    config.archive_dir.mkdir()
    (config.archive_dir / S.STEER_FILE).write_text(json.dumps({"objective": "crafter"}))
    Sweep(config, CraftingSim(), MockEmbedder()).run()
    data = check_files(config)
    assert data["objective"] == {
        "name": "crafter", "lifeform": 0.5, "butterfly": 0.0, "organism": 0.0, "oe": 1.8,
        "oe_share": 0.25, "craft": 1.0,
    }  # fmt: skip
    # The search space is the one the sweep started with: no materials, so the craft term is 0.
    assert all(row["craft_score"] == 0.0 and row["materials"] is None for row in data["entries"])
