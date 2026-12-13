"""Search space, and a whole two-GPU sweep against a fake simulator."""

from collections import Counter
import json
import random
import signal
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from conftest import blob, draw_butterfly, world

from flutterfly_eval import cli
from flutterfly_eval import search_space as P
from flutterfly_eval.archive import BEST_GENOME, ArchiveEntry
from flutterfly_eval.embedder import MockEmbedder
from flutterfly_eval.genome import WorldGenome
from flutterfly_eval.sim import SimError, SimServer, read_container_meta
from flutterfly_eval.sweep import OnlineGate, Sweep, SweepConfig


def test_parameters_round_trip():
    for param in P.PARAMS:
        for u in np.linspace(0.01, 0.99, 23):
            value = param.decode(u)
            again = param.decode(param.encode(value))
            if isinstance(value, str):
                assert again == value, param.name
            else:
                assert again == pytest.approx(value, rel=1e-3), param.name


def test_proposals_are_valid_and_reproducible():
    configs = [P.propose_config(i, []).config for i in range(1, 129)]
    assert configs[:3] == [P.propose_config(i, []).config for i in range(1, 4)]
    for c in configs:
        # `SimConfig::validate`
        assert 1024 <= c["max_cells"] <= 320_000 and c["initial_pop"] <= c["max_cells"]
        assert c["target_pop"] <= c["max_cells"]
        assert P.MIN_TARGET_POP <= c["target_pop"] <= P.MAX_TARGET_POP
        assert c["cell_diameter_texels"] == P.CELL_DIAMETER
        assert c["rnn_hidden"] == 16
        assert 1 <= c["coarse_diff_passes"] <= 8 and len(c["decay_morphogens"]) == 8
        assert c["initial_pop"] >= 0.04 * c["target_pop"]
        assert c["turnover_rate"] > 0.0 and c["chirality_scale"] == 0.0
    assert {c["init_mode"] for c in configs} == {"clonal", "uniform"}
    assert {c["sensor_frame"] for c in configs} == {"bilateral", "polar", "cartesian"}
    assert {c["coarse_diff_passes"] for c in configs} == {1, 2, 3}


def test_mutation_changes_one_to_three_levers():
    rng = random.Random(1)
    parent = P.propose_config(1, []).config
    for _ in range(50):
        child = P.mutate(parent, rng)
        assert 1 <= sum(child[k] != parent[k] for k in parent) <= 3
        assert child.keys() == parent.keys()


def test_later_generations_descend_from_active_entries():
    config = P.propose_config(1, []).config
    active = [ArchiveEntry(f"exp-{i:05}", generation=2, config=config) for i in range(6)]
    proposals = [P.propose_config(i, active, explore_trials=10) for i in range(1, 100)]
    assert all(p.parent_exp_id is None and p.genome_op == "random" for p in proposals[:10])
    children = [p for p in proposals if p.parent_exp_id]
    assert 0.6 < len(children) / 89 < 0.95
    assert all(c.generation == 3 for c in children)
    assert all(c.genome_op in ("mutate", "crossover") for c in children)


class FakeSim:
    """Writes the files of a `sim-server run` with one drifting organism, or a frozen world."""

    def __init__(self, max_per_gpu: int = 1):
        self.max_per_gpu = max_per_gpu
        self.running: Counter[int] = Counter()
        self.max_parallel = 0
        self.max_parallel_per_gpu: Counter[int] = Counter()
        self.lock = threading.Lock()
        self.genomes = []
        self.configs = []

    def render_synthetic(self, out_dir, gpu=0, count=16):
        (out_dir / "butterflies").mkdir(parents=True, exist_ok=True)
        draw_butterfly().save(out_dir / "butterflies" / "butterfly_00.png")

    def render_crops(self, crops, spec_path, gpu=0):
        for crop in crops:
            assert crop.checkpoint.exists()
            draw_butterfly(crop.size).save(crop.out)

    def run_trial(self, config_path, out_dir, *, gpu, ticks, eval_interval, macro_interval,
                  genome, export_genome, should_stop):  # fmt: skip
        config = json.loads(config_path.read_text())
        with self.lock:
            self.running[gpu] += 1
            assert self.running[gpu] <= self.max_per_gpu
            self.max_parallel_per_gpu[gpu] = max(self.max_parallel_per_gpu[gpu], self.running[gpu])
            self.max_parallel = max(self.max_parallel, sum(self.running.values()))
            self.genomes.append(genome)
            self.configs.append(config)
        time.sleep(0.05)
        rng = np.random.default_rng(config["seed"])
        frozen = rng.random() < 0.2
        h, k = P.network_shape(config)
        if export_genome is not None:
            g = WorldGenome.random(rng, h, k)
            g.save(export_genome)
            ghash = g.digest()
        else:
            ghash = WorldGenome.load(genome).digest() if genome else ""
        for i, tick in enumerate(range(eval_interval, ticks + 1, eval_interval)):
            x = 100 if frozen else 100 + 20 * i
            em = world(blob(x, 200), tick, grid=config["grid_size"])
            (out_dir / f"eval_t{tick:06}.flm").write_bytes(em.to_bytes())
            meta = json.dumps(
                {"adapter_name": "Fake", "compute_shader_hash": "abc", "genome_hash": ghash}
            ).encode()
            (out_dir / f"ckpt_t{tick:06}.flf").write_bytes(
                b"FLF1" + struct.pack("<I", len(meta)) + meta
            )
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            draw_butterfly(hue=color).save(out_dir / f"macro_t{tick:06}.png")
        with self.lock:
            self.running[gpu] -= 1
        return True


def sweep_config(tmp_path, **changes):
    defaults = {
        "archive_dir": tmp_path / "archive",
        "checkpoints_dir": tmp_path / "ckpt",
        "work_dir": tmp_path / "work",
        "gpus": (0, 1),
        "trials": 20,
        "ticks": 1000,
        "explore_trials": 6,
        "max_checkpoints": 2,
    }
    return SweepConfig(**(defaults | changes))


def check_files(config):
    """Every URL and checkpoint in archive.json exists, and nothing else was left behind."""
    data = json.loads((config.archive_dir / "archive.json").read_text())
    runs = set()
    for e in data["entries"]:
        for key in ("thumb_url", "best_crop_url", "motion_strip_url"):
            assert (config.archive_dir / e[key].removeprefix("/api/archive/media/")).is_file()
        runs.add(e["exp_id"])
    assert {p.name for p in (config.archive_dir / "runs").iterdir()} == runs
    checkpoints = {e["checkpoint_id"] for e in data["entries"] if e["checkpoint_id"]}
    assert {p.name for p in config.checkpoints_dir.iterdir()} == checkpoints
    assert 1 <= len(checkpoints) <= config.max_checkpoints
    assert not list(config.work_dir.iterdir())
    return data


def test_parallel_sweep_and_resume(tmp_path):
    config, sim = sweep_config(tmp_path), FakeSim()
    Sweep(config, sim, MockEmbedder()).run()
    data = check_files(config)
    assert data["total_evaluated"] == 20
    assert data["total_early_stopped"] > 0
    assert sim.max_parallel == 2
    assert any(sim.genomes), "children should evolve from their parent's genome.json"
    first = data["entries"][0]
    assert first["adapter_name"] == "Fake" and first["shader_hash"] == "abc"
    assert first["genome_hash"] and first["genome_url"]
    assert first["best_roi"]["speed"] == pytest.approx(0.125, abs=0.02)
    assert WorldGenome.load(config.archive_dir / BEST_GENOME).shape == (16, 16)

    Sweep(sweep_config(tmp_path, trials=5), sim, MockEmbedder()).run()
    data = check_files(config)
    assert data["total_evaluated"] == 25
    ids = [e["exp_id"] for e in data["entries"]]
    assert len(set(ids)) == len(ids)


def test_worker_gives_up_on_a_broken_simulator(tmp_path):
    class Broken(FakeSim):
        calls = 0

        def run_trial(self, *args, **kwargs):
            self.calls += 1
            raise SimError("no device")

    sim = Broken()
    Sweep(sweep_config(tmp_path, gpus=(0,)), sim, MockEmbedder()).run()
    assert sim.calls == 3


def test_online_gate_needs_two_strikes_after_the_grace_period(tmp_path):
    gate = OnlineGate(tmp_path, grace_ticks=1000)
    results = []
    for tick in range(200, 1601, 200):
        (tmp_path / f"eval_t{tick:06}.flm").write_bytes(world(blob(100, 100), tick).to_bytes())
        results.append(gate())
    assert results[:6] == [False] * 5 + [True]
    assert gate.verdict.code == "frozen"


def test_stopped_trial_kills_its_process(tmp_path):
    script = tmp_path / "sim-server"
    script.write_text("#!/bin/sh\necho $$ > " + str(tmp_path / "pid") + "\nexec sleep 60\n")
    script.chmod(0o755)
    start = time.monotonic()
    finished = SimServer(script).run_trial(
        tmp_path / "c.json", tmp_path / "run", gpu=0, ticks=1, eval_interval=1, macro_interval=1,
        should_stop=lambda: (tmp_path / "pid").exists(), poll_seconds=0.02,
    )  # fmt: skip
    assert finished is False and time.monotonic() - start < 10
    pid = (tmp_path / "pid").read_text().strip()
    assert subprocess.run(["kill", "-0", pid], capture_output=True).returncode != 0


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_interrupted_sweep_leaves_nothing_running(tmp_path, sig):
    """Runs the real CLI in its own process, with two GPUs and a simulator that never ends."""
    draw_butterfly().save(tmp_path / "target.png")
    script = tmp_path / "sim-server"
    script.write_text(
        f"""#!/bin/sh
if [ "$1" = render-synthetic ]; then
    mkdir -p "$3/butterflies" && exec cp {tmp_path}/target.png "$3/butterflies/b.png"
fi
echo $$ > {tmp_path}/$$.pid
exec sleep 60
"""
    )
    script.chmod(0o755)
    program = (
        "import sys; from flutterfly_eval import cli, embedder as e; "
        "e.create_embedder = lambda *a: e.MockEmbedder(); sys.exit(cli.main(sys.argv[1:]))"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", program, "sweep", "--gpus", "0,1", "--sim-server", script,
         "--archive-dir", tmp_path / "a", "--checkpoints-dir", tmp_path / "c",
         "--work-dir", tmp_path / "w"],
    )  # fmt: skip
    deadline = time.monotonic() + 30
    while len(list(tmp_path.glob("*.pid"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    process.send_signal(sig)
    assert process.wait(15) == 130
    pids = [p.read_text().strip() for p in tmp_path.glob("*.pid")]
    assert len(pids) == 2
    for pid in pids:
        assert subprocess.run(["kill", "-0", pid], capture_output=True).returncode != 0
    assert not list((tmp_path / "w").iterdir())


def test_sim_errors_carry_the_log(tmp_path):
    script = tmp_path / "sim-server"
    script.write_text("#!/bin/sh\necho no such adapter >&2\nexit 3\n")
    script.chmod(0o755)
    with pytest.raises(SimError, match="no such adapter"):
        SimServer(script).render_synthetic(tmp_path)
    with pytest.raises(SimError, match="no such adapter"):
        SimServer(script).run_trial(
            tmp_path / "c.json", tmp_path / "r", gpu=0, ticks=1, eval_interval=1, macro_interval=1
        )
    with pytest.raises(SimError, match="cargo build"):
        SimServer(tmp_path / "missing")
    (tmp_path / "x.flf").write_bytes(b"NOPE\0\0\0\0")
    with pytest.raises(ValueError):
        read_container_meta(tmp_path / "x.flf")


def test_search_space_sizing_and_overrides():
    space = P.SearchSpace(
        grid_size=1024,
        min_target_pop=1_000_000,
        max_target_pop=1_000_000,
        clonal_founders=48_000,
        overrides={
            "init_mode": "clonal",
            "sensor_frame": "polarity",
            "cell_diameter_texels": 0.72,
            "num_oases": 8,
            "crowd_max": 3.5,
        },
    )
    configs = [P.propose_config(i, [], space=space).config for i in range(1, 25)]
    for c in configs:
        assert c["grid_size"] == 1024
        assert c["target_pop"] == 1_000_000
        assert c["max_cells"] == 1_150_976
        assert c["initial_pop"] == 48_000
        assert c["init_mode"] == "clonal"
        assert c["sensor_frame"] == "bilateral"
        assert c["cell_diameter_texels"] == 0.72
        assert c["num_oases"] == 8
        assert c["crowd_max"] == 3.5

    # Mutations must preserve pinned values and still move 1..3 free levers.
    rng = random.Random(7)
    parent = P.propose_config(1, []).config  # old 512^2 parent
    for _ in range(30):
        child = P.mutate(parent, rng, space=space)
        assert child["target_pop"] == 1_000_000
        assert child["init_mode"] == "clonal"
        assert child["sensor_frame"] == "bilateral"
        assert child["num_oases"] == 8
        assert child["crowd_max"] == 3.5
        free = [
            p.name for p in P.PARAMS if p.name not in space.overrides and p.name != "target_pop"
        ]
        assert 1 <= sum(child[k] != parent[k] for k in free) <= 3


def test_search_space_custom_range_and_explicit_caps():
    ranged = P.SearchSpace(
        grid_size=1024,
        min_target_pop=400_000,
        max_target_pop=900_000,
        max_cells=1_200_000,
        initial_pop=300_000,
    )
    configs = [P.propose_config(i, [], space=ranged).config for i in range(1, 40)]
    pops = [c["target_pop"] for c in configs]
    assert min(pops) >= 400_000 and max(pops) <= 900_000 and len(set(pops)) > 5
    assert all(c["max_cells"] == 1_200_000 and c["initial_pop"] == 300_000 for c in configs)

    # Small target_pop clamps default clonal founders cleanly below max_cells.
    tiny = P.SearchSpace(grid_size=128, min_target_pop=4_000, max_target_pop=4_000)
    c_tiny = P.propose_config(1, [], space=tiny).config
    assert c_tiny["max_cells"] == 8_192 and c_tiny["initial_pop"] <= c_tiny["target_pop"]

    # Explicit ambient_energy override is respected even when num_oases == 0.
    zero_oasis = P.SearchSpace(overrides={"num_oases": 0, "ambient_energy": 0.004})
    assert P.propose_config(1, [], space=zero_oasis).config["ambient_energy"] == 0.004


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grid_size": 500}, "multiple of 8"),
        ({"grid_size": 32}, "grid_size"),
        ({"min_target_pop": 300_000, "max_target_pop": 200_000}, "must not exceed"),
        ({"max_target_pop": 500_000, "max_cells": 400_000}, "max_cells"),
        ({"max_cells": 5_000_000}, "max_cells"),
        ({"max_cells": 300_000, "initial_pop": 350_000}, "initial_pop"),
        ({"overrides": {"grid_size": 1024}}, "directly on SearchSpace"),
        ({"overrides": {"unknown_knob": 1}}, "unknown SimConfig field"),
        ({"overrides": {"seed": 123}}, "cannot be overridden"),
        ({"overrides": {"num_oases": 9}}, "num_oases"),
        ({"overrides": {"rnn_hidden": 12}}, "rnn_hidden"),
        ({"overrides": {"rnn_hidden": 4104}}, "rnn_hidden"),
        ({"overrides": {"num_genomes": 4}}, "one genome per world"),
        ({"overrides": {"rnn_fan_in": 6}}, "rnn_fan_in"),
        ({"overrides": {"rnn_hidden": 16, "rnn_fan_in": 32}}, "cannot exceed"),
        ({"overrides": {"cell_diameter_texels": 0.0}}, "positive"),
        ({"overrides": {"init_mode": "chaos"}}, "init_mode"),
        ({"overrides": {"decay_morphogens": [0.1, 0.2]}}, "list of 8"),
    ],
)
def test_search_space_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        P.SearchSpace(**kwargs)


def test_genomes_are_only_inherited_between_equal_networks():
    config = P.propose_config(1, []).config
    parents = [ArchiveEntry(f"exp-{i:05}", config=config) for i in range(8)]

    def inheriting(**overrides: int) -> int:
        space = P.SearchSpace(overrides=overrides)
        proposals = [
            P.propose_config(i, parents, explore_trials=0, explore_fraction=0.0, space=space)
            for i in range(1, 41)
        ]
        assert all(p.parent_exp_id for p in proposals)
        return sum(p.genome_op != "random" for p in proposals)

    # Default developmental parents have 16 fully connected neurons.
    assert inheriting() == inheriting(rnn_hidden=16) == inheriting(rnn_fan_in=16) == 40
    assert inheriting(rnn_hidden=32) == 0
    assert inheriting(rnn_fan_in=8) == 0


def test_dense_flag_sets_the_fan_in():
    def network(*flags: str) -> tuple[int, int]:
        space = cli._build_search_space(cli.build_parser().parse_args(["sweep", *flags]))
        return P.network_shape(P.propose_config(1, [], space=space).config)

    assert network() == network("--dense") == (16, 16)
    assert network("--set", "rnn_hidden=64") == (64, 32)
    assert network("--set", "rnn_hidden=64", "--dense") == (64, 64)
    with pytest.raises(ValueError, match="--dense"):
        network("--dense", "--set", "rnn_fan_in=4")


def test_world_presets():
    def space(*flags: str) -> P.SearchSpace:
        return cli._build_search_space(cli.build_parser().parse_args(["sweep", *flags]))

    assert space() == space("--fast") == P.SearchSpace()
    for name, (grid, pop, founders) in P.WORLD_PRESETS.items():
        assert space(f"--{name}") == P.SearchSpace(
            grid_size=grid, min_target_pop=pop, max_target_pop=pop, clonal_founders=founders
        )
    # Explicit flags win.
    custom = space("--1m", "--grid-size", "1024", "--min-target-pop", "800000")
    assert (custom.grid_size, custom.min_target_pop, custom.max_target_pop) == (
        1024,
        800_000,
        1_000_000,
    )
    assert space("--2m", "--clonal-founders", "5000").clonal_founders == 5_000
    with pytest.raises(SystemExit):
        space("--1m", "--2m")


def test_parse_override():
    assert P.parse_override("num_oases=4") == ("num_oases", 4)
    assert P.parse_override("cell_diameter_texels=0.72") == ("cell_diameter_texels", 0.72)
    assert P.parse_override("init_mode=clonal") == ("init_mode", "clonal")
    assert P.parse_override("decay_morphogens=[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]") == (
        "decay_morphogens",
        [0.1] * 8,
    )
    with pytest.raises(ValueError, match="KEY=VALUE"):
        P.parse_override("bad")
    with pytest.raises(ValueError, match="integer"):
        P.parse_override("num_oases=true")


def test_workers_per_gpu_runs_parallel_on_one_gpu(tmp_path):
    space = P.SearchSpace(
        grid_size=1024,
        min_target_pop=500_000,
        max_target_pop=500_000,
        overrides={"cell_diameter_texels": 0.8},
    )
    config = sweep_config(
        tmp_path,
        gpus=(0,),
        workers_per_gpu=3,
        trials=12,
        search_space=space,
    )
    sim = FakeSim(max_per_gpu=3)
    assert Sweep(config, sim, MockEmbedder()).run() is True
    data = check_files(config)
    assert data["total_evaluated"] == 12
    assert sim.max_parallel == 3
    assert sim.max_parallel_per_gpu[0] == 3
    assert len(sim.configs) == 12
    assert all(c["grid_size"] == 1024 and c["target_pop"] == 500_000 for c in sim.configs)
    assert all(c["max_cells"] == 575_488 and c["cell_diameter_texels"] == 0.8 for c in sim.configs)
    assert all(e["grid_size"] == 1024 for e in data["entries"])


def test_cli_sweep_workers_and_overrides(tmp_path, monkeypatch, capsys):
    captured = []

    class FakeSweep:
        def __init__(self, config, sim, embedder):
            captured.append(config)

        def run(self):
            return True

    monkeypatch.setattr("flutterfly_eval.sweep.Sweep", FakeSweep)
    monkeypatch.setattr("flutterfly_eval.embedder.create_embedder", lambda *a: MockEmbedder())
    monkeypatch.setattr(cli, "SimServer", lambda path: FakeSim())

    rc = cli.main(
        [
            "sweep",
            "--gpus", "0",
            "--workers-per-gpu", "4",
            "--grid-size", "1024",
            "--target-pop", "1000000",
            "--clonal-founders", "48000",
            "--cell-diameter", "0.72",
            "--init-mode", "clonal",
            "--sensor-frame", "polarity",
            "--set", "num_oases=8",
            "--set", "crowd_max=3.2",
            "--archive-dir", str(tmp_path / "a"),
            "--checkpoints-dir", str(tmp_path / "c"),
            "--work-dir", str(tmp_path / "w"),
        ]
    )
    assert rc == 0
    cfg = captured.pop()
    assert cfg.gpus == [0] and cfg.workers_per_gpu == 4
    assert cfg.search_space == P.SearchSpace(
        grid_size=1024,
        min_target_pop=1_000_000,
        max_target_pop=1_000_000,
        clonal_founders=48_000,
        overrides={
            "cell_diameter_texels": 0.72,
            "init_mode": "clonal",
            "sensor_frame": "polarity",
            "num_oases": 8,
            "crowd_max": 3.2,
        },
    )

    # Structural fields also work through `--set` when their dedicated flag is omitted.
    rc = cli.main(["sweep", "--set", "grid_size=768", "--set", "target_pop=400000"])
    assert rc == 0
    cfg = captured.pop()
    assert cfg.search_space.grid_size == 768 and cfg.search_space.min_target_pop == 400_000

    # Conflicting flags exit cleanly with an error message.
    assert cli.main(["sweep", "--target-pop", "500000", "--min-target-pop", "200000"]) == 1
    assert "cannot combine" in capsys.readouterr().err
    assert cli.main(["sweep", "--grid-size", "1024", "--set", "grid_size=512"]) == 1
    assert "cannot specify both" in capsys.readouterr().err


def test_select_parent_breaks_zero_ties_uniformly():
    """On an all-zero plateau, select_parent must not starve newer runs behind the oldest 12."""
    active = [ArchiveEntry(f"exp-{i:05}", butterfly_score=0.0, organism_score=0.0, oe_score=0.0) for i in range(30)]
    rng = random.Random(42)
    picked = {P.select_parent(active, rng, pool=12).exp_id for _ in range(200)}
    late = {f"exp-{i:05}" for i in range(12, 30)}
    assert len(picked & late) >= 8


def test_hero_and_vlm_rank_isolated_organism_above_zero_soup(tmp_path):
    """When butterfly_score ties at 0, hero and VLM judge pick the entry with higher organism_score."""
    from dataclasses import asdict

    from flutterfly_eval.archive import media_url
    from flutterfly_eval.hero import pick_winner
    from flutterfly_eval.vlm_judge import select_candidates

    entries = [
        ArchiveEntry(
            "exp-00001",
            butterfly_score=0.0,
            organism_score=0.0,
            oe_score=0.05,
            best_roi={"cx": 10.0, "cy": 10.0, "radius": 10.0},
            best_crop_url=media_url("runs/exp-00001/best_crop.png"),
        ),
        ArchiveEntry(
            "exp-00002",
            butterfly_score=0.0,
            organism_score=0.65,
            oe_score=0.02,
            best_roi={"cx": 20.0, "cy": 20.0, "radius": 10.0},
            best_crop_url=media_url("runs/exp-00002/best_crop.png"),
        ),
    ]
    for e in entries:
        run = tmp_path / "runs" / e.exp_id
        run.mkdir(parents=True)
        (run / "best_crop.png").write_bytes(b"png")
    (tmp_path / "archive.json").write_text(json.dumps({"entries": [asdict(e) for e in entries]}))

    assert pick_winner(tmp_path)["exp_id"] == "exp-00002"
    assert list(select_candidates(tmp_path, top=1)) == ["exp-00002"]


def test_sweep_fills_the_genome_atlas(tmp_path):
    from flutterfly_eval.atlas import Atlas

    config = sweep_config(tmp_path, trials=12)
    Sweep(config, FakeSim(), MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    with Atlas.for_archive(config.archive_dir) as atlas:
        counts = atlas.counts()
        # Every trial, also those the archive turned away or that stopped early.
        assert counts["trial"] == 12
        assert counts["observation"] >= data["total_evaluated"] - data["total_early_stopped"]
        hits = atlas.query(["glider"])
        assert hits and all(h.seeds_hit == 1 for h in hits)
        obs = atlas.observation(hits[0].best_obs_id)
        assert obs["context"] == "solo"
        assert obs["track"]["target_cal"] is not None
        assert obs["butterfly_score"] is not None
        status = dict(atlas._db.execute("SELECT status, COUNT(*) FROM trial GROUP BY status"))
        assert status.get("early_stopped") == data["total_early_stopped"]
        assert atlas.load_genome(hits[0].genome_hash).shape == (16, 16)
        children = atlas._db.execute("SELECT COUNT(*) FROM genome WHERE parent_hash IS NOT NULL")
        assert children.fetchone()[0] > 0


def test_sweep_without_atlas(tmp_path):
    config = sweep_config(tmp_path, trials=3, atlas=False)
    Sweep(config, FakeSim(), MockEmbedder()).run()
    assert not (config.archive_dir / "atlas").exists()


def test_atlas_command_line(tmp_path, capsys):
    from flutterfly_eval.cli import main

    config = sweep_config(tmp_path, trials=8)
    Sweep(config, FakeSim(), MockEmbedder()).run()
    archive = ["atlas", "--archive-dir", str(config.archive_dir)]
    assert main([*archive, "summary"]) == 0
    assert "glider" in capsys.readouterr().out
    assert main([*archive, "query", "--class", "glider"]) == 0
    line = capsys.readouterr().out.splitlines()[0]
    recipe, obs = int(line.split()[1]), int(line.split("best obs ")[1].split()[0])
    assert main([*archive, "show", str(obs)]) == 0
    assert '"glider"' in capsys.readouterr().out
    out = tmp_path / "recipe"
    assert main([*archive, "export", str(recipe), "--out", str(out), "--observation", str(obs)]) == 0
    assert (out / "genome.json").exists() and (out / "preset.json").exists()
    assert main([*archive, "reclassify"]) == 0
    assert main([*archive, "query", "--class", "unicorn"]) == 1
    assert main(["atlas", "--archive-dir", str(tmp_path / "none"), "summary"]) == 1
