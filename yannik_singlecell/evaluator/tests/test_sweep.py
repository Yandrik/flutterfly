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
from flutterfly_eval.archive import ArchiveEntry
from flutterfly_eval.embedder import MockEmbedder
from flutterfly_eval.sim import SimError, SimServer, read_container_meta
from flutterfly_eval.steering import STEER_FILE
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
        assert 0 <= c["num_oases"] <= 6 and len(c["decay_morphogens"]) == 8
        assert c["initial_pop"] >= 0.04 * c["target_pop"]
        if c["num_oases"] == 0:
            assert c["ambient_energy"] >= P.MIN_AMBIENT_WITHOUT_OASES
    assert {c["init_mode"] for c in configs} == {"clonal", "uniform"}
    assert {c["num_oases"] for c in configs} == {0, 1, 2, 4}
    straight = np.mean([c["chirality_scale"] == 0 for c in configs])
    assert 0.5 < straight < 0.7
    assert (
        min(c["chirality_scale"] for c in configs) < 0 < max(c["chirality_scale"] for c in configs)
    )


def test_mutation_changes_two_to_five_levers():
    rng = random.Random(1)
    parent = P.propose_config(1, []).config
    for _ in range(50):
        child = P.mutate(parent, rng)
        assert 1 <= sum(child[k] != parent[k] for k in parent) <= 5
        assert child.keys() == parent.keys()


def test_later_generations_descend_from_active_entries():
    config = P.propose_config(1, []).config
    active = [ArchiveEntry(f"exp-{i:05}", generation=2, config=config) for i in range(6)]
    proposals = [P.propose_config(i, active, explore_trials=10) for i in range(1, 100)]
    assert all(p.parent_exp_id is None for p in proposals[:10])
    children = [p for p in proposals if p.parent_exp_id]
    assert 0.6 < len(children) / 89 < 0.95
    assert all(c.generation == 3 for c in children)
    assert any(c.inherit_genomes for c in children)


class FakeSim:
    """Writes the files of a `sim-server run` with one drifting organism, or a frozen world."""

    def __init__(self, max_per_gpu: int = 1):
        self.max_per_gpu = max_per_gpu
        self.mid_ticks: list[int | None] = []
        self.running: Counter[int] = Counter()
        self.max_parallel = 0
        self.max_parallel_per_gpu: Counter[int] = Counter()
        self.lock = threading.Lock()
        self.banks = []
        self.configs = []

    def render_synthetic(self, out_dir, gpu=0, count=16):
        (out_dir / "butterflies").mkdir(parents=True, exist_ok=True)
        draw_butterfly().save(out_dir / "butterflies" / "butterfly_00.png")

    def render_crops(self, crops, spec_path, gpu=0):
        for crop in crops:
            assert crop.checkpoint.exists()
            draw_butterfly(crop.size).save(crop.out)

    def run_trial(self, config_path, out_dir, *, gpu, ticks, eval_interval, macro_interval,
                  genome_bank, export_genome_bank, should_stop, keep_checkpoint_at=None,
                  final_image_size=0, timeout=None):  # fmt: skip
        config = json.loads(config_path.read_text())
        self.mid_ticks.append(keep_checkpoint_at)
        with self.lock:
            self.running[gpu] += 1
            assert self.running[gpu] <= self.max_per_gpu
            self.max_parallel_per_gpu[gpu] = max(self.max_parallel_per_gpu[gpu], self.running[gpu])
            self.max_parallel = max(self.max_parallel, sum(self.running.values()))
            self.banks.append(genome_bank)
            self.configs.append(config)
        time.sleep(0.05)
        rng = np.random.default_rng(config["seed"])
        frozen = rng.random() < 0.2
        for i, tick in enumerate(range(eval_interval, ticks + 1, eval_interval)):
            x = 100 if frozen else 100 + 20 * i
            em = world(blob(x, 200), tick, grid=config["grid_size"])
            (out_dir / f"eval_t{tick:06}.flm").write_bytes(em.to_bytes())
            meta = json.dumps({"adapter_name": "Fake", "compute_shader_hash": "abc"}).encode()
            (out_dir / f"ckpt_t{tick:06}.flf").write_bytes(
                b"FLF1" + struct.pack("<I", len(meta)) + meta
            )
            if keep_checkpoint_at and tick - eval_interval < keep_checkpoint_at <= tick:
                (out_dir / f"mid_t{keep_checkpoint_at:06}.flf").write_bytes(b"mid")
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            draw_butterfly(hue=color).save(out_dir / f"macro_t{tick:06}.png")
        if final_image_size:
            draw_butterfly(size=final_image_size).save(out_dir / "final_hires.jpg")
        export_genome_bank.write_bytes(b"bank")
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
        "final_image_size": 64,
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
    entries = data["entries"]
    checkpoints = {e["checkpoint_id"] for e in entries if e["checkpoint_id"]}
    mids = {e["mid_checkpoint_id"] for e in entries if e["mid_checkpoint_id"]}
    assert {p.name for p in config.checkpoints_dir.iterdir()} == checkpoints | mids
    assert 1 <= len(checkpoints) <= config.max_checkpoints
    for e in entries:
        assert bool(e["mid_checkpoint_id"]) == bool(e["checkpoint_id"] and config.mid_tick)
        if e["hires_url"]:
            assert (config.archive_dir / e["hires_url"].removeprefix("/api/archive/media/")).is_file()
    assert not list(config.work_dir.iterdir())
    return data


def test_parallel_sweep_and_resume(tmp_path):
    config, sim = sweep_config(tmp_path), FakeSim()
    Sweep(config, sim, MockEmbedder()).run()
    data = check_files(config)
    assert data["total_evaluated"] == 20
    assert data["total_early_stopped"] > 0
    assert sim.max_parallel == 2
    assert any(sim.banks), "children should start from their parent's genomes"
    first = data["entries"][0]
    assert first["adapter_name"] == "Fake" and first["shader_hash"] == "abc"
    assert first["best_roi"]["speed"] == pytest.approx(0.1, abs=0.01)
    assert (config.archive_dir / "genome_bank.flgb").read_bytes() == b"bank"

    assert set(sim.mid_ticks) == {500}
    assert any(e["hires_url"] for e in data["entries"])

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
        assert c["max_cells"] == 1_280_000
        assert c["initial_pop"] == 48_000
        assert c["init_mode"] == "clonal"
        assert c["sensor_frame"] == "polarity"
        assert c["cell_diameter_texels"] == 0.72
        assert c["num_oases"] == 8
        assert c["crowd_max"] == 3.5

    # Mutations must preserve pinned values and still move 2..5 free levers.
    rng = random.Random(7)
    parent = P.propose_config(1, []).config  # old 512^2 / <=250k parent
    for _ in range(30):
        child = P.mutate(parent, rng, space=space)
        assert child["target_pop"] == 1_000_000
        assert child["init_mode"] == "clonal"
        assert child["sensor_frame"] == "polarity"
        assert child["num_oases"] == 8
        assert child["crowd_max"] == 3.5
        free = [
            p.name for p in P.PARAMS if p.name not in space.overrides and p.name != "target_pop"
        ]
        assert 1 <= sum(child[k] != parent[k] for k in free) <= 5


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
    assert c_tiny["max_cells"] == 5_120 and c_tiny["initial_pop"] <= c_tiny["target_pop"]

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
        ({"overrides": {"unknown_knob": 1}, "strict_schema": True}, "unknown SimConfig field"),
        ({"overrides": {"seed": 123}}, "cannot be overridden"),
        ({"overrides": {"num_oases": 9}}, "num_oases"),
        ({"overrides": {"rnn_hidden": 12}}, "rnn_hidden"),
        ({"overrides": {"rnn_hidden": 264}}, "rnn_hidden"),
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
        return sum(p.inherit_genomes for p in proposals)

    # The parents predate configurable sizes, i.e. they have 8 fully connected neurons.
    assert inheriting() == inheriting(rnn_hidden=8) == inheriting(rnn_fan_in=8) > 20
    assert inheriting(rnn_hidden=32) == 0
    assert inheriting(rnn_fan_in=4) == 0


def test_dense_flag_sets_the_fan_in():
    def network(*flags: str) -> tuple[int, int]:
        space = cli._build_search_space(cli.build_parser().parse_args(["sweep", *flags]))
        return P.network_shape(P.propose_config(1, [], space=space).config)

    assert network() == network("--dense") == (8, 8)
    assert network("--set", "rnn_hidden=64") == (64, 32)
    assert network("--set", "rnn_hidden=64", "--dense") == (64, 64)
    with pytest.raises(ValueError, match="--dense"):
        network("--dense", "--set", "rnn_fan_in=4")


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
    assert all(c["max_cells"] == 640_000 and c["cell_diameter_texels"] == 0.8 for c in sim.configs)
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


def test_trial_log_records_every_trial(tmp_path):
    """`trials.jsonl` also has the rejected and early-stopped trials that `archive.json` drops."""
    config = sweep_config(tmp_path, trials=12, gpus=(0,))
    Sweep(config, FakeSim(), MockEmbedder()).run()
    rows = [json.loads(line) for line in (config.archive_dir / "trials.jsonl").read_text().splitlines()]
    data = json.loads((config.archive_dir / "archive.json").read_text())
    assert len(rows) == 12 == data["total_evaluated"]  # early stops count as evaluated
    assert {r["exp_id"] for r in rows} > {e["exp_id"] for e in data["entries"]}
    stopped = [r for r in rows if "lifeform_score" not in r]
    assert len(stopped) == data["total_early_stopped"] and all(r["outcome"] == "frozen" for r in stopped)
    assert all(r["dna_merge_op"] in {"none", "inherit", "hungarian_crossover", "symbiotic_merge"} for r in rows)


def test_tail_checkpoint_flag_falls_back_to_the_older_name(tmp_path):
    """Simulator builds differ in the flag's name; the wrapper learns it from the first trial."""
    script = tmp_path / "sim-server"
    script.write_text(
        f"""#!/bin/sh
echo "$@" >> {tmp_path}/calls
for arg in "$@"; do
    if [ "$arg" = --tail-checkpoints ]; then
        echo "error: unexpected argument '--tail-checkpoints' found" >&2
        exit 2
    fi
done
exit 0
"""
    )
    script.chmod(0o755)
    sim = SimServer(script)
    for i in range(2):
        assert sim.run_trial(
            tmp_path / "c.json", tmp_path / f"run{i}", gpu=0, ticks=1, eval_interval=1, macro_interval=1
        )
    calls = (tmp_path / "calls").read_text().splitlines()
    # One rejected attempt, then the old name for that trial and every later one.
    assert len(calls) == 3
    assert "--tail-checkpoints" in calls[0]
    assert all("--final-window-only" in c and "--tail-checkpoints" not in c for c in calls[1:])

    # A simulator that knows neither name runs without the flag rather than failing.
    neither = tmp_path / "old-sim"
    neither.write_text(
        f"""#!/bin/sh
for arg in "$@"; do
    case "$arg" in --tail-checkpoints|--final-window-only)
        echo "error: unexpected argument '$arg' found" >&2; exit 2;;
    esac
done
exit 0
"""
    )
    neither.chmod(0o755)
    assert SimServer(neither).run_trial(
        tmp_path / "c.json", tmp_path / "run9", gpu=0, ticks=1, eval_interval=1, macro_interval=1
    )


def test_kept_checkpoints_survive_and_retired_ones_go_last(tmp_path):
    config, sim = sweep_config(tmp_path, trials=8, max_checkpoints=1, mid_checkpoint=0.0), FakeSim()
    Sweep(config, sim, MockEmbedder()).run()
    data = check_files(config)
    assert sim.mid_ticks and set(sim.mid_ticks) == {None}
    holder = next(e["exp_id"] for e in data["entries"] if e["checkpoint_id"])
    # A kept entry holds on to its checkpoint while better ones come and take the free slot.
    (config.archive_dir / STEER_FILE).write_text(json.dumps({"keep": [holder]}))
    Sweep(sweep_config(tmp_path, trials=8, max_checkpoints=1), sim, MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    by_id = {e["exp_id"]: e for e in data["entries"]}
    assert by_id[holder]["checkpoint_id"]
    assert sum(1 for e in data["entries"] if e["checkpoint_id"]) <= 2


def test_parents_come_from_the_searched_network_size():
    from flutterfly_eval.archive import ArchiveEntry
    from flutterfly_eval.search_space import SearchSpace
    from flutterfly_eval.sweep import _same_network

    small = [ArchiveEntry(f"exp-{i:05d}", config={"rnn_hidden": 8}) for i in range(5)]
    big = [ArchiveEntry(f"exp-{i:05d}", config={"rnn_hidden": 32}) for i in range(5, 8)]
    active, embs = small + big, np.eye(8, dtype=np.float32)
    space = SearchSpace(overrides={"rnn_hidden": 8})
    picked, picked_embs = _same_network(active, embs, space)
    assert picked == small and picked_embs.shape == (5, 8)
    # Too few of its own size: every entry may still pass on its physics.
    space = SearchSpace(overrides={"rnn_hidden": 32})
    assert _same_network(active, embs, space)[0] == active


def test_tissue_metrics_are_reported_on_entries(tmp_path):
    """Entries carry the simulator's tissue digest of their last and mid-run checkpoints."""

    class TissueSim(FakeSim):
        def __init__(self):
            super().__init__()
            self.measured = []

        def tissue_metrics(self, checkpoint, later=None):
            self.measured.append((checkpoint.name, later.name if later else None))
            return {"organism_share": 0.5, "threshold": "0.25"}

    sim = TissueSim()
    config = sweep_config(tmp_path, trials=6, gpus=(0,))
    Sweep(config, sim, MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    assert data["entries"] and all(e["tissue"]["organism_share"] == 0.5 for e in data["entries"])
    assert all(first.startswith("mid_t") and later.startswith("ckpt_t") for first, later in sim.measured)

    # A simulator that cannot measure them leaves the field empty instead of failing the trial.
    class Failing(FakeSim):
        def tissue_metrics(self, checkpoint, later=None):
            raise SimError("unknown subcommand")

    config = sweep_config(tmp_path / "b", trials=4, gpus=(0,))
    Sweep(config, Failing(), MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    assert data["entries"] and all(e["tissue"] is None for e in data["entries"])


def test_tissue_metrics_parse_the_summary(tmp_path):
    script = tmp_path / "sim-server"
    script.write_text('#!/bin/sh\necho "$@" > "$(dirname "$0")/args"\necho \'{"organism_share": 0.25}\'\n')
    script.chmod(0o755)
    sim = SimServer(script)
    assert sim.tissue_metrics(tmp_path / "a.flf", tmp_path / "b.flf") == {"organism_share": 0.25}
    args = (tmp_path / "args").read_text().split()
    assert args[0] == "tissue-metrics" and args[-1] == "--summary" and args[2].endswith("b.flf")
    script.write_text("#!/bin/sh\necho nothing\n")
    with pytest.raises(SimError, match="no JSON"):
        sim.tissue_metrics(tmp_path / "a.flf")


def test_run_tags_reach_every_entry_and_the_status(tmp_path):
    """`--tags` labels every entry a sweep adds; later sweeps tag only their own."""
    config = sweep_config(tmp_path, trials=4, gpus=(0,), run_tags=("food", "2m test"))
    Sweep(config, FakeSim(), MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    assert data["entries"] and all(e["run_tags"] == ["food", "2m test"] for e in data["entries"])
    status = json.loads((config.archive_dir / "sweep_status.json").read_text())
    assert status["run_tags"] == ["food", "2m test"]
    first = {e["exp_id"] for e in data["entries"]}

    Sweep(sweep_config(tmp_path, trials=3, gpus=(0,)), FakeSim(), MockEmbedder()).run()
    data = json.loads((config.archive_dir / "archive.json").read_text())
    for e in data["entries"]:
        assert e["run_tags"] == (["food", "2m test"] if e["exp_id"] in first else [])


def test_tags_flag_parsing():
    parse = lambda *flags: cli.build_parser().parse_args(["sweep", *flags]).tags  # noqa: E731
    assert parse() == []
    assert parse("--tags", " food , 2m   test,,food") == ["food", "2m test"]
    with pytest.raises(SystemExit):
        parse("--tags", "x" * 41)
