"""Search space, and a whole two-GPU sweep against a fake simulator."""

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

from flutterfly_eval import search_space as P
from flutterfly_eval.archive import ArchiveEntry
from flutterfly_eval.embedder import MockEmbedder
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
        assert c["target_pop"] <= c["max_cells"] and 80_000 <= c["target_pop"] <= 250_000
        assert 0 <= c["num_oases"] <= 6 and len(c["decay_morphogens"]) == 8
        assert c["initial_pop"] >= 0.04 * c["target_pop"]
        if c["num_oases"] == 0:
            assert c["ambient_energy"] >= P.MIN_AMBIENT_WITHOUT_OASES
    assert {c["init_mode"] for c in configs} == {"clonal", "uniform"}
    assert {c["num_oases"] for c in configs} == set(range(7))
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

    def __init__(self):
        self.running = set()
        self.max_parallel = 0
        self.lock = threading.Lock()
        self.banks = []

    def render_synthetic(self, out_dir, gpu=0, count=16):
        (out_dir / "butterflies").mkdir(parents=True, exist_ok=True)
        draw_butterfly().save(out_dir / "butterflies" / "butterfly_00.png")

    def render_crops(self, crops, spec_path, gpu=0):
        for crop in crops:
            assert crop.checkpoint.exists()
            draw_butterfly(crop.size).save(crop.out)

    def run_trial(self, config_path, out_dir, *, gpu, ticks, eval_interval, macro_interval,
                  genome_bank, export_genome_bank, should_stop):  # fmt: skip
        config = json.loads(config_path.read_text())
        with self.lock:
            assert gpu not in self.running
            self.running.add(gpu)
            self.max_parallel = max(self.max_parallel, len(self.running))
            self.banks.append(genome_bank)
        time.sleep(0.05)
        rng = np.random.default_rng(config["seed"])
        frozen = rng.random() < 0.2
        for i, tick in enumerate(range(eval_interval, ticks + 1, eval_interval)):
            x = 100 if frozen else 100 + 20 * i
            em = world(blob(x, 200), tick)
            (out_dir / f"eval_t{tick:06}.flm").write_bytes(em.to_bytes())
            meta = json.dumps({"adapter_name": "Fake", "compute_shader_hash": "abc"}).encode()
            (out_dir / f"ckpt_t{tick:06}.flf").write_bytes(
                b"FLF1" + struct.pack("<I", len(meta)) + meta
            )
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            draw_butterfly(hue=color).save(out_dir / f"macro_t{tick:06}.png")
        export_genome_bank.write_bytes(b"bank")
        with self.lock:
            self.running.discard(gpu)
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
    assert any(sim.banks), "children should start from their parent's genomes"
    first = data["entries"][0]
    assert first["adapter_name"] == "Fake" and first["shader_hash"] == "abc"
    assert first["best_roi"]["speed"] == pytest.approx(0.1, abs=0.01)
    assert (config.archive_dir / "genome_bank.flgb").read_bytes() == b"bank"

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
