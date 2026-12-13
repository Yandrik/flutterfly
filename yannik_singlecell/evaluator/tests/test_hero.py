"""Storyboard, winner selection, and breeding against a fake simulator."""

import json
import math
import struct

import pytest
from conftest import blob, world

from flutterfly_eval import cli
from flutterfly_eval import hero as H
from flutterfly_eval.sim import SimError, SimServer

CONFIG = {"init_mode": "clonal", "initial_pop": 12_000, "target_pop": 100_000, "seed": 1}


def row(i, score=0.0, *, stored=True, organism=True, **changes):
    exp_id = f"exp-{i:05}"
    return {
        "exp_id": exp_id,
        "parent_exp_id": None,
        "status": "active",
        "seed": 40 + i,
        "tick": 3200,
        "grid_size": 512,
        "adapter_name": "Fake GPU",
        "butterfly_score": score,
        "live_count": 600,
        "field_gini": 0.5,
        "mean_speed": 0.2,
        "best_roi": {"cx": 500.0, "cy": 20.0, "radius": 30.0} if organism else None,
        "checkpoint_id": f"{exp_id}_t003200.flf" if stored else None,
        "config": CONFIG,
    } | changes


def write_archive(directory, *rows, ranking=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "archive.json").write_text(json.dumps({"entries": rows}))
    if ranking is not None:
        report = {"ranking": [{"exp_id": f"exp-{i:05}"} for i in ranking]}
        (directory / "vlm_judge.json").write_text(json.dumps(report))
    return directory


def write_checkpoint(path, seed, tick=3200):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({"seed": seed, "tick": tick}).encode()
    path.write_bytes(b"FLF1" + struct.pack("<I", len(meta)) + meta)


class FakeSim:
    """Records the calls. `exact_bank` is the genome bank that reproduces the archived run."""

    def __init__(self, exact_bank=None):
        self.calls = []
        self.exact_bank = exact_bank

    def run_trial(self, config_path, out_dir, *, ticks, genome_bank=None, **kwargs):
        config = json.loads(config_path.read_text())
        self.calls.append(("run", config, ticks, genome_bank))
        out_dir.mkdir(parents=True)
        (out_dir / "initial_state_hash.txt").write_text("a" * 64)
        exact = genome_bank == self.exact_bank
        em = world(blob(100, 100), ticks, field_gini=0.5 if exact else 0.6)
        (out_dir / f"eval_t{ticks:06}.flm").write_bytes(em.to_bytes())
        write_checkpoint(out_dir / f"ckpt_t{ticks:06}.flf", config["seed"], ticks)
        return True

    def export_specimen(self, checkpoint, cx, cy, radius, output, gpu=0):
        assert checkpoint.exists()
        self.calls.append(("export", checkpoint, cx, cy, radius, gpu))
        output.write_bytes(b"FLSP")

    def breed_hero(self, specimen, config, output, *, preview_png, **kwargs):
        assert specimen.exists()
        self.calls.append(("breed", config, kwargs))
        output.write_bytes(b"hero")
        preview_png.write_bytes(b"png")

    def render_video(self, input_path, output, **kwargs):
        assert input_path.exists() and kwargs["storyboard"].exists()
        self.calls.append(("render", input_path, kwargs))
        output.write_bytes(b"mp4")

    def names(self):
        return [c[0] for c in self.calls]


# -- storyboard ----------------------------------------------------------------------------------


def sample(board, t, grid):
    """Camera and shader of `Storyboard::sample` in crates/sim-server/src/video.rs."""
    frames = board["keyframes"]
    i = max(k for k, f in enumerate(frames) if f["t"] <= t)
    a, b = frames[i], frames[min(i + 1, len(frames) - 1)]
    u = min(max((t - a["t"]) / max(b["t"] - a["t"], 1e-6), 0.0), 1.0)
    s = u * u * (3 - 2 * u)

    def pan(key):
        d = b[key] - a[key]
        return (a[key] + (d - grid * round(d / grid)) * s) % grid

    zoom = math.exp(math.log(a["zoom"]) + (math.log(b["zoom"]) - math.log(a["zoom"])) * s)
    return pan("cx"), pan("cy"), zoom, (a if u < 0.5 else b)["mode"]


def test_storyboard_schema_and_acts():
    board = H.build_hero_storyboard(300, 700, 1024, 26.0)
    assert json.loads(json.dumps(board, allow_nan=False)) == board
    assert list(board) == ["keyframes"]
    frames = board["keyframes"]
    assert all(
        list(f) == ["t", "cx", "cy", "zoom", "mode", "contours", "contour_opacity", "bloom",
                    "exposure"]
        for f in frames
    )  # fmt: skip
    acts = [(f["t"], f["zoom"], f["mode"], f["contours"]) for f in frames]
    assert acts == [
        (0.00, 1.0, "stained_glass", True),
        (0.25, 8.0, "stained_glass", True),
        (0.52, 26.0, "stained_glass", False),
        (0.76, 26.0, "voronoi_dome", False),
        (1.00, pytest.approx(22.1), "brightfield", True),
    ]
    assert [(f["cx"], f["cy"]) for f in frames] == [(512, 512)] + [(300, 700)] * 4


def test_storyboard_without_other_shaders_keeps_the_camera():
    plain = H.build_hero_storyboard(1, 2, include_dome_and_brightfield=False)["keyframes"]
    full = H.build_hero_storyboard(1, 2)["keyframes"]
    assert {f["mode"] for f in plain} == {"stained_glass"}
    assert [(f["t"], f["zoom"], f["contours"]) for f in plain] == [
        (f["t"], f["zoom"], f["contours"]) for f in full
    ]


@pytest.mark.parametrize("max_zoom", [0.0, 1.0, 5.0, 26.0, 5000.0])
@pytest.mark.parametrize("center", [(512, 512), (-10, 1500), (1023.9, 0)])
def test_interpolated_storyboard_stays_in_bounds(max_zoom, center):
    board = H.build_hero_storyboard(*center, 1024, max_zoom)
    times = [f["t"] for f in board["keyframes"]]
    assert times == sorted(times) and (times[0], times[-1]) == (0.0, 1.0)
    samples = [sample(board, i / 359, 1024) for i in range(360)]
    for cx, cy, zoom, _ in samples:
        assert 0 <= cx < 1024 and 0 <= cy < 1024
        assert 1 - 1e-9 <= zoom <= H.MAX_ZOOM + 1e-9
    # The zoom never jumps, and only falls in the last act.
    zooms = [s[2] for s in samples]
    assert all(b / a < 1.15 for a, b in zip(zooms, zooms[1:], strict=False))
    before_finale = [z for i, z in enumerate(zooms) if i / 359 <= 0.76]
    assert all(b >= a - 1e-9 for a, b in zip(before_finale, before_finale[1:], strict=False))
    modes = list(dict.fromkeys(s[3] for s in samples))
    assert modes == ["stained_glass", "voronoi_dome", "brightfield"]


# -- winner --------------------------------------------------------------------------------------


def test_winner_by_butterfly_score(tmp_path):
    write_archive(
        tmp_path,
        row(1, 1.0),
        row(2, 2.0),
        row(3, 9.0, stored=False),
        row(4, 9.0, organism=False),
        row(5, 9.0, status="retired", stored=False),
    )
    assert H.pick_winner(tmp_path)["exp_id"] == "exp-00002"
    assert H.pick_winner(tmp_path, "exp-00005")["exp_id"] == "exp-00005"
    with pytest.raises(ValueError, match="exp-00099"):
        H.pick_winner(tmp_path, "exp-00099")


def test_winner_without_stored_checkpoints(tmp_path):
    retired = row(1, 9.0, stored=False, status="retired")
    write_archive(tmp_path, retired, row(2, 1.0, stored=False))
    assert H.pick_winner(tmp_path)["exp_id"] == "exp-00002"
    write_archive(tmp_path, retired)
    assert H.pick_winner(tmp_path)["exp_id"] == "exp-00001"
    write_archive(tmp_path, row(1, organism=False))
    with pytest.raises(ValueError, match="no entry"):
        H.pick_winner(tmp_path)


def test_vlm_ranking_beats_the_butterfly_score(tmp_path):
    rows = [row(1, 1.0), row(2, 2.0), row(3, 3.0), row(4, stored=False)]
    # The VLM's favorite has no checkpoint and its second is no longer in the archive.
    write_archive(tmp_path, *rows, ranking=[4, 7, 1, 3])
    assert H.pick_winner(tmp_path)["exp_id"] == "exp-00001"
    assert H.pick_winner(tmp_path, "exp-00003")["exp_id"] == "exp-00003"
    write_archive(tmp_path, *rows, ranking=[7])
    assert H.pick_winner(tmp_path)["exp_id"] == "exp-00003"


def test_specimen_region_is_clamped():
    assert H.specimen_region(row(1)) == (500.0, 20.0, pytest.approx(42.0))
    edge = {"cx": 512.0, "cy": -3.0, "radius": 1.0}
    assert H.specimen_region(row(1, best_roi=edge)) == (0.0, 509.0, 4.0)
    huge = {"cx": 1.0, "cy": 1.0, "radius": 400.0}
    assert H.specimen_region(row(1, best_roi=huge))[2] == pytest.approx(230.4)
    with pytest.raises(ValueError, match="no tracked organism"):
        H.specimen_region(row(1, organism=False))


# -- breeding ------------------------------------------------------------------------------------


def test_breeds_and_films_the_stored_checkpoint(tmp_path):
    archive = write_archive(tmp_path / "archive", row(1, 1.0), row(2, 2.0))
    source = tmp_path / "ckpt" / "exp-00002_t003200.flf"
    write_checkpoint(source, seed=42)
    sim, out = FakeSim(), tmp_path / "out"
    result = H.run_breed_hero(
        archive, tmp_path / "ckpt", out, sim, gpu=2, copies=3, target_pop=2_000_000, frames=12,
        max_zoom=20.0,
    )  # fmt: skip
    assert sim.names() == ["export", "breed", "render"]
    assert sim.calls[0] == ("export", source, 500.0, 20.0, pytest.approx(42.0), 2)
    _, config, options = sim.calls[1]
    assert config == source
    assert options == {
        "gpu": 2, "grid_size": 1024, "target_pop": 2_000_000, "copies": 3, "warmup_ticks": 120,
        "genome_bank": None,
    }  # fmt: skip
    _, filmed, options = sim.calls[2]
    assert filmed == out / "hero.flf"
    assert (options["cx"], options["cy"], options["frames"]) == (512, 512, 12)
    assert options["follow_roi"] and options["supersample"]

    assert (result.exp_id, result.regenerated) == ("exp-00002", False)
    assert {p.name for p in out.iterdir()} == {
        "specimen.flsp", "hero.flf", "hero_preview_6x.png", "storyboard.json", "hero_meta.json",
        "hero_showcase.mp4",
    }  # fmt: skip
    assert json.loads(result.storyboard.read_text())["keyframes"][2]["zoom"] == 20.0
    meta = json.loads(result.meta.read_text())
    assert (meta["exp_id"], meta["copies"], meta["video"]) == ("exp-00002", 3, "hero_showcase.mp4")
    assert json.loads((archive / "hero_meta.json").read_text()) == meta


def test_no_video_and_genome_bank(tmp_path):
    archive = write_archive(tmp_path, row(1))
    write_checkpoint(tmp_path / "exp-00001_t003200.flf", seed=41)
    with pytest.raises(FileNotFoundError, match="genome_bank"):
        H.run_breed_hero(archive, tmp_path, tmp_path, FakeSim(), use_genome_bank=True)
    (tmp_path / "genome_bank.flgb").write_bytes(b"bank")
    sim = FakeSim()
    result = H.run_breed_hero(
        archive, tmp_path, tmp_path / "out", sim, use_genome_bank=True, render_video=False
    )
    assert sim.names() == ["export", "breed"]
    assert sim.calls[1][2]["genome_bank"] == tmp_path / "genome_bank.flgb"
    assert result.video is None and json.loads(result.meta.read_text())["video"] is None


@pytest.mark.parametrize("inherited", [True, False])
def test_missing_checkpoint_is_simulated_again(tmp_path, inherited):
    archive = write_archive(
        tmp_path / "a", row(1, 9.0, organism=False), row(2, stored=False, parent_exp_id="exp-00001")
    )
    bank = archive / "runs" / "exp-00001" / "genomes.flgb"
    bank.parent.mkdir(parents=True)
    bank.write_bytes(b"bank")
    sim = FakeSim(exact_bank=bank if inherited else None)
    result = H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", sim)

    runs = [c for c in sim.calls if c[0] == "run"]
    assert [c[3] for c in runs] == ([bank] if inherited else [bank, None])
    assert all(c[1] == CONFIG | {"seed": 42} and c[2] == 3200 for c in runs)
    assert result.regenerated and result.source_checkpoint.exists()
    assert [p.name for p in (tmp_path / "ckpt").iterdir()] == ["exp-00002_t003200.flf"]
    assert not list((tmp_path / "out").glob(".replay-*"))

    # The next run finds it.
    again = FakeSim()
    assert not H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", again).regenerated
    assert again.names() == ["export", "breed", "render"]


def test_uniform_worlds_tell_whether_they_inherited(tmp_path):
    bank = tmp_path / "runs" / "exp-00001" / "genomes.flgb"
    child = row(2, parent_exp_id="exp-00001")
    assert H.genome_bank_candidates(tmp_path, child) == [None]
    bank.parent.mkdir(parents=True)
    bank.write_bytes(b"bank")
    uniform = CONFIG | {"init_mode": "uniform"}
    assert H.genome_bank_candidates(tmp_path, child | {"config": uniform}) == [bank]
    filled = uniform | {"initial_pop": 72_000}
    assert H.genome_bank_candidates(tmp_path, child | {"config": filled}) == [None]
    custom = uniform | {"initial_pop": 48_000}
    assert H.genome_bank_candidates(tmp_path, child | {"config": custom}) == [bank, None]


def test_wrong_worlds_are_not_bred(tmp_path):
    archive = write_archive(tmp_path / "a", row(1))
    diverging = FakeSim(exact_bank="never")
    with pytest.raises(SimError, match="Fake GPU"):
        H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", diverging)
    assert diverging.names() == ["run"] and not (tmp_path / "ckpt").exists()

    write_checkpoint(tmp_path / "ckpt" / "exp-00001_t003200.flf", seed=999)
    sim = FakeSim()
    with pytest.raises(ValueError, match="another run"):
        H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", sim)
    assert not sim.calls


@pytest.mark.parametrize(
    "options", [{"copies": 0}, {"copies": 17}, {"target_pop": 4_194_304}, {"grid_size": 1001}]
)
def test_rejects_what_the_simulator_cannot_do(tmp_path, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        H.run_breed_hero(tmp_path, tmp_path, tmp_path, FakeSim(), **options)


# -- command lines -------------------------------------------------------------------------------


@pytest.fixture
def recorder(tmp_path):
    """A `sim-server` that writes its arguments to a file, and a reader for them."""
    script = tmp_path / "sim-server"
    script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {tmp_path}/args\n')
    script.chmod(0o755)
    return SimServer(script), lambda: (tmp_path / "args").read_text().splitlines()


def test_sim_server_arguments(tmp_path, recorder):
    sim, args = recorder
    sim.export_specimen(tmp_path / "a.flf", 1.5, 2.5, 30.0, tmp_path / "new" / "s.flsp", gpu=1)
    assert args() == [
        "export-specimen", "--checkpoint", f"{tmp_path}/a.flf", "--cx", "1.5", "--cy", "2.5",
        "--radius", "30.0", "--output", f"{tmp_path}/new/s.flsp", "--gpu", "1",
    ]  # fmt: skip

    sim.breed_hero(tmp_path / "s.flsp", "clonal", tmp_path / "h.flf")
    assert args() == [
        "breed-hero", "--specimen", f"{tmp_path}/s.flsp", "--config", "clonal",
        "--output", f"{tmp_path}/h.flf", "--gpu", "0", "--grid-size", "1024",
        "--target-pop", "1000000", "--copies", "4", "--warmup-ticks", "120",
    ]  # fmt: skip
    sim.breed_hero(
        tmp_path / "s", "clonal", tmp_path / "h", preview_png=tmp_path / "p.png", seed=0,
        genome_bank=tmp_path / "b",
    )  # fmt: skip
    assert args()[-6:] == [
        "--preview-png", f"{tmp_path}/p.png", "--seed", "0", "--genome-bank", f"{tmp_path}/b",
    ]  # fmt: skip

    sim.render_video("hero_1m", tmp_path / "v.mp4")
    flags = ("--cx", "--cy", "--storyboard", "--no-supersample", "--no-contours", "--follow-roi")
    assert not set(flags) & set(args())
    sim.render_video(
        "hero_1m", tmp_path / "v.mp4", cx=0.0, cy=0.0, storyboard=tmp_path / "s.json",
        supersample=False, contours=False, follow_roi=True,
    )  # fmt: skip
    assert set(flags) <= set(args())


def test_cli_breed_hero(tmp_path, monkeypatch, recorder, capsys):
    archive = write_archive(tmp_path / "a", row(1))
    write_checkpoint(tmp_path / "ckpt" / "exp-00001_t003200.flf", seed=41)
    sim = FakeSim()
    monkeypatch.setattr(cli, "SimServer", lambda path: sim)
    command = ["breed-hero", "--archive-dir", str(archive), "--checkpoints-dir",
               str(tmp_path / "ckpt"), "--copies", "2", "--frames", "9"]  # fmt: skip
    assert cli.main([*command, "--render-video"]) == 0
    assert sim.names() == ["export", "breed", "render"]
    assert sim.calls[1][2]["copies"] == 2 and sim.calls[2][2]["frames"] == 9
    assert str(archive / "hero" / "hero_showcase.mp4") in capsys.readouterr().out
    assert cli.main([*command, "--no-render-video"]) == 0
    assert sim.names()[3:] == ["export", "breed"]
    assert cli.main([*command, "--exp-id", "nope"]) == 1
    assert "no entry nope" in capsys.readouterr().err


def test_recorded_founders_override_parent_and_never_fall_back(tmp_path):
    child = row(
        2, stored=False, parent_exp_id="exp-00001", used_founder_bank=True,
        initial_state_hash="a" * 64,
    )
    archive = write_archive(tmp_path / "a", child)
    bank = archive / "runs" / child["exp_id"] / "founders.flgb"
    parent = archive / "runs" / "exp-00001" / "genomes.flgb"
    parent.parent.mkdir(parents=True)
    parent.write_bytes(b"parent")
    assert H.genome_bank_candidates(archive, child | {"used_founder_bank": False}) == [None]
    sim = FakeSim(exact_bank=bank)
    with pytest.raises(FileNotFoundError, match="founders.flgb"):
        H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", sim)
    assert not sim.calls
    bank.parent.mkdir()
    bank.write_bytes(b"merged")
    assert H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", sim).regenerated
    assert sim.calls[0][3] == bank


def test_regeneration_rejects_mismatched_initial_state(tmp_path):
    archive = write_archive(tmp_path / "a", row(1, stored=False, initial_state_hash="b" * 64))
    with pytest.raises(SimError, match="tick-zero"):
        H.run_breed_hero(archive, tmp_path / "ckpt", tmp_path / "out", FakeSim())
    assert not (tmp_path / "ckpt").exists()
