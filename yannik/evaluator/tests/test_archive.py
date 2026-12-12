import json
from dataclasses import fields

import numpy as np
import pytest
from conftest import draw_butterfly

from flutterfly_eval import archive as A

SCHEMA = """exp_id generation parent_exp_id status preset_name seed tick grid_size adapter_name
shader_hash pc1 pc2 butterfly_score target_sim target_z symmetry_score oe_score oe_trend oe_lag
oe_pop oe_self live_count target_pop field_gini mean_speed roi_count best_roi thumb_url
best_crop_url motion_strip_url checkpoint_id config vlm_caption created_unix_ms""".split()


def at(angle):
    v = np.zeros(8, np.float32)
    v[:2] = np.cos(angle), np.sin(angle)
    return v


def entry(i, sim=0.5, symmetry=0.0, oe=0.0, roi=True):
    return A.ArchiveEntry(
        f"exp-{i:05}", target_sim=sim, symmetry_score=symmetry, oe_score=oe,
        best_roi={"cx": 1.0} if roi else None,
    )  # fmt: skip


def seeded(tmp_path):
    archive = A.Archive(tmp_path, "mock")
    for i in range(4):
        assert archive.submit(entry(i), at(i * 0.7)).reason == "seed"
    return archive


def test_admission_rule(tmp_path):
    archive = seeded(tmp_path)
    assert archive.submit(entry(4), at(2.9)).reason == "novel"
    worse = archive.submit(entry(5, symmetry=-0.1), at(0.71))
    assert (worse.admitted, worse.reason) == (False, "rejected")
    better = archive.submit(entry(6, symmetry=0.4), at(0.72))
    assert (better.reason, better.replaced) == ("replaced", "exp-00001")
    # Open-endedness alone can win too.
    assert archive.submit(entry(7, roi=False, oe=0.3), at(1.41)).replaced == "exp-00002"

    status = {e.exp_id: e.status for e in archive.entries}
    assert [k for k, v in status.items() if v == "retired"] == ["exp-00001", "exp-00002"]
    assert "exp-00005" not in status
    assert (archive.total_evaluated, archive.total_admitted) == (8, 7)
    # A retired neighbor no longer defends its place: exp-00006 does.
    assert archive.submit(entry(8, symmetry=0.2), at(0.70)).reason == "rejected"


def test_z_scores_share_one_distribution(tmp_path):
    archive = A.Archive(tmp_path, "mock")
    sims = [0.70, 0.71, 0.90, 0.72]
    for i, sim in enumerate(sims):
        archive.submit(entry(i, sim), at(i * 0.7))
    mean, sigma = archive.target_stats
    assert (mean, sigma) == pytest.approx((np.mean(sims), np.std(sims)))
    assert [e.target_z for e in archive.entries] == pytest.approx((np.array(sims) - mean) / sigma)
    assert archive.entries[2].best_roi["target_z"] == archive.entries[2].target_z
    # Runs without an organism neither shift the statistics nor look average.
    archive.submit(entry(9, sim=0.0, roi=False), at(3.0))
    assert archive.target_stats == (mean, sigma)
    assert archive.entries[-1].butterfly_score < min(e.butterfly_score for e in archive.entries[:4])


def test_sigma_floor_tames_the_first_runs(tmp_path):
    archive = A.Archive(tmp_path, "mock")
    archive.submit(entry(0, 0.800), at(0))
    archive.submit(entry(1, 0.802), at(1))
    assert abs(archive.entries[1].target_z) < 0.1


def test_round_trip_and_schema(tmp_path):
    archive = seeded(tmp_path)
    archive.record_early_stop()
    archive.save()
    data = json.loads((tmp_path / "archive.json").read_text())
    assert list(data) == [
        "format_version", "updated_unix_ms", "target_name", "embedder_model", "total_evaluated",
        "total_early_stopped", "total_admitted", "genome_bank_path", "entries",
    ]  # fmt: skip
    assert (data["total_evaluated"], data["total_early_stopped"]) == (5, 1)
    assert all(list(row) == SCHEMA for row in data["entries"])
    assert [f.name for f in fields(A.ArchiveEntry)] == SCHEMA

    again = A.Archive(tmp_path, "mock")
    assert again.entries == archive.entries
    assert again.target_stats == archive.target_stats
    np.testing.assert_array_equal(again.embeddings, archive.embeddings)
    assert again.submit(entry(5, symmetry=0.4), at(0.71)).replaced == "exp-00001"
    with pytest.raises(ValueError, match="cannot be compared"):
        A.Archive(tmp_path, "another-model")
    assert not [p for p in tmp_path.iterdir() if "tmp" in p.name]


def test_empty_archive_round_trip(tmp_path):
    archive = A.Archive(tmp_path, "mock")
    archive.record_early_stop()
    archive.save()
    again = A.Archive(tmp_path, "mock")
    assert again.total_evaluated == 1 and again.entries == []
    assert again.submit(entry(1), at(0)).admitted


def test_captions_survive_a_concurrent_sweep(tmp_path):
    archive = seeded(tmp_path)
    archive.save()
    A.update_captions(tmp_path, {"exp-00002": "a moth"})
    archive.submit(entry(9), at(3.0))
    archive.save()
    rows = json.loads((tmp_path / "archive.json").read_text())["entries"]
    assert {r["exp_id"]: r["vlm_caption"] for r in rows if r["vlm_caption"]} == {
        "exp-00002": "a moth"
    }
    assert len(rows) == 5


def test_one_sweep_per_archive(tmp_path):
    second = A.exclusive_sweep(tmp_path)
    with A.exclusive_sweep(tmp_path), pytest.raises(RuntimeError, match="another sweep"), second:
        pass
    with A.exclusive_sweep(tmp_path):
        pass


def test_pca_handles_tiny_archives():
    assert A.pca_2d(np.zeros((0, 0))).shape == (0, 2)
    assert A.pca_2d(at(0)[None]).tolist() == [[0.0, 0.0]]
    assert A.pca_2d(np.stack([at(0), at(0)])).tolist() == [[0.0, 0.0]] * 2
    two = A.pca_2d(np.stack([at(0), at(1)]))
    assert two[0, 0] == pytest.approx(-two[1, 0]) and abs(two[0, 0]) > 0.1
    assert not two[:, 1].any()
    many = np.random.default_rng(0).normal(size=(30, 8))
    pcs = A.pca_2d(many)
    assert np.isfinite(pcs).all() and pcs[:, 0].var() >= pcs[:, 1].var() > 0


def test_motion_strip():
    frames = [draw_butterfly()] * 5
    strip = A.compose_motion_strip(frames, [1, 2, 3, 4, 5])
    assert strip.size == (1536, 384)
    short = np.asarray(A.compose_motion_strip(frames[:2], [1, 2]))
    assert (short[:, 800:] == A.BACKGROUND).all()
    assert short[100:300, 450:700].max() > 200
