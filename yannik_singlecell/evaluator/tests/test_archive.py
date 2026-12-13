import json
from dataclasses import fields

import numpy as np
import pytest
from conftest import draw_butterfly

from flutterfly_eval import archive as A

SCHEMA = """exp_id generation parent_exp_id status preset_name seed tick grid_size adapter_name
shader_hash pc1 pc2 butterfly_score organism_score target_sim target_cal target_z symmetry_score
oe_score oe_trend oe_lag oe_pop oe_self live_count target_pop field_gini mean_speed roi_count
best_roi thumb_url best_crop_url motion_strip_url checkpoint_id config vlm_caption
created_unix_ms lifeform_score lifeform_breakdown dna_parents dna_merge_op used_founder_bank initial_state_hash
hires_url mid_checkpoint_id mid_tick materials max_tier_crafted materials_discovered
craft_score""".split()


def at(angle):
    v = np.zeros(8, np.float32)
    v[:2] = np.cos(angle), np.sin(angle)
    return v


def entry(i, sim=0.5, symmetry=0.0, oe=0.0, roi=True, cal=0.0, isolation=1.0, roi_score=0.5):
    return A.ArchiveEntry(
        f"exp-{i:05}",
        target_sim=sim,
        target_cal=cal,
        symmetry_score=symmetry,
        oe_score=oe,
        best_roi={"cx": 1.0, "score": roi_score, "crop_isolation": isolation} if roi else None,
    )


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
        archive.submit(entry(i, sim, cal=0.5), at(i * 0.7))
    mean, sigma = archive.target_stats
    assert (mean, sigma) == pytest.approx((np.mean(sims), np.std(sims)))
    assert [e.target_z for e in archive.entries] == pytest.approx((np.array(sims) - mean) / sigma)
    assert archive.entries[2].best_roi["target_z"] == archive.entries[2].target_z
    # Runs without an organism neither shift the statistics nor outrank real organisms.
    archive.submit(entry(9, sim=0.0, roi=False), at(3.0))
    assert archive.target_stats == (mean, sigma)
    assert archive.entries[-1].butterfly_score == 0.0
    assert archive.entries[-1].organism_score == 0.0
    assert archive.entries[-1].selection_score < min(
        e.selection_score for e in archive.entries[:4]
    )


def test_trash_archive_cannot_inflate_butterfly_score(tmp_path):
    """Even when every trial is soup/wallpaper, calibrated butterfly_score stays at 0."""
    from flutterfly_eval.embedder import (
        MockEmbedder,
        build_butterfly_target_bank,
        calibrate_target_score,
        generate_failure_distractors,
        score_against_target,
    )
    from flutterfly_eval.symmetry import compute_bilateral_symmetry

    targets = tmp_path / "targets"
    (targets / "butterflies").mkdir(parents=True)
    draw_butterfly().save(targets / "butterflies" / "butterfly_00.png")
    embedder = MockEmbedder()
    bank = build_butterfly_target_bank(targets, embedder)

    archive = A.Archive(tmp_path / "a", embedder.name)
    archive.configure_calibration(embedder, bank)
    mosaics = generate_failure_distractors(size=128, seed_offset=500)["mosaic"]
    for i, img in enumerate(mosaics):
        sym = compute_bilateral_symmetry(img)
        margin = score_against_target(embedder.embed_images([img])[0], bank)
        cal = calibrate_target_score(margin, bank)
        e = A.ArchiveEntry(
            f"exp-{i:05}",
            target_sim=margin,
            target_cal=cal,
            symmetry_score=sym.score,
            best_roi={
                "cx": 1.0,
                "score": 0.4,
                "crop_isolation": sym.isolation,
                "raw_symmetry": sym.raw_score,
            },
        )
        archive.submit(e, at(i * 0.5))
    assert all(e.butterfly_score == 0.0 for e in archive.entries)

    # An isolated circle earns Stage-1 organism_score > 0 (beats median-OE soup on merit)
    # while keeping butterfly_score == 0.
    circle_entry = entry(10, sim=-0.12, cal=-1.0, symmetry=0.0, isolation=1.0, roi_score=0.5)
    archive.submit(circle_entry, at(3.0))
    assert circle_entry.organism_score == pytest.approx(0.5)
    assert circle_entry.butterfly_score == 0.0
    median_soup = A.ArchiveEntry("exp-00011", oe_score=0.08)
    assert circle_entry.merit > median_soup.merit

    # A true isolated symmetric butterfly clearly beats both wallpaper and circle.
    bf_img = draw_butterfly()
    bf_sym = compute_bilateral_symmetry(bf_img)
    bf_margin = score_against_target(embedder.embed_images([bf_img])[0], bank)
    bf_cal = calibrate_target_score(bf_margin, bank)
    bf_entry = A.ArchiveEntry(
        "exp-00012",
        target_sim=bf_margin,
        target_cal=bf_cal,
        symmetry_score=bf_sym.score,
        best_roi={
            "cx": 1.0,
            "score": 0.8,
            "crop_isolation": bf_sym.isolation,
            "raw_symmetry": bf_sym.raw_score,
        },
    )
    archive.submit(bf_entry, at(4.0))
    assert bf_entry.butterfly_score > 0.75
    assert bf_entry.selection_score > circle_entry.selection_score


def test_legacy_archive_resume_migrates_without_fabricating_isolation(tmp_path):
    """Loading a v1 archive never stamps crop_isolation=1.0 onto old wallpaper; migration
    recomputes true isolation, symmetry and target_cal from saved crops."""
    from flutterfly_eval.embedder import (
        MockEmbedder,
        build_butterfly_target_bank,
        generate_failure_distractors,
    )

    archive_dir = tmp_path / "legacy"
    (archive_dir / "runs" / "exp-00001").mkdir(parents=True)
    (archive_dir / "runs" / "exp-00002").mkdir(parents=True)
    wallpaper = generate_failure_distractors(size=128)["mosaic"][0]
    wallpaper.save(archive_dir / "runs" / "exp-00001" / "best_crop.png")
    draw_butterfly().save(archive_dir / "runs" / "exp-00002" / "best_crop.png")

    legacy_entries = [
        {
            "exp_id": "exp-00001",
            "status": "active",
            "butterfly_score": 0.98,
            "target_sim": 0.165,
            "target_z": 1.11,
            "symmetry_score": 0.15,
            "best_roi": {"cx": 100.0, "cy": 100.0, "radius": 20.0, "score": 0.6},
            "best_crop_url": A.media_url("runs/exp-00001/best_crop.png"),
        },
        {
            "exp_id": "exp-00002",
            "status": "active",
            "butterfly_score": 0.50,
            "target_sim": 0.140,
            "target_z": 0.10,
            "symmetry_score": 0.40,
            "best_roi": {"cx": 200.0, "cy": 200.0, "radius": 20.0, "score": 0.7},
            "best_crop_url": A.media_url("runs/exp-00002/best_crop.png"),
        },
    ]
    payload = {
        "format_version": 1,
        "updated_unix_ms": 1,
        "target_name": A.TARGET_NAME,
        "embedder_model": "mock",
        "total_evaluated": 2,
        "total_early_stopped": 0,
        "total_admitted": 2,
        "genome_bank_path": A.GENOME_BANK,
        "entries": legacy_entries,
    }
    (archive_dir / "archive.json").write_text(json.dumps(payload))
    np.savez(
        archive_dir / "embeddings.npz",
        embeddings=np.stack([at(0.0), at(1.0)]),
        exp_ids=np.array(["exp-00001", "exp-00002"], dtype=np.str_),
        target_stats=np.array([2, 0.15, 0.001]),
    )

    loaded = A.Archive(archive_dir, "mock")
    assert loaded.needs_migration()
    # Before migration, missing crop_isolation must NOT be fabricated as 1.0.
    for e in loaded.entries:
        assert "crop_isolation" not in e.best_roi
        assert e.butterfly_score == 0.0
        assert e.organism_score == 0.0

    # Migration recomputes real metrics from saved crops.
    targets = tmp_path / "targets"
    (targets / "butterflies").mkdir(parents=True)
    draw_butterfly().save(targets / "butterflies" / "butterfly_00.png")
    embedder = MockEmbedder()
    bank = build_butterfly_target_bank(targets, embedder)
    loaded.configure_calibration(embedder, bank)
    loaded.save()

    assert not loaded.needs_migration()
    assert loaded.scoring_version == A.SCORING_VERSION
    assert loaded.calibration and loaded.calibration["bank_hash"] == bank.bank_hash
    by_id = {e.exp_id: e for e in loaded.entries}
    assert by_id["exp-00001"].best_roi["crop_isolation"] == 0.0
    assert by_id["exp-00001"].butterfly_score == 0.0
    assert by_id["exp-00001"].organism_score == 0.0
    assert by_id["exp-00002"].best_roi["crop_isolation"] > 0.9
    assert by_id["exp-00002"].butterfly_score > 0.7
    assert by_id["exp-00002"].organism_score > 0.6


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
        "format_version", "scoring_version", "updated_unix_ms", "target_name", "embedder_model",
        "calibration", "objective", "total_evaluated", "total_early_stopped", "total_admitted",
        "genome_bank_path", "entries",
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


def test_projection_only_changes_on_admission(tmp_path, monkeypatch):
    sizes = []
    project = A.pca_2d

    def counted(rows):
        sizes.append(len(rows))
        return project(rows)

    monkeypatch.setattr(A, "pca_2d", counted)
    archive = A.Archive(tmp_path, "mock")
    archive.submit(entry(1), at(0))
    archive.save()
    archive.record_early_stop()
    archive.save()
    archive.submit(entry(2), at(1))
    archive.save()
    assert sizes == [1, 2]
    assert A.Archive(tmp_path, "mock").total_evaluated == 3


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


def _lifeform_entry(exp_id: str, lifeform: float, *, target_cal: float = 0.9, frames: int = 4):
    """An entry as the sweep writes it: a best ROI with a lifeform breakdown and butterfly inputs."""
    return A.ArchiveEntry(
        exp_id,
        target_cal=target_cal,
        symmetry_score=0.6,
        lifeform_score=lifeform,
        lifeform_breakdown={"lifeform_score": lifeform},
        best_roi={
            "score": 0.8, "crop_isolation": 1.0, "raw_symmetry": 0.6,
            "lifeform_score": lifeform, "butterfly_frames": frames,
        },
    )  # fmt: skip


def test_butterfly_is_a_tag_on_lifeforms_and_never_buys_admission(tmp_path):
    archive = A.Archive(tmp_path, "mock")
    looker = _lifeform_entry("exp-00001", 0.30)  # a lifeform that also looks like a butterfly
    plain = _lifeform_entry("exp-00002", 0.30, target_cal=-0.5)
    failed = _lifeform_entry("exp-00003", 0.04)  # looks like one, but is no lifeform
    glimpse = _lifeform_entry("exp-00004", 0.30, frames=2)  # seen in two snapshots only
    for entry in (looker, plain, failed, glimpse):
        archive.rescore(entry)

    assert looker.butterfly_score > 0.7 > plain.butterfly_score
    assert failed.butterfly_score == 0.0 and glimpse.butterfly_score == 0.0
    # Same lifeform score: same fitness for parent selection, same merit for admission.
    assert looker.selection_score == plain.selection_score == 0.30
    assert looker.merit == plain.merit
    assert failed.merit < plain.merit
    # The tag still orders the butterfly leaderboard, and breaks exact ties on the main one.
    assert A.butterfly_rank_key(looker) > A.butterfly_rank_key(plain)
    assert A.entry_rank_key(looker) > A.entry_rank_key(plain)
    better = _lifeform_entry("exp-00005", 0.31, target_cal=-0.5)
    archive.rescore(better)
    assert A.entry_rank_key(better) > A.entry_rank_key(looker)
