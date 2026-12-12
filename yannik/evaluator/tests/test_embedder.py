import numpy as np
import pytest
from conftest import draw_butterfly, draw_circle

from flutterfly_eval import embedder as E


def unit(*angles):
    return np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def test_target_bank(tmp_path):
    with pytest.raises(FileNotFoundError):
        E.build_butterfly_target_bank(tmp_path, E.MockEmbedder())
    (tmp_path / "butterflies").mkdir()
    (tmp_path / "distractors").mkdir()
    for i, hue in enumerate([(230, 60, 200), (60, 160, 250), (240, 200, 30)]):
        draw_butterfly(hue=hue).save(tmp_path / "butterflies" / f"butterfly_{i:02}.png")
    draw_circle().save(tmp_path / "distractors" / "circle_00.png")
    bank = E.build_butterfly_target_bank(tmp_path, E.MockEmbedder())
    assert bank.embeddings.shape == (3, 192)
    assert np.linalg.norm(bank.prototype) == pytest.approx(1)
    assert {"circle", "filament", "mosaic", "noise", "rosette"} <= set(bank.distractor_names)
    known, other = E.MockEmbedder().embed_images([draw_butterfly(), draw_circle()])
    bf_margin = E.score_against_target(known, bank)
    ci_margin = E.score_against_target(other, bank)
    assert 1.0 >= bf_margin > ci_margin + 0.05
    assert E.calibrate_target_score(bf_margin, bank) > 0.7
    assert E.calibrate_target_score(ci_margin, bank) <= 0.05
    # Held-out failure distractors (unseen seeds) must also score at or below the ceiling.
    held_out = E.generate_failure_distractors(size=64, seed_offset=10_000)
    for family in ("mosaic", "filament", "rosette"):
        for emb in E.MockEmbedder().embed_images(held_out[family]):
            assert E.calibrate_target_score(E.score_against_target(emb, bank), bank) <= 0.05
    # Bank fingerprint is non-empty and deterministic across rebuilds.
    again = E.build_butterfly_target_bank(tmp_path, E.MockEmbedder())
    assert bank.bank_hash and bank.bank_hash == again.bank_hash
    # The scale of the query must not matter.
    assert E.score_against_target(5 * known, bank) == pytest.approx(bf_margin)


def test_open_endedness_rewards_lasting_change():
    frozen = E.compute_open_endedness(unit(0, 0, 0, 0, 0))
    drifting = E.compute_open_endedness(unit(0, 0.2, 0.4, 0.6, 0.8))
    flicker = E.compute_open_endedness(unit(0, 0.4, 0, 0.4, 0))
    settled = E.compute_open_endedness(unit(0, 0.8, 0.8, 0.8, 0.8))
    assert frozen.score == pytest.approx(0, abs=1e-6)
    assert drifting.score > 2 * max(flicker.score, settled.score)
    assert flicker.self_delta > drifting.self_delta
    assert settled.trend == pytest.approx(0, abs=1e-6)
    assert drifting.score == pytest.approx(
        0.45 * drifting.lag + 0.30 * drifting.trend + 0.05 * drifting.self_delta
    )


def test_open_endedness_edge_cases():
    archive = unit(0.0, 1.0)
    single = E.compute_open_endedness(unit(0.5), archive)
    assert single.pop == pytest.approx(1 - np.cos(0.5), abs=1e-5)
    assert single.lag == single.trend == 0
    for steps in (2, 3):
        result = E.compute_open_endedness(unit(*np.linspace(0, 0.5, steps)), np.zeros((0, 0)))
        assert result.pop == 0 and result.trend > 0


def test_model_choice(monkeypatch):
    loaded = []

    def load(model, pretrained, device):
        loaded.append((model, pretrained))
        if model == "ViT-B-16-SigLIP":
            raise OSError("offline")
        return loaded[-1]

    monkeypatch.setattr(E, "OpenClipEmbedder", load)
    assert E.create_embedder() == E.FALLBACK_MODEL
    # An explicit choice never turns into another model.
    with pytest.raises(OSError):
        E.create_embedder("ViT-B-16-SigLIP")
    with pytest.raises(ValueError):
        E.create_embedder("ViT-L-14")
    with pytest.raises(ValueError):
        E.create_embedder(None, "webli")
