"""Unit tests for shared developmental `WorldGenome` serialization, mutation, and crossover."""

from __future__ import annotations

import numpy as np
import pytest

from flutterfly_eval.genome import (
    DEFAULT_RNN_HIDDEN,
    RNN_INPUTS,
    RNN_OUTPUTS,
    WorldGenome,
    compute_offsets,
    crossover_genomes,
    resolve_shape,
    share_recent_ancestor,
)


def test_shape_and_offsets_match_rust_rnn():
    assert resolve_shape(16, 0) == (16, 16)
    assert compute_offsets(16, 16).total == 662
    assert compute_offsets(8, 8).total == 418
    assert compute_offsets(64, 32).total == 2286
    assert compute_offsets(64, 64).total == 2798
    with pytest.raises(ValueError):
        resolve_shape(12, 0)
    with pytest.raises(ValueError):
        resolve_shape(16, 20)


def test_random_save_load_and_mutation(tmp_path):
    rng = np.random.default_rng(123)
    g = WorldGenome.random(rng, DEFAULT_RNN_HIDDEN, 0)
    assert g.shape == (16, 16)
    assert g.weights.size == 662 * 4
    path = tmp_path / "dna" / "genome.json"
    g.save(path)
    loaded = WorldGenome.load(path)
    assert loaded.shape == g.shape
    assert np.array_equal(loaded.weights, g.weights)
    assert loaded.digest() == g.digest()

    child = g.mutate(np.random.default_rng(456))
    assert child.shape == g.shape
    assert not np.array_equal(child.weights, g.weights)
    assert np.isfinite(child.weights).all()
    assert (child.weights >= -12.0).all() and (child.weights <= 12.0).all()


def test_whole_neuron_crossover_keeps_neuron_blocks_coherent():
    h, k = 16, 16
    off = compute_offsets(h, k)
    a = WorldGenome(h, k, np.full(off.num_floats, 1.0, dtype=np.float32))
    b = WorldGenome(h, k, np.full(off.num_floats, -2.0, dtype=np.float32))
    child = crossover_genomes(a, b, np.random.default_rng(7))
    w = child.weights
    w_in = w[: off.w_rec * 4].reshape(h, RNN_INPUTS)
    w_rec = w[off.w_rec * 4 : off.b_h * 4].reshape(h, k)
    b_h = w[off.b_h * 4 : off.b_leak * 4]
    b_leak = w[off.b_leak * 4 : off.w_out * 4]
    w_out = w[off.w_out * 4 : off.b_out * 4].reshape(RNN_OUTPUTS, h)

    from_a = 0
    from_b = 0
    for i in range(h):
        val = float(b_h[i])
        assert val in (1.0, -2.0)
        assert np.all(w_in[i] == val)
        assert np.all(w_rec[i] == val)
        assert float(b_leak[i]) == val
        assert np.all(w_out[:, i] == val)
        from_a += val == 1.0
        from_b += val == -2.0
    assert from_a > 0 and from_b > 0


def test_share_recent_ancestor():
    parents = {
        "exp-00001": None,
        "exp-00002": "exp-00001",
        "exp-00003": "exp-00001",
        "exp-00004": "exp-00002",
        "exp-00010": None,
        "exp-00011": "exp-00010",
    }
    assert share_recent_ancestor("exp-00002", "exp-00003", parents)
    assert share_recent_ancestor("exp-00004", "exp-00003", parents)
    assert not share_recent_ancestor("exp-00004", "exp-00011", parents)
    assert not share_recent_ancestor("exp-00002", "exp-00002", parents)
