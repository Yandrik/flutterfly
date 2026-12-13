"""Unit tests for Organism DNA Harvesting, Symbiotic Co-Seeding & Hungarian-Aligned Crossover."""

from __future__ import annotations

import numpy as np
import pytest

from flutterfly_eval import cli
from flutterfly_eval.dna_lab import (
    ALIVE_BIT,
    CELL_DTYPE,
    GenomeBank,
    GenomeRecord,
    OrganismMask,
    RnnShape,
    align_rnn_hungarian,
    decode_weights,
    encode_weights,
    harvest_organism_dna,
    load_checkpoint_cells,
    load_genome_bank,
    merge_hungarian_crossover,
    merge_symbiotic_dna,
    mutate_genome_bank,
    pack2x16snorm,
    pack_traits,
    permute_rnn_neurons,
    save_genome_bank,
    unpack_traits,
    write_synthetic_checkpoint,
)


def _random_words(shape: RnnShape, rng: np.random.Generator) -> np.ndarray:
    # Avoid -128 so int8 -> float -> int8 roundtrip is bit-exact.
    i8 = rng.integers(-127, 128, size=shape.weight_words * 4, dtype=np.int8)
    return np.ascontiguousarray(i8).view("<u4").copy()


def _random_bank(
    shape: RnnShape, count: int, *, seed: int, lineage_base: int = 100
) -> GenomeBank:
    rng = np.random.default_rng(seed)
    entries = []
    for i in range(count):
        traits = rng.uniform(-0.9, 0.9, size=4)
        entries.append(
            GenomeRecord(
                traits_packed=pack_traits(traits),
                lineage_id=lineage_base + (i % 3),
                weights=_random_words(shape, rng),
            )
        )
    return GenomeBank(shape=shape, entries=entries, source_preset=f"src_{seed}", source_seed=seed, source_tick=4000)


@pytest.mark.parametrize(
    ("hidden", "fan_in", "expected_words", "expected_ext"),
    [(8, 8, 104, 0), (16, 16, 236, 4), (24, 12, 328, 8), (64, 32, 1188, 28), (64, 64, 1700, 28)],
)
def test_rnn_shape_matches_rust_sim_core(hidden, fan_in, expected_words, expected_ext):
    shape = RnnShape(hidden, fan_in)
    assert shape.core_weight_words == expected_words
    # Contact inputs (2 words a neuron), adhesion outputs (4 x groups) and their biases.
    assert shape.weight_words == expected_words + 2 * hidden + hidden + 1
    assert shape.hidden_ext_words == expected_ext
    rng = np.random.default_rng(hidden * 100 + fan_in)
    words = _random_words(shape, rng)
    rnn = decode_weights(words, shape)
    repacked = encode_weights(rnn, shape)
    np.testing.assert_array_equal(repacked, words)


def test_traits_pack_unpack_roundtrip():
    vec = np.array([-0.85, 0.25, 0.99, -0.12], dtype=np.float32)
    packed = pack_traits(vec)
    unpacked = unpack_traits(packed)
    np.testing.assert_allclose(unpacked, vec, atol=1e-4)


def test_organism_mask_flf_harvest_roundtrip_across_torus_and_shards(tmp_path):
    """Harvests ONLY live cells inside a seam-straddling organism across lo/hi shards & hidden_ext."""
    shape = RnnShape(16, 16)
    max_cells = 1001  # Odd slot count tests unequal weights_lo (501) and weights_hi (500) shards!
    rng = np.random.default_rng(123)

    cells = np.zeros(max_cells, dtype=CELL_DTYPE)
    weights = np.stack([_random_words(shape, rng) for _ in range(max_cells)], axis=0)
    hidden_ext = np.zeros((max_cells, shape.hidden_ext_words), dtype="<u4")

    # Place 60 live organism cells straddling torus corner (510, 4): 30 in lo shard, 30 in hi shard!
    org_slots = list(range(10, 40)) + list(range(600, 630))
    for k, slot in enumerate(org_slots):
        cells["pos"][slot] = ((510.0 + rng.uniform(-6.0, 6.0)) % 512.0, (4.0 + rng.uniform(-6.0, 6.0)) % 512.0)
        cells["energy"][slot] = 1.0 + 0.05 * k
        cells["lineage_id"][slot] = 701 if k < 40 else 702
        cells["traits_packed"][slot] = pack_traits([0.3, -0.4, 0.5, 0.1 * (k % 5)])
        cells["flags_color"][slot] = ALIVE_BIT | 0x00FF8040
        # Distinctive hidden activations in both Cell.hidden_packed (0..7) and hidden_ext (8..15).
        for p in range(4):
            cells["hidden_packed"][slot, p] = pack2x16snorm(0.1 * p, -0.1 * p)
        for p in range(shape.hidden_ext_words):
            hidden_ext[slot, p] = pack2x16snorm(0.2 + 0.1 * p, -0.2 - 0.1 * p)

    # Place 20 DEAD cells right inside the organism mask — must NEVER be harvested!
    for slot in range(100, 120):
        cells["pos"][slot] = (510.0, 4.0)
        cells["energy"][slot] = 99.0
        cells["lineage_id"][slot] = 999
        cells["flags_color"][slot] = 0x00FFFFFF  # ALIVE_BIT is 0!

    # Place 200 live background cells far away at (256, 256) — must NEVER be harvested!
    for slot in range(200, 400):
        cells["pos"][slot] = (256.0 + rng.uniform(-10, 10), 256.0 + rng.uniform(-10, 10))
        cells["energy"][slot] = 50.0
        cells["lineage_id"][slot] = 888
        cells["flags_color"][slot] = ALIVE_BIT | 0x0000FF00

    ckpt_path = write_synthetic_checkpoint(
        tmp_path / "run.flf",
        cells=cells,
        weights_by_slot=weights,
        shape=shape,
        grid_size=512,
        tick=3600,
        seed=777,
        hidden_ext_by_slot=hidden_ext,
    )

    loaded = load_checkpoint_cells(ckpt_path)
    assert loaded.tick == 3600 and loaded.shape == shape and loaded.max_cells == 1001

    out_flgb = tmp_path / "organism.flgb"
    sidecar = tmp_path / "organism_hidden.npz"
    res = harvest_organism_dna(
        ckpt_path,
        [OrganismMask(cx=510.0, cy=4.0, radius=12.0, extent=12.0)],
        max_genomes=100,
        mask_scale=1.1,
        output_path=out_flgb,
        hidden_sidecar_path=sidecar,
    )
    assert res.total_live_cells == 260
    assert res.matched_mask_cells == 60
    assert len(res.bank.entries) == 60
    assert res.unique_lineages == 2
    assert {e.lineage_id for e in res.bank.entries} == {701, 702}
    # Verify exact weights & full 16-dim hidden states recovered from both lo and hi shards!
    by_weights = {bytes(weights[s].tobytes()): s for s in org_slots}
    matched_shards = set()
    for rec in res.bank.entries:
        slot = by_weights[bytes(rec.weights.tobytes())]
        matched_shards.add("lo" if slot < 501 else "hi")
        assert rec.traits_packed == tuple(int(v) for v in cells["traits_packed"][slot])
        assert rec.hidden_state is not None and rec.hidden_state.shape == (16,)
        assert rec.hidden_state[8] == pytest.approx(0.2, abs=1e-3)
        assert rec.hidden_state[15] == pytest.approx(-0.5, abs=1e-3)
    assert matched_shards == {"lo", "hi"}

    # Verify `.flgb` file roundtrip!
    reloaded_bank = load_genome_bank(out_flgb)
    assert reloaded_bank.shape == shape
    assert len(reloaded_bank.entries) == 60
    for a, b in zip(res.bank.entries, reloaded_bank.entries, strict=True):
        assert a.lineage_id == b.lineage_id
        assert a.traits_packed == b.traits_packed
        np.testing.assert_array_equal(a.weights, b.weights)

    with np.load(sidecar) as npz:
        assert npz["hidden_states"].shape == (60, 16)


def test_symbiotic_dna_merge_preserves_proportions_and_separates_lineages(tmp_path):
    shape = RnnShape(8, 8)
    b0 = _random_bank(shape, 40, seed=1, lineage_base=10)
    b1 = _random_bank(shape, 40, seed=2, lineage_base=10)  # Intentionally colliding lineage IDs!
    b2 = _random_bank(shape, 40, seed=3, lineage_base=10)

    merged = merge_symbiotic_dna([b0, b1, b2], proportions=[0.5, 0.3, 0.2], max_genomes=100, seed=7)
    assert len(merged.entries) == 100
    assert merged.shape == shape

    # Map each entry back to source bank via exact weights.
    w_sets = [
        {e.weights.tobytes() for e in bank.entries} for bank in (b0, b1, b2)
    ]
    counts = [sum(e.weights.tobytes() in ws for e in merged.entries) for ws in w_sets]
    assert counts == [50, 30, 20]

    # Even the first 10 entries contain all 3 species (smooth interleaving for founder pockets!).
    prefix_counts = [sum(e.weights.tobytes() in ws for e in merged.entries[:10]) for ws in w_sets]
    assert prefix_counts == [5, 3, 2]

    # Colliding lineage IDs from different species were remapped so species stay disjoint.
    species_lins = [
        {e.lineage_id for e in merged.entries if e.weights.tobytes() in ws} for ws in w_sets
    ]
    assert not (species_lins[0] & species_lins[1])
    assert not (species_lins[0] & species_lins[2])
    assert not (species_lins[1] & species_lins[2])
    # Each species is turned as a whole: hue differences inside it are what they were.
    for bank, lins in zip((b0, b1, b2), species_lins, strict=True):
        before = sorted({e.lineage_id for e in bank.entries})
        after = sorted(lins)
        assert np.array_equal(np.diff(after), np.diff(before[: len(after)]))
    assert species_lins[0] <= {e.lineage_id for e in b0.entries}

    out = save_genome_bank(tmp_path / "symbiotic.flgb", merged)
    assert len(load_genome_bank(out).entries) == 100


def test_hungarian_alignment_recovers_exact_neuron_permutation():
    """For dense networks, aligning a permuted clone recovers the exact permutation with zero cost."""
    shape = RnnShape(16, 16)
    rng = np.random.default_rng(99)
    rnn_a = decode_weights(_random_words(shape, rng), shape)
    perm = rng.permutation(shape.hidden)
    rnn_permuted = permute_rnn_neurons(rnn_a, perm, shape)

    aligned, recovered_perm, cost = align_rnn_hungarian(rnn_a, rnn_permuted, shape)
    assert cost < 1e-5
    np.testing.assert_allclose(aligned.w_in, rnn_a.w_in, atol=1e-6)
    np.testing.assert_allclose(aligned.w_rec, rnn_a.w_rec, atol=1e-6)
    np.testing.assert_allclose(aligned.b_h, rnn_a.b_h, atol=1e-6)
    np.testing.assert_allclose(aligned.b_leak, rnn_a.b_leak, atol=1e-6)
    np.testing.assert_allclose(aligned.w_out, rnn_a.w_out, atol=1e-6)
    np.testing.assert_allclose(aligned.b_out, rnn_a.b_out, atol=1e-6)
    # `perm[recovered_perm]` must be identity!
    np.testing.assert_array_equal(perm[recovered_perm], np.arange(shape.hidden))


@pytest.mark.parametrize("shape", [RnnShape(8, 8), RnnShape(24, 12)])
def test_hungarian_crossover_and_mutation_roundtrip(tmp_path, shape):
    bank_a = _random_bank(shape, 30, seed=11, lineage_base=100)
    bank_b = _random_bank(shape, 30, seed=22, lineage_base=200)

    child, stats = merge_hungarian_crossover(
        bank_a, bank_b, max_genomes=60, hybrid_fraction=0.6, mutation_rate=0.0, seed=5
    )
    assert len(child.entries) == 60
    assert stats.hybrid_count == 36
    assert stats.parent_a_count == 12 and stats.parent_b_count == 12
    assert stats.mean_alignment_cost > 0.0

    # Verify hybrids are genuinely novel (differ from both raw parents) while parents are retained.
    a_set = {e.weights.tobytes() for e in bank_a.entries}
    b_set = {e.weights.tobytes() for e in bank_b.entries}
    in_a = sum(e.weights.tobytes() in a_set for e in child.entries)
    in_b = sum(e.weights.tobytes() in b_set for e in child.entries)
    novel = sum(e.weights.tobytes() not in a_set and e.weights.tobytes() not in b_set for e in child.entries)
    assert in_a >= 12 and in_b >= 12 and novel >= 30

    # Save & reload `.flgb`
    out = save_genome_bank(tmp_path / "xover.flgb", child)
    reloaded = load_genome_bank(out)
    assert reloaded.shape == shape and len(reloaded.entries) == 60

    # Mutate genome bank keeps elites and mutates others.
    mut = mutate_genome_bank(child, mutation_rate=0.15, mutation_sigma_i8=5.0, seed=9)
    assert len(mut.entries) == len(child.entries)
    changed = sum(
        not np.array_equal(a.weights, b.weights)
        for a, b in zip(child.entries, mut.entries, strict=True)
    )
    assert 0 < changed < len(child.entries)


def test_cli_harvest_dna_and_merge_dna(tmp_path):
    shape = RnnShape(8, 8)
    rng = np.random.default_rng(7)
    cells = np.zeros(200, dtype=CELL_DTYPE)
    weights = np.stack([_random_words(shape, rng) for _ in range(200)], axis=0)
    for s in range(40):
        cells["pos"][s] = (100.0 + rng.uniform(-4, 4), 100.0 + rng.uniform(-4, 4))
        cells["energy"][s] = 2.0
        cells["lineage_id"][s] = 10
        cells["flags_color"][s] = ALIVE_BIT | 0x00FF0000
    for s in range(40, 80):
        cells["pos"][s] = (350.0 + rng.uniform(-4, 4), 350.0 + rng.uniform(-4, 4))
        cells["energy"][s] = 2.0
        cells["lineage_id"][s] = 20
        cells["flags_color"][s] = ALIVE_BIT | 0x0000FF00

    ckpt = write_synthetic_checkpoint(tmp_path / "c.flf", cells=cells, weights_by_slot=weights, shape=shape)
    bank_a = tmp_path / "a.flgb"
    bank_b = tmp_path / "b.flgb"
    assert cli.main(["harvest-dna", "--checkpoint", str(ckpt), "--output", str(bank_a), "--cx", "100", "--cy", "100", "--radius", "12"]) == 0
    assert cli.main(["harvest-dna", "--checkpoint", str(ckpt), "--output", str(bank_b), "--cx", "350", "--cy", "350", "--radius", "12"]) == 0
    assert len(load_genome_bank(bank_a).entries) == 40
    assert len(load_genome_bank(bank_b).entries) == 40

    out_xover = tmp_path / "xover.flgb"
    out_symb = tmp_path / "symb.flgb"
    assert cli.main(["merge-dna", "--inputs", str(bank_a), str(bank_b), "--output", str(out_xover), "--mode", "crossover"]) == 0
    assert cli.main(["merge-dna", "--inputs", str(bank_a), str(bank_b), "--output", str(out_symb), "--mode", "symbiotic", "--proportions", "0.7,0.3"]) == 0
    assert len(load_genome_bank(out_xover).entries) > 0
    assert len(load_genome_bank(out_symb).entries) > 0


def _cells_at(points: list[tuple[float, float, float]], max_cells: int = 64) -> np.ndarray:
    """Live cells at `(x, y, age)`; the remaining slots stay dead."""
    cells = np.zeros(max_cells, dtype=CELL_DTYPE)
    for slot, (x, y, age) in enumerate(points):
        cells["pos"][slot] = (x, y)
        cells["age"][slot] = age
        cells["energy"][slot] = 1.0
        cells["lineage_id"][slot] = 5
        cells["flags_color"][slot] = ALIVE_BIT | 0x0000FF00
    return cells


@pytest.mark.parametrize("version", [4, 5])
def test_particle_checkpoint_cell_offsets(tmp_path, version):
    from flutterfly_eval.dna_lab import CHECKPOINT_MAGIC, _read_container, _write_container

    shape = RnnShape(8, 8)
    cells = _cells_at([(20.5, 21.5, 30.0)])
    weights = np.zeros((len(cells), shape.weight_words), dtype="<u4")
    path = write_synthetic_checkpoint(
        tmp_path / "particles.flf", cells=cells, weights_by_slot=weights, shape=shape, grid_size=64,
        format_version=3,
    )
    meta, body = _read_container(path, CHECKPOINT_MAGIC)
    meta["format_version"] = version
    meta["config"]["food_particles"] = True
    # Extra counter after tick and v3 stats, then a trailing food plane.
    body = body[:52] + (7).to_bytes(4, "little") + body[52:] + bytes(64 * 64 * 4)
    _write_container(path, CHECKPOINT_MAGIC, meta, body)
    np.testing.assert_array_equal(load_checkpoint_cells(path).cells, cells)


def test_young_cell_share_counts_births_inside_the_body_only(tmp_path):
    from flutterfly_eval.dna_lab import young_cell_share

    shape = RnnShape(8, 8)
    # Body: bins (x 10..11, y 10..11) of a 256 map on a 512 world, so texels 20..23.
    body = [(20.5, 20.5, 30.0), (21.5, 22.5, 150.0), (22.5, 21.0, 500.0), (23.5, 23.5, 900.0)]
    # Newborns just outside the body, and a dead slot inside it, must not count.
    outside = [(30.0, 30.0, 0.0), (100.0, 100.0, 1.0)]
    cells = _cells_at(body + outside)
    cells["pos"][40] = (21.0, 21.0)  # dead: ALIVE_BIT not set
    weights = np.zeros((len(cells), shape.weight_words), dtype="<u4")
    path = write_synthetic_checkpoint(tmp_path / "c.flf", cells=cells, weights_by_slot=weights, shape=shape)
    ckpt = load_checkpoint_cells(path)
    bins = np.array([10 * 256 + 10, 10 * 256 + 11, 11 * 256 + 10, 11 * 256 + 11])
    share, count = young_cell_share(ckpt, bins, 256, max_age=200.0)
    assert count == 4 and share == pytest.approx(0.5)
    assert young_cell_share(ckpt, np.array([0]), 256, max_age=200.0) == (0.0, 0)


def test_harvest_with_body_bins_leaves_out_soup_inside_the_circle(tmp_path):
    shape = RnnShape(8, 8)
    rng = np.random.default_rng(5)
    body = [(100.0 + rng.uniform(0, 8), 100.0 + rng.uniform(0, 8), 10.0) for _ in range(20)]
    soup = [(100.0 + 14.0, 100.0 + rng.uniform(0, 8), 10.0) for _ in range(10)]  # inside radius 20
    cells = _cells_at(body + soup)
    cells["lineage_id"][20:30] = 99
    weights = np.stack([_random_words(shape, rng) for _ in range(len(cells))], axis=0)
    path = write_synthetic_checkpoint(tmp_path / "c.flf", cells=cells, weights_by_slot=weights, shape=shape)

    circle = harvest_organism_dna(path, [OrganismMask(104.0, 104.0, radius=20.0)])
    assert circle.matched_mask_cells == 30
    # Bins 50..53 in x and y cover texels 100..107: the body. One bin of slack reaches 109.
    bins = np.array([y * 256 + x for y in range(50, 54) for x in range(50, 54)])
    masked = harvest_organism_dna(
        path, [OrganismMask(104.0, 104.0, radius=20.0, bins=bins, map_width=256)]
    )
    assert masked.matched_mask_cells == 20
    assert {e.lineage_id for e in masked.bank.entries} == {5}


def test_files_from_before_adhesion_are_read_with_the_new_weights_at_zero(tmp_path):
    from flutterfly_eval.dna_lab import GENOME_BANK_MAGIC, _write_container

    shape = RnnShape(16, 8)
    core = shape.core_weight_words
    rng = np.random.default_rng(3)
    cells = _cells_at([(20.5, 21.5, 30.0), (40.0, 41.0, 10.0)])
    weights = np.stack([_random_words(shape, rng) for _ in cells])

    paths = {
        version: write_synthetic_checkpoint(
            tmp_path / f"v{version}.flf", cells=cells, weights_by_slot=weights, shape=shape,
            grid_size=64, format_version=version,
        )
        for version in (3, 6)
    }
    old, new = (load_checkpoint_cells(paths[v]).genome_words_for(np.arange(2)) for v in (3, 6))
    assert paths[3].stat().st_size < paths[6].stat().st_size
    np.testing.assert_array_equal(new, weights[:2])
    np.testing.assert_array_equal(old[:, :core], weights[:2, :core])
    assert old.shape == new.shape and not old[:, core:].any()
    rnn = decode_weights(old[0], shape)
    assert not rnn.x_in.any() and not rnn.x_out.any() and not rnn.x_b.any()
    np.testing.assert_array_equal(encode_weights(rnn, shape), old[0])
    # A bare old genome decodes the same way.
    np.testing.assert_array_equal(decode_weights(weights[0, :core], shape).w_out, rnn.w_out)

    table = np.concatenate([np.array([[1, 2, 3]], dtype="<u4"), weights[:1, :core]], axis=1)
    meta = {"format_version": 3, "count": 1, "rnn_hidden": 16, "rnn_fan_in": 8}
    bank = load_genome_bank(_write_container(tmp_path / "old.flgb", GENOME_BANK_MAGIC, meta, table.tobytes()))
    np.testing.assert_array_equal(bank.entries[0].weights, old[0])
    saved = load_genome_bank(save_genome_bank(tmp_path / "new.flgb", bank))
    assert saved.meta["format_version"] == 4
    np.testing.assert_array_equal(saved.entries[0].weights, old[0])


def test_neuron_permutation_carries_the_adhesion_weights_along():
    shape = RnnShape(8, 8)
    rng = np.random.default_rng(11)
    rnn = decode_weights(_random_words(shape, rng), shape)
    perm = rng.permutation(shape.hidden)
    moved = permute_rnn_neurons(rnn, perm, shape)
    np.testing.assert_array_equal(moved.x_in, rnn.x_in[perm])
    np.testing.assert_array_equal(moved.x_out, rnn.x_out[:, perm])
    aligned, _, cost = align_rnn_hungarian(rnn, moved, shape)
    assert cost == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(aligned.x_in, rnn.x_in, atol=1e-6)
    np.testing.assert_allclose(aligned.x_out, rnn.x_out, atol=1e-6)
