"""Tests for `finetune.py`, dynamic extra SimConfig fields, and adjacent-idea sweep merges."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import blob, draw_butterfly, world

from flutterfly_eval import cli
from flutterfly_eval import search_space as P
from flutterfly_eval.archive import ArchiveEntry
from flutterfly_eval.dna_lab import (
    ALIVE_BIT,
    CELL_DTYPE,
    GenomeBank,
    GenomeRecord,
    RnnShape,
    load_genome_bank,
    pack_traits,
    save_genome_bank,
    write_synthetic_checkpoint,
)
from flutterfly_eval.embedder import MockEmbedder
from flutterfly_eval.finetune import (
    FinetuneConfig,
    Finetuner,
    breed_next_generation,
    compute_finetune_fitness,
    parse_curriculum,
)
from flutterfly_eval.sweep import Sweep, SweepConfig


def _make_bank(tmp_path, name: str, seed: int, count: int = 24) -> tuple[GenomeBank, object]:
    shape = RnnShape(8, 8)
    rng = np.random.default_rng(seed)
    entries = [
        GenomeRecord(
            traits_packed=pack_traits(rng.uniform(-0.8, 0.8, size=4)),
            lineage_id=100 * seed + (i % 2),
            weights=np.ascontiguousarray(
                rng.integers(-127, 128, size=shape.weight_words * 4, dtype=np.int8)
            ).view("<u4"),
        )
        for i in range(count)
    ]
    bank = GenomeBank(shape=shape, entries=entries, source_preset=name, source_seed=seed, source_tick=1000)
    path = save_genome_bank(tmp_path / f"{name}.flgb", bank)
    return bank, path


def test_curriculum_knob_interpolation_and_extra_fields():
    k_float = parse_curriculum("ambient_energy:0.012:0.004")
    assert k_float.value_at(0, 5) == pytest.approx(0.012)
    assert k_float.value_at(2, 5) == pytest.approx(0.008)
    assert k_float.value_at(4, 5) == pytest.approx(0.004)

    # Extra physics field (e.g. Approach A/B/C extension) accepted cleanly!
    k_extra = parse_curriculum("trophallaxis_share_rate:0.10:0.40")
    assert k_extra.value_at(0, 3) == pytest.approx(0.10)
    assert k_extra.value_at(2, 3) == pytest.approx(0.40)

    k_int = parse_curriculum("num_oases:4:1")
    assert k_int.value_at(0, 4) == 4 and k_int.value_at(3, 4) == 1

    with pytest.raises(ValueError, match="KEY:START:END"):
        parse_curriculum("bad_format")


def test_butterfly_finetune_fitness_is_strictly_gated_on_lifeform_score():
    # Zero lifeform score -> strictly 0.0 fitness even with high butterfly score!
    assert compute_finetune_fitness(0.0, 0.98, 0.20, objective="butterfly") == 0.0
    # Tiny lifeform score (below gate) is heavily suppressed vs living butterfly.
    weak = compute_finetune_fitness(0.05, 0.95, 0.10, objective="butterfly", min_lifeform_gate=0.25)
    living = compute_finetune_fitness(0.75, 0.85, 0.10, objective="butterfly", min_lifeform_gate=0.25)
    assert living > 4.0 * weak
    # Lifeform objective prioritizes biological richness directly.
    lf_rich = compute_finetune_fitness(0.85, 0.05, 0.15, objective="lifeform")
    lf_poor = compute_finetune_fitness(0.20, 0.95, 0.15, objective="lifeform")
    assert lf_rich > lf_poor


def test_dynamic_extra_simconfig_fields_pass_through_sweep_space(tmp_path):
    """Approaches A/B/C can pass custom SimConfig keys via --set or --preset-json without crashing."""
    preset = tmp_path / "approach_a.json"
    preset.write_text(
        json.dumps(
            {
                "grid_size": 512,
                "target_pop": 60_000,
                "trophallaxis_rate": 0.22,
                "adhesion_strength": 1.35,
                "hgt_exchange_prob": 0.08,
            }
        )
    )
    space = cli._build_search_space(
        cli.build_parser().parse_args(
            ["sweep", "--preset-json", str(preset), "--set", "morphogen_coupling=0.45"]
        )
    )
    cfg = P.propose_config(1, [], space=space).config
    assert cfg["target_pop"] == 60_000
    assert cfg["trophallaxis_rate"] == 0.22
    assert cfg["adhesion_strength"] == 1.35
    assert cfg["hgt_exchange_prob"] == 0.08
    assert cfg["morphogen_coupling"] == 0.45


def test_propose_config_generates_adjacent_idea_dna_merges():
    cfg = P.propose_config(1, []).config
    active = [
        ArchiveEntry(
            f"exp-{i:05d}",
            generation=1,
            lifeform_score=0.5 + 0.05 * i,
            config=cfg,
            best_roi={"cx": 100.0, "cy": 100.0, "radius": 15.0},
        )
        for i in range(6)
    ]
    angles = np.linspace(0.0, 2.0, 6)
    embs = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    proposals = [
        P.propose_config(i, active, explore_trials=0, explore_fraction=0.0, merge_fraction=0.6, embeddings=embs)
        for i in range(1, 60)
    ]
    ops = {p.dna_merge_op for p in proposals}
    assert "hungarian_crossover" in ops
    assert "symbiotic_merge" in ops
    for p in proposals:
        if p.dna_merge_op in ("hungarian_crossover", "symbiotic_merge"):
            assert p.inherit_genomes and len(p.partner_exp_ids) >= 1
            assert p.parent_exp_id not in p.partner_exp_ids


class _RealFlfFakeSim:
    """Fake simulator that writes real `.flf` checkpoints & `.flgb` banks for DNA Lab tests."""

    def __init__(self):
        self.configs: list[dict] = []
        self.seed_banks: list[object] = []
        self.inputs = {}

    def render_synthetic(self, out_dir, gpu=0, count=16):
        (out_dir / "butterflies").mkdir(parents=True, exist_ok=True)
        draw_butterfly().save(out_dir / "butterflies" / "butterfly_00.png")

    def render_crops(self, crops, spec_path, gpu=0):
        from PIL import Image
        from flutterfly_eval.symmetry import BACKGROUND

        for crop in crops:
            assert crop.checkpoint.exists()
            # Match sim-server's overscan rendering: 384px butterfly centered inside 557px canvas.
            bf = draw_butterfly(min(384, crop.size))
            canvas = Image.new("RGB", (crop.size, crop.size), BACKGROUND)
            off = (crop.size - bf.width) // 2
            canvas.paste(bf, (off, off))
            canvas.save(crop.out)

    def run_trial(
        self,
        config_path,
        out_dir,
        *,
        gpu,
        ticks,
        eval_interval,
        macro_interval,
        genome_bank=None,
        export_genome_bank=None,
        should_stop=lambda: False,
        **_,
    ):
        config = json.loads(config_path.read_text())
        self.configs.append(config)
        self.seed_banks.append(genome_bank)
        self.inputs[config["seed"]] = genome_bank.read_bytes() if genome_bank else None
        out_dir.mkdir(exist_ok=True, parents=True)
        (out_dir / "initial_state_hash.txt").write_text("a" * 64)
        rng = np.random.default_rng(config["seed"])
        shape = RnnShape(8, 8)

        # Load incoming genome bank if provided to verify it's always a valid `.flgb`!
        in_bank = load_genome_bank(genome_bank) if genome_bank is not None else None
        for i, tick in enumerate(range(eval_interval, ticks + 1, eval_interval)):
            # Swim upward (-y) to match nose-up `draw_butterfly()` crops under motion alignment.
            y = 320.0 - 18.0 * i
            em = world(blob(220.0, y, radius=18.0, count=1000, vx=0.0, vy=-0.09, seed=i), tick, grid=config["grid_size"])
            (out_dir / f"eval_t{tick:06}.flm").write_bytes(em.to_bytes())

            # Write a real parseable `.flf` checkpoint with live cells around (220, y)!
            cells = np.zeros(120, dtype=CELL_DTYPE)
            weights = np.zeros((120, shape.weight_words), dtype="<u4")
            for s in range(60):
                cells["pos"][s] = (220.0 + rng.uniform(-10, 10), y + rng.uniform(-10, 10))
                cells["energy"][s] = 1.5 + 0.02 * s
                cells["lineage_id"][s] = in_bank.entries[s % len(in_bank.entries)].lineage_id if in_bank else 7
                cells["traits_packed"][s] = (
                    in_bank.entries[s % len(in_bank.entries)].traits_packed
                    if in_bank
                    else pack_traits([0.1, 0.2, 0.3, 0.0])
                )
                cells["flags_color"][s] = ALIVE_BIT | 0x00FF8040
                weights[s] = (
                    in_bank.entries[s % len(in_bank.entries)].weights
                    if in_bank
                    else np.ascontiguousarray(
                        rng.integers(-127, 128, size=shape.weight_words * 4, dtype=np.int8)
                    ).view("<u4")
                )
            write_synthetic_checkpoint(
                out_dir / f"ckpt_t{tick:06}.flf",
                cells=cells,
                weights_by_slot=weights,
                shape=shape,
                grid_size=config["grid_size"],
                tick=tick,
                seed=config["seed"],
            )
            color = tuple(int(v) for v in rng.integers(40, 250, 3))
            draw_butterfly(hue=color).save(out_dir / f"macro_t{tick:06}.png")

        if export_genome_bank is not None:
            out_entries = [
                GenomeRecord(
                    traits_packed=pack_traits([0.1, 0.2, 0.3, 0.0]),
                    lineage_id=7,
                    weights=np.ascontiguousarray(
                        rng.integers(-127, 128, size=shape.weight_words * 4, dtype=np.int8)
                    ).view("<u4"),
                )
                for _ in range(16)
            ]
            save_genome_bank(export_genome_bank, GenomeBank(shape=shape, entries=out_entries))
        return True


def test_finetuner_end_to_end_with_curriculum_and_cli(tmp_path, monkeypatch):
    _, dna_a = _make_bank(tmp_path, "seed_a", seed=1)
    _, dna_b = _make_bank(tmp_path, "seed_b", seed=2)
    base_cfg = P.propose_config(1, []).config | {"ambient_energy": 0.012, "trophallaxis_rate": 0.2}
    cfg_path = tmp_path / "locked_world.json"
    cfg_path.write_text(json.dumps(base_cfg))

    sim = _RealFlfFakeSim()
    ft_cfg = FinetuneConfig(
        base_config=base_cfg,
        seed_dna_paths=(dna_a, dna_b),
        out_dir=tmp_path / "ft_out",
        work_dir=tmp_path / "ft_work",
        gpus=(0,),
        generations=3,
        population=4,
        elites=2,
        ticks=1200,
        eval_interval=200,
        macro_interval=400,
        objective="butterfly",
        curriculum=(parse_curriculum("ambient_energy:0.012:0.006"),),
        eval_seeds=2,
    )
    res = Finetuner(ft_cfg, sim, MockEmbedder()).run()
    assert res.generations_completed == 3
    assert res.best_dna_path.is_file()
    assert res.history_path.is_file()
    assert res.best_lifeform_score > 0.3
    assert res.best_butterfly_score > 0.5
    assert res.best_fitness > 0.4

    # Verify curriculum ramped ambient_energy linearly across 3 generations: 0.012 -> 0.009 -> 0.006!
    # Each of the 4 candidates runs in 2 worlds per generation.
    ambients = [c["ambient_energy"] for c in sim.configs]
    assert ambients[:8] == pytest.approx([0.012] * 8)
    assert ambients[8:16] == pytest.approx([0.009] * 8)
    assert ambients[16:24] == pytest.approx([0.006] * 8)
    # Candidates of one generation share their worlds, and generations do not reuse them, so a
    # ranking compares DNA and not seeds.
    seeds = [c["seed"] for c in sim.configs]
    assert seeds[:8] == seeds[:2] * 4 and seeds[8:16] == seeds[8:10] * 4
    assert len(set(seeds)) == 6
    history = json.loads(res.history_path.read_text())
    first = history["history"][0]["candidates"][0]
    assert len(first["replicate_fitness"]) == 2
    assert first["fitness"] == pytest.approx(sum(first["replicate_fitness"]) / 2, abs=1e-3)
    # Extra field preserved across all generations.
    assert all(c["trophallaxis_rate"] == 0.2 for c in sim.configs)
    # Champion DNA bank is valid and loadable.
    champ = load_genome_bank(res.best_dna_path)
    assert len(champ.entries) > 0

    # Verify CLI wiring for `finetune`.
    sim2 = _RealFlfFakeSim()
    monkeypatch.setattr(cli, "SimServer", lambda path: sim2)
    monkeypatch.setattr("flutterfly_eval.embedder.create_embedder", lambda *a: MockEmbedder())
    rc = cli.main(
        [
            "finetune",
            "--config", str(cfg_path),
            "--seed-dna", str(dna_a),
            "--out-dir", str(tmp_path / "ft_cli"),
            "--work-dir", str(tmp_path / "ft_cli_work"),
            "--generations", "2",
            "--population", "2",
            "--elites", "1",
            "--ticks", "600",
            "--eval-interval", "200",
            "--macro-interval", "200",
            "--objective", "lifeform",
            "--curriculum", "cost_basal:0.008:0.014",
        ]
    )
    assert rc == 0
    assert (tmp_path / "ft_cli" / "best_dna.flgb").is_file()
    assert (tmp_path / "ft_cli" / "finetune_history.json").is_file()


def test_sweep_performs_real_organism_harvest_and_dna_merges(tmp_path):
    """End-to-end sweep with real `.flf` checkpoints harvests `organism_dna.flgb` and merges DNA."""
    sim = _RealFlfFakeSim()
    cfg = SweepConfig(
        archive_dir=tmp_path / "archive",
        checkpoints_dir=tmp_path / "ckpt",
        work_dir=tmp_path / "work",
        gpus=(0,),
        trials=12,
        ticks=1000,
        eval_interval=200,
        macro_interval=200,
        explore_trials=4,
        merge_fraction=0.75,
        max_checkpoints=3,
    )
    assert Sweep(cfg, sim, MockEmbedder()).run() is True
    data = json.loads((cfg.archive_dir / "archive.json").read_text())
    assert data["total_evaluated"] == 12
    assert any(e["lifeform_score"] > 0.3 for e in data["entries"])
    # Harvested organism_dna.flgb files were produced for admitted runs with organisms!
    harvested = list((cfg.archive_dir / "runs").glob("*/organism_dna.flgb"))
    assert len(harvested) >= 4
    # At least one evolutionary trial performed an adjacent-idea DNA merge!
    merge_ops = {e.get("dna_merge_op") for e in data["entries"] if e.get("dna_merge_op")}
    assert merge_ops & {"hungarian_crossover", "symbiotic_merge"}
    # All seed banks passed to sim-server were valid loadable `.flgb` files!
    assert any(b is not None for b in sim.seed_banks)

    for entry in data["entries"]:
        original = sim.inputs[entry["seed"]]
        bank = cfg.archive_dir / "runs" / entry["exp_id"] / "founders.flgb"
        assert entry["initial_state_hash"] == "a" * 64
        assert entry["used_founder_bank"] is (original is not None)
        assert (bank.read_bytes() if bank.exists() else None) == original
