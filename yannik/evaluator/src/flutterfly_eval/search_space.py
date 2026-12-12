"""Search space over `SimConfig` (crates/sim-core/src/config.rs) and the proposal policy."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from .archive import ArchiveEntry

# Fields that are not listed here keep the defaults of `SimConfig::search_default()`, which serde
# fills in. The values below are the defaults of the searched fields that have a derived setter.
_DEFAULT_MORPHOGEN_DECAY = (0.14, 0.09, 0.055, 0.032, 0.018, 0.012, 0.0045, 0.0025)
GRID_SIZE = 512
MAX_CELLS = 320_000
CLONAL_FOUNDERS = 12_000
#: Without oases ambient light is the only food; below this worlds reliably starve.
MIN_AMBIENT_WITHOUT_OASES = 0.010


@dataclass(frozen=True)
class Param:
    """One searched lever, mapped from and to the unit interval."""

    name: str
    decode: Callable[[float], object]
    encode: Callable[[object], float]
    discrete: bool = False


def _sig(x: float) -> float:
    return float(f"{x:.5g}")


def _linear(name: str, lo: float, hi: float) -> Param:
    return Param(name, lambda u: _sig(lo + u * (hi - lo)), lambda v: (v - lo) / (hi - lo))


def _log(name: str, lo: float, hi: float) -> Param:
    ratio = math.log(hi / lo)
    return Param(name, lambda u: _sig(lo * math.exp(u * ratio)), lambda v: math.log(v / lo) / ratio)


def _choice(name: str, *options: object) -> Param:
    n = len(options)
    return Param(
        name,
        lambda u: options[min(int(u * n), n - 1)],
        lambda v: (options.index(v) + 0.5) / n,
        discrete=True,
    )


def _morphogen_decay() -> Param:
    """Scales all eight decay rates together, which keeps the short-to-long range ordering."""
    lo, ratio = 0.35, math.log(2.5 / 0.35)
    return Param(
        "decay_morphogens",
        lambda u: [_sig(d * lo * math.exp(u * ratio)) for d in _DEFAULT_MORPHOGEN_DECAY],
        lambda v: math.log(v[0] / _DEFAULT_MORPHOGEN_DECAY[0] / lo) / ratio,
    )


def _chirality(limit: float = 0.6, zero_share: float = 0.6) -> Param:
    """Exactly 0 (mirror-symmetric physics) for most of the range, signed at both ends."""
    side = (1.0 - zero_share) / 2.0

    def decode(u: float) -> float:
        if u < side:
            return _sig(-limit * (side - u) / side)
        if u > 1.0 - side:
            return _sig(limit * (u - 1.0 + side) / side)
        return 0.0

    def encode(v: float) -> float:
        if v == 0.0:
            return 0.5
        return side - side * -v / limit if v < 0.0 else 1.0 - side + side * v / limit

    return Param("chirality_scale", decode, encode)


PARAMS: tuple[Param, ...] = (
    _choice("init_mode", "clonal", "uniform"),
    _choice("sensor_frame", "polarity", "polarity", "cartesian"),
    _choice("num_oases", *range(7)),
    _log("oasis_power", 0.03, 0.25),
    _log("oasis_radius", 14.0, 80.0),
    _log("ambient_energy", 0.001, 0.02),
    _linear("diff_fine", 0.15, 0.70),
    _linear("diff_med", 0.30, 0.90),
    _linear("diff_coarse", 0.60, 1.0),
    _linear("decay_density", 0.30, 0.80),
    _morphogen_decay(),
    _linear("lenia_strength", 0.05, 0.90),
    _linear("lenia_dog_weight", 0.30, 1.10),
    _log("lenia_sigma", 0.20, 1.20),
    _log("motor_strength", 0.08, 0.60),
    _chirality(),
    _linear("drag", 0.12, 0.70),
    _log("cost_basal", 0.005, 0.025),
    _log("emit_strength", 0.08, 0.70),
    _log("affinity_gain", 0.80, 4.0),
    _linear("affinity_bias", -0.90, 0.30),
    _log("mutations_per_genome", 0.10, 1.50),
    Param(
        "target_pop",
        lambda u: round((80_000 + u * 170_000) / 1000) * 1000,
        lambda v: (v - 80_000) / 170_000,
    ),
)


@dataclass(frozen=True)
class Proposal:
    exp_id: str
    generation: int
    parent_exp_id: str | None
    config: dict
    #: The parent's genome bank should seed this run, if it exists.
    inherit_genomes: bool = False


def finalize_config(config: dict, *, name: str, seed: int, genome_seeded: bool = False) -> dict:
    """Fills the fields that follow from the searched ones."""
    cfg = copy.deepcopy(config)
    if cfg["num_oases"] == 0:
        cfg["ambient_energy"] = max(cfg["ambient_energy"], MIN_AMBIENT_WITHOUT_OASES)
    target = cfg["target_pop"]
    founders = cfg["init_mode"] == "clonal" or genome_seeded
    cfg |= {
        "preset_name": name,
        "seed": seed,
        "grid_size": GRID_SIZE,
        "max_cells": min(MAX_CELLS, math.ceil(target * 1.28 / 1024) * 1024),
        "initial_pop": CLONAL_FOUNDERS if founders else round(0.72 * target),
    }
    return cfg


def decode(u: np.ndarray) -> dict:
    return {p.name: p.decode(float(x)) for p, x in zip(PARAMS, u, strict=True)}


def sobol_point(index: int, seed: int) -> np.ndarray:
    """Point `index` of a scrambled Sobol sequence, so a resumed sweep continues the sequence."""
    engine = qmc.Sobol(len(PARAMS), scramble=True, seed=seed)
    if index:
        engine.fast_forward(index)
    return engine.random(1)[0]


def mutate(config: dict, rng: random.Random, strength: float = 0.15) -> dict:
    """Changes 2 to 5 levers: Gaussian steps in (log-)scaled space, resampling for choices."""
    child = dict(config)
    for param in rng.sample(PARAMS, rng.randint(2, 5)):
        old = child[param.name]
        for _ in range(16):
            if param.discrete:
                u = rng.random()
            else:
                u = min(max(param.encode(old) + rng.gauss(0.0, strength), 0.0), 1.0)
                # The zero plateau of chirality is wider than a step, so also jump out of it.
                if param.name == "chirality_scale" and rng.random() < 0.4:
                    u = rng.random()
            new = param.decode(u)
            if new != old:
                child[param.name] = new
                break
    return child


def select_parent(active: list[ArchiveEntry], rng: random.Random, pool: int = 12) -> ArchiveEntry:
    """Tournament of three among the leaders of one objective, butterfly score 60% of the time."""
    key = (lambda e: e.butterfly_score) if rng.random() < 0.6 else (lambda e: e.oe_score)
    leaders = sorted(active, key=key, reverse=True)[:pool]
    return max(rng.sample(leaders, min(3, len(leaders))), key=key)


def propose_config(
    index: int,
    active: list[ArchiveEntry],
    *,
    base_seed: int = 0,
    explore_trials: int = 32,
    explore_fraction: float = 0.2,
    min_parents: int = 4,
) -> Proposal:
    """Trial number `index`: Sobol exploration first, then mostly mutations of archive elites."""
    rng = random.Random(f"{base_seed}:{index}")
    exp_id = f"exp-{index:05d}"
    seed = rng.randrange(2**31)
    explore = (
        index <= explore_trials or len(active) < min_parents or rng.random() < explore_fraction
    )
    if explore:
        raw = decode(sobol_point(index, base_seed))
        name = f"g0_{raw['init_mode']}_{raw['sensor_frame']}"
        return Proposal(exp_id, 0, None, finalize_config(raw, name=name, seed=seed))

    parent = select_parent(active, rng)
    raw = mutate(parent.config, rng)
    generation = parent.generation + 1
    inherit = rng.random() < 0.7
    name = f"g{generation}_{raw['init_mode']}_{raw['sensor_frame']}"
    config = finalize_config(raw, name=name, seed=seed, genome_seeded=inherit)
    return Proposal(exp_id, generation, parent.exp_id, config, inherit)
