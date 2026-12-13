"""Search space over `SimConfig` (crates/sim-core/src/config.rs) and the proposal policy."""

from __future__ import annotations

import copy
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .archive import ArchiveEntry
from .sim import read_container_meta
from .steering import DEFAULT_OBJECTIVE, Objective

# Fields that are not listed here keep the defaults of `SimConfig::search_default()`, which serde
# fills in. The values below are the defaults of the searched fields that have a derived setter.
_DEFAULT_MORPHOGEN_DECAY = (0.06, 0.030, 0.014, 0.018, 0.008, 0.0038, 0.005, 0.002)
GRID_SIZE = 512
MAX_CELLS = 140_000
#: Hard fixed-slot capacity of `SimConfig::validate` (crates/sim-core/src/config.rs).
SIM_MAX_CELLS = 4_194_304
MIN_TARGET_POP = 30_000
MAX_TARGET_POP = 90_000
CLONAL_FOUNDERS = 12_000
#: Thermostat scales ambient_energy_eff up to 10x, so even modest ambient floors sustain life.
MIN_AMBIENT_WITHOUT_OASES = 0.004

# Complete schema of overrideable `SimConfig` fields (crates/sim-core/src/config.rs).
_INIT_MODES = ("uniform", "clonal", "genome_bank")
_SENSOR_FRAMES = ("polarity", "cartesian")
_STRUCTURAL_FIELDS = frozenset({"grid_size", "target_pop", "max_cells", "initial_pop"})
_MANAGED_FIELDS = frozenset({"preset_name", "seed"})
_INT_FIELDS = frozenset(
    {
        "grid_size",
        "max_cells",
        "target_pop",
        "initial_pop",
        "num_oases",
        "rnn_hidden",
        "rnn_fan_in",
    }
)
#: Fan-in of `rnn_fan_in = 0` (`DEFAULT_FAN_IN` in crates/sim-core/src/rnn.rs).
DEFAULT_FAN_IN = 32
#: Largest `rnn_hidden` (`MAX_RNN_HIDDEN` in crates/sim-core/src/rnn.rs).
MAX_RNN_HIDDEN = 64
_FLOAT_FIELDS = frozenset(
    {
        "cell_diameter_texels",
        "dt",
        "diff_fine",
        "diff_med",
        "diff_coarse",
        "decay_energy",
        "decay_density",
        "decay_momentum",
        "decay_corpse",
        "oasis_power",
        "oasis_radius",
        "oasis_drift_speed",
        "ambient_energy",
        "thermostat_gamma",
        "thermostat_ema_alpha",
        "uptake_max",
        "uptake_km",
        "affinity_eta_max",
        "affinity_gain",
        "affinity_bias",
        "quorum_km",
        "corpse_toxicity",
        "cost_basal",
        "cost_age_factor",
        "cost_move",
        "cost_emit",
        "initial_energy",
        "divide_threshold",
        "divide_cost",
        "lysis_energy_fraction",
        "lysis_corpse_amount",
        "max_cell_energy",
        "drag",
        "max_speed",
        "motor_strength",
        "chirality_scale",
        "polarity_relax",
        "lenia_dog_weight",
        "lenia_strength",
        "lenia_sigma",
        "crowd_max",
        "crowd_repulsion",
        "emit_strength",
        "mutations_per_genome",
        "mutation_step_i8",
        "trait_mutation_sigma",
        "epigenetic_asym_sigma",
        "init_weight_std",
        "lineage_drift_prob",
    }
)
_ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "init_mode": _INIT_MODES,
    "sensor_frame": _SENSOR_FRAMES,
}
_POSITIVE_FLOAT_FIELDS = frozenset({"cell_diameter_texels", "dt"})
SIM_CONFIG_FIELDS = _INT_FIELDS | _FLOAT_FIELDS | frozenset(_ENUM_FIELDS) | {"decay_morphogens"}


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


def _target_pop_param(lo: int = MIN_TARGET_POP, hi: int = MAX_TARGET_POP) -> Param:
    if lo == hi:
        return Param("target_pop", lambda _u, v=lo: v, lambda _v: 0.5, discrete=True)
    span = hi - lo
    step = 1000 if span >= 10_000 else (100 if span >= 1_000 else 1)

    def decode_pop(u: float) -> int:
        raw = round((lo + u * span) / step) * step
        return max(lo, min(hi, int(raw)))

    return Param("target_pop", decode_pop, lambda v: (float(v) - lo) / span)


PARAMS: tuple[Param, ...] = (
    _choice("init_mode", "clonal", "clonal", "uniform"),
    _choice("sensor_frame", "polarity", "polarity", "cartesian"),
    _choice("num_oases", 0, 0, 0, 0, 1, 2, 4),
    _log("oasis_power", 0.03, 0.18),
    _log("oasis_radius", 18.0, 80.0),
    _log("ambient_energy", 0.003, 0.015),
    _log("uptake_max", 0.030, 0.095),
    _linear("diff_fine", 0.65, 0.98),
    _linear("diff_med", 0.60, 1.00),
    _linear("diff_coarse", 0.65, 1.00),
    _morphogen_decay(),
    _linear("lenia_strength", 0.45, 1.40),
    _linear("lenia_dog_weight", 0.0, 0.65),
    _log("lenia_sigma", 0.30, 0.80),
    _linear("crowd_max", 0.95, 1.35),
    _linear("crowd_repulsion", 1.10, 2.20),
    _log("motor_strength", 0.08, 0.40),
    _linear("polarity_relax", 0.0, 0.10),
    _chirality(),
    _linear("drag", 0.55, 0.90),
    _log("cost_basal", 0.007, 0.020),
    _log("emit_strength", 0.15, 0.60),
    _log("quorum_km", 0.25, 1.10),
    _log("affinity_gain", 1.80, 4.50),
    _linear("affinity_bias", 0.15, 0.58),
    _log("mutations_per_genome", 0.15, 1.20),
    _target_pop_param(),
)


def _validate_extra_json_value(key: str, value: object) -> object:
    """Validates unknown/extended `SimConfig` field values (e.g. Approach A/B/C knobs)."""
    if isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number, got {value!r}")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_validate_extra_json_value(key, item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _validate_extra_json_value(f"{key}.{k}", v) for k, v in value.items()}
    raise ValueError(f"{key} must be a finite JSON value, got {value!r}")


def validate_sim_override(
    key: str, value: object, *, allow_unknown: bool = True
) -> object:
    """Validates and normalizes a single `SimConfig` override against `config.rs`.

    When `allow_unknown=True` (default), extra `SimConfig` fields introduced by experimental
    physics variants (e.g., Approaches A/B/C) are accepted as long as they are finite JSON values.
    Pass `allow_unknown=False` (or `SearchSpace(strict_schema=True)`) to reject unknown keys.
    """
    if key in _MANAGED_FIELDS:
        hint = "use --seed instead" if key == "seed" else "assigned per trial"
        raise ValueError(f"{key!r} cannot be overridden ({hint})")
    if key not in SIM_CONFIG_FIELDS:
        if not allow_unknown:
            raise ValueError(f"unknown SimConfig field {key!r}")
        return _validate_extra_json_value(key, value)
    if key in _ENUM_FIELDS:
        allowed = _ENUM_FIELDS[key]
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"{key} must be one of {', '.join(allowed)}, got {value!r}")
        return value
    if key in _INT_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{key} must be an integer, got {value!r}")
        if key == "grid_size" and (value < 64 or value % 8):
            raise ValueError(f"grid_size must be >= 64 and a multiple of 8, got {value}")
        if key == "max_cells" and not 1024 <= value <= SIM_MAX_CELLS:
            raise ValueError(f"max_cells must be in 1024..{SIM_MAX_CELLS}, got {value}")
        if key in ("target_pop", "initial_pop") and not 1 <= value <= SIM_MAX_CELLS:
            raise ValueError(f"{key} must be in 1..{SIM_MAX_CELLS}, got {value}")
        if key == "num_oases" and not 0 <= value <= 8:
            raise ValueError(f"num_oases must be in 0..8, got {value}")
        if key == "rnn_hidden" and (not 8 <= value <= MAX_RNN_HIDDEN or value % 8):
            raise ValueError(
                f"rnn_hidden must be a multiple of 8 in 8..{MAX_RNN_HIDDEN}, got {value}"
            )
        if key == "rnn_fan_in" and (not 0 <= value <= MAX_RNN_HIDDEN or value % 4):
            raise ValueError(
                f"rnn_fan_in must be 0 (default) or a multiple of 4 up to rnn_hidden, got {value}"
            )
        return value
    if key == "decay_morphogens":
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 8:
            raise ValueError(f"decay_morphogens must be a list of 8 numbers, got {value!r}")
        out: list[float] = []
        for item in value:
            if (
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(item)
            ):
                raise ValueError(f"decay_morphogens entries must be finite numbers, got {item!r}")
            if item < 0.0:
                raise ValueError(f"decay_morphogens entries must be >= 0, got {item!r}")
            out.append(float(item))
        return out
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    number = float(value)
    if key in _POSITIVE_FLOAT_FIELDS and number <= 0.0:
        raise ValueError(f"{key} must be positive, got {value!r}")
    return number


def network_shape(config: Mapping[str, object]) -> tuple[int, int]:
    """Resolved `(rnn_hidden, rnn_fan_in)`; genomes only fit worlds with the same shape."""
    hidden = int(config.get("rnn_hidden", 8))
    return hidden, int(config.get("rnn_fan_in", 0)) or min(hidden, DEFAULT_FAN_IN)


def parse_override(text: str, *, allow_unknown: bool = True) -> tuple[str, object]:
    """Parses `KEY=VALUE` from `--set`, accepting JSON values or bare strings."""
    if "=" not in text:
        raise ValueError(f"expected KEY=VALUE, got {text!r}")
    key, raw = text.split("=", 1)
    key, raw = key.strip(), raw.strip()
    if not key or not raw:
        raise ValueError(f"expected KEY=VALUE, got {text!r}")
    try:
        value: object = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return key, validate_sim_override(key, value, allow_unknown=allow_unknown)


def load_preset_config(path: str | Path) -> dict:
    """Loads a `SimConfig` dictionary from a JSON file or `.flf` checkpoint header."""
    p = Path(path)
    if p.suffix.lower() == ".flf":
        meta = read_container_meta(p)
        if "config" not in meta or not isinstance(meta["config"], dict):
            raise ValueError(f"{p}: checkpoint header contains no config dict")
        return copy.deepcopy(meta["config"])
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{p}: preset JSON must be an object")
    return data


def load_preset_overrides(
    path: str | Path, *, allow_unknown: bool = True
) -> tuple[dict[str, object], dict[str, object]]:
    """Splits a preset JSON or `.flf` config into `(structural_fields, overrides)`."""
    raw = load_preset_config(path)
    structural: dict[str, object] = {}
    overrides: dict[str, object] = {}
    for key, value in raw.items():
        if key in _MANAGED_FIELDS:
            continue
        cleaned = validate_sim_override(key, value, allow_unknown=allow_unknown)
        if key in _STRUCTURAL_FIELDS:
            structural[key] = cleaned
        else:
            overrides[key] = cleaned
    return structural, overrides


@dataclass(frozen=True)
class SearchSpace:
    """World sizing and optional fixed `SimConfig` overrides for a sweep."""

    grid_size: int = GRID_SIZE
    min_target_pop: int = MIN_TARGET_POP
    max_target_pop: int = MAX_TARGET_POP
    #: Fixed-slot capacity `N_max`; `None` auto-scales as ~1.28 * `target_pop` (up to 4,194,304).
    max_cells: int | None = None
    #: Explicit `initial_pop` for all modes; `None` uses `clonal_founders` or `0.72 * target_pop`.
    initial_pop: int | None = None
    clonal_founders: int = CLONAL_FOUNDERS
    #: Fixed `SimConfig` overrides pinned across Sobol exploration and elite mutation.
    overrides: Mapping[str, object] = field(default_factory=dict)
    #: When False (default), unknown `SimConfig` keys (e.g. Approach A/B/C knobs) pass through.
    strict_schema: bool = False

    def __post_init__(self) -> None:
        validate_sim_override("grid_size", self.grid_size)
        validate_sim_override("target_pop", self.min_target_pop)
        validate_sim_override("target_pop", self.max_target_pop)
        if self.min_target_pop > self.max_target_pop:
            raise ValueError(
                f"min_target_pop ({self.min_target_pop}) must not exceed "
                f"max_target_pop ({self.max_target_pop})"
            )
        if self.max_cells is not None:
            validate_sim_override("max_cells", self.max_cells)
            if self.max_cells < self.max_target_pop:
                raise ValueError(
                    f"max_cells ({self.max_cells}) must be >= max_target_pop "
                    f"({self.max_target_pop})"
                )
        if self.initial_pop is not None:
            validate_sim_override("initial_pop", self.initial_pop)
            if self.max_cells is not None and self.initial_pop > self.max_cells:
                raise ValueError(
                    f"initial_pop ({self.initial_pop}) cannot exceed max_cells ({self.max_cells})"
                )
        validate_sim_override("initial_pop", self.clonal_founders)

        cleaned: dict[str, object] = {}
        for key, value in self.overrides.items():
            if key in _STRUCTURAL_FIELDS:
                raise ValueError(f"set {key} directly on SearchSpace rather than in overrides")
            cleaned[key] = validate_sim_override(
                key, value, allow_unknown=not self.strict_schema
            )
        hidden, fan_in = network_shape(cleaned)
        if fan_in > hidden:
            raise ValueError(f"rnn_fan_in ({fan_in}) cannot exceed rnn_hidden ({hidden})")
        object.__setattr__(self, "overrides", cleaned)

    @property
    def params(self) -> tuple[Param, ...]:
        if (self.min_target_pop, self.max_target_pop) == (MIN_TARGET_POP, MAX_TARGET_POP):
            return PARAMS
        return (*PARAMS[:-1], _target_pop_param(self.min_target_pop, self.max_target_pop))


DEFAULT_SPACE = SearchSpace()


@dataclass(frozen=True)
class Proposal:
    exp_id: str
    generation: int
    parent_exp_id: str | None
    config: dict
    #: The parent's (or merged) genome bank should seed this run, if it exists.
    inherit_genomes: bool = False
    #: Adjacent-niche partner experiment IDs for DNA merging.
    partner_exp_ids: tuple[str, ...] = ()
    #: DNA seeding mode: "none", "inherit", "hungarian_crossover", or "symbiotic_merge".
    dna_merge_op: str = "none"


def finalize_config(
    config: dict,
    *,
    name: str,
    seed: int,
    genome_seeded: bool = False,
    space: SearchSpace = DEFAULT_SPACE,
) -> dict:
    """Fills the fields that follow from the searched ones."""
    cfg = copy.deepcopy(config)
    if space.overrides:
        cfg.update(copy.deepcopy(dict(space.overrides)))
    if cfg["num_oases"] == 0 and "ambient_energy" not in space.overrides:
        cfg["ambient_energy"] = max(cfg["ambient_energy"], MIN_AMBIENT_WITHOUT_OASES)
    if space.min_target_pop == space.max_target_pop:
        cfg["target_pop"] = space.min_target_pop
    else:
        cfg["target_pop"] = max(
            space.min_target_pop, min(space.max_target_pop, int(cfg["target_pop"]))
        )
    target = int(cfg["target_pop"])
    founders = cfg["init_mode"] == "clonal" or genome_seeded
    uniform_pop = max(1, round(0.72 * target))
    if space.initial_pop is not None:
        initial_pop = space.initial_pop
    elif founders:
        initial_pop = min(space.clonal_founders, uniform_pop)
    else:
        initial_pop = uniform_pop
    if space.max_cells is not None:
        max_cells = space.max_cells
    else:
        needed = max(math.ceil(target * 1.28), initial_pop)
        max_cells = min(SIM_MAX_CELLS, max(1024, math.ceil(needed / 1024) * 1024))
    initial_pop = min(initial_pop, max_cells)
    cfg |= {
        "preset_name": name,
        "seed": seed,
        "grid_size": space.grid_size,
        "max_cells": max_cells,
        "initial_pop": initial_pop,
    }
    return cfg


def decode(u: np.ndarray, space: SearchSpace = DEFAULT_SPACE) -> dict:
    raw = {p.name: p.decode(float(x)) for p, x in zip(space.params, u, strict=True)}
    if space.overrides:
        raw.update(copy.deepcopy(dict(space.overrides)))
    return raw


def sobol_point(index: int, seed: int) -> np.ndarray:
    """Point `index` of a scrambled Sobol sequence, so a resumed sweep continues the sequence."""
    engine = qmc.Sobol(len(PARAMS), scramble=True, seed=seed)
    if index:
        engine.fast_forward(index)
    return engine.random(1)[0]


def mutate(
    config: dict, rng: random.Random, strength: float = 0.15, space: SearchSpace = DEFAULT_SPACE
) -> dict:
    """Changes 2 to 5 free levers: Gaussian steps in (log-)scaled space, resampling for choices."""
    child = copy.deepcopy(config)
    if space.overrides:
        child.update(copy.deepcopy(dict(space.overrides)))
    if space.min_target_pop == space.max_target_pop:
        child["target_pop"] = space.min_target_pop
    else:
        child["target_pop"] = max(
            space.min_target_pop, min(space.max_target_pop, int(child["target_pop"]))
        )
    mutable = [
        p
        for p in space.params
        if p.name not in space.overrides
        and not (p.name == "target_pop" and space.min_target_pop == space.max_target_pop)
    ]
    count = min(len(mutable), rng.randint(2, 5))
    for param in rng.sample(mutable, count):
        old = child[param.name]
        for _ in range(16):
            if param.discrete:
                u = rng.random()
            else:
                try:
                    base_u = min(max(param.encode(old), 0.0), 1.0)
                except ValueError:
                    base_u = rng.random()
                u = min(max(base_u + rng.gauss(0.0, strength), 0.0), 1.0)
                # The zero plateau of chirality is wider than a step, so also jump out of it.
                if param.name == "chirality_scale" and rng.random() < 0.4:
                    u = rng.random()
            new = param.decode(u)
            if new != old:
                child[param.name] = new
                break
    return child


def select_parent(
    active: list[ArchiveEntry],
    rng: random.Random,
    pool: int = 12,
    *,
    objective: Objective = DEFAULT_OBJECTIVE,
    score: Callable[[ArchiveEntry], float] | None = None,
) -> ArchiveEntry:
    """Tournament of three among the leaders of one score.

    The score is the objective's selection score (by default the lifeform score, 75% of the
    time) or else open-endedness. The butterfly score selects a parent only under an objective
    that weighs it. `score` replaces the selection score, e.g. `Archive.selection_of`, which adds
    manual boosts and the population goal.

    Shuffles before sorting so equal-score plateaus (e.g. early zero-score soup) sample uniformly
    instead of starving newer runs in favor of the oldest archive entries.
    """
    if rng.random() < 1.0 - objective.oe_share:
        key = score or objective.selection_score
    else:
        key = lambda e: e.oe_score  # noqa: E731
    shuffled = list(active)
    rng.shuffle(shuffled)
    leaders = sorted(shuffled, key=key, reverse=True)[:pool]
    return max(rng.sample(leaders, min(3, len(leaders))), key=key)


def find_adjacent_neighbors(
    parent: ArchiveEntry,
    active: list[ArchiveEntry],
    embeddings: np.ndarray | None,
    *,
    max_neighbors: int = 3,
    min_distance: float = 0.002,
) -> list[ArchiveEntry]:
    """Finds the nearest distinct active neighbors of `parent` with matching network shape.

    Uses cosine distance in archive Look+Motion embedding space when `embeddings` is supplied,
    preferring nearby 'adjacent-idea' niches that have viable organisms to merge.
    """
    parent_shape = network_shape(parent.config)
    parent_idx = next((i for i, e in enumerate(active) if e.exp_id == parent.exp_id), None)
    compatible = [
        (i, e)
        for i, e in enumerate(active)
        if e.exp_id != parent.exp_id and network_shape(e.config) == parent_shape
    ]
    if not compatible:
        return []

    if embeddings is not None and parent_idx is not None and len(embeddings) == len(active):
        p_emb = embeddings[parent_idx]
        scored: list[tuple[float, ArchiveEntry]] = []
        for idx, entry in compatible:
            dist = float(1.0 - np.dot(p_emb, embeddings[idx]))
            if dist >= min_distance:
                # Gently favor neighbors that actually have a tracked organism when distances are close.
                bonus = 0.0 if entry.best_roi is not None else 0.12
                scored.append((dist + bonus, entry))
        if not scored:
            scored = [
                (float(1.0 - np.dot(p_emb, embeddings[idx])), entry) for idx, entry in compatible
            ]
        scored.sort(key=lambda item: item[0])
        return [e for _, e in scored[:max_neighbors]]

    # Fallback when embeddings are unavailable: prefer entries with organisms by merit proximity.
    compatible.sort(
        key=lambda item: (item[1].best_roi is None, abs(item[1].selection_score - parent.selection_score))
    )
    return [e for _, e in compatible[:max_neighbors]]


def blend_configs(
    cfg_a: dict, cfg_b: dict, rng: random.Random, space: SearchSpace = DEFAULT_SPACE
) -> dict:
    """Blends 1-3 free continuous physics levers between two adjacent-niche parents."""
    out = copy.deepcopy(cfg_a)
    continuous = [
        p
        for p in space.params
        if not p.discrete
        and p.name not in space.overrides
        and p.name in cfg_a
        and p.name in cfg_b
        and not (p.name == "target_pop" and space.min_target_pop == space.max_target_pop)
    ]
    if not continuous:
        return out
    k = min(len(continuous), rng.randint(1, 3))
    for param in rng.sample(continuous, k):
        try:
            ua = min(max(param.encode(cfg_a[param.name]), 0.0), 1.0)
            ub = min(max(param.encode(cfg_b[param.name]), 0.0), 1.0)
        except ValueError:
            continue
        t = rng.uniform(0.3, 0.7)
        out[param.name] = param.decode((1.0 - t) * ua + t * ub)
    return out


def propose_config(
    index: int,
    active: list[ArchiveEntry],
    *,
    base_seed: int = 0,
    explore_trials: int = 32,
    explore_fraction: float = 0.2,
    min_parents: int = 4,
    merge_fraction: float = 0.35,
    embeddings: np.ndarray | None = None,
    space: SearchSpace = DEFAULT_SPACE,
    objective: Objective = DEFAULT_OBJECTIVE,
    score: Callable[[ArchiveEntry], float] | None = None,
    pinned: Sequence[ArchiveEntry] = (),
    mutation_strength: float = 0.15,
) -> Proposal:
    """Trial number `index`: Sobol exploration, elite mutation, and adjacent-idea DNA merges.

    While `pinned` holds entries, every mutation descends from one of them, also during the
    initial exploration phase; `explore_fraction` of the trials still explore.
    """
    rng = random.Random(f"{base_seed}:{index}")
    exp_id = f"exp-{index:05d}"
    seed = rng.randrange(2**31)
    if pinned:
        explore = rng.random() < explore_fraction
    else:
        explore = (
            index <= explore_trials or len(active) < min_parents or rng.random() < explore_fraction
        )
    if explore:
        raw = decode(sobol_point(index, base_seed), space=space)
        name = f"g0_{raw['init_mode']}_{raw['sensor_frame']}"
        return Proposal(exp_id, 0, None, finalize_config(raw, name=name, seed=seed, space=space))

    if pinned:
        parent = rng.choice(list(pinned))
    else:
        parent = select_parent(active, rng, objective=objective, score=score)
    # Draw DNA operator choices up-front so RNG stream stays stable across resumed sweeps.
    dna_roll = rng.random()
    merge_kind_roll = rng.random()
    symbiotic_k = rng.randint(1, 3)

    neighbors = find_adjacent_neighbors(parent, active, embeddings, max_neighbors=3)
    base_raw = parent.config
    partners: tuple[str, ...] = ()
    dna_merge_op = "none"

    if dna_roll < merge_fraction and neighbors:
        if merge_kind_roll < 0.5:
            partner = neighbors[0]
            partners = (partner.exp_id,)
            dna_merge_op = "hungarian_crossover"
            base_raw = blend_configs(parent.config, partner.config, rng, space=space)
        else:
            chosen = neighbors[: min(symbiotic_k, len(neighbors))]
            partners = tuple(e.exp_id for e in chosen)
            dna_merge_op = "symbiotic_merge"
    elif dna_roll < 0.75:
        dna_merge_op = "inherit"

    raw = mutate(base_raw, rng, strength=mutation_strength, space=space)
    generation = parent.generation + 1
    same_shape = network_shape(raw) == network_shape(parent.config)
    if not same_shape:
        dna_merge_op = "none"
        partners = ()
    inherit = dna_merge_op != "none"
    tag = {
        "hungarian_crossover": "xover",
        "symbiotic_merge": "symb",
        "inherit": raw["init_mode"],
        "none": raw["init_mode"],
    }[dna_merge_op]
    name = f"g{generation}_{tag}_{raw['sensor_frame']}"
    config = finalize_config(raw, name=name, seed=seed, genome_seeded=inherit, space=space)
    return Proposal(
        exp_id=exp_id,
        generation=generation,
        parent_exp_id=parent.exp_id,
        config=config,
        inherit_genomes=inherit,
        partner_exp_ids=partners,
        dna_merge_op=dna_merge_op,
    )
