"""Developmental search space over `SimConfig` (crates/sim-core/src/config.rs) and proposal policy."""

from __future__ import annotations

import copy
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc

from .archive import ArchiveEntry
from .genome import DEFAULT_FAN_IN, DEFAULT_RNN_HIDDEN, MAX_RNN_HIDDEN, share_recent_ancestor

# Fields that are not listed here keep the defaults of `SimConfig::search_default()`, which serde
# fills in. The values below are the defaults of the searched fields that have a derived setter.
_DEFAULT_MORPHOGEN_DECAY = (0.06, 0.030, 0.014, 0.018, 0.008, 0.0038, 0.005, 0.002)
GRID_SIZE = 512
#: Cell diameter pinned to match Hero 1M (1024²) so morphogen ranges stay scale-invariant.
CELL_DIAMETER = 0.68
MAX_CELLS = 240_000
#: Hard fixed-slot capacity of `SimConfig::validate` (crates/sim-core/src/config.rs).
SIM_MAX_CELLS = 4_194_304
MIN_TARGET_POP = 120_000
MAX_TARGET_POP = 200_000
CLONAL_FOUNDERS = 24_000
#: World presets of the `sweep` command: (grid_size, target_pop, clonal_founders). The plain sizes
#: keep the cell density and founder share of the default world, so the searched ranges still fit.
#: The `-big` ones spread the same cells over about 45% more area.
WORLD_PRESETS: dict[str, tuple[int, int, int]] = {
    "256k": (640, 256_000, 38_000),
    "512k": (896, 512_000, 77_000),
    "1m": (1280, 1_000_000, 150_000),
    "1m-big": (1536, 1_000_000, 150_000),
    "2m": (1792, 2_000_000, 300_000),
    "2m-big": (2176, 2_000_000, 300_000),
}
#: Thermostat scales ambient_energy_eff up to 10x, so even modest ambient floors sustain life.
MIN_AMBIENT_WITHOUT_OASES = 0.004

# Complete schema of overrideable `SimConfig` fields (crates/sim-core/src/config.rs).
_INIT_MODES = ("uniform", "clonal")
_SENSOR_FRAMES = ("bilateral", "polar", "cartesian")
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
        "num_genomes",
        "coarse_diff_passes",
        "identity_init_dims",
    }
)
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
        "swirl_strength",
        "chirality_scale",
        "polarity_relax",
        "polarity_vel_align",
        "polarity_turn_rate",
        "lenia_dog_weight",
        "lenia_strength",
        "lenia_sigma",
        "crowd_max",
        "crowd_repulsion",
        "emit_strength",
        "turnover_rate",
        "homeo_beta",
        "homeo_kp",
        "homeo_ki",
        "crowd_birth_inhibit",
        "energy_birth_weight",
        "epigenetic_asym_sigma",
        "init_weight_std",
        "init_rec_gain",
        "init_out_gain",
        "init_sparsity",
        "init_leak_min",
        "init_leak_max",
        "lineage_drift_prob",
        "adhesion_strength",
        "identity_rate",
        "identity_deadzone",
        "identity_birth_sigma",
        "identity_init_sigma",
        "init_identity_gain",
        "init_adhesion_std",
    }
)
_ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "init_mode": _INIT_MODES,
    "sensor_frame": _SENSOR_FRAMES,
    "color_source": ("identity", "activity"),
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
    _choice("sensor_frame", "bilateral", "bilateral", "bilateral", "polar", "cartesian"),
    _choice("init_mode", "uniform", "uniform", "clonal"),
    _log("turnover_rate", 0.006, 0.028),
    _linear("crowd_birth_inhibit", 0.40, 2.20),
    _linear("energy_birth_weight", 0.0, 0.35),
    _linear("diff_fine", 0.70, 0.98),
    _linear("diff_med", 0.65, 1.00),
    _linear("diff_coarse", 0.65, 1.00),
    _choice("coarse_diff_passes", 1, 2, 2, 3),
    _morphogen_decay(),
    _linear("crowd_max", 0.85, 1.35),
    _linear("crowd_repulsion", 1.10, 2.20),
    _log("motor_strength", 0.12, 0.42),
    _linear("swirl_strength", 0.10, 0.85),
    _linear("polarity_relax", 0.0, 0.12),
    _linear("polarity_vel_align", 0.0, 0.25),
    _linear("drag", 0.55, 0.90),
    _log("emit_strength", 0.20, 0.65),
    # Slowest hidden-neuron memory of Gen-0 genomes: sigmoid(-1.2) forgets in ~4 ticks,
    # sigmoid(-7) in ~1000. The fastest neurons stay at init_leak_max.
    _linear("init_leak_min", -7.0, -1.2),
    # Tissue types: how hard cells sort by identity, how fast and how readily a cell's network
    # changes its identity, and how much the identity retunes behaviour in Gen-0 genomes.
    _linear("adhesion_strength", 0.0, 1.6),
    _log("identity_rate", 0.005, 0.12),
    _linear("identity_deadzone", 0.1, 0.7),
    _linear("init_identity_gain", 0.3, 2.0),
    _target_pop_param(),
)


def validate_sim_override(key: str, value: object) -> object:
    """Validates and normalizes a single `SimConfig` override against `config.rs`."""
    if key in _MANAGED_FIELDS:
        hint = "use --seed instead" if key == "seed" else "assigned per trial"
        raise ValueError(f"{key!r} cannot be overridden ({hint})")
    if key not in SIM_CONFIG_FIELDS:
        raise ValueError(f"unknown SimConfig field {key!r}")
    if key in _ENUM_FIELDS:
        if key == "sensor_frame" and value == "polarity":
            value = "bilateral"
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
        if key == "coarse_diff_passes" and not 1 <= value <= 8:
            raise ValueError(f"coarse_diff_passes must be in 1..8, got {value}")
        if key == "rnn_hidden" and (not 8 <= value <= MAX_RNN_HIDDEN or value % 8):
            raise ValueError(
                f"rnn_hidden must be a multiple of 8 in 8..{MAX_RNN_HIDDEN}, got {value}"
            )
        if key == "num_genomes" and value != 1:
            # A trial scores, archives and breeds exactly one genome.
            raise ValueError(
                f"num_genomes must be 1 in a sweep, which runs one genome per world, got {value}"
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
    hidden = int(config.get("rnn_hidden", DEFAULT_RNN_HIDDEN))
    return hidden, int(config.get("rnn_fan_in", 0)) or min(hidden, DEFAULT_FAN_IN)


def parse_override(text: str) -> tuple[str, object]:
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
    return key, validate_sim_override(key, value)


@dataclass(frozen=True)
class SearchSpace:
    """World sizing and optional fixed `SimConfig` overrides for a sweep."""

    grid_size: int = GRID_SIZE
    min_target_pop: int = MIN_TARGET_POP
    max_target_pop: int = MAX_TARGET_POP
    #: Fixed-slot capacity `N_max`; `None` auto-scales as ~1.15 * `target_pop` (up to 4,194,304).
    max_cells: int | None = None
    #: Explicit `initial_pop` for all modes; `None` uses `clonal_founders` or `target_pop`.
    initial_pop: int | None = None
    clonal_founders: int = CLONAL_FOUNDERS
    #: Fixed `SimConfig` overrides pinned across Sobol exploration and elite mutation.
    overrides: Mapping[str, object] = field(default_factory=dict)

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
            cleaned[key] = validate_sim_override(key, value)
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
    #: `"random"` (Gen-0 from seed), `"mutate"` (parent genome + Gaussian step), or `"crossover"`.
    genome_op: str = "random"
    #: Secondary parent for same-ancestry whole-neuron crossover.
    parent_b_exp_id: str | None = None


def finalize_config(
    config: dict,
    *,
    name: str,
    seed: int,
    space: SearchSpace = DEFAULT_SPACE,
) -> dict:
    """Fills scale-invariant developmental defaults and structural sizes."""
    frame = config.get("sensor_frame", "bilateral")
    if frame == "polarity":
        frame = "bilateral"
    defaults: dict[str, object] = {
        "cell_diameter_texels": CELL_DIAMETER,
        "rnn_hidden": DEFAULT_RNN_HIDDEN,
        "rnn_fan_in": 0,
        "num_oases": 0,
        "ambient_energy": 0.008,
        "lenia_strength": 0.0,
        "chirality_scale": 0.0,
        "polarity_turn_rate": 0.0 if frame == "bilateral" else 0.20,
        "homeo_beta": 2.5,
        "homeo_kp": 0.40,
        "homeo_ki": 0.05,
        "init_weight_std": 0.34,
        "init_rec_gain": 1.25,
        "init_out_gain": 1.15,
        "init_sparsity": 0.20,
        "init_leak_min": -1.2,
        "init_leak_max": 1.2,
        "adhesion_strength": 0.8,
        "identity_rate": 0.03,
        "identity_deadzone": 0.4,
        "init_identity_gain": 1.0,
    }
    cfg = defaults | copy.deepcopy(config)
    cfg["sensor_frame"] = frame
    if space.overrides:
        cfg.update(copy.deepcopy(dict(space.overrides)))
    if cfg.get("num_oases", 0) == 0 and "ambient_energy" not in space.overrides:
        cfg["ambient_energy"] = max(float(cfg["ambient_energy"]), MIN_AMBIENT_WITHOUT_OASES)
    if space.min_target_pop == space.max_target_pop:
        cfg["target_pop"] = space.min_target_pop
    else:
        cfg["target_pop"] = max(
            space.min_target_pop, min(space.max_target_pop, int(cfg["target_pop"]))
        )
    target = int(cfg["target_pop"])
    if space.initial_pop is not None:
        initial_pop = space.initial_pop
    elif cfg.get("init_mode") == "clonal":
        initial_pop = min(space.clonal_founders, target)
    else:
        initial_pop = target
    if space.max_cells is not None:
        max_cells = space.max_cells
    else:
        needed = max(math.ceil(target * 1.15), initial_pop + 4096)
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
    config: dict, rng: random.Random, strength: float = 0.14, space: SearchSpace = DEFAULT_SPACE
) -> dict:
    """Changes 1 to 3 physical levers so DNA mutations stay comparable across generations."""
    child = copy.deepcopy(config)
    if child.get("sensor_frame") == "polarity":
        child["sensor_frame"] = "bilateral"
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
        if p.name in child
        and p.name not in space.overrides
        and not (p.name == "target_pop" and space.min_target_pop == space.max_target_pop)
    ]
    if not mutable:
        return child
    count = min(len(mutable), rng.randint(1, 3))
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
            new = param.decode(u)
            if new != old:
                child[param.name] = new
                break
    return child


def select_parent(active: list[ArchiveEntry], rng: random.Random, pool: int = 12) -> ArchiveEntry:
    """Tournament of three among the leaders of one objective, organism/butterfly 60% of the time.

    Shuffles before sorting so equal-score plateaus (e.g. early zero-score soup) sample uniformly
    instead of starving newer runs in favor of the oldest archive entries.
    """
    key = (lambda e: e.selection_score) if rng.random() < 0.6 else (lambda e: e.oe_score)
    shuffled = list(active)
    rng.shuffle(shuffled)
    leaders = sorted(shuffled, key=key, reverse=True)[:pool]
    return max(rng.sample(leaders, min(3, len(leaders))), key=key)


def propose_config(
    index: int,
    active: list[ArchiveEntry],
    *,
    base_seed: int = 0,
    explore_trials: int = 32,
    explore_fraction: float = 0.2,
    min_parents: int = 4,
    space: SearchSpace = DEFAULT_SPACE,
) -> Proposal:
    """Trial number `index`: Sobol Gen-0 exploration first, then DNA + physics co-evolution."""
    rng = random.Random(f"{base_seed}:{index}")
    exp_id = f"exp-{index:05d}"
    seed = rng.randrange(2**31)
    explore = (
        index <= explore_trials or len(active) < min_parents or rng.random() < explore_fraction
    )
    if explore:
        raw = decode(sobol_point(index, base_seed), space=space)
        name = f"g0_{raw['init_mode']}_{raw['sensor_frame']}"
        return Proposal(
            exp_id, 0, None, finalize_config(raw, name=name, seed=seed, space=space), "random"
        )

    parent = select_parent(active, rng)
    # 55% pure DNA refinement (same physics), 45% co-evolve DNA + 1..3 physics levers.
    if rng.random() < 0.45:
        raw = mutate(parent.config, rng, space=space)
    else:
        raw = copy.deepcopy(parent.config)
        if space.overrides:
            raw.update(copy.deepcopy(dict(space.overrides)))
    generation = parent.generation + 1
    parent_shape = network_shape(parent.config)
    same_shape = network_shape(raw) == parent_shape

    # Same-ancestry whole-neuron crossover (20% when a compatible kin exists in the archive).
    parent_b_id: str | None = None
    genome_op = "mutate" if same_shape else "random"
    if same_shape and rng.random() < 0.20:
        parents_map = {e.exp_id: e.parent_exp_id for e in active}
        kin = [
            e
            for e in active
            if e.exp_id != parent.exp_id
            and network_shape(e.config) == parent_shape
            and share_recent_ancestor(parent.exp_id, e.exp_id, parents_map)
        ]
        if kin:
            mate = rng.choice(kin)
            parent_b_id = mate.exp_id
            genome_op = "crossover"

    name = f"g{generation}_{raw.get('init_mode', 'uniform')}_{raw.get('sensor_frame', 'bilateral')}"
    config = finalize_config(raw, name=name, seed=seed, space=space)
    return Proposal(exp_id, generation, parent.exp_id, config, genome_op, parent_b_id)
