"""Search space over `SimConfig` (crates/sim-core/src/config.rs) and the proposal policy."""

from __future__ import annotations

import copy
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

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
_FOOD_SPAWNS = ("uniform", "fixed", "moving", "relocating")
_BOOL_FIELDS = frozenset({"food_particles", "replace_energy", "predation", "adhesion"})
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
        "food_oasis_count",
        "food_oasis_lifetime",
    }
)
#: Fan-in of `rnn_fan_in = 0` (`DEFAULT_FAN_IN` in crates/sim-core/src/rnn.rs).
DEFAULT_FAN_IN = 32
#: Largest `rnn_hidden` (`MAX_RNN_HIDDEN` in crates/sim-core/src/rnn.rs).
MAX_RNN_HIDDEN = 256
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
        "food_spawn_rate",
        "food_background_rate",
        "food_energy",
        "food_oasis_radius",
        "food_oasis_speed",
        "predation_ratio",
        "predation_efficiency",
        "adhesion_strength",
        "adhesion_base",
        "adhesion_range",
        "adhesion_repulsion",
        "adhesion_polarity",
        "cost_adhesion",
        "contact_inhibition",
    }
)
_ENUM_FIELDS: dict[str, tuple[str, ...]] = {
    "init_mode": _INIT_MODES,
    "sensor_frame": _SENSOR_FRAMES,
    "food_spawn": _FOOD_SPAWNS,
}
_POSITIVE_FLOAT_FIELDS = frozenset({"cell_diameter_texels", "dt"})
#: The nested `SimConfig.materials` object (`MaterialsConfig` in crates/sim-core/src/config.rs).
MATERIALS = "materials"
SIM_CONFIG_FIELDS = (
    _INT_FIELDS
    | _FLOAT_FIELDS
    | _BOOL_FIELDS
    | frozenset(_ENUM_FIELDS)
    | {"decay_morphogens", MATERIALS}
)

# `MaterialsConfig` (crates/sim-core/src/config.rs, `MaterialsConfig::validate`), addressed as
# `materials.<key>` from `--set`, sweep ranges and configs (materials_plan.md section 8.2).
_MATERIAL_BOOL_FIELDS = frozenset({"enabled", "auto", "lock_forbid", "share_enabled"})
#: Integer fields with their inclusive bounds.
_MATERIAL_INT_FIELDS: dict[str, tuple[int, int]] = {
    "num_minerals": (1, 15),
    "num_materials": (0, 48),
    "max_tier": (1, 8),
    "lock_max_bits": (0, 32),
    "deposit_count": (1, 8),
    "max_stack": (1, 16),
}
#: Float fields with `(low, high, low_inclusive)`; the high end is always inclusive.
_MATERIAL_FLOAT_FIELDS: dict[str, tuple[float, float, bool]] = {
    "a_max": (1.0, 4.0, True),
    "tier_bias": (-4.0, 8.0, True),
    "lock_inherit_share": (0.0, 1.0, True),
    "enzyme_founder_density": (0.0, 1.0, True),
    "mineral_spawn_rate": (0.0, 1.0, True),
    "deposit_radius": (0.5, 50.0, True),
    "craft_cost_base": (0.0, 1.0, True),
    "energy_per_unit": (0.0, 10.0, False),
    "material_offset": (0.0, 1.0, True),
    "offset_floor": (0.0, 1.0, True),
    "enzyme_mutation_rate": (0.0, 0.5, True),
    "enzyme_cost": (0.0, 0.01, True),
}
#: `[f32; 3]` fields: relative chances (>= 0, sum > 0) and value factors (each in (1, 4]).
_MATERIAL_TRIPLE_FIELDS = frozenset({"arity_probs", "arity_bonus"})
MATERIAL_FIELDS = (
    _MATERIAL_BOOL_FIELDS
    | frozenset(_MATERIAL_INT_FIELDS)
    | frozenset(_MATERIAL_FLOAT_FIELDS)
    | _MATERIAL_TRIPLE_FIELDS
    | {"recipe_seed"}
)
_U64_MAX = 2**64 - 1


def _path(name: str) -> tuple[str, ...]:
    return tuple(name.split(".")) if name.startswith(f"{MATERIALS}.") else (name,)


def get_field(config: Mapping[str, object], name: str, default: object = None) -> object:
    """`config[name]`, where `materials.x` reads the nested `config["materials"]["x"]`."""
    node: object = config
    for part in _path(name):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def has_field(config: Mapping[str, object], name: str) -> bool:
    marker = object()
    return get_field(config, name, marker) is not marker


def set_field(config: dict, name: str, value: object) -> None:
    """`config[name] = value`, creating the nested `materials` object for `materials.x`."""
    *parents, last = _path(name)
    node = config
    for part in parents:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[last] = value


def apply_overrides(config: dict, overrides: Mapping[str, object]) -> None:
    """Applies fixed overrides like `SimConfig::from_json_str`: a whole `materials` object is
    merged into the nested one, then dotted `materials.x` keys win over it."""
    for key, value in overrides.items():
        if key == MATERIALS and isinstance(value, Mapping):
            nested = config.get(MATERIALS)
            merged = dict(nested) if isinstance(nested, Mapping) else {}
            merged.update(copy.deepcopy(dict(value)))
            config[MATERIALS] = merged
        elif not key.startswith(f"{MATERIALS}."):
            config[key] = copy.deepcopy(value)
    for key, value in overrides.items():
        if key.startswith(f"{MATERIALS}."):
            set_field(config, key, copy.deepcopy(value))


def materials_enabled(config: Mapping[str, object]) -> bool:
    return get_field(config, f"{MATERIALS}.enabled", False) is True


@dataclass(frozen=True)
class Param:
    """One searched lever, mapped from and to the unit interval."""

    name: str
    decode: Callable[[float], object]
    encode: Callable[[object], float]
    discrete: bool = False
    #: Only matters while pellets (`food`), pellet oases (`food_oases`), `predation` or `adhesion`
    #: are on.
    requires: str | None = None
    #: The range holds a single value, so mutations leave it alone.
    fixed: bool = False


def _sig(x: float) -> float:
    return float(f"{x:.5g}")


def _linear(name: str, lo: float, hi: float) -> Param:
    return Param(name, lambda u: _sig(lo + u * (hi - lo)), lambda v: (v - lo) / (hi - lo))


def _log(name: str, lo: float, hi: float) -> Param:
    ratio = math.log(hi / lo)
    return Param(name, lambda u: _sig(lo * math.exp(u * ratio)), lambda v: math.log(v / lo) / ratio)


def _int(name: str, lo: int, hi: int) -> Param:
    span = hi - lo + 1
    return Param(
        name,
        lambda u: min(hi, lo + int(u * span)),
        lambda v: (float(v) - lo + 0.5) / span,
    )


def _int_log(name: str, lo: int, hi: int) -> Param:
    ratio = math.log(hi / lo)
    return Param(
        name,
        lambda u: max(lo, min(hi, round(lo * math.exp(u * ratio)))),
        lambda v: math.log(max(float(v), 1e-9) / lo) / ratio,
    )


def _choice(name: str, *options: object) -> Param:
    n = len(options)
    return Param(
        name,
        lambda u: options[min(int(u * n), n - 1)],
        lambda v: (_index(options, v) + 0.5) / n,
        discrete=True,
    )


def _same(a: object, b: object) -> bool:
    """Equality that keeps `False` apart from `0` and `1` apart from `True`."""
    return type(a) is type(b) and a == b


def _index(options: Sequence[object], value: object) -> int:
    for i, option in enumerate(options):
        if _same(option, value):
            return i
    raise ValueError(f"{value!r} is not among {options!r}")


def _morphogen_decay(lo: float = 0.35, hi: float = 2.5) -> Param:
    """Scales all eight decay rates together, which keeps the short-to-long range ordering."""
    ratio = math.log(hi / lo)
    return Param(
        "decay_morphogens",
        lambda u: [_sig(d * lo * math.exp(u * ratio)) for d in _DEFAULT_MORPHOGEN_DECAY],
        lambda v: math.log(v[0] / _DEFAULT_MORPHOGEN_DECAY[0] / lo) / ratio,
    )


def _chirality(lo: float = -0.6, hi: float = 0.6, zero_share: float = 0.6) -> Param:
    """Exactly 0 (mirror-symmetric physics) for `zero_share` of the range, signed at the ends.

    Each signed end gets a share of the rest in proportion to its length. A range that does not
    reach 0 is plain linear.
    """
    if lo > 0.0 or hi < 0.0:
        return _linear("chirality_scale", lo, hi)
    neg, pos = -lo, hi
    signed = (1.0 - zero_share) if neg + pos > 0.0 else 0.0
    sn = signed * neg / (neg + pos) if signed else 0.0
    sp = signed * pos / (neg + pos) if signed else 0.0

    def decode(u: float) -> float:
        if sn and u < sn:
            return _sig(lo * (sn - u) / sn)
        if sp and u > 1.0 - sp:
            return _sig(hi * (u - 1.0 + sp) / sp)
        return 0.0

    def encode(v: float) -> float:
        if v == 0.0:
            return sn + (1.0 - sn - sp) / 2.0
        if v < 0.0:
            return sn - sn * v / lo if lo else -1.0
        return 1.0 - sp + sp * v / hi if hi else 2.0

    return Param("chirality_scale", decode, encode)


def _target_pop_param(lo: int = MIN_TARGET_POP, hi: int = MAX_TARGET_POP) -> Param:
    if lo == hi:
        return Param("target_pop", lambda _u, v=lo: v, lambda _v: 0.5, discrete=True, fixed=True)
    span = hi - lo
    step = 1000 if span >= 10_000 else (100 if span >= 1_000 else 1)

    def decode_pop(u: float) -> int:
        raw = round((lo + u * span) / step) * step
        return max(lo, min(hi, int(raw)))

    return Param("target_pop", decode_pop, lambda v: (float(v) - lo) / span)


# --- Ranges -------------------------------------------------------------------------------------

#: Every searched lever with its default range and limits, in Sobol dimension order. Shared with
#: sim-server (which checks the dashboard's ranges against it) and the dashboard (which draws it).
_RANGES_FILE = json.loads(Path(__file__).with_name("search_ranges.json").read_text())
RANGE_SPECS: tuple[dict, ...] = tuple(_RANGES_FILE["params"])
#: The `materials.*` levers, searched only with `SearchSpace(materials=True)`. Their Sobol
#: dimensions follow `target_pop`, so a sweep without materials draws the same points as before.
MATERIAL_RANGE_SPECS: tuple[dict, ...] = tuple(_RANGES_FILE.get("materials_params", ()))
_SPEC_BY_KEY: dict[str, dict] = {spec["key"]: spec for spec in (*RANGE_SPECS, *MATERIAL_RANGE_SPECS)}
_INT_KINDS = frozenset({"int", "int_log"})


def validate_range(key: str, value: object) -> tuple:
    """Checks a sweep range against `search_ranges.json`.

    A choice takes the list of allowed options, anything else `[low, high]` within its limits,
    chirality optionally `[low, high, zero_share]`. `low == high` pins the value.
    """
    spec = _SPEC_BY_KEY.get(key)
    if spec is None:
        raise ValueError(f"{key!r} is not a searched parameter")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"the range of {key} must be a non-empty list, got {value!r}")
    if spec["kind"] == "choice":
        allowed = [o["value"] for o in spec["options"]]
        chosen: list[object] = []
        for item in value:
            if not any(_same(item, a) for a in allowed):
                raise ValueError(f"{key} has no option {item!r} (options: {allowed})")
            if not any(_same(item, c) for c in chosen):
                chosen.append(item)
        return tuple(chosen)
    size = (2, 3) if spec["kind"] == "chirality" else (2,)
    if len(value) not in size:
        raise ValueError(f"the range of {key} must be [low, high], got {value!r}")
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError(f"the range of {key} must hold finite numbers, got {item!r}")
        numbers.append(float(item))
    lo, hi = numbers[:2]
    lim_lo, lim_hi = spec["limits"]
    if not lim_lo <= lo <= hi <= lim_hi:
        raise ValueError(f"{key} needs {lim_lo} <= low <= high <= {lim_hi}, got {lo}..{hi}")
    if spec["kind"] in _INT_KINDS:
        if not (lo.is_integer() and hi.is_integer()):
            raise ValueError(f"the range of {key} must hold whole numbers, got {lo}..{hi}")
        return (int(lo), int(hi))
    if len(numbers) == 3 and not 0.0 <= numbers[2] <= 1.0:
        raise ValueError(f"the zero share of {key} must be within 0..1, got {numbers[2]}")
    return tuple(numbers)


def _build_param(spec: Mapping, chosen: Sequence | None = None) -> Param:
    """The lever of `spec`, over `chosen` (a validated range) or its default range."""
    key, kind = spec["key"], spec["kind"]
    span = spec["default"] if chosen is None else chosen
    if kind == "choice":
        options = [
            o["value"]
            for o in spec["options"]
            if any(_same(o["value"], c) for c in span)
            for _ in range(o["weight"])
        ]
        param = _choice(key, *options)
        return replace(
            param,
            requires=spec.get("requires"),
            fixed=len({json.dumps(o) for o in options}) == 1,
        )
    lo, hi = span[0], span[1]
    if kind == "chirality":
        zero = span[2] if len(span) > 2 else spec["zero_share"]
        param = _chirality(lo, hi, zero)
    elif lo == hi:
        param = _linear(key, lo, lo + 1.0)
    elif kind == "linear" or (kind == "log" and lo <= 0.0):
        param = _linear(key, lo, hi)
    elif kind == "log":
        param = _log(key, lo, hi)
    elif kind == "int" or (kind == "int_log" and lo <= 0):
        param = _int(key, int(lo), int(hi))
    elif kind == "int_log":
        param = _int_log(key, int(lo), int(hi))
    elif kind == "scale":
        param = _morphogen_decay(lo, hi)
    else:
        raise ValueError(f"unknown kind {kind!r} of {key}")
    if lo == hi:
        value = param.decode(0.0)
        if kind == "scale":
            value = _morphogen_decay(lo, lo * 2.0).decode(0.0)
        elif kind in _INT_KINDS:
            value = int(lo)
        param = Param(key, lambda _u, v=value: copy.deepcopy(v), lambda _v: 0.5, fixed=True)
    return replace(param, requires=spec.get("requires"))


PARAMS: tuple[Param, ...] = (
    *(_build_param(spec) for spec in RANGE_SPECS),
    _target_pop_param(),
)
#: Appended to `PARAMS` by a sweep with materials on.
MATERIAL_PARAMS: tuple[Param, ...] = tuple(_build_param(spec) for spec in MATERIAL_RANGE_SPECS)


def _active(param: Param, config: Mapping[str, object]) -> bool:
    """Whether the lever does anything in a world with `config`."""
    food = bool(config.get("food_particles", False))
    match param.requires:
        case None:
            return True
        case "food":
            return food
        case "food_oases":
            return food and config.get("food_spawn", "uniform") != "uniform"
        case "predation":
            return bool(config.get("predation", False))
        case "adhesion":
            return bool(config.get("adhesion", False))
        case "materials":
            return materials_enabled(config)
    return True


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
    if key == MATERIALS:
        if not isinstance(value, Mapping):
            raise ValueError(f"materials must be an object of MaterialsConfig fields, got {value!r}")
        return {
            str(k): validate_material_field(str(k), v, allow_unknown=allow_unknown)
            for k, v in value.items()
        }
    if key.startswith(f"{MATERIALS}."):
        return validate_material_field(
            key.removeprefix(f"{MATERIALS}."), value, allow_unknown=allow_unknown
        )
    if key not in SIM_CONFIG_FIELDS:
        if not allow_unknown:
            raise ValueError(f"unknown SimConfig field {key!r}")
        return _validate_extra_json_value(key, value)
    if key in _BOOL_FIELDS:
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false, got {value!r}")
        return value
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


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def validate_material_field(key: str, value: object, *, allow_unknown: bool = True) -> object:
    """Validates one `MaterialsConfig` field (`materials.<key>`) against `config.rs`."""
    name = f"{MATERIALS}.{key}"
    if key not in MATERIAL_FIELDS:
        if not allow_unknown:
            raise ValueError(f"unknown MaterialsConfig field {name!r}")
        return _validate_extra_json_value(name, value)
    if key in _MATERIAL_BOOL_FIELDS:
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be true or false, got {value!r}")
        return value
    if key == "recipe_seed":
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _U64_MAX:
            raise ValueError(f"{name} must be null (the world seed) or a u64, got {value!r}")
        return value
    if key in _MATERIAL_INT_FIELDS:
        lo, hi = _MATERIAL_INT_FIELDS[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        if not lo <= value <= hi:
            raise ValueError(f"{name} must be in {lo}..{hi}, got {value}")
        return value
    if key in _MATERIAL_TRIPLE_FIELDS:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
            raise ValueError(f"{name} must be a list of 3 numbers, got {value!r}")
        numbers = [_finite(f"{name} entries", item) for item in value]
        if key == "arity_probs" and (min(numbers) < 0.0 or sum(numbers) <= 0.0):
            raise ValueError(f"{name} must be >= 0 with a positive sum, got {value!r}")
        if key == "arity_bonus" and not all(1.0 < b <= 4.0 for b in numbers):
            raise ValueError(f"{name} entries must be within (1, 4], got {value!r}")
        return numbers
    number = _finite(name, value)
    lo, hi, lo_inclusive = _MATERIAL_FLOAT_FIELDS[key]
    if not (lo <= number if lo_inclusive else lo < number) or number > hi:
        bounds = f"{'[' if lo_inclusive else '('}{lo:g}, {hi:g}]"
        raise ValueError(f"{name} must be within {bounds}, got {value!r}")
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
    #: Ranges that replace the defaults of `search_ranges.json` (see `validate_range`).
    ranges: Mapping[str, object] = field(default_factory=dict)
    #: Turns materials on in every trial and also searches the `materials.*` levers
    #: (`MATERIAL_RANGE_SPECS`). Off keeps the search exactly as without materials.
    materials: bool = False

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
        ranges = {key: validate_range(key, value) for key, value in self.ranges.items()}
        if not self.materials:
            searched = [key for key in ranges if key.startswith(f"{MATERIALS}.")]
            if searched:
                raise ValueError(
                    f"ranges of {', '.join(searched)} need a sweep with materials on (--materials)"
                )
        object.__setattr__(self, "ranges", ranges)

    @cached_property
    def params(self) -> tuple[Param, ...]:
        if not self.ranges and (self.min_target_pop, self.max_target_pop) == (
            MIN_TARGET_POP,
            MAX_TARGET_POP,
        ):
            return (*PARAMS, *MATERIAL_PARAMS) if self.materials else PARAMS
        base = (
            *(_build_param(spec, self.ranges.get(spec["key"])) for spec in RANGE_SPECS),
            _target_pop_param(self.min_target_pop, self.max_target_pop),
        )
        if not self.materials:
            return base
        return (
            *base,
            *(_build_param(spec, self.ranges.get(spec["key"])) for spec in MATERIAL_RANGE_SPECS),
        )

    def pinned(self, name: str) -> bool:
        """Whether a fixed override holds lever `name` (`materials.x` also by a whole object)."""
        if name in self.overrides:
            return True
        if name.startswith(f"{MATERIALS}."):
            nested = self.overrides.get(MATERIALS)
            return isinstance(nested, Mapping) and name.split(".", 1)[1] in nested
        return False

    def free(self, config: Mapping[str, object]) -> list[Param]:
        """Levers a mutation may change in a world with `config`."""
        return [
            p
            for p in self.params
            if not self.pinned(p.name) and not p.fixed and _active(p, config)
        ]

    def project(self, config: dict, rng: random.Random) -> None:
        """Pulls an older config into this space: fills searched levers it lacks and moves the
        levers that have a chosen range into it. Default ranges keep the values they have.

        With materials on, it also switches them on, unless an override pins `enabled`."""
        if self.materials and not self.pinned(f"{MATERIALS}.enabled"):
            set_field(config, f"{MATERIALS}.enabled", True)
        for param in self.params:
            name = param.name
            if not has_field(config, name):
                set_field(config, name, param.decode(rng.random()))
                continue
            if name not in self.ranges:
                continue
            value = get_field(config, name)
            if param.fixed:
                set_field(config, name, param.decode(0.5))
            elif param.discrete:
                try:
                    param.encode(value)
                except ValueError:
                    set_field(config, name, param.decode(rng.random()))
            else:
                try:
                    u = param.encode(value)
                except (TypeError, ValueError, ZeroDivisionError, IndexError):
                    u = rng.random()
                if not -1e-9 <= u <= 1.0 + 1e-9:
                    set_field(config, name, param.decode(min(max(u, 0.0), 1.0)))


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
        apply_overrides(cfg, space.overrides)
    if space.materials and not space.pinned(f"{MATERIALS}.enabled"):
        set_field(cfg, f"{MATERIALS}.enabled", True)
    if (
        cfg["num_oases"] == 0
        and "ambient_energy" not in space.overrides
        and "ambient_energy" not in space.ranges
    ):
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
    raw: dict = {}
    for p, x in zip(space.params, u, strict=True):
        set_field(raw, p.name, p.decode(float(x)))
    if space.overrides:
        apply_overrides(raw, space.overrides)
    return raw


def sobol_point(index: int, seed: int, dims: int = len(PARAMS)) -> np.ndarray:
    """Point `index` of a scrambled Sobol sequence, so a resumed sweep continues the sequence."""
    engine = qmc.Sobol(dims, scramble=True, seed=seed)
    if index:
        engine.fast_forward(index)
    return engine.random(1)[0]


def mutate(
    config: dict, rng: random.Random, strength: float = 0.15, space: SearchSpace = DEFAULT_SPACE
) -> dict:
    """Changes 2 to 5 free levers: Gaussian steps in (log-)scaled space, resampling for choices."""
    child = copy.deepcopy(config)
    if space.overrides:
        apply_overrides(child, space.overrides)
    if space.min_target_pop == space.max_target_pop:
        child["target_pop"] = space.min_target_pop
    else:
        child["target_pop"] = max(
            space.min_target_pop, min(space.max_target_pop, int(child["target_pop"]))
        )
    space.project(child, rng)
    mutable = space.free(child)
    count = min(len(mutable), rng.randint(2, 5))
    for param in rng.sample(mutable, count):
        old = get_field(child, param.name)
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
                set_field(child, param.name, new)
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
        for p in space.free(cfg_a)
        if not p.discrete and has_field(cfg_a, p.name) and has_field(cfg_b, p.name)
    ]
    if not continuous:
        return out
    k = min(len(continuous), rng.randint(1, 3))
    for param in rng.sample(continuous, k):
        try:
            ua = min(max(param.encode(get_field(cfg_a, param.name)), 0.0), 1.0)
            ub = min(max(param.encode(get_field(cfg_b, param.name)), 0.0), 1.0)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        t = rng.uniform(0.3, 0.7)
        set_field(out, param.name, param.decode((1.0 - t) * ua + t * ub))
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
        raw = decode(sobol_point(index, base_seed, len(space.params)), space=space)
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
