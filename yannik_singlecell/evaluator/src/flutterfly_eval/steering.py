"""What a sweep optimizes, and how a person steers it while it runs.

The objective is a set of weights over the scores every archive entry already stores. `steer.json`
in the archive directory is written by `sim-server` for the dashboard (or by hand) and read by a
running sweep before each proposal, so a change applies to the next trial that starts.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

STEER_FILE = "steer.json"
OE_MERIT_SCALE = 1.8
ORGANISM_MERIT_WEIGHT = 0.60
#: Open-endedness a lifeform objective adds to the lifeform score in the niche merit.
OE_LIFEFORM_WEIGHT = 0.30
MAX_WEIGHT = 10.0
MAX_BOOST = 5.0
WEIGHTS = ("lifeform", "butterfly", "organism", "oe", "craft")


def _scores(entry: object) -> tuple[float, float, float, float, float]:
    """`(lifeform, butterfly, organism, oe, craft)` of an `ArchiveEntry` or of its JSON row.

    An entry from before the lifeform score (no `lifeform_breakdown`) stands in with its old
    fitness `butterfly + 0.6 * organism`, so that an old archive keeps its order. Entries of
    worlds without materials (and from before them) have a craft score of 0.
    """
    keys = ("lifeform_score", "butterfly_score", "organism_score", "oe_score", "craft_score")
    if isinstance(entry, Mapping):
        lifeform, butterfly, organism, oe, craft = (
            float(entry.get(key, 0.0) or 0.0) for key in keys
        )
        scored = entry.get("lifeform_breakdown") is not None
    else:
        lifeform, butterfly, organism, oe, craft = (
            float(getattr(entry, key, 0.0) or 0.0) for key in keys
        )
        scored = entry.lifeform_breakdown is not None  # type: ignore[attr-defined]
    if not scored and lifeform <= 0.0:
        lifeform = butterfly + ORGANISM_MERIT_WEIGHT * organism
    return lifeform, butterfly, organism, oe, craft


@dataclass(frozen=True)
class Objective:
    """`selection = lifeform * L + butterfly * B + organism * O + craft * C`.

    The craft score (`MaterialsSummary.craft_score`, 0..2) is
    `max_tier_crafted / 8 + materials_discovered / num_materials`, and 0 without materials.

    `merit = max(selection + 0.3 * L * oe, oe * OE)`: what decides who holds a niche.

    The butterfly score is a tag on lifeforms: it is 0 for anything that fails as a lifeform, so
    a butterfly weight only ever chooses among lifeforms.
    """

    name: str = "lifeform"
    lifeform: float = 1.0
    butterfly: float = 0.0
    #: The older score of clean isolated organisms in void.
    organism: float = 0.0
    #: Scale of open-endedness in the merit that decides who holds a niche.
    oe: float = OE_MERIT_SCALE
    #: Share of parent tournaments decided by open-endedness instead of the selection score.
    oe_share: float = 0.25
    #: Weight of the craft score (materials_plan.md section 5).
    craft: float = 0.0

    def __post_init__(self) -> None:
        for key in WEIGHTS:
            value = getattr(self, key)
            if not (math.isfinite(value) and 0.0 <= value <= MAX_WEIGHT):
                raise ValueError(f"objective {key} must be within 0..{MAX_WEIGHT:g}, got {value!r}")
        if not (math.isfinite(self.oe_share) and 0.0 <= self.oe_share <= 1.0):
            raise ValueError(f"objective oe_share must be within 0..1, got {self.oe_share!r}")

    def selection(
        self, lifeform: float, butterfly: float, organism: float, craft: float = 0.0
    ) -> float:
        return (
            self.lifeform * lifeform
            + self.butterfly * butterfly
            + self.organism * organism
            + self.craft * craft
        )

    def selection_score(self, entry: object) -> float:
        lifeform, butterfly, organism, _, craft = _scores(entry)
        return self.selection(lifeform, butterfly, organism, craft)

    def merit(self, entry: object) -> float:
        lifeform, butterfly, organism, oe, craft = _scores(entry)
        selection = self.selection(lifeform, butterfly, organism, craft)
        return max(selection + OE_LIFEFORM_WEIGHT * self.lifeform * oe, self.oe * oe)

    def rank_key(self, entry: object) -> tuple[float, ...]:
        lifeform, butterfly, organism, oe, craft = _scores(entry)
        selection = self.selection(lifeform, butterfly, organism, craft)
        return (selection, lifeform, butterfly, organism, oe, craft)


DEFAULT_OBJECTIVE = Objective()
OBJECTIVES: dict[str, Objective] = {
    # Coherent, persistent, structured bodies of any shape.
    "lifeform": DEFAULT_OBJECTIVE,
    # Lifeforms first, then wings.
    "butterfly": Objective("butterfly", lifeform=0.6, butterfly=1.0, oe_share=0.4),
    # Clean isolated organisms in void, as scored before the lifeform finder.
    "organism": Objective("organism", lifeform=0.0, organism=1.0, oe_share=0.4),
    # Worlds that keep changing; lifeform quality only breaks ties between quiet ones.
    "open_ended": Objective("open_ended", lifeform=0.3, oe=3.0, oe_share=0.8),
    # Worlds that craft deep into their tree; living bodies still count half. Needs materials,
    # so `flutterfly-eval sweep --objective crafter` also searches the materials levers.
    "crafter": Objective("crafter", lifeform=0.5, craft=1.0, oe_share=0.25),
}


_CUSTOM_BASE = Objective("custom", lifeform=0.0)


def parse_objective(data: object) -> Objective:
    """A preset name, or `{"name": ..., "lifeform": ..., ...}` on top of that preset.

    A name that is no preset starts from weights of 0, so that the weights of a custom objective
    written before the lifeform score keep their meaning.
    """
    if isinstance(data, str):
        data = {"name": data}
    if not isinstance(data, Mapping):
        raise ValueError(f"objective must be a name or an object, got {data!r}")
    name = str(data.get("name", "custom"))
    base = OBJECTIVES.get(name, _CUSTOM_BASE)
    weights = {}
    for key in (*WEIGHTS, "oe_share"):
        value = data.get(key, getattr(base, key))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"objective {key} must be a number, got {value!r}")
        weights[key] = float(value)
    return Objective(name, **weights)


@dataclass(frozen=True)
class Steering:
    """Manual control of a sweep. The defaults change nothing."""

    #: Replaces the objective the sweep was started with.
    objective: Objective | None = None
    #: Entries to breed from: while any is listed, mutations take their parent from here.
    parents: tuple[str, ...] = ()
    #: Added to an entry's merit and selection score.
    boost: Mapping[str, float] = field(default_factory=dict)
    #: Entries to retire. They stop being parents and give up their niche.
    ban: frozenset[str] = frozenset()
    #: Entries whose checkpoints are never deleted to make room for better ones.
    keep: frozenset[str] = frozenset()
    explore_fraction: float | None = None
    mutation_strength: float | None = None
    #: 0 (almost no nutrients) to 100 (abundant): pins the nutrient supply of every new trial.
    resources: float | None = None
    #: Trials that end with fewer or more live cells than this are not archived.
    pop_min: int | None = None
    pop_max: int | None = None
    #: Live population to breed towards: merit falls off with the distance from it.
    pop_goal: int | None = None

    def to_json(self) -> dict:
        return {
            "objective": asdict(self.objective) if self.objective else None,
            "parents": list(self.parents),
            "boost": dict(self.boost),
            "ban": sorted(self.ban),
            "keep": sorted(self.keep),
            "explore_fraction": self.explore_fraction,
            "mutation_strength": self.mutation_strength,
            "resources": self.resources,
            "pop_min": self.pop_min,
            "pop_max": self.pop_max,
            "pop_goal": self.pop_goal,
        }


NO_STEERING = Steering()


def resource_overrides(level: float) -> dict[str, float]:
    """`SimConfig` nutrient supply for a resource level of 0..100, on a log scale.

    50 is the simulator default. The ends lie a factor of 10 beyond it, outside the searched
    range: the thermostat multiplies the supply by up to 10 while a world is below its target
    population, so at 0 even the boosted supply only reaches the default.
    """
    scale = 100.0 ** (level / 100.0)
    return {
        "ambient_energy": float(f"{0.0006 * scale:.4g}"),
        "oasis_power": float(f"{0.006 * scale:.4g}"),
    }


def population_fit(live_count: float, goal: float | None) -> float:
    """1 at the goal population, 0.5 at half or double of it, 0.06 at a quarter or four times."""
    if not goal:
        return 1.0
    if live_count <= 0:
        return 0.0
    return 0.5 ** (math.log2(live_count / goal) ** 2)


def _ids(data: Mapping, key: str) -> list[str]:
    value = data.get(key) or []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be a list of experiment ids, got {value!r}")
    return list(dict.fromkeys(value))


def _fraction(data: Mapping, key: str, low: float, high: float) -> float | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key} must be a number within {low:g}..{high:g}, got {value!r}")
    return float(value)


def _count(data: Mapping, key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 2**31:
        raise ValueError(f"{key} must be a cell count, got {value!r}")
    return int(value)


def parse_steering(data: object) -> Steering:
    if not isinstance(data, Mapping):
        raise ValueError(f"steering must be an object, got {data!r}")
    boost = data.get("boost") or {}
    if not isinstance(boost, Mapping):
        raise ValueError(f"boost must map experiment ids to numbers, got {boost!r}")
    for key, value in boost.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not -MAX_BOOST <= value <= MAX_BOOST
        ):
            raise ValueError(f"boost of {key} must be within ±{MAX_BOOST:g}, got {value!r}")
    ban = frozenset(_ids(data, "ban"))
    objective = data.get("objective")
    pop_min, pop_max = _count(data, "pop_min"), _count(data, "pop_max")
    if pop_min is not None and pop_max is not None and pop_min > pop_max:
        raise ValueError(f"pop_min ({pop_min}) must not exceed pop_max ({pop_max})")
    return Steering(
        objective=None if objective is None else parse_objective(objective),
        parents=tuple(p for p in _ids(data, "parents") if p not in ban),
        boost={str(k): float(v) for k, v in boost.items() if v},
        ban=ban,
        keep=frozenset(_ids(data, "keep")),
        explore_fraction=_fraction(data, "explore_fraction", 0.0, 1.0),
        mutation_strength=_fraction(data, "mutation_strength", 0.01, 1.0),
        resources=_fraction(data, "resources", 0.0, 100.0),
        pop_min=pop_min,
        pop_max=pop_max,
        pop_goal=_count(data, "pop_goal") or None,
    )


class SteeringFile:
    """Reads `steer.json` again whenever it changed. A broken file keeps the last good state."""

    def __init__(self, path: Path):
        self.path = path
        self.current = NO_STEERING
        self._stamp: tuple[int, int] | None = None

    def read(self) -> Steering:
        try:
            stat = self.path.stat()
        except OSError:
            stamp = None
        else:
            stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._stamp:
            return self.current
        self._stamp = stamp
        if stamp is None:
            self.current = NO_STEERING
            return self.current
        try:
            self.current = parse_steering(json.loads(self.path.read_text()))
        except (OSError, ValueError) as error:
            log.warning("Ignoring %s: %s", self.path, error)
        return self.current
