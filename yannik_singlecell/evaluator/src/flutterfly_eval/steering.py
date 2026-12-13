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
MAX_WEIGHT = 10.0
MAX_BOOST = 5.0


def _scores(entry: object) -> tuple[float, float, float]:
    """`(butterfly, organism, oe)` of an `ArchiveEntry` or of its JSON row."""
    if isinstance(entry, Mapping):
        return tuple(  # type: ignore[return-value]
            float(entry.get(key, 0.0) or 0.0)
            for key in ("butterfly_score", "organism_score", "oe_score")
        )
    return entry.butterfly_score, entry.organism_score, entry.oe_score  # type: ignore[attr-defined]


@dataclass(frozen=True)
class Objective:
    """`selection = butterfly * B + organism * O`; `merit = max(selection, oe * OE)`."""

    name: str = "butterfly"
    butterfly: float = 1.0
    organism: float = ORGANISM_MERIT_WEIGHT
    #: Scale of open-endedness in the merit that decides who holds a niche.
    oe: float = OE_MERIT_SCALE
    #: Share of parent tournaments decided by open-endedness instead of the selection score.
    oe_share: float = 0.4

    def __post_init__(self) -> None:
        for key in ("butterfly", "organism", "oe"):
            value = getattr(self, key)
            if not (math.isfinite(value) and 0.0 <= value <= MAX_WEIGHT):
                raise ValueError(f"objective {key} must be within 0..{MAX_WEIGHT:g}, got {value!r}")
        if not (math.isfinite(self.oe_share) and 0.0 <= self.oe_share <= 1.0):
            raise ValueError(f"objective oe_share must be within 0..1, got {self.oe_share!r}")

    def selection(self, butterfly: float, organism: float) -> float:
        return self.butterfly * butterfly + self.organism * organism

    def selection_score(self, entry: object) -> float:
        butterfly, organism, _ = _scores(entry)
        return self.selection(butterfly, organism)

    def merit(self, entry: object) -> float:
        return max(self.selection_score(entry), self.oe * _scores(entry)[2])

    def rank_key(self, entry: object) -> tuple[float, float, float, float]:
        butterfly, organism, oe = _scores(entry)
        return (self.selection(butterfly, organism), butterfly, organism, oe)


DEFAULT_OBJECTIVE = Objective()
OBJECTIVES: dict[str, Objective] = {
    "butterfly": DEFAULT_OBJECTIVE,
    # Clean isolated organisms of any shape.
    "organism": Objective("organism", butterfly=0.0, organism=1.0),
    # Worlds that keep changing; organism quality only breaks ties between quiet ones.
    "open_ended": Objective("open_ended", butterfly=0.0, organism=0.3, oe=3.0, oe_share=0.8),
}


def parse_objective(data: object) -> Objective:
    """A preset name, or `{"name": ..., "butterfly": ..., ...}` on top of that preset."""
    if isinstance(data, str):
        data = {"name": data}
    if not isinstance(data, Mapping):
        raise ValueError(f"objective must be a name or an object, got {data!r}")
    name = str(data.get("name", "custom"))
    base = OBJECTIVES.get(name, DEFAULT_OBJECTIVE)
    weights = {}
    for key in ("butterfly", "organism", "oe", "oe_share"):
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
