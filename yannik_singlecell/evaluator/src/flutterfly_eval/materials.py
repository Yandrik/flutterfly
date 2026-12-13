"""Crafting summary of one trial, from `metrics.jsonl` and `crafting_tree.json`.

`sim-server run` writes both into the trial's output directory (materials_plan.md section 8.7):
`crafting_tree.json` once when materials are on, and with materials on every `metrics.jsonl` line
(a `Tier0Metrics` object) gains the flattened keys of `METRIC_KEYS`. Worlds without materials
have neither, and their summary is `None`, which scores 0 on the craft term of an objective.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger(__name__)

METRICS_FILE = "metrics.jsonl"
TREE_FILE = "crafting_tree.json"
#: Deepest tier any crafting tree may have (`MAX_TIER` in crates/sim-core/src/crafting.rs). The
#: tier term of the craft score is measured against it, not against the world's own `max_tier`,
#: so that a sweep cannot raise the score by searching shallower trees.
MAX_TIER_CAP = 8

#: Keys `metrics.jsonl` gains with materials on (contract 8.7), with their types.
METRIC_KEYS: dict[str, type] = {
    "materials_discovered": int,
    "max_tier_crafted": int,
    "material_energy_share": float,
    "crafts_per_tick": float,
    "share_rate": float,
    "kin_share_fraction": float,
    "craft_entropy": float,
    "enzyme_diversity": int,
    "specialist_count": int,
    "supply_factor": float,
    "items_held": float,
    "items_ground": float,
    "tree_s_max": float,
    "tree_max_a_raw": float,
    "tree_deepest_tier": int,
    "tree_num_materials": int,
}
#: Rates of the sampled tick, averaged over the second half of the run.
_LATE_MEANS = (
    "material_energy_share",
    "crafts_per_tick",
    "share_rate",
    "kin_share_fraction",
    "craft_entropy",
)


@dataclass(frozen=True)
class MaterialsSummary:
    """What a trial did with its crafting tree. Stored as `ArchiveEntry.materials`."""

    #: Materials crafted at least once by the end of the run.
    materials_discovered: int = 0
    #: Deepest tier crafted by the end of the run.
    max_tier_crafted: int = 0
    #: `bonus / (supply + bonus)`, mean over the second half of the run.
    material_energy_share: float = 0.0
    crafts_per_tick: float = 0.0
    #: Hand-overs per live cell and tick, mean over the second half of the run.
    share_rate: float = 0.0
    #: Share of hand-overs between kin, mean over the second half of the run.
    kin_share_fraction: float = 0.0
    #: Shannon entropy (bits) of crafts per material, mean over the second half of the run.
    craft_entropy: float = 0.0
    #: Distinct enzyme words alive at the end.
    enzyme_diversity: int = 0
    #: Genotypes alive at the end that are the only ones able to craft some material.
    specialist_count: int = 0
    supply_factor: float = 1.0
    items_held: float = 0.0
    items_ground: float = 0.0
    #: Tick of the first line that reports a discovered material, if any.
    first_craft_tick: int | None = None
    #: From the tree summary (metrics lines, else `crafting_tree.json`).
    tree_s_max: float | None = None
    tree_max_a_raw: float | None = None
    tree_deepest_tier: int | None = None
    tree_num_materials: int | None = None
    #: `metrics.jsonl` lines that carried materials keys.
    samples: int = 0

    @property
    def craft_score(self) -> float:
        """`max_tier_crafted / MAX_TIER_CAP + discovered / N` on 0..2 (materials_plan.md 5).

        `N` is the number of materials the tree really holds (the generator may make fewer than
        asked). A tree without materials scores 0.
        """
        tier = min(max(self.max_tier_crafted, 0), MAX_TIER_CAP) / MAX_TIER_CAP
        n = self.tree_num_materials or 0
        found = min(max(self.materials_discovered, 0), n) / n if n > 0 else 0.0
        return float(tier + found)

    def to_json(self) -> dict:
        return asdict(self) | {"craft_score": round(self.craft_score, 6)}


def craft_score_of(materials: Mapping[str, object] | None) -> float:
    """Craft score of a stored summary (`ArchiveEntry.materials`); 0 without materials."""
    if not materials:
        return 0.0
    return summary_from_json(materials).craft_score


def summary_from_json(data: Mapping[str, object]) -> MaterialsSummary:
    known = MaterialsSummary.__dataclass_fields__
    return MaterialsSummary(**{k: v for k, v in data.items() if k in known})


def _number(value: object) -> float | None:
    """A finite number, or None (serde_json writes NaN and infinity as null)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def read_metrics_lines(path: Path) -> list[dict]:
    """The JSON objects of `metrics.jsonl`; a torn or broken line (e.g. a killed run) is skipped."""
    rows: list[dict] = []
    try:
        text = path.read_text()
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def read_tree(path: Path) -> dict | None:
    """`crafting_tree.json` (the serde form of `sim_core::CraftingTree`), or None."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def tree_summary(tree: Mapping[str, object] | None) -> dict[str, object]:
    """`tree_*` values from the `summary` of a crafting tree."""
    summary = tree.get("summary") if isinstance(tree, Mapping) else None
    if not isinstance(summary, Mapping):
        return {}
    out: dict[str, object] = {}
    for key, name, kind in (
        ("s_max", "tree_s_max", float),
        ("max_a_raw", "tree_max_a_raw", float),
        ("deepest_tier", "tree_deepest_tier", int),
        ("num_materials", "tree_num_materials", int),
    ):
        number = _number(summary.get(key))
        if number is not None:
            out[name] = kind(number)
    return out


def summarize(rows: Iterable[Mapping[str, object]], tree: Mapping | None = None) -> MaterialsSummary | None:
    """Summary of the materials keys of `metrics.jsonl` lines; None for a world without materials.

    Counters (`materials_discovered`, `max_tier_crafted`) take the largest value of the run,
    states (`enzyme_diversity`, `specialist_count`, ...) the last line, rates the mean over the
    lines of the second half of the run. Missing and null values are left out.
    """
    lines = [row for row in rows if any(key in row for key in METRIC_KEYS)]
    from_tree = tree_summary(tree)
    if not lines and tree is None:
        return None
    values: dict[str, object] = {"samples": len(lines)}
    if lines:
        last_tick = max(int(_number(row.get("tick")) or 0) for row in lines)
        late = [row for row in lines if (_number(row.get("tick")) or 0) * 2 >= last_tick] or lines
        for key in ("materials_discovered", "max_tier_crafted"):
            seen = [n for row in lines if (n := _number(row.get(key))) is not None]
            if seen:
                values[key] = int(max(seen))
        for key in _LATE_MEANS:
            seen = [n for row in late if (n := _number(row.get(key))) is not None]
            if seen:
                values[key] = sum(seen) / len(seen)
        for key in ("enzyme_diversity", "specialist_count", "supply_factor", "items_held",
                    "items_ground", "tree_s_max", "tree_max_a_raw", "tree_deepest_tier",
                    "tree_num_materials"):  # fmt: skip
            for row in reversed(lines):
                number = _number(row.get(key))
                if number is not None:
                    values[key] = METRIC_KEYS[key](number)
                    break
        first = [
            int(_number(row.get("tick")) or 0)
            for row in lines
            if (_number(row.get("materials_discovered")) or 0) > 0
        ]
        if first:
            values["first_craft_tick"] = min(first)
    for key, value in from_tree.items():
        values.setdefault(key, value)
    return MaterialsSummary(**values)  # type: ignore[arg-type]


def summarize_run(run_dir: Path) -> MaterialsSummary | None:
    """Summary of the trial in `run_dir`, or None if its world has no materials."""
    tree_path = run_dir / TREE_FILE
    tree = read_tree(tree_path) if tree_path.exists() else None
    if tree_path.exists() and tree is None:
        log.warning("%s is not a crafting tree; using metrics.jsonl alone", tree_path)
        tree = {}
    return summarize(read_metrics_lines(run_dir / METRICS_FILE), tree)


def entry_fields(summary: MaterialsSummary | None) -> dict[str, object]:
    """The materials fields of an `ArchiveEntry` (and `trials.jsonl` row) for `summary`."""
    if summary is None:
        return {
            "materials": None,
            "max_tier_crafted": None,
            "materials_discovered": None,
            "craft_score": 0.0,
        }
    return {
        "materials": summary.to_json(),
        "max_tier_crafted": summary.max_tier_crafted,
        "materials_discovered": summary.materials_discovered,
        "craft_score": round(summary.craft_score, 6),
    }
