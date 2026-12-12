"""`FLM1` coarse eval maps and the Tier-0 early-stop gate (spec.md sections 7.1 and 7.2).

The byte layout mirrors `crates/sim-core/src/eval_map.rs::EvalMap::to_bytes`: the magic `FLM1`, five
little-endian `u32` (width, height, tick, grid_size, metrics_json_len), the metrics JSON, and the
row-major planes density (f32), dominant_lineage (u32), vx (f32), vy (f32) and rgb (3 x u8).
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.special import ive

MAGIC = b"FLM1"
_HEADER = struct.Struct("<4s5I")


class FlmError(ValueError):
    """The bytes are not a complete, well-formed `FLM1` map."""


@dataclass(frozen=True)
class Tier0Metrics:
    """Same fields as `Tier0Metrics` in eval_map.rs. Speeds are in world texels per tick."""

    tick: int = 0
    live_count: int = 0
    target_pop: int = 0
    births_accepted: int = 0
    deaths_this_tick: int = 0
    non_finite_count: int = 0
    mean_speed: float = 0.0
    mean_energy: float = 0.0
    field_gini: float = 0.0
    occupied_bin_fraction: float = 0.0
    unique_dominant_lineages: int = 0
    polar_order: float = 0.0

    @classmethod
    def from_json(cls, raw: bytes | str) -> Tier0Metrics:
        data = json.loads(raw)
        # serde_json writes NaN and infinity as null; read them back as NaN so they fail the gate.
        kwargs = {}
        for f in fields(cls):
            if f.name not in data and f.name == "polar_order":
                kwargs[f.name] = 0.0
            else:
                kwargs[f.name] = float("nan") if data[f.name] is None else data[f.name]
        return cls(**kwargs)


@dataclass(frozen=True)
class EvalMap:
    """One coarse world snapshot. Planes are indexed `[y, x]`."""

    width: int
    height: int
    tick: int
    grid_size: int
    metrics: Tier0Metrics
    density: np.ndarray
    dominant_lineage: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    rgb: np.ndarray

    def to_bytes(self) -> bytes:
        meta = json.dumps(asdict(self.metrics), separators=(",", ":")).encode()
        header = _HEADER.pack(MAGIC, self.width, self.height, self.tick, self.grid_size, len(meta))
        return b"".join(
            [
                header,
                meta,
                self.density.astype("<f4").tobytes(),
                self.dominant_lineage.astype("<u4").tobytes(),
                self.vx.astype("<f4").tobytes(),
                self.vy.astype("<f4").tobytes(),
                self.rgb.astype(np.uint8).tobytes(),
            ]
        )


def parse_flm(data: bytes) -> EvalMap:
    if len(data) < _HEADER.size:
        raise FlmError("truncated FLM1 header")
    magic, width, height, tick, grid_size, meta_len = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise FlmError(f"bad magic {magic!r}, expected {MAGIC!r}")
    bins = width * height
    expected = _HEADER.size + meta_len + bins * (4 * 4 + 3)
    if len(data) != expected:
        raise FlmError(f"FLM1 file is {len(data)} bytes, header implies {expected}")

    offset = _HEADER.size + meta_len
    try:
        metrics = Tier0Metrics.from_json(data[_HEADER.size : offset])
    except (ValueError, KeyError) as error:
        raise FlmError(f"corrupt metrics JSON: {error}") from error

    def plane(dtype: str, channels: int = 1) -> np.ndarray:
        nonlocal offset
        values = np.frombuffer(data, dtype=dtype, count=bins * channels, offset=offset)
        offset += values.nbytes
        shape = (height, width) if channels == 1 else (height, width, channels)
        return values.reshape(shape)

    return EvalMap(
        width=width,
        height=height,
        tick=tick,
        grid_size=grid_size,
        metrics=metrics,
        density=plane("<f4"),
        dominant_lineage=plane("<u4"),
        vx=plane("<f4"),
        vy=plane("<f4"),
        rgb=plane("u1", 3),
    )


def load_flm(path: str | Path) -> EvalMap:
    try:
        return parse_flm(Path(path).read_bytes())
    except FlmError as error:
        raise FlmError(f"{path}: {error}") from error


def load_flm_sequence(directory: str | Path) -> list[EvalMap]:
    """All `eval_t*.flm` maps of a run, ordered by tick."""
    maps = [load_flm(p) for p in Path(directory).glob("eval_t*.flm")]
    return sorted(maps, key=lambda m: m.tick)


# ------------------------------------------------------------------------------------------------
# Tier 0
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tier0Config:
    min_pop_fraction: float = 0.05
    min_mean_speed: float = 0.005
    min_density_mse: float = 1e-4
    gini_margin: float = 0.06
    #: Above this random baseline the Gini coefficient is saturated (a sparse world scores ~1
    #: however its cells are placed), so clustering is judged by `min_dispersion` instead.
    max_gini_baseline: float = 0.85
    min_occupied_fraction: float = 0.05
    #: Variance-to-mean ratio of the bin counts. Random (Poisson) placement gives 1.
    min_dispersion: float = 1.25
    #: Maximum global velocity alignment `|sum(v)| / sum(|v|)` before rejecting a broad sheet as a
    #: global flock (sparse worlds with 1-2 lone swimmers in void are not global flocks).
    max_polar_order: float = 0.65
    min_flock_occupied_fraction: float = 0.20


@dataclass(frozen=True)
class Tier0Verdict:
    passed: bool
    #: One of "", "no_data", "non_finite", "extinct", "static", "frozen", "flock", "soup".
    code: str = ""
    reason: str = ""
    gini_baseline: float = 0.0
    density_mse: float | None = None

    def __bool__(self) -> bool:
        return self.passed


def gini_random(mean_count: float) -> float:
    """Expected Gini coefficient of bin counts when cells are placed uniformly at random.

    For Poisson counts with mean `lam` this is exactly `exp(-2 lam) (I0(2 lam) + I1(2 lam))`:
    1 for an empty world, 0.286 at 250k cells and 0.144 at 1M cells on 256x256 bins.
    """
    if mean_count <= 0.0:
        return 1.0
    return float(ive(0, 2.0 * mean_count) + ive(1, 2.0 * mean_count))


def check_tier0(eval_maps: Sequence[EvalMap], config: Tier0Config = Tier0Config()) -> Tier0Verdict:
    """Judges the newest map of a run; older maps supply the frozen-world comparison."""
    if not eval_maps:
        return Tier0Verdict(False, "no_data", "the run produced no eval maps")
    maps = sorted(eval_maps, key=lambda m: m.tick)
    last = maps[-1]
    metrics = last.metrics

    bad = sum(m.metrics.non_finite_count for m in maps)
    planes_finite = all(np.isfinite(p).all() for p in (last.density, last.vx, last.vy))
    if (
        bad > 0
        or not planes_finite
        or not np.isfinite(metrics.mean_speed)
        or not np.isfinite(metrics.polar_order)
    ):
        return Tier0Verdict(False, "non_finite", f"{bad} non-finite cells")

    min_pop = config.min_pop_fraction * metrics.target_pop
    if metrics.live_count < min_pop or metrics.live_count == 0:
        return Tier0Verdict(
            False, "extinct", f"{metrics.live_count} live cells, need {min_pop:.0f}"
        )

    if metrics.mean_speed < config.min_mean_speed:
        return Tier0Verdict(
            False, "static", f"mean speed {metrics.mean_speed:.4f} < {config.min_mean_speed}"
        )
    if (
        metrics.polar_order > config.max_polar_order
        and metrics.occupied_bin_fraction >= config.min_flock_occupied_fraction
    ):
        return Tier0Verdict(
            False,
            "flock",
            f"polar order {metrics.polar_order:.3f} > {config.max_polar_order}",
        )
    mse = None
    earlier = [m for m in maps if m.tick < last.tick]
    if earlier:
        mse = float(np.mean(np.square(last.density - earlier[-1].density, dtype=np.float64)))
        if mse < config.min_density_mse:
            return Tier0Verdict(
                False, "frozen", f"density MSE {mse:.2e} between snapshots", density_mse=mse
            )

    baseline = gini_random(metrics.live_count / last.density.size)
    saturated = (
        baseline > config.max_gini_baseline
        or metrics.occupied_bin_fraction < config.min_occupied_fraction
    )
    if saturated:
        dispersion = float(last.density.var(dtype=np.float64) / last.density.mean(dtype=np.float64))
        soup = dispersion < config.min_dispersion
        detail = f"dispersion {dispersion:.2f} < {config.min_dispersion}"
    else:
        need = baseline + config.gini_margin
        soup = metrics.field_gini < need
        detail = f"gini {metrics.field_gini:.3f} < {need:.3f} (random placement {baseline:.3f})"
    if soup:
        return Tier0Verdict(False, "soup", detail, baseline, mse)
    return Tier0Verdict(True, gini_baseline=baseline, density_mse=mse)
