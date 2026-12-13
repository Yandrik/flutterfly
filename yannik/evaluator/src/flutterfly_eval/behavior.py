"""Behaviour descriptors of tracked structures (behavior_atlas_spec.md section 5).

`measure_behavior` re-reads the eval maps along a `TrackedROI`'s trajectory and describes the
structure with interpretable numbers: size, shape, tissue layout, motion and life cycle. Everything
is computed on the CPU from the 256x256 maps the tracker already loaded. Lengths are converted to
cell diameters and rates to "per 100 ticks", so descriptors compare across world sizes.

Coordinates follow `roi.py`: world texels, +x right, +y down.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from .flm import EvalMap
from .roi import TrackedROI, count_color_regions, wrap_delta

#: Bump when a feature's definition changes; stored with every observation.
DESCRIPTOR_VERSION = 1

#: Angular resolution of the boundary profile `r(theta)`.
PROFILE_BINS = 64
#: Profiles flatter than this coefficient of variation are discs: no lobes, no symmetry axis.
ROUND_CV = 0.05


@dataclass(frozen=True)
class Behavior:
    """Descriptor of one tracked structure. See the spec's feature table for definitions."""

    #: Genome number (1-based, as in the dashboard) that built the structure.
    genome: int
    #: Density-weighted share of the structure's bins that belong to `genome`.
    genome_purity: float
    # Size (cells, cell diameters).
    mass: float
    radius: float
    # Shape.
    elongation: float
    compactness: float
    hollowness: float
    lobes: int
    bilateral_sym: float
    radial_sym: float
    #: Order of the best rotational symmetry (3..8), 0 if none.
    radial_k: int
    # Tissue.
    tissue_types: int
    #: Correlation of tissue colour with the distance from the centre (core vs. cortex).
    tissue_radial: float
    #: Correlation of tissue colour with the position along the heading (head vs. tail).
    tissue_polar: float
    # Motion.
    #: Cell diameters per 100 ticks.
    speed: float
    #: Body lengths (2 * radius) per 100 ticks.
    body_speed: float
    straightness: float
    #: Signed heading change in rad per 100 ticks (positive turns clockwise on screen).
    turn_rate: float
    #: Rotation of the body's own cells about its centre, rad per 100 ticks, clockwise positive.
    spin: float
    # Life cycle.
    area_cv: float
    #: Period of the strongest area oscillation in ticks, 0 if none fits.
    pulse_period: float
    #: Adjusted R^2 of that oscillation, 0..1.
    pulse_power: float
    #: Slope of log(mass) per 1000 ticks.
    growth: float
    lifetime: int
    persistence: int
    # Ecology.
    isolation: float
    #: Other structures of the same genome and kind in the same world.
    copies: int = 0
    #: Fission / fusion events per 1000 ticks; None until the tracker links splits (spec 4.2).
    fission_rate: float | None = None
    fusion_rate: float | None = None

    @property
    def tissue_layout(self) -> str:
        if self.tissue_types < 2:
            return "uniform"
        if max(self.tissue_radial, self.tissue_polar) < 0.5:
            return "mixed"
        return "radial" if self.tissue_radial >= self.tissue_polar else "polar"

    def to_json(self) -> dict:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, data: dict) -> Behavior:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def vector(self) -> np.ndarray:
        """Numeric features in `FEATURES` order (unmeasured ones as NaN)."""
        return np.array(
            [np.nan if getattr(self, n) is None else float(getattr(self, n)) for n in FEATURES]
        )


#: Numeric descriptor features, in vector order.
FEATURES: tuple[str, ...] = tuple(
    f.name for f in fields(Behavior) if f.name not in ("genome", "genome_purity")
)


# ------------------------------------------------------------------------------------------------
# One snapshot
# ------------------------------------------------------------------------------------------------


@dataclass
class _Snapshot:
    tick: int
    mass: float
    area: float
    radius: float
    elongation: float
    compactness: float
    hollowness: float
    lobes: int
    bilateral_sym: float
    radial_sym: float
    radial_k: int
    tissue_types: int
    tissue_radial: float
    tissue_polar: float
    spin: float
    genome: int
    genome_purity: float


def _weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    if w.sum() <= 0:
        return 0.0
    a = a - np.average(a, weights=w)
    b = b - np.average(b, weights=w)
    den = math.sqrt(float(np.dot(w, a * a)) * float(np.dot(w, b * b)))
    return float(np.dot(w, a * b) / den) if den > 1e-12 else 0.0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def boundary_profile(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Farthest body bin per angle (`PROFILE_BINS` sectors), gaps interpolated, lightly smoothed."""
    theta = np.arctan2(dy, dx) % math.tau
    index = np.minimum((theta / math.tau * PROFILE_BINS).astype(int), PROFILE_BINS - 1)
    profile = np.full(PROFILE_BINS, -1.0)
    np.maximum.at(profile, index, np.hypot(dx, dy) + 0.5)
    known = np.flatnonzero(profile >= 0)
    if len(known) == 0:
        return np.zeros(PROFILE_BINS)
    if len(known) < PROFILE_BINS:
        xs = np.concatenate([known - PROFILE_BINS, known, known + PROFILE_BINS])
        ys = np.tile(profile[known], 3)
        profile = np.interp(np.arange(PROFILE_BINS), xs, ys)
    return ndimage.gaussian_filter1d(profile, 1.5, mode="wrap")


def profile_symmetry(profile: np.ndarray) -> tuple[int, float, float, int]:
    """`(lobes, bilateral, radial, radial_k)` of a boundary profile; zeros for a disc."""
    mean = float(profile.mean())
    if mean <= 0 or float(profile.std()) / mean < ROUND_CV:
        return 0, 0.0, 0.0, 0
    n = len(profile)
    tiled = np.tile(profile, 3)
    peaks, _ = find_peaks(tiled, prominence=0.12 * mean)
    lobes = int(((peaks >= n) & (peaks < 2 * n)).sum())
    i = np.arange(n)
    # Mirror about every axis: theta -> 2 alpha - theta.
    bilateral = max(_corr(profile, profile[(m - i) % n]) for m in range(n))
    # k-fold rotational symmetry: the share of the outline's variance in harmonics k, 2k, ...
    power = np.abs(np.fft.rfft(profile - mean))[1:] ** 2
    radial, radial_k = 0.0, 0
    for k in range(3, 9):
        score = float(power[k - 1 :: k].sum() / power.sum())
        if score > radial:
            radial, radial_k = score, k
    return lobes, max(0.0, bilateral), radial, radial_k


def genome_purity(genome: np.ndarray, weight: np.ndarray) -> tuple[int, float]:
    """Majority genome (1-based) of occupied bins and its density-weighted share."""
    occupied = (genome > 0) & (weight > 0)
    if not occupied.any():
        return 0, 0.0
    share = np.bincount(genome[occupied].astype(np.int64), weights=weight[occupied])
    top = int(np.argmax(share))
    return top, float(share[top] / share.sum())


def _measure_snapshot(
    em: EvalMap, cx: float, cy: float, radius: float, extent: float, heading: float, vel
) -> _Snapshot | None:
    h, w = em.density.shape
    bin_size = em.grid_size / em.width
    cxb, cyb = cx / bin_size, cy / bin_size
    half = min(math.ceil(1.3 * extent / bin_size) + 2, w // 2 - 1, h // 2 - 1)
    ox, oy = round(cxb), round(cyb)
    offsets = np.arange(-half, half + 1)
    window = np.ix_((offsets + oy) % h, (offsets + ox) % w)
    # Bin centres relative to the tracked centre.
    gx = (offsets + ox + 0.5 - cxb)[None, :]
    gy = (offsets + oy + 0.5 - cyb)[:, None]
    gx, gy = np.broadcast_arrays(gx, gy)

    density = em.density[window].astype(np.float64)
    smoothed = ndimage.gaussian_filter(density, 1.0, mode="nearest")
    core = np.hypot(gx, gy) <= max(radius / bin_size, 1.5)
    if not core.any() or smoothed[core].max() <= 0:
        return None
    threshold = max(0.3, 0.3 * float(np.percentile(smoothed[core], 90)))
    labels, count = ndimage.label(smoothed > threshold, structure=np.ones((3, 3), bool))
    if count == 0:
        return None
    overlap = np.bincount(labels[core], weights=density[core], minlength=count + 1)
    overlap[0] = 0
    if overlap.max() <= 0:
        return None
    body = ndimage.binary_fill_holes(labels == int(np.argmax(overlap)))
    weight = np.where(body, density, 0.0)
    mass = float(weight.sum())
    if mass <= 0:
        return None

    mx = float((weight * gx).sum() / mass)
    my = float((weight * gy).sum() / mass)
    dx, dy = gx - mx, gy - my
    cov = (
        np.array(
            [
                [(weight * dx * dx).sum(), (weight * dx * dy).sum()],
                [(weight * dx * dy).sum(), (weight * dy * dy).sum()],
            ]
        )
        / mass
    )
    lo, hi = np.linalg.eigvalsh(cov)
    elongation = float(1.0 - lo / hi) if hi > 1e-9 else 0.0

    area = float(body.sum())
    r = np.hypot(dx, dy)
    reach = float(r[body].max() + 0.5)
    radius_eq = math.sqrt(area / math.pi)
    compactness = radius_eq / reach if reach > 0 else 0.0

    hollowness = 0.0
    if reach >= 3.0:
        inner, rim = body & (r < 0.35 * reach), body & (r >= 0.6 * reach)
        rho_rim = float(density[rim].mean()) if rim.any() else 0.0
        if rho_rim > 0 and inner.any():
            hollowness = float(np.clip(1.0 - density[inner].mean() / rho_rim, 0.0, 1.0))

    lobes, bilateral, radial, radial_k = profile_symmetry(boundary_profile(dx[body], dy[body]))

    rgb = em.rgb[window][body]
    wb = weight[body]
    tissue_types = count_color_regions(rgb, wb)
    tissue_radial = tissue_polar = 0.0
    if tissue_types >= 2:
        colors = rgb.astype(np.float64) / 255.0
        centred = colors - np.average(colors, axis=0, weights=wb)
        _, vecs = np.linalg.eigh((centred * wb[:, None]).T @ centred)
        tone = centred @ vecs[:, -1]
        along = dx[body] * math.cos(heading) + dy[body] * math.sin(heading)
        tissue_radial = abs(_weighted_corr(tone, r[body], wb))
        tissue_polar = abs(_weighted_corr(tone, along, wb))

    # Spin: angular velocity of the cells about the centroid, the body's own drift removed.
    rx, ry = dx * bin_size, dy * bin_size
    ux = em.vx[window] - vel[0]
    uy = em.vy[window] - vel[1]
    inertia = float((weight * (rx * rx + ry * ry)).sum())
    spin = float((weight * (rx * uy - ry * ux)).sum() / inertia) if inertia > 0 else 0.0

    genome_plane = getattr(em, "dominant_genome", None)
    if genome_plane is None:
        # Maps without a genome plane come from one-genome worlds.
        genome, purity = 1, 1.0
    else:
        genome, purity = genome_purity(np.asarray(genome_plane)[window], weight)

    return _Snapshot(
        tick=em.tick,
        mass=mass,
        area=area * bin_size * bin_size,
        radius=radius_eq * bin_size,
        elongation=elongation,
        compactness=compactness,
        hollowness=hollowness,
        lobes=lobes,
        bilateral_sym=bilateral,
        radial_sym=radial,
        radial_k=radial_k,
        tissue_types=tissue_types,
        tissue_radial=tissue_radial,
        tissue_polar=tissue_polar,
        spin=spin,
        genome=genome,
        genome_purity=purity,
    )


# ------------------------------------------------------------------------------------------------
# Track level
# ------------------------------------------------------------------------------------------------


def fit_oscillation(ticks: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """`(period, adjusted R^2)` of the best sinusoid on top of a linear trend; `(0, 0)` if none.

    Least squares over a grid of periods between three samples and two thirds of the span
    (a Lomb-Scargle periodogram that also copes with uneven spacing). The adjustment for the
    fitted parameters keeps 8 noisy samples from looking periodic.
    """
    n = len(ticks)
    if n < 8:
        return 0.0, 0.0
    t = ticks - ticks.mean()
    y = values - np.polyval(np.polyfit(t, values, 1), t)
    total = float(np.dot(y, y))
    mean = float(np.abs(values).mean())
    if total <= 1e-12 or mean <= 0:
        return 0.0, 0.0
    span = float(ticks[-1] - ticks[0])
    step = float(np.median(np.diff(ticks)))
    if span <= 0 or step <= 0:
        return 0.0, 0.0
    best = (0.0, 0.0, 0.0)
    for period in np.geomspace(3.0 * step, span / 1.5, 48):
        phase = math.tau * t / period
        basis = np.stack([np.sin(phase), np.cos(phase)], axis=1)
        coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
        fitted = basis @ coef
        r2 = 1.0 - float(np.dot(y - fitted, y - fitted)) / total
        if r2 > best[1]:
            best = (float(period), r2, float(np.hypot(*coef)))
    period, r2, amplitude = best
    # Two trend + two sinusoid parameters.
    adjusted = 1.0 - (1.0 - r2) * (n - 1) / max(n - 5, 1)
    if amplitude / mean < 0.05 or adjusted <= 0:
        return 0.0, 0.0
    return period, float(min(adjusted, 1.0))


def measure_behavior(
    eval_maps: Sequence[EvalMap],
    roi: TrackedROI,
    cell_diameter: float = 1.0,
) -> Behavior | None:
    """Descriptor of `roi`, measured on the maps of its trajectory; None if it cannot be found."""
    by_tick = {m.tick: m for m in eval_maps}
    headings = roi.headings or [roi.heading_rad] * len(roi.trajectory)
    vel = (roi.track_vx, roi.track_vy)
    snaps = [
        s
        for (tick, cx, cy), heading in zip(roi.trajectory, headings, strict=True)
        if tick in by_tick
        and (s := _measure_snapshot(by_tick[tick], cx, cy, roi.radius, roi.extent, heading, vel))
    ]
    if not snaps:
        return None
    grid = float(next(iter(by_tick.values())).grid_size)

    def median(name: str) -> float:
        return float(np.median([getattr(s, name) for s in snaps]))

    ticks = np.array([s.tick for s in snaps], dtype=np.float64)
    pulse_period, pulse_power = fit_oscillation(ticks, np.array([s.area for s in snaps]))
    growth = 0.0
    if len(snaps) >= 3 and ticks[-1] > ticks[0]:
        log_mass = np.log(np.maximum([s.mass for s in snaps], 1.0))
        growth = float(np.polyfit(ticks, log_mass, 1)[0] * 1000.0)

    traj = np.array([(x, y) for _, x, y in roi.trajectory])
    steps = wrap_delta(np.diff(traj, axis=0), grid) if len(traj) > 1 else np.zeros((0, 2))
    path = float(np.hypot(steps[:, 0], steps[:, 1]).sum())
    straightness = min(1.0, roi.displacement / path) if path > 0 else 0.0
    traj_ticks = np.array([t for t, _, _ in roi.trajectory], dtype=np.float64)
    turn_rate = 0.0
    if len(headings) >= 3 and roi.displacement > roi.radius and traj_ticks[-1] > traj_ticks[0]:
        turn_rate = float(np.polyfit(traj_ticks, np.unwrap(headings), 1)[0] * 100.0)

    genomes = [s.genome for s in snaps]
    genome = max(set(genomes), key=genomes.count)
    isolation = max(0.0, 1.0 - roi.void_margin_ratio) * math.sqrt(max(0.0, roi.void_empty_fraction))
    return Behavior(
        genome=genome,
        genome_purity=median("genome_purity"),
        mass=median("mass"),
        radius=median("radius") / cell_diameter,
        elongation=median("elongation"),
        compactness=median("compactness"),
        hollowness=median("hollowness"),
        lobes=round(median("lobes")),
        bilateral_sym=median("bilateral_sym"),
        radial_sym=median("radial_sym"),
        radial_k=max(set(k := [s.radial_k for s in snaps]), key=k.count),
        tissue_types=round(median("tissue_types")),
        tissue_radial=median("tissue_radial"),
        tissue_polar=median("tissue_polar"),
        speed=roi.speed * 100.0 / cell_diameter,
        body_speed=roi.speed * 100.0 / max(2.0 * roi.radius, 1e-6),
        straightness=straightness,
        turn_rate=turn_rate,
        spin=median("spin") * 100.0,
        area_cv=float(roi.area_cv),
        pulse_period=pulse_period,
        pulse_power=pulse_power,
        growth=growth,
        lifetime=int(traj_ticks[-1] - traj_ticks[0]),
        persistence=int(roi.persistence),
        isolation=float(isolation),
    )


def _same_kind(a: Behavior, b: Behavior) -> bool:
    return (
        a.genome == b.genome
        and max(a.radius, b.radius) <= 1.35 * max(min(a.radius, b.radius), 1e-6)
        and abs(a.elongation - b.elongation) <= 0.2
        and abs(a.hollowness - b.hollowness) <= 0.25
        and a.tissue_types == b.tissue_types
    )


def with_copies(behaviors: Sequence[Behavior | None]) -> list[Behavior | None]:
    """Fills `copies`: how many other structures of the same world look like each one."""
    out: list[Behavior | None] = []
    for i, b in enumerate(behaviors):
        if b is None:
            out.append(None)
            continue
        n = sum(1 for j, o in enumerate(behaviors) if j != i and o is not None and _same_kind(b, o))
        out.append(Behavior.from_json(asdict(b) | {"copies": n}))
    return out
