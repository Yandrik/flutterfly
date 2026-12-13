"""Lawn-aware organism tracking and Behavior-First Lifeform scoring on 256x256 eval maps.

Every snapshot is segmented across both global density thresholds AND local background-subtracted
density-contrast / color-structure maps so real multicellular organisms are detected both in empty
void and inside sparse or dense microbial lawns. Connected components on the torus are linked
across snapshots into tracks with fission/budding detection, body-frame stability, multi-organ
spatial differentiation, and internal velocity dynamics.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .flm import EvalMap
from .lifeform import (
    DistinctnessMetrics,
    FissionEvent,
    LifeformBreakdown,
    MorphologyMetrics,
    MultiOrganMetrics,
    VelocityDynamics,
    aligned_mask_iou,
    compute_component_velocity_dynamics,
    compute_density_footprint,
    compute_environment_distinctness,
    compute_layout_footprint,
    compute_lifeform_breakdown,
    compute_morphology_metrics,
    compute_multi_organ_metrics,
    detect_fission_events,
    layout_similarity,
    to_chroma_space,
    with_color_share,
    wrap_delta,
)

#: Crops are rendered this much wider than the organism needs, so that rotating the square about
#: its center and cutting out the middle never reaches a corner (sqrt(2) = 1.414 is the minimum).
OVERSCAN = 1.45
#: Empty border kept around the organism's farthest bin.
FRAME_MARGIN = 1.12


@dataclass(frozen=True)
class RoiConfig:
    # Coherence gate. Per-snapshot measurements are judged by their median over the track.
    min_persistence: int = 3
    #: Snapshot count that earns full persistence credit in long runs (6-10 snapshots).
    target_persistence: int = 8
    #: Top-3 lineage share floor: allows 2-3 species symbiont consortia while rejecting random soup.
    min_lineage_purity: float = 0.35
    max_void_margin_ratio: float = 0.20
    #: Minimum share of bins in the outer ring [0.25 R, 1.0 R] that must be sparse void when
    #: `lawn_aware=False`. Normalizing by bin area keeps it invariant across 512^2 and 1024^2.
    min_void_empty_fraction: float = 0.50
    void_texel_density: float = 0.07
    #: When True (default), organisms embedded inside sparse or dense background lawns are accepted
    #: whenever they stand out clearly in density/color/lineage contrast (`min_distinctness`).
    lawn_aware: bool = True
    #: Minimum environment distinctness in lawn-aware mode (rejects featureless carpet ripples).
    min_distinctness: float = 0.22
    #: Outline match (`aligned_mask_iou`) below which two components are never linked.
    min_link_iou: float = 0.15
    #: Median outline match along a track below which it is not one body (soup fragments).
    min_body_consistency: float = 0.35
    #: One-colored bodies are kept and ranked low (`multi_organ_score` near 0), not hidden.
    min_color_regions: int = 1
    min_radius: float = 4.0
    max_radius: float = 90.0
    max_area_cv: float = 0.48
    #: Live cells in the organism. Random density fluctuations of a thin cell soup form compact
    #: components too, but only of a few dozen cells.
    min_mass: float = 100.0
    #: Equivalent radius / farthest bin distance: relaxed from 0.40 to 0.18 so winged, crescent,
    #: elongated, and filamentous organisms survive.
    min_compactness: float = 0.18
    #: Farthest bin distance as a fraction of the world; above ~0.32 a crop shows world copies.
    max_extent_fraction: float = 0.32
    #: Only report tracks that are still alive in the newest snapshot.
    require_current: bool = True

    #: Global density levels `(smoothing sigma in bins, factor)` relative to world mean density.
    levels: tuple[tuple[float, float], ...] = (
        (1.0, 0.35),
        (1.0, 0.75),
        (1.0, 1.25),
        (3.0, 0.9),
        (3.0, 1.4),
    )
    #: Lawn-aware local contrast levels `(sigma_fg, sigma_bg, z_thresh, color_weight)`.
    #: Separates distinct clumps from sparse or dense surrounding microbial lawns.
    contrast_levels: tuple[tuple[float, float, float, float], ...] = (
        (1.2, 14.0, 2.0, 0.0),
        (1.8, 18.0, 2.6, 0.0),
        (1.4, 16.0, 2.1, 1.4),
    )
    min_density: float = 0.30
    color_sigma_bins: float = 1.4

    # Linking.
    max_area_ratio: float = 2.6
    max_missing_distance: float = 8.0


@dataclass
class Component:
    """One connected component of one snapshot."""

    tick: int
    cx: float
    cy: float
    #: Radius of the disc with the same area.
    radius: float
    #: Distance from the centroid to the farthest foreground bin.
    extent: float
    area: float
    mass: float
    vx: float
    vy: float
    void_margin_ratio: float
    #: Share of bins in the surrounding ring [0.25 R, 1.0 R] that are genuinely empty void.
    void_empty_fraction: float
    lineage_purity: float
    color_regions: int
    #: Up to three heaviest lineages, heaviest first.
    lineages: tuple[int, ...]
    # Behavior-first biological features
    distinctness: DistinctnessMetrics = field(default_factory=DistinctnessMetrics)
    multi_organ: MultiOrganMetrics = field(default_factory=MultiOrganMetrics)
    velocity_dynamics: VelocityDynamics = field(default_factory=VelocityDynamics)
    morphology: MorphologyMetrics = field(default_factory=MorphologyMetrics)
    footprint: np.ndarray = field(default_factory=lambda: np.zeros((16, 16), dtype=np.float32))
    #: Polar mass and color layout (`compute_layout_footprint`).
    layout: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 4), dtype=np.float64))
    #: Share of the body's cells in its largest piece of touching occupied bins.
    cohesion: float = 1.0


@dataclass
class TrackedROI:
    """A persistent organism. `cx`, `cy` are its position in the newest snapshot of the track."""

    trajectory: list[tuple[int, float, float]]
    cx: float
    cy: float
    track_vx: float
    track_vy: float
    heading_rad: float
    radius: float
    extent: float
    mass: float
    area_cv: float
    void_margin_ratio: float
    lineage_purity: float
    color_regions: int
    persistence: int
    #: Net distance travelled over the whole track.
    displacement: float
    #: Camera zoom that shows the organism with `FRAME_MARGIN` and `OVERSCAN`.
    zoom: float
    score: float
    dominant_lineage: int
    #: Direction of travel around each trajectory point (differs on curved paths).
    headings: list[float] = field(default_factory=list)
    #: Share of bins in the surrounding ring [0.25 R, 1.0 R] that are genuinely empty void.
    void_empty_fraction: float = 1.0
    #: Primary Behavior-First biological richness score in [0, 1].
    lifeform_score: float = 0.0
    #: Decomposed breakdown of distinctness, multi-organ coherence, replication/fission & dynamics.
    lifeform_breakdown: LifeformBreakdown = field(default_factory=LifeformBreakdown)
    #: Detected fission/budding events linked to this track.
    fission_events: list[FissionEvent] = field(default_factory=list)
    #: Flat eval-map bin indices of the body at every trajectory point (not serialized).
    masks: list[np.ndarray] = field(default_factory=list, repr=False)

    @property
    def speed(self) -> float:
        return math.hypot(self.track_vx, self.track_vy)

    def to_json(self) -> dict:
        return {
            "cx": round(self.cx, 3),
            "cy": round(self.cy, 3),
            "zoom": round(self.zoom, 4),
            "radius": round(self.radius, 3),
            "extent": round(self.extent, 3),
            "mass": round(self.mass, 1),
            "track_vx": round(self.track_vx, 5),
            "track_vy": round(self.track_vy, 5),
            "speed": round(self.speed, 5),
            "heading_rad": round(self.heading_rad, 5),
            "displacement": round(self.displacement, 2),
            "persistence": self.persistence,
            "area_cv": round(self.area_cv, 4),
            "void_margin_ratio": round(self.void_margin_ratio, 4),
            "void_empty_fraction": round(self.void_empty_fraction, 4),
            "lineage_purity": round(self.lineage_purity, 4),
            "color_regions": self.color_regions,
            "dominant_lineage": self.dominant_lineage,
            "score": round(self.score, 4),
            "lifeform_score": round(self.lifeform_score, 4),
            "lifeform_breakdown": self.lifeform_breakdown.to_json(),
            "fission_count": len(self.fission_events),
            "trajectory": [[t, round(x, 3), round(y, 3)] for t, x, y in self.trajectory],
        }


# ------------------------------------------------------------------------------------------------
# Segmentation
# ------------------------------------------------------------------------------------------------


def label_periodic(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components on a torus: labels `1..n`, 0 is background."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return labels, 0
    parent = np.arange(count + 1)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Each seam touches straight across and diagonally; rolling also links the four corners.
    for near, far in ((labels[0], labels[-1]), (labels[:, 0], labels[:, -1])):
        for shift in (-1, 0, 1):
            other = np.roll(far, shift)
            touching = (near > 0) & (other > 0)
            for a, b in {*zip(near[touching].tolist(), other[touching].tolist(), strict=True)}:
                ra, rb = find(a), find(b)
                parent[max(ra, rb)] = min(ra, rb)

    roots = np.array([find(i) for i in range(count + 1)])
    kept, relabel = np.unique(roots, return_inverse=True)
    return relabel[labels], len(kept) - 1


def circular_centroid(
    xs: np.ndarray, ys: np.ndarray, weights: np.ndarray, period_x: float, period_y: float
) -> tuple[float, float]:
    """Weighted centroid on a torus.

    The circular mean only picks a reference point: averaging the unwrapped offsets from it gives
    the exact centroid of any component narrower than half the world.
    """

    def axis(v: np.ndarray, period: float) -> float:
        angle = v * (2.0 * math.pi / period)
        ref = math.atan2(
            float(np.dot(weights, np.sin(angle))), float(np.dot(weights, np.cos(angle)))
        )
        ref *= period / (2.0 * math.pi)
        offset = float(np.dot(weights, wrap_delta(v - ref, period)) / weights.sum())
        return (ref + offset) % period

    return axis(xs, period_x), axis(ys, period_y)


def count_color_regions(
    rgb: np.ndarray, weights: np.ndarray, min_fraction: float = 0.08, radius: float = 0.4
) -> int:
    """Number of distinct colors that each cover at least `min_fraction` of the weight.

    Works in a hue/saturation disc plus a compressed value axis, where shading of one hue stays
    within `radius` but hues about 25 degrees apart do not.
    """
    if len(rgb) == 0:
        return 0
    c = rgb.astype(np.float64) / 255.0
    value = c.max(axis=1)
    chroma = value - c.min(axis=1)
    saturation = np.divide(chroma, value, out=np.zeros_like(value), where=value > 1e-6)
    alpha = c[:, 0] - 0.5 * (c[:, 1] + c[:, 2])
    beta = (math.sqrt(3.0) / 2.0) * (c[:, 1] - c[:, 2])
    norm = np.hypot(alpha, beta)
    scale = np.divide(saturation, norm, out=np.zeros_like(norm), where=norm > 1e-6)
    scale = scale * np.clip(value / 0.15, 0.0, 1.0)
    points = np.stack([alpha * scale, beta * scale, 0.5 * value], axis=1)

    weights = np.asarray(weights, dtype=np.float64)
    need = min_fraction * weights.sum()
    count = 0
    while len(points) and weights.sum() >= need:
        cells = np.floor(points / 0.25).astype(np.int64)
        _, inverse = np.unique(cells, axis=0, return_inverse=True)
        mode = np.argmax(np.bincount(inverse.ravel(), weights=weights))
        center = np.average(points[inverse.ravel() == mode], axis=0)
        near = np.linalg.norm(points - center, axis=1) < radius
        if not near.any():
            break
        center = np.average(points[near], axis=0, weights=weights[near])
        near |= np.linalg.norm(points - center, axis=1) < radius
        count += bool(weights[near].sum() >= need)
        points, weights = points[~near], weights[~near]
    return count


def _smooth(plane: np.ndarray, sigma: float) -> np.ndarray:
    return ndimage.gaussian_filter(plane.astype(np.float32), sigma, mode="wrap")


@dataclass
class _Candidate:
    """Features needed for linking and fission detection; heavy stats run on stable tracks."""

    tick: int
    cx: float
    cy: float
    radius: float
    area: float
    mass: float
    vx: float
    vy: float
    lineages: tuple[int, ...]
    measure: Callable[[], Component]
    #: Flat indices of the component's bins in the eval map.
    index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))


class _Frame:
    """One eval map with cached smoothed density, color, and local contrast planes."""

    def __init__(self, em: EvalMap, config: RoiConfig):
        self.map = em
        self.config = config
        self.density = em.density.astype(np.float32)
        self._smoothed: dict[float, np.ndarray] = {}
        self._bg_rgb: dict[float, np.ndarray] = {}
        self._z_maps: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        # Density-weighted color smoothing: single-cell confetti blends to gray, real patches stay.
        sigma = config.color_sigma_bins
        total = np.maximum(self.smoothed(sigma), 1e-6)
        self.rgb = np.stack(
            [_smooth(self.density * em.rgb[..., k], sigma) / total for k in range(3)],
            axis=-1,
        )
        # Precompute a reference local density-contrast z-map for distinctness scoring.
        self._ref_z, _ = self.contrast_z_map(1.2, 16.0)

    def smoothed(self, sigma: float) -> np.ndarray:
        if sigma not in self._smoothed:
            self._smoothed[sigma] = _smooth(self.density, sigma)
        return self._smoothed[sigma]

    def bg_rgb(self, sigma_bg: float) -> np.ndarray:
        if sigma_bg not in self._bg_rgb:
            denom = np.maximum(self.smoothed(sigma_bg), 1e-6)
            self._bg_rgb[sigma_bg] = np.stack(
                [_smooth(self.density * self.map.rgb[..., k], sigma_bg) / denom for k in range(3)],
                axis=-1,
            )
        return self._bg_rgb[sigma_bg]

    def contrast_z_map(self, sigma_fg: float, sigma_bg: float) -> tuple[np.ndarray, np.ndarray]:
        """Local percentile-based background lawn & density contrast z-score map on the torus.

        Estimating the background lawn with a coarse 30th-percentile filter prevents large organisms
        (up to `max_radius`) from pulling up their own background and getting sliced into edge rings.
        """
        key = (sigma_fg, sigma_bg)
        if key not in self._z_maps:
            fg = self.smoothed(sigma_fg)
            h, w = fg.shape
            ch, cw = min(32, h), min(32, w)
            if h % ch == 0 and w % cw == 0:
                bh, bw = h // ch, w // cw
                coarse = fg.reshape(ch, bh, cw, bw).mean(axis=(1, 3))
            else:
                coarse = ndimage.zoom(fg, (ch / h, cw / w), order=1)
            win = max(5, min(17, min(ch, cw) // 2 | 1))
            p30 = ndimage.percentile_filter(coarse, 30, size=win, mode="wrap")
            p70 = ndimage.percentile_filter(coarse, 70, size=win, mode="wrap")
            p30_s = ndimage.gaussian_filter(p30.astype(np.float32), 1.0, mode="wrap")
            iqr_s = ndimage.gaussian_filter(
                np.maximum(p70 - p30, 0.0).astype(np.float32), 1.0, mode="wrap"
            )
            bg_lawn = ndimage.zoom(p30_s, (h / ch, w / cw), order=1)[:h, :w]
            iqr_full = ndimage.zoom(iqr_s, (h / ch, w / cw), order=1)[:h, :w]

            diff = fg - bg_lawn
            global_mad = 1.4826 * float(np.median(np.abs(diff - np.median(diff))))
            poisson_std = np.sqrt(np.maximum(bg_lawn, 0.0)) / (
                2.0 * math.sqrt(math.pi) * max(sigma_fg, 1.0)
            )
            floor = max(global_mad, 0.10 * max(float(self.density.mean()), 0.15), 0.08)
            scale = np.maximum(np.maximum(iqr_full / 1.05, poisson_std + 0.05), floor)
            self._z_maps[key] = ((diff / scale).astype(np.float32), bg_lawn.astype(np.float32))
        return self._z_maps[key]

    def threshold(self, factor: float) -> float:
        return max(self.config.min_density, factor * float(self.density.mean()))

    def components(self, sigma: float, threshold: float) -> list[_Candidate]:
        return self._components_from_mask(self.smoothed(sigma) > threshold)

    def contrast_components(
        self, sigma_fg: float, sigma_bg: float, z_thresh: float, color_weight: float = 0.0
    ) -> list[_Candidate]:
        """Segments clumps standing out from local sparse or dense background lawns."""
        fg = self.smoothed(sigma_fg)
        z, bg_lawn = self.contrast_z_map(sigma_fg, sigma_bg)
        if color_weight > 0.0:
            # Color-contrast boost lifts porous/lacy organisms with distinct color vs lawn.
            bg_c = self.bg_rgb(sigma_bg)
            cdiff = np.linalg.norm(self.rgb - bg_c, axis=-1) / 255.0
            presence = np.clip(fg / max(self.config.min_density, 0.25), 0.0, 1.0)
            score_map = z + color_weight * cdiff * presence
            min_ratio = 1.25
        else:
            score_map = z
            min_ratio = 1.35
        mask = (score_map > z_thresh) & (fg > np.maximum(self.config.min_density, min_ratio * bg_lawn))
        return self._components_from_mask(mask)

    def _components_from_mask(self, mask: np.ndarray) -> list[_Candidate]:
        cfg, em = self.config, self.map
        bin_size = em.grid_size / em.width
        labels, count = label_periodic(mask)
        if count == 0:
            return []
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        radii = np.sqrt(areas / math.pi) * bin_size
        # Generous limits: the track median decides, single snapshots may fall just outside.
        mass = np.bincount(labels.ravel(), weights=self.density.ravel(), minlength=count + 1)
        wanted = (radii >= 0.7 * cfg.min_radius) & (radii <= 1.3 * cfg.max_radius)
        wanted &= mass >= 0.5 * cfg.min_mass
        wanted[0] = False
        order = np.argsort(labels.ravel(), kind="stable")
        ends = np.cumsum(areas)
        return [
            self._candidate(
                labels, i, order[ends[i - 1] : ends[i]], float(radii[i]), float(mass[i]), bin_size
            )
            for i in np.flatnonzero(wanted)
        ]

    def _candidate(
        self,
        labels: np.ndarray,
        label: int,
        index: np.ndarray,
        radius: float,
        mass_val: float,
        bin_size: float,
    ) -> _Candidate:
        em = self.map
        h, w = labels.shape
        ys, xs = np.divmod(index, w)
        density = self.density.ravel()[index]
        # Smoothing can admit a few empty bins, so a tiny floor keeps the weights usable.
        weight = np.maximum(density, 1e-3).astype(np.float64)
        bx, by = circular_centroid(xs + 0.5, ys + 0.5, weight, w, h)
        lineage = em.dominant_lineage.ravel()[index]
        occupied = density > 0
        ids, inverse = np.unique(lineage[occupied], return_inverse=True)
        share = np.bincount(inverse.ravel(), weights=weight[occupied])
        top = np.argsort(share)[::-1][:3]
        vx_arr = em.vx.ravel()[index]
        vy_arr = em.vy.ravel()[index]
        vx = float(np.dot(weight, vx_arr) / weight.sum())
        vy = float(np.dot(weight, vy_arr) / weight.sum())
        lineages = tuple(int(ids[t]) for t in top)

        def measure() -> Component:
            dx = np.asarray(wrap_delta(xs + 0.5 - bx, w), dtype=np.float64)
            dy = np.asarray(wrap_delta(ys + 0.5 - by, h), dtype=np.float64)
            dist = np.hypot(dx, dy)

            mass = float(density.sum())
            extent = float(dist.max() + 0.5)
            interior_mean = mass / max(len(index), 1)
            smooth_rgb_in = self.rgb.reshape(-1, 3)[index]
            raw_rgb_in = em.rgb.reshape(-1, 3)[index]

            void_ratio, void_empty, body_mask, dens_win = self._surround_and_window(
                labels, label, (bx, by), radius / bin_size, extent, interior_mean, bin_size
            )
            # Local density z-score averaged over interior bins.
            contrast_z = float(np.dot(weight, self._ref_z.ravel()[index]) / weight.sum())
            distinctness, lawn = self._distinctness(
                labels, label, index, weight, (bx, by), radius / bin_size, extent, lineages, contrast_z
            )
            # Unless the body stands out by density, the bins of its mask in the color of the
            # lawn around it are lawn. A mask that is mostly lawn is only as distinct by color as
            # its own share, and organs are counted on the body's own bins without the outermost
            # ones: lawn cells in the mask made every one-colored body look like a core with a rim.
            everything = np.ones(len(index), dtype=bool)
            own = everything
            if lawn is not None and distinctness.density_saliency < LAWN_SALIENCY:
                own = np.linalg.norm(to_chroma_space(raw_rgb_in) - lawn, axis=1) >= LAWN_COLOR_RADIUS
                distinctness = with_color_share(distinctness, float(density[own].sum()) / max(mass, 1e-9))
            core = own & _core_bins(index, xs, ys, w, h)
            if core.sum() < 12 or density[core].sum() < 0.5 * density[own].sum():
                core = own if own.sum() >= 12 else everything
            c_regions = count_color_regions(smooth_rgb_in[core], weight[core])
            multi_organ = compute_multi_organ_metrics(
                raw_rgb=raw_rgb_in[core],
                smooth_rgb=smooth_rgb_in[core],
                density=density[core],
                xs=xs[core],
                ys=ys[core],
                bx=bx,
                by=by,
                width=w,
                height=h,
                color_regions=c_regions,
            )
            vel_dyn = compute_component_velocity_dynamics(
                vx=vx_arr,
                vy=vy_arr,
                density=density,
                xs=xs,
                ys=ys,
                bx=bx,
                by=by,
                width=w,
                height=h,
                mean_vx=vx,
                mean_vy=vy,
            )
            morph = compute_morphology_metrics(body_mask, dens_win, dx, dy, weight)
            fp = compute_density_footprint(self.density, bx, by, radius / bin_size)

            return Component(
                tick=em.tick,
                cx=bx * bin_size,
                cy=by * bin_size,
                radius=radius,
                extent=extent * bin_size,
                area=float(len(index)),
                mass=mass,
                vx=vx,
                vy=vy,
                void_margin_ratio=void_ratio,
                void_empty_fraction=void_empty,
                lineage_purity=float(share[top].sum() / share.sum()) if len(ids) else 0.0,
                color_regions=c_regions,
                lineages=lineages,
                distinctness=distinctness,
                multi_organ=multi_organ,
                velocity_dynamics=vel_dyn,
                morphology=morph,
                footprint=fp,
                layout=compute_layout_footprint(raw_rgb_in, density, dx, dy, radius / bin_size),
                cohesion=_cohesion(body_mask, dens_win),
            )

        return _Candidate(
            em.tick,
            bx * bin_size,
            by * bin_size,
            radius,
            float(len(index)),
            mass_val,
            vx,
            vy,
            lineages,
            measure,
            index,
        )

    def _surround_and_window(
        self,
        labels: np.ndarray,
        label: int,
        center: tuple[float, float],
        radius: float,
        extent: float,
        interior: float,
        bin_size: float,
    ):
        """Extracts body mask and surrounding ring `[0.25 R, 1.0 R]` stats on a torus window."""
        h, w = labels.shape
        outer = max(radius, 3.0)
        half = math.ceil(extent + outer) + 1
        cols = np.arange(-min(half, w // 2), min(half, w // 2 - 1) + 1) + int(center[0])
        rows = np.arange(-min(half, h // 2), min(half, h // 2 - 1) + 1) + int(center[1])
        window = np.ix_(rows % h, cols % w)
        raw_mask = labels[window] == label
        body = ndimage.binary_fill_holes(raw_mask)
        outside = ndimage.distance_transform_edt(~body)
        ring = (outside >= max(0.25 * radius, 1.5)) & (outside <= outer)
        dens_win = self.density[window]
        if not ring.any() or interior <= 0.0:
            return 1.0, 0.0, raw_mask, dens_win
        surround = dens_win[ring]
        bin_threshold = self.config.void_texel_density * (bin_size * bin_size)
        empty = float((surround <= bin_threshold).mean())
        return float(surround.mean() / interior), empty, raw_mask, dens_win

    def _distinctness(
        self,
        labels: np.ndarray,
        label: int,
        index: np.ndarray,
        weight: np.ndarray,
        center: tuple[float, float],
        radius: float,
        extent: float,
        lineages: tuple[int, ...],
        contrast_z: float,
    ) -> tuple[DistinctnessMetrics, np.ndarray | None]:
        """Body against a ring of two body radii, both smoothed at the body's own scale.

        Also returns the most common color of that ring (`to_chroma_space`) where there is a lawn
        of one color, and `None` in a void or among patches of many colors.
        """
        h, w = labels.shape
        # A few fixed scales, so the smoothed planes are shared by all bodies of a frame.
        sigma = min((1.5, 2.5, 4.0, 6.0, 9.0, 13.0), key=lambda s: abs(s - 0.5 * radius))
        level = self.smoothed(sigma)
        color = self.bg_rgb(sigma)
        gap, reach = max(0.5 * radius, 2.0), max(2.5 * radius, 6.0)
        half = math.ceil(extent + reach) + 2
        cols = np.arange(-min(half, w // 2), min(half, w // 2 - 1) + 1) + int(center[0])
        rows = np.arange(-min(half, h // 2), min(half, h // 2 - 1) + 1) + int(center[1])
        window = np.ix_(rows % h, cols % w)
        body = ndimage.binary_fill_holes(labels[window] == label)
        outside = ndimage.distance_transform_edt(~body)
        ring = (outside >= gap) & (outside <= reach)
        body_level = float(np.dot(weight, level.ravel()[index]) / weight.sum())
        body_rgb = (weight[:, None] * color.reshape(-1, 3)[index]).sum(axis=0) / weight.sum()
        surround_levels = level[window][ring]
        metrics = compute_environment_distinctness(
            body_level=body_level,
            surround_levels=surround_levels,
            body_rgb=body_rgb,
            surround_rgb=color[window][ring],
            surround_weights=surround_levels,
            interior_top_lineages=lineages,
            surround_lineages=self.map.dominant_lineage[window][ring],
            density_contrast_z=contrast_z,
        )
        lawn = None
        total = float(surround_levels.sum())
        if len(surround_levels) and total > LAWN_PRESENCE * body_level * len(surround_levels):
            chroma = to_chroma_space(color[window][ring])
            # The most common color: start at the per-axis median, keep what is close to it.
            order = np.argsort(chroma, axis=0)
            center = np.empty(3)
            for axis in range(3):
                cumulative = np.cumsum(surround_levels[order[:, axis]])
                center[axis] = chroma[order[np.searchsorted(cumulative, 0.5 * total), axis], axis]
            share = 0.0
            for _ in range(2):
                near = np.linalg.norm(chroma - center, axis=1) < LAWN_COLOR_RADIUS
                share = float(surround_levels[near].sum()) / total
                if share <= 0.0:  # The per-axis medians can fall between two colors.
                    break
                center = np.average(chroma[near], axis=0, weights=surround_levels[near])
            if share >= LAWN_COLOR_SHARE:
                lawn = center
        return metrics, lawn


#: The surround holds a lawn of one color when it has `LAWN_PRESENCE` of the body's density and
#: `LAWN_COLOR_SHARE` of it lies within `LAWN_COLOR_RADIUS` of its most common color
#: (`to_chroma_space`, where hues 25 degrees apart are ~0.4 apart). Bins of a body in that color
#: are lawn too, unless the body stands out by density (`density_saliency >= LAWN_SALIENCY`).
LAWN_PRESENCE = 0.10
LAWN_COLOR_SHARE = 0.40
LAWN_COLOR_RADIUS = 0.35
LAWN_SALIENCY = 0.5


def _core_bins(index: np.ndarray, xs: np.ndarray, ys: np.ndarray, w: int, h: int) -> np.ndarray:
    """Which of a component's bins have all four neighbors inside the component (periodic)."""
    member = np.zeros(h * w, dtype=bool)
    member[index] = True
    core = np.ones(len(index), dtype=bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        core &= member[((ys + dy) % h) * w + (xs + dx) % w]
    return core


def _cohesion(body_mask: np.ndarray, density: np.ndarray) -> float:
    """Share of the body's cells that sit in its largest piece of touching occupied bins.

    A tissue, however lacy, is one piece. A stretch of soup is many small clusters with empty
    bins between them, which the smoothed segmentation mask bridges but the raw map does not.
    """
    occupied = body_mask & (density > 0.0)
    labels, count = ndimage.label(occupied, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return 0.0
    mass = ndimage.sum_labels(density, labels, index=np.arange(1, count + 1))
    return float(mass.max() / max(float(mass.sum()), 1e-9))


def segment(
    em: EvalMap, config: RoiConfig = RoiConfig(), level: tuple[float, float] = (1.0, 0.0)
) -> list[Component]:
    """Components of one map at one `(sigma, factor)` level."""
    frame = _Frame(em, config)
    return [c.measure() for c in frame.components(level[0], frame.threshold(level[1]))]


# ------------------------------------------------------------------------------------------------
# Linking
# ------------------------------------------------------------------------------------------------


@dataclass
class _Track:
    parts: list[_Candidate]
    #: Torus-unwrapped centroids, continuous across the world edges.
    points: list[tuple[float, float]]
    #: Outline match of each part with the one before it (one entry fewer than `parts`).
    ious: list[float] = field(default_factory=list)


def _outline_match(a: _Candidate, b: _Candidate, shape: tuple[int, int], bin_size: float) -> float:
    return aligned_mask_iou(
        a.index, (a.cx / bin_size, a.cy / bin_size), b.index, (b.cx / bin_size, b.cy / bin_size), shape
    )


def _link(
    track: _Track, cand: _Candidate, grid: float, cfg: RoiConfig, shape: tuple[int, int] | None = None
):
    """Matching cost, unwrapped position and outline match of `cand` as the next point, or None."""
    last = track.parts[-1]
    ratio = max(cand.area / last.area, last.area / cand.area)
    if ratio > cfg.max_area_ratio:
        return None
    dt = cand.tick - last.tick
    px, py = track.points[-1]
    moves = [(last.vx * dt, last.vy * dt), (0.0, 0.0)]
    if len(track.points) >= 2:
        qx, qy = track.points[-2]
        step = dt / (last.tick - track.parts[-2].tick)
        moves.insert(0, ((px - qx) * step, (py - qy) * step))
    gate = max(last.radius, cfg.max_missing_distance)
    best = None
    for mx, my in moves:
        dx = float(wrap_delta(cand.cx - px - mx, grid))
        dy = float(wrap_delta(cand.cy - py - my, grid))
        distance = math.hypot(dx, dy) / (gate + 0.25 * math.hypot(mx, my))
        if distance <= 1.0 and (best is None or distance < best[0]):
            best = (distance, (px + mx + dx, py + my + dy))
    if best is None:
        return None
    foreign = not set(cand.lineages) & set(last.lineages)
    if foreign and math.hypot(best[1][0] - px, best[1][1] - py) > gate:
        return None
    iou = 1.0
    if shape is not None and len(last.index) and len(cand.index):
        iou = _outline_match(last, cand, shape, grid / shape[1])
        if iou < cfg.min_link_iou:
            return None
    return best[0] + math.log(ratio) + 0.5 * foreign + (1.0 - iou), best[1], iou


def _build_tracks(
    frames: Sequence[list[_Candidate]],
    grid: float,
    cfg: RoiConfig,
    shape: tuple[int, int] | None = None,
) -> list[_Track]:
    done: list[_Track] = []
    active: list[_Track] = []
    for components in frames:
        fresh = set(range(len(components)))
        survivors: list[_Track] = []
        if active and components:
            links = [[_link(t, c, grid, cfg, shape) for c in components] for t in active]
            impossible = 1e6
            cost = np.array([[link[0] if link else impossible for link in row] for row in links])
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                if (link := links[i][j]) is None:
                    continue
                active[i].parts.append(components[j])
                active[i].points.append(link[1])
                active[i].ious.append(link[2])
                survivors.append(active[i])
                fresh.discard(int(j))
        kept = {id(t) for t in survivors}
        done += [t for t in active if id(t) not in kept]
        active = survivors + [
            _Track([components[j]], [(components[j].cx, components[j].cy)]) for j in sorted(fresh)
        ]
    return done + active


def _stable_tail(track: _Track, cfg: RoiConfig) -> tuple[_Track, float] | None:
    """Longest run up to the newest point with bounded area variation, so growth phases drop off."""
    for start in range(len(track.parts) - cfg.min_persistence + 1):
        areas = np.array([p.area for p in track.parts[start:]])
        cv = float(areas.std() / areas.mean())
        if cv <= cfg.max_area_cv:
            return _Track(track.parts[start:], track.points[start:], track.ious[start:]), cv
    return None


def _local_headings(
    ticks: np.ndarray, pts: np.ndarray, overall: float, scale: float
) -> list[float]:
    """Direction of travel at every point; falls back to `overall` where it barely moves."""
    out = []
    for i in range(len(ticks)):
        dx, dy = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        out.append(math.atan2(dy, dx) if math.hypot(dx, dy) > scale else overall)
    return out


def _to_roi(
    track: _Track,
    area_cv: float,
    grid: float,
    bin_size: float,
    cfg: RoiConfig,
    *,
    total_snapshots: int,
    fission_events: Sequence[FissionEvent] = (),
):
    parts = [candidate.measure() for candidate in track.parts]

    def median(name: str) -> float:
        return float(np.median([getattr(p, name) for p in parts]))

    radius, purity, void = median("radius"), median("lineage_purity"), median("void_margin_ratio")
    void_empty = median("void_empty_fraction")
    colors = int(median("color_regions"))
    extent = min(max(p.extent for p in parts), 1.25 * median("extent"))

    med_distinct = DistinctnessMetrics(
        score=float(np.median([p.distinctness.score for p in parts])),
        density_contrast_z=float(np.median([p.distinctness.density_contrast_z for p in parts])),
        density_saliency=float(np.median([p.distinctness.density_saliency for p in parts])),
        color_contrast_vs_surround=float(
            np.median([p.distinctness.color_contrast_vs_surround for p in parts])
        ),
        lineage_contrast_vs_surround=float(
            np.median([p.distinctness.lineage_contrast_vs_surround for p in parts])
        ),
    )

    # Outline match between consecutive snapshots, weighted down where the colors changed too:
    # a body is the same thing from one snapshot to the next.
    layouts = [layout_similarity(a.layout, b.layout) for a, b in zip(parts, parts[1:], strict=False)]
    matches = [math.sqrt(iou * layout) for iou, layout in zip(track.ious, layouts, strict=False)]
    consistency = float(np.median(matches)) if matches else 1.0
    shape_iou = float(np.median(track.ious)) if track.ious else 1.0
    layout_sim = float(np.median(layouts)) if layouts else 1.0
    cohesion = median("cohesion")

    if (
        not cfg.min_radius <= radius <= cfg.max_radius
        or median("mass") < cfg.min_mass
        or purity < cfg.min_lineage_purity
        or colors < cfg.min_color_regions
        or radius / median("extent") < cfg.min_compactness
        or extent > cfg.max_extent_fraction * grid
        or consistency < cfg.min_body_consistency
    ):
        return None

    if cfg.lawn_aware:
        # Inside a lawn or in the void alike: the body must stand out at its own scale.
        if med_distinct.score < cfg.min_distinctness:
            return None
    elif void > cfg.max_void_margin_ratio or void_empty < cfg.min_void_empty_fraction:
        return None

    ticks = np.array([p.tick for p in parts], dtype=np.float64)
    pts = np.array(track.points)
    vx, vy = np.polyfit(ticks - ticks.mean(), pts, 1)[0]
    displacement = float(np.hypot(*(pts[-1] - pts[0])))
    step_dists = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) if len(pts) >= 2 else np.zeros(0)
    path_length = float(step_dists.sum())
    heading = math.atan2(vy, vx)

    # Aggregate biological richness metrics across the track (median resists single-frame glitches).
    # A body that shows one color in most snapshots has no organs, whatever gradient is left.
    med_organ = MultiOrganMetrics(
        score=float(np.median([p.multi_organ.score for p in parts])) if colors >= 2 else 0.0,
        radial_contrast=float(np.median([p.multi_organ.radial_contrast for p in parts])),
        sector_contrast=float(np.median([p.multi_organ.sector_contrast for p in parts])),
        color_coherence=float(np.median([p.multi_organ.color_coherence for p in parts])),
        scale_retention=float(np.median([p.multi_organ.scale_retention for p in parts])),
        color_regions=colors,
    )
    med_vel_coh = float(np.median([p.velocity_dynamics.velocity_coherence for p in parts]))
    med_curl = float(np.median([p.velocity_dynamics.internal_curl for p in parts]))
    med_flow = float(np.median([p.velocity_dynamics.internal_flow_coherence for p in parts]))
    med_morph = float(np.median([p.morphology.score for p in parts]))

    breakdown = compute_lifeform_breakdown(
        persistence=len(parts),
        total_snapshots=total_snapshots,
        area_cv=area_cv,
        masses=[p.mass for p in parts],
        eccentricities=[p.morphology.eccentricity for p in parts],
        footprints=[p.footprint for p in parts],
        lineage_sets=[set(p.lineages) for p in parts],
        distinctness=med_distinct,
        multi_organ=med_organ,
        velocity_coherence=med_vel_coh,
        internal_curl=med_curl,
        internal_flow_coherence=med_flow,
        morphology_score=med_morph,
        displacement=displacement,
        path_length=path_length,
        radius=radius,
        body_consistency=consistency,
        shape_iou=shape_iou,
        layout_sim=layout_sim,
        cohesion=cohesion,
        body_mass=parts[-1].mass,
        fission_events=fission_events,
        target_persistence=cfg.target_persistence,
    )

    # Classic compatibility `score` (also reflects lawn-aware distinctness when not in pure void).
    persistence_lin = min((len(parts) - cfg.min_persistence + 1) / 4.0, 1.0)
    locomotion = math.tanh(displacement / radius)
    void_isolation = max(0.0, 1.0 - void) * math.sqrt(max(0.0, void_empty))
    env_factor = max(void_isolation, med_distinct.score) if cfg.lawn_aware else void_isolation
    compat_score = (
        purity
        * env_factor
        * (min(max(colors, 1), 4) / 4.0) ** 0.5
        * (0.6 + 0.4 * persistence_lin)
        * (0.5 + 0.5 * locomotion)
    )
    # Use lifeform_score as the primary ranking score when in lawn-aware mode (with compat tiebreak).
    last = parts[-1]
    return TrackedROI(
        trajectory=[(p.tick, p.cx, p.cy) for p in parts],
        cx=last.cx,
        cy=last.cy,
        track_vx=float(vx),
        track_vy=float(vy),
        heading_rad=heading,
        radius=radius,
        extent=extent,
        mass=last.mass,
        area_cv=area_cv,
        void_margin_ratio=void,
        lineage_purity=purity,
        color_regions=colors,
        persistence=len(parts),
        displacement=displacement,
        zoom=grid / (2.0 * extent * FRAME_MARGIN * OVERSCAN),
        score=compat_score,
        dominant_lineage=last.lineages[0] if last.lineages else 0,
        headings=_local_headings(ticks, pts, heading, 2.0 * bin_size),
        void_empty_fraction=void_empty,
        lifeform_score=breakdown.lifeform_score,
        lifeform_breakdown=breakdown,
        fission_events=list(fission_events),
        masks=[candidate.index for candidate in track.parts],
    )


def track_rois(
    eval_maps: Sequence[EvalMap], config: RoiConfig = RoiConfig(), top_k: int = 4
) -> list[TrackedROI]:
    """Persistent coherent organisms of a run, ranked by Behavior-First `lifeform_score`.

    Runs both global density levels AND lawn-aware local contrast levels (when `lawn_aware=True`),
    detects fission/budding events on each level's track graph, and deduplicates across levels.
    """
    maps = sorted({m.tick: m for m in eval_maps}.values(), key=lambda m: m.tick)
    if len(maps) < config.min_persistence:
        return []
    grid, bin_size = float(maps[0].grid_size), maps[0].grid_size / maps[0].width
    frames = [_Frame(m, config) for m in maps]
    last_tick = maps[-1].tick
    total_snapshots = len(maps)
    shape = (maps[0].height, maps[0].width)

    # Collect per-level component sequences: global thresholds + lawn-aware local contrast levels.
    level_parts: list[list[list[_Candidate]]] = []
    seen: set[tuple[float, ...]] = set()
    for sigma, factor in config.levels:
        thresholds = [f.threshold(factor) for f in frames]
        if (key := (sigma, *thresholds)) in seen:
            continue
        seen.add(key)
        level_parts.append([f.components(sigma, t) for f, t in zip(frames, thresholds, strict=True)])

    if config.lawn_aware:
        for sigma_fg, sigma_bg, z_thresh, color_w in config.contrast_levels:
            level_parts.append(
                [f.contrast_components(sigma_fg, sigma_bg, z_thresh, color_w) for f in frames]
            )

    rois: list[TrackedROI] = []
    for parts_seq in level_parts:
        tracks = _build_tracks(parts_seq, grid, config, shape)
        _, fission_by_track = detect_fission_events(
            tracks, grid, last_tick=last_tick, shape=shape, is_body=_is_body
        )
        for idx, track in enumerate(tracks):
            if config.require_current and track.parts[-1].tick != last_tick:
                continue
            if (stable := _stable_tail(track, config)) is None:
                continue
            track_fissions = fission_by_track.get(idx, [])
            if roi := _to_roi(
                *stable,
                grid,
                bin_size,
                config,
                total_snapshots=total_snapshots,
                fission_events=track_fissions,
            ):
                rois.append(roi)

    rois = [roi for roi in rois if not _is_composite(roi, rois)]
    rois.sort(key=lambda r: (r.lifeform_score, r.score), reverse=True)
    best: list[TrackedROI] = []
    for roi in rois:
        if not any(_same_body(roi, kept, grid) for kept in best):
            best.append(roi)
        if len(best) == top_k:
            break
    return best


def _is_body(candidate: _Candidate, standing_out: bool) -> bool:
    """One cohesive piece and, if asked, one that stands out by density from what is around it."""
    part = candidate.measure()
    return part.cohesion >= 0.75 and (
        not standing_out or part.distinctness.density_saliency >= 0.5
    )


def _is_composite(roi: TrackedROI, others: Sequence[TrackedROI]) -> bool:
    """True if a coarser level merged two or more separate bodies into this one.

    Two neighbors of different color would otherwise score as one body with two "organs".
    Bodies count as separate when each stands out by density from what surrounds it, which
    includes the gap between them; organs embedded in one tissue do not.
    """
    if not roi.masks or len(roi.masks[-1]) == 0:
        return False
    whole = roi.masks[-1]
    inner: list[np.ndarray] = []
    for other in others:
        if other is roi or not other.masks or other.trajectory[-1][0] != roi.trajectory[-1][0]:
            continue
        part = other.masks[-1]
        if not 0.08 * len(whole) <= len(part) <= 0.7 * len(whole):
            continue
        if other.lifeform_breakdown.density_saliency < 0.5:
            continue
        if len(np.intersect1d(part, whole, assume_unique=True)) < 0.8 * len(part):
            continue
        # Count bodies, not the same body seen at two levels.
        if all(len(np.intersect1d(part, seen, assume_unique=True)) < 0.3 * len(part) for seen in inner):
            inner.append(part)
    return len(inner) >= 2


def _same_body(a: TrackedROI, b: TrackedROI, grid: float) -> bool:
    """Two tracks from different segmentation levels that cover the same body right now."""
    if a.trajectory[-1][0] != b.trajectory[-1][0]:
        return False
    if a.masks and b.masks and len(a.masks[-1]) and len(b.masks[-1]):
        shared = len(np.intersect1d(a.masks[-1], b.masks[-1], assume_unique=True))
        return shared > 0.4 * min(len(a.masks[-1]), len(b.masks[-1]))
    distance = math.hypot(wrap_delta(a.cx - b.cx, grid), wrap_delta(a.cy - b.cy, grid))
    return distance < 0.6 * max(a.radius, b.radius)
