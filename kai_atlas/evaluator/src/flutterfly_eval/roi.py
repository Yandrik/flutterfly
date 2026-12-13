"""Ground-truth organism tracking on 256x256 eval maps (spec.md section 7.2).

Every snapshot is smoothed, thresholded at a few density levels and split into connected
components on the torus. Components are linked across snapshots into tracks, and only tracks that
persist with a stable size, clonal lineages, an empty surrounding and internal color structure
are reported. Positions, radii and speeds are in world texels, with +x right and +y down.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .flm import EvalMap

#: Crops are rendered this much wider than the organism needs, so that rotating the square about
#: its center and cutting out the middle never reaches a corner (sqrt(2) = 1.414 is the minimum).
OVERSCAN = 1.45
#: Empty border kept around the organism's farthest bin.
FRAME_MARGIN = 1.12


@dataclass(frozen=True)
class RoiConfig:
    # Coherence gate. Per-snapshot measurements are judged by their median over the track.
    min_persistence: int = 3
    min_lineage_purity: float = 0.45
    max_void_margin_ratio: float = 0.20
    #: Minimum share of bins in the outer ring [0.25 R, 1.0 R] that must be genuinely sparse void
    #: (`density / bin_area <= void_texel_density`). Normalizing by bin area keeps the gate
    #: invariant across 512² (4 texels/bin) and 1024² (16 texels/bin) worlds.
    min_void_empty_fraction: float = 0.50
    void_texel_density: float = 0.07
    #: Allow 1-color organisms as Stage-1 stepping stones (graded down relative to 2-4 organ colors).
    min_color_regions: int = 1
    min_radius: float = 4.0
    max_radius: float = 120.0
    max_area_cv: float = 0.45
    #: Live cells in the organism. Random density fluctuations of a thin cell soup form compact,
    #: void-surrounded components too, but only of a few dozen cells.
    min_mass: float = 100.0
    #: Equivalent radius / farthest bin distance: 1 for a disc, ~0.1 for a thin filament.
    min_compactness: float = 0.4
    #: Farthest bin distance as a fraction of the world; allows large multi-wing developmental bodies.
    max_extent_fraction: float = 0.38
    #: Only report tracks that are still alive in the newest snapshot.
    require_current: bool = True

    #: Segmentation levels `(smoothing sigma in bins, factor)`. The threshold is `factor * mean
    #: density`, never below `min_density` cells per bin. Light smoothing resolves small organisms,
    #: heavy smoothing cuts large ones free from the wisps that connect them to their neighbors.
    levels: tuple[tuple[float, float], ...] = (
        (1.0, 0.35),
        (1.0, 0.75),
        (1.0, 1.25),
        (3.0, 0.9),
        (3.0, 1.4),
    )
    min_density: float = 0.30
    color_sigma_bins: float = 1.4

    # Linking.
    max_area_ratio: float = 2.5
    max_missing_distance: float = 8.0
    #: Maximum normalized RGB distance between linked components before treating them as foreign
    #: (essential when every cell shares `lineage_id == 1` in shared-DNA worlds).
    max_link_color_dist: float = 0.40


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
    #: Up to two heaviest lineages, heaviest first.
    lineages: tuple[int, ...]
    #: Density-weighted mean RGB normalized to [0, 1] for shared-DNA identity linking.
    mean_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)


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
            "trajectory": [[t, round(x, 3), round(y, 3)] for t, x, y in self.trajectory],
        }


def wrap_delta(d: float | np.ndarray, period: float) -> float | np.ndarray:
    """Shortest signed displacement on a circle of length `period`."""
    return (d + 0.5 * period) % period - 0.5 * period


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
    # Hue direction without branches: the projection of RGB onto the plane normal to gray.
    alpha = c[:, 0] - 0.5 * (c[:, 1] + c[:, 2])
    beta = (math.sqrt(3.0) / 2.0) * (c[:, 1] - c[:, 2])
    norm = np.hypot(alpha, beta)
    scale = np.divide(saturation, norm, out=np.zeros_like(norm), where=norm > 1e-6)
    # Hue and saturation of near-black bins are noise.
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
    """Only the features needed for linking. Measure isolation and colors on stable tracks."""

    tick: int
    cx: float
    cy: float
    radius: float
    area: float
    vx: float
    vy: float
    lineages: tuple[int, ...]
    measure: Callable[[], Component]
    mean_rgb: tuple[float, float, float]


class _Frame:
    """One eval map with the smoothed planes shared by all threshold levels."""

    def __init__(self, em: EvalMap, config: RoiConfig):
        self.map = em
        self.config = config
        self.density = em.density.astype(np.float32)
        self._smoothed: dict[float, np.ndarray] = {}
        # Density-weighted color smoothing: single-cell confetti blends to gray, real patches stay.
        sigma = config.color_sigma_bins
        total = np.maximum(self.smoothed(sigma), 1e-6)
        self.rgb = np.stack(
            [_smooth(self.density * em.rgb[..., k], sigma) / total for k in range(3)],
            axis=-1,
        )

    def smoothed(self, sigma: float) -> np.ndarray:
        if sigma not in self._smoothed:
            self._smoothed[sigma] = _smooth(self.density, sigma)
        return self._smoothed[sigma]

    def threshold(self, factor: float) -> float:
        return max(self.config.min_density, factor * float(self.density.mean()))

    def components(self, sigma: float, threshold: float) -> list[_Candidate]:
        cfg, em = self.config, self.map
        bin_size = em.grid_size / em.width
        labels, count = label_periodic(self.smoothed(sigma) > threshold)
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
            self._candidate(labels, i, order[ends[i - 1] : ends[i]], float(radii[i]), bin_size)
            for i in np.flatnonzero(wanted)
        ]

    def _candidate(
        self, labels: np.ndarray, label: int, index: np.ndarray, radius: float, bin_size: float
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
        top = np.argsort(share)[::-1][:2]
        comp_rgb = self.rgb.reshape(-1, 3)[index]
        mean_rgb_arr = np.average(comp_rgb, axis=0, weights=weight) / 255.0
        mean_rgb = (float(mean_rgb_arr[0]), float(mean_rgb_arr[1]), float(mean_rgb_arr[2]))
        vx = float(np.dot(weight, em.vx.ravel()[index]) / weight.sum())
        vy = float(np.dot(weight, em.vy.ravel()[index]) / weight.sum())
        lineages = tuple(int(ids[t]) for t in top)

        def measure() -> Component:
            dist = np.hypot(wrap_delta(xs + 0.5 - bx, w), wrap_delta(ys + 0.5 - by, h))

            mass = float(density.sum())
            extent = float(dist.max() + 0.5)

            void_ratio, void_empty = self._void_margin(
                labels, label, (bx, by), radius / bin_size, extent, mass / len(index), bin_size
            )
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
                color_regions=count_color_regions(comp_rgb, weight),
                lineages=lineages,
                mean_rgb=mean_rgb,
            )

        return _Candidate(
            em.tick, bx * bin_size, by * bin_size, radius, float(len(index)), vx, vy,
            lineages, measure, mean_rgb,
        )

    def _void_margin(
        self,
        labels: np.ndarray,
        label: int,
        center: tuple[float, float],
        radius: float,
        extent: float,
        interior: float,
        bin_size: float,
    ) -> tuple[float, float]:
        """Relative density and sparse-void bin share 0.25 R to 1.0 R outside the outline.

        For a disc this is exactly the ring [1.25 R, 2 R] around the center. Measuring from the
        outline instead keeps the wings of a non-circular organism out of its own ring.
        """
        h, w = labels.shape
        outer = max(radius, 3.0)
        # Torus-wrapped window around the organism, at most the whole world.
        half = math.ceil(extent + outer) + 1
        cols = np.arange(-min(half, w // 2), min(half, w // 2 - 1) + 1) + int(center[0])
        rows = np.arange(-min(half, h // 2), min(half, h // 2 - 1) + 1) + int(center[1])
        window = np.ix_(rows % h, cols % w)
        # Fill enclosed holes so a hollow organism's inside does not count as surroundings.
        body = ndimage.binary_fill_holes(labels[window] == label)
        outside = ndimage.distance_transform_edt(~body)
        ring = (outside >= max(0.25 * radius, 1.5)) & (outside <= outer)
        if not ring.any() or interior <= 0.0:
            return 1.0, 0.0
        surround = self.density[window][ring]
        bin_threshold = self.config.void_texel_density * (bin_size * bin_size)
        empty = float((surround <= bin_threshold).mean())
        return float(surround.mean() / interior), empty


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


def _link(track: _Track, cand: _Candidate, grid: float, cfg: RoiConfig):
    """Matching cost and unwrapped position of `cand` as the next point, or None if impossible."""
    last = track.parts[-1]
    ratio = max(cand.area / last.area, last.area / cand.area)
    if ratio > cfg.max_area_ratio:
        return None
    dt = cand.tick - last.tick
    px, py = track.points[-1]
    # An organism need not move with its cells (tissue can circulate inside a standing pattern),
    # so it may follow its cells, its own past motion, or stay put.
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
        # Long predicted jumps are less certain.
        distance = math.hypot(dx, dy) / (gate + 0.25 * math.hypot(mx, my))
        if distance <= 1.0 and (best is None or distance < best[0]):
            best = (distance, (px + mx + dx, py + my + dy))
    if best is None:
        return None
    color_dist = math.sqrt(
        sum((a - b) * (a - b) for a, b in zip(cand.mean_rgb, last.mean_rgb, strict=True))
    )
    shared_lineage = cand.lineages == (1,) and last.lineages == (1,)
    lineage_foreign = not (set(cand.lineages) & set(last.lineages))
    color_foreign = color_dist > cfg.max_link_color_dist
    foreign = color_foreign if shared_lineage else (lineage_foreign or color_foreign)
    # In a crowded world any blob lies near some prediction: a jump clear of the old position only
    # counts as motion if the same clone / color signature arrives.
    if foreign and math.hypot(best[1][0] - px, best[1][1] - py) > gate:
        return None
    return best[0] + math.log(ratio) + 0.35 * color_dist + 0.5 * foreign, best[1]


def _build_tracks(frames: Sequence[list[_Candidate]], grid: float, cfg: RoiConfig) -> list[_Track]:
    done: list[_Track] = []
    active: list[_Track] = []
    for components in frames:
        fresh = set(range(len(components)))
        survivors: list[_Track] = []
        if active and components:
            links = [[_link(t, c, grid, cfg) for c in components] for t in active]
            impossible = 1e6
            cost = np.array([[link[0] if link else impossible for link in row] for row in links])
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                if (link := links[i][j]) is None:
                    continue
                active[i].parts.append(components[j])
                active[i].points.append(link[1])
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
            return _Track(track.parts[start:], track.points[start:]), cv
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


def _to_roi(track: _Track, area_cv: float, grid: float, bin_size: float, cfg: RoiConfig):
    parts = [candidate.measure() for candidate in track.parts]

    def median(name: str) -> float:
        return float(np.median([getattr(p, name) for p in parts]))

    radius, purity, void = median("radius"), median("lineage_purity"), median("void_margin_ratio")
    void_empty = median("void_empty_fraction")
    colors = int(median("color_regions"))
    # The largest extent keeps wingtips in frame, unless one snapshot caught a stray filament.
    extent = min(max(p.extent for p in parts), 1.25 * median("extent"))
    if (
        not cfg.min_radius <= radius <= cfg.max_radius
        or median("mass") < cfg.min_mass
        or purity < cfg.min_lineage_purity
        or void > cfg.max_void_margin_ratio
        or void_empty < cfg.min_void_empty_fraction
        or colors < cfg.min_color_regions
        or radius / median("extent") < cfg.min_compactness
        or extent > cfg.max_extent_fraction * grid
    ):
        return None

    ticks = np.array([p.tick for p in parts], dtype=np.float64)
    pts = np.array(track.points)
    # Least squares over the full track: one noisy centroid hardly moves the velocity.
    vx, vy = np.polyfit(ticks - ticks.mean(), pts, 1)[0]
    displacement = float(np.hypot(*(pts[-1] - pts[0])))
    heading = math.atan2(vy, vx)

    persistence = min((len(parts) - cfg.min_persistence + 1) / 4.0, 1.0)
    locomotion = math.tanh(displacement / radius)
    # Soft sqrt on void_empty avoids double-crushing organisms that also get crop-isolation gated.
    isolation = max(0.0, 1.0 - void) * math.sqrt(max(0.0, void_empty))
    # Graded color differentiation: monochrome organisms survive as Stage-1 stepping stones (0.40x)
    # while multi-organ creatures (2-4+ distinct colors) dominate Stage-1 ranking.
    color_factor = {0: 0.0, 1: 0.40, 2: 0.75, 3: 0.90}.get(colors, 1.0)
    score = (
        purity
        * isolation
        * color_factor
        * (0.6 + 0.4 * persistence)
        * (0.5 + 0.5 * locomotion)
    )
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
        score=score,
        dominant_lineage=last.lineages[0],
        headings=_local_headings(ticks, pts, heading, 2.0 * bin_size),
        void_empty_fraction=void_empty,
    )


def track_rois(
    eval_maps: Sequence[EvalMap], config: RoiConfig = RoiConfig(), top_k: int = 4
) -> list[TrackedROI]:
    """Persistent coherent organisms of a run, best first.

    Evolving worlds have no single right threshold (a colony may sit in a thin soup or in a void),
    so every density level is tracked on its own and duplicates keep the best-scoring level.
    """
    maps = sorted({m.tick: m for m in eval_maps}.values(), key=lambda m: m.tick)
    if len(maps) < config.min_persistence:
        return []
    grid, bin_size = float(maps[0].grid_size), maps[0].grid_size / maps[0].width
    frames = [_Frame(m, config) for m in maps]

    rois: list[TrackedROI] = []
    seen: set[tuple[float, ...]] = set()
    for sigma, factor in config.levels:
        thresholds = [f.threshold(factor) for f in frames]
        if (key := (sigma, *thresholds)) in seen:
            continue
        seen.add(key)
        parts = [f.components(sigma, t) for f, t in zip(frames, thresholds, strict=True)]
        for track in _build_tracks(parts, grid, config):
            if config.require_current and track.parts[-1].tick != maps[-1].tick:
                continue
            if (stable := _stable_tail(track, config)) is None:
                continue
            if roi := _to_roi(*stable, grid, bin_size, config):
                rois.append(roi)

    rois.sort(key=lambda r: r.score, reverse=True)
    best: list[TrackedROI] = []
    for roi in rois:
        duplicate = any(
            math.hypot(wrap_delta(roi.cx - b.cx, grid), wrap_delta(roi.cy - b.cy, grid))
            < 0.6 * max(roi.radius, b.radius)
            for b in best
            if roi.trajectory[-1][0] == b.trajectory[-1][0]
        )
        if not duplicate:
            best.append(roi)
        if len(best) == top_k:
            break
    return best
