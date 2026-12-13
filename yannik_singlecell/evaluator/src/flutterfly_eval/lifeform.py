"""Behavior-First Lifeform Finder: biological richness, multi-organ coherence, fission & dynamics.

Evaluates tracked clumps across 6-10 snapshots on five biological axes so real primitive
multicellular organisms (including porous, winged, filamentous, and lawn-embedded organisms)
rank far above transient collisions, uniform 1-color blobs, unstructured rainbow confetti,
and featureless wallpaper.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage


def wrap_delta(d: float | np.ndarray, period: float) -> float | np.ndarray:
    """Shortest signed displacement on a circle of length `period`."""
    return (d + 0.5 * period) % period - 0.5 * period


# ------------------------------------------------------------------------------------------------
# Perceptual color space & multi-organ spatial differentiation
# ------------------------------------------------------------------------------------------------


def to_chroma_space(rgb: np.ndarray) -> np.ndarray:
    """Maps RGB in [0, 255] to `(a_chroma, b_chroma, 0.40 * value)`.

    Distinct hues are separated by ~1.0-1.7 while brightness shading of a single hue stays small,
    and near-black pixels collapse near the origin so dark noise never fakes color organs.
    """
    if len(rgb) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    value = c.max(axis=1)
    chroma = value - c.min(axis=1)
    saturation = np.divide(chroma, value, out=np.zeros_like(value), where=value > 1e-6)
    alpha = c[:, 0] - 0.5 * (c[:, 1] + c[:, 2])
    beta = (math.sqrt(3.0) / 2.0) * (c[:, 1] - c[:, 2])
    norm = np.hypot(alpha, beta)
    scale = np.divide(saturation, norm, out=np.zeros_like(norm), where=norm > 1e-6)
    scale = scale * np.clip(value / 0.15, 0.0, 1.0)
    return np.stack([alpha * scale, beta * scale, 0.40 * value], axis=1)


@dataclass(frozen=True)
class MultiOrganMetrics:
    """Spatially organized internal color/state differentiation."""

    score: float = 0.0
    radial_contrast: float = 0.0
    sector_contrast: float = 0.0
    color_coherence: float = 0.0
    scale_retention: float = 0.0
    color_regions: int = 0


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    order = np.argsort(values)
    v = values[order]
    cdf = np.cumsum(weights[order])
    total = float(cdf[-1])
    if total <= 0.0:
        return np.zeros(len(qs), dtype=np.float64)
    cdf /= total
    return np.interp(qs, cdf, v)


def _between_group_rms(
    points: np.ndarray, weights: np.ndarray, group_ids: np.ndarray, n_groups: int, overall: np.ndarray
) -> float:
    total_w = float(weights.sum())
    if total_w <= 1e-9:
        return 0.0
    var_between = 0.0
    for g in range(n_groups):
        sel = group_ids == g
        wg = float(weights[sel].sum())
        if wg <= 1e-9:
            continue
        mu_g = (weights[sel, None] * points[sel]).sum(axis=0) / wg
        diff = mu_g - overall
        var_between += (wg / total_w) * float(np.dot(diff, diff))
    return math.sqrt(max(var_between, 0.0))


def compute_multi_organ_metrics(
    raw_rgb: np.ndarray,
    smooth_rgb: np.ndarray,
    density: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    bx: float,
    by: float,
    width: int,
    height: int,
    color_regions: int,
) -> MultiOrganMetrics:
    """Measures spatially coherent multi-organ differentiation inside a clump.

    Explicitly separates three regimes:
    - Uniform 1-color blob -> near 0.0 (no radial/sector color variance).
    - Unstructured rainbow confetti -> near 0.0 (zero spatial autocorrelation & zero macro contrast).
    - Layered core/rim or anterior-posterior/lobed multi-organ body -> high (0.65-1.0).
    """
    occ = density > 0.0
    if int(occ.sum()) < 4:
        return MultiOrganMetrics(color_regions=color_regions)

    wt = density[occ].astype(np.float64)
    wt_sum = float(wt.sum())
    if wt_sum <= 1e-9:
        return MultiOrganMetrics(color_regions=color_regions)

    p_raw = to_chroma_space(raw_rgb[occ])
    p_smooth = to_chroma_space(smooth_rgb[occ])

    mu_raw = (wt[:, None] * p_raw).sum(axis=0) / wt_sum
    var_raw = float((wt * np.sum((p_raw - mu_raw) ** 2, axis=1)).sum() / wt_sum)
    if var_raw < 1e-4:
        return MultiOrganMetrics(score=0.0, color_regions=color_regions)

    mu_sm = (wt[:, None] * p_smooth).sum(axis=0) / wt_sum
    var_sm = float((wt * np.sum((p_smooth - mu_sm) ** 2, axis=1)).sum() / wt_sum)
    retention = float(np.clip(var_sm / max(var_raw, 1e-6), 0.0, 1.0))

    dx = np.asarray(wrap_delta(xs[occ] + 0.5 - bx, float(width)), dtype=np.float64)
    dy = np.asarray(wrap_delta(ys[occ] + 0.5 - by, float(height)), dtype=np.float64)
    r = np.hypot(dx, dy)

    # 1. Radial shells: 3 equal-weight rings (core, mantle, rim) AND 2-ring (core vs rim).
    r33, r66 = _weighted_quantiles(r, wt, (1.0 / 3.0, 2.0 / 3.0))
    shells3 = np.where(r < r33, 0, np.where(r < r66, 1, 2))
    r50 = float(_weighted_quantiles(r, wt, (0.5,))[0])
    shells2 = (r >= r50).astype(np.int64)
    radial_contrast = max(
        _between_group_rms(p_raw, wt, shells3, 3, mu_raw),
        _between_group_rms(p_raw, wt, shells2, 2, mu_raw),
    )

    # 2. Angular sectors aligned to principal inertia axis (rotation-invariant).
    cov_xx = float((wt * dx * dx).sum() / wt_sum)
    cov_yy = float((wt * dy * dy).sum() / wt_sum)
    cov_xy = float((wt * dx * dy).sum() / wt_sum)
    theta0 = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
    ang = (np.arctan2(dy, dx) - theta0) % math.tau
    quads = np.minimum((ang / (math.pi / 2.0)).astype(np.int64), 3)
    # Also test rotated 45 deg quadrants and 2 halves (anterior/posterior, left/right)
    # so a 2-organ boundary never gets split down the middle of one quadrant.
    quads45 = np.minimum((((ang + math.pi / 4.0) % math.tau) / (math.pi / 2.0)).astype(np.int64), 3)
    halves_a = (ang >= math.pi).astype(np.int64)
    halves_b = (((ang + math.pi / 2.0) % math.tau) >= math.pi).astype(np.int64)
    sector_contrast = max(
        _between_group_rms(p_raw, wt, quads, 4, mu_raw),
        _between_group_rms(p_raw, wt, quads45, 4, mu_raw),
        _between_group_rms(p_raw, wt, halves_a, 2, mu_raw),
        _between_group_rms(p_raw, wt, halves_b, 2, mu_raw),
    )

    # 3. Meso-scale spatial color autocorrelation (adjacent occupied bin pairs on torus).
    ox = xs[occ].astype(np.int64)
    oy = ys[occ].astype(np.int64)
    # Map occupied bins onto a tight local grid around centroid to find 4-connected neighbors fast.
    rx_i = np.rint(dx).astype(np.int64)
    ry_i = np.rint(dy).astype(np.int64)
    min_x, max_x = int(rx_i.min()), int(rx_i.max())
    min_y, max_y = int(ry_i.min()), int(ry_i.max())
    gw = max_x - min_x + 1
    gh = max_y - min_y + 1
    color_coherence = retention
    if gw <= width and gh <= height and gw * gh <= 65536:
        idx_grid = np.full((gh, gw), -1, dtype=np.int32)
        idx_grid[ry_i - min_y, rx_i - min_x] = np.arange(len(ox), dtype=np.int32)
        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        if gw > 1:
            left, right = idx_grid[:, :-1], idx_grid[:, 1:]
            valid = (left >= 0) & (right >= 0)
            if valid.any():
                a_list.append(left[valid])
                b_list.append(right[valid])
        if gh > 1:
            up, down = idx_grid[:-1, :], idx_grid[1:, :]
            valid = (up >= 0) & (down >= 0)
            if valid.any():
                a_list.append(up[valid])
                b_list.append(down[valid])
        if a_list:
            ia = np.concatenate(a_list)
            ib = np.concatenate(b_list)
            if len(ia) >= 4:
                pair_var = 0.5 * float(np.mean(np.sum((p_raw[ia] - p_raw[ib]) ** 2, axis=1)))
                color_coherence = float(np.clip(1.0 - pair_var / max(var_raw, 1e-6), 0.0, 1.0))

    # 4. Combine macro differentiation, spatial organization, and region count.
    macro_raw = max(radial_contrast, sector_contrast) + 0.30 * min(radial_contrast, sector_contrast)
    macro_score = math.tanh(macro_raw / 0.42)
    org_coherence = 0.55 * color_coherence + 0.45 * math.sqrt(retention)
    if color_regions <= 1:
        region_factor = 0.08 if macro_raw > 0.25 and org_coherence > 0.5 else 0.0
    elif color_regions == 2:
        region_factor = 0.82
    elif color_regions == 3:
        region_factor = 0.94
    else:
        region_factor = 1.0

    score = float(
        np.clip(
            macro_score * (0.12 + 0.88 * org_coherence) * (0.18 + 0.82 * region_factor),
            0.0,
            1.0,
        )
    )
    # Explicit confetti safeguard: random uncorrelated hues fail both local coherence & smoothing.
    if color_coherence < 0.22 and retention < 0.25:
        score *= 0.12

    return MultiOrganMetrics(
        score=score,
        radial_contrast=float(radial_contrast),
        sector_contrast=float(sector_contrast),
        color_coherence=float(color_coherence),
        scale_retention=float(retention),
        color_regions=color_regions,
    )


# ------------------------------------------------------------------------------------------------
# Environment distinctness (void AND sparse/dense microbial lawns)
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DistinctnessMetrics:
    score: float = 0.0
    density_contrast_z: float = 0.0
    color_contrast_vs_surround: float = 0.0
    lineage_contrast_vs_surround: float = 0.0
    #: How far the body's own-scale density stands above the densest 15% of its surroundings.
    density_saliency: float = 0.0


def with_color_share(metrics: DistinctnessMetrics, own_share: float) -> DistinctnessMetrics:
    """Scales what color and lineage contribute by the share of the mask that is not lawn.

    A mask that is three quarters lawn with a colored inclusion differs from the lawn in its mean
    color, but it is not a body of that color.
    """
    share = float(np.clip(own_share, 0.0, 1.0))
    rest = 1.0 - metrics.density_saliency
    identity = 1.0 - (1.0 - metrics.score) / rest if rest > 1e-6 else 0.0
    score = 1.0 - rest * (1.0 - share * max(identity, 0.0))
    return replace(
        metrics,
        score=float(np.clip(score, 0.0, 1.0)),
        color_contrast_vs_surround=metrics.color_contrast_vs_surround * share,
        lineage_contrast_vs_surround=metrics.lineage_contrast_vs_surround * share,
    )


def compute_environment_distinctness(
    *,
    body_level: float,
    surround_levels: np.ndarray,
    body_rgb: np.ndarray,
    surround_rgb: np.ndarray,
    surround_weights: np.ndarray,
    interior_top_lineages: Sequence[int],
    surround_lineages: np.ndarray,
    density_contrast_z: float = 0.0,
) -> DistinctnessMetrics:
    """How strongly a body stands out from what lies around it, measured at the body's own scale.

    `body_level` is the density smoothed over about half a body radius and averaged over the body;
    `surround_levels` is the same smoothed density in a ring of two body radii around it. A piece
    of crowded soup is no denser than the soup next to it at that scale, however sharp its
    thresholded outline is, so it scores near 0. A body in empty or sparse space scores near 1.
    A body inside a lawn of equal density can still be distinct by color and by lineage.
    """
    if body_level <= 1e-9:
        return DistinctnessMetrics()
    if len(surround_levels) == 0:
        return DistinctnessMetrics(score=0.0, density_contrast_z=float(density_contrast_z))

    rival = float(np.quantile(surround_levels, 0.85))
    density_saliency = float(np.clip((body_level - rival) / body_level, 0.0, 1.0))
    # Color and lineage only count where there is material to compare with.
    presence = float(np.clip(float(np.mean(surround_levels)) / (0.20 * body_level), 0.0, 1.0))

    color_contrast = 0.0
    lineage_contrast = 0.0
    sw = np.asarray(surround_weights, dtype=np.float64)
    occupied = sw > 0.0
    if occupied.any() and len(body_rgb):
        sw = sw[occupied]
        p_surr = to_chroma_space(surround_rgb[occupied])
        mu_surr = (sw[:, None] * p_surr).sum(axis=0) / sw.sum()
        spread = math.sqrt(float((sw * np.sum((p_surr - mu_surr) ** 2, axis=1)).sum() / sw.sum()))
        mu_body = to_chroma_space(np.asarray(body_rgb, dtype=np.float64).reshape(1, 3))[0]
        distance = float(np.linalg.norm(mu_body - mu_surr))
        # A lawn that itself varies in color makes a color difference less telling.
        color_contrast = math.tanh(distance / (0.30 + 1.2 * spread))
        top = list(set(interior_top_lineages))
        if top:
            shared = np.isin(surround_lineages[occupied], top)
            lineage_contrast = float(np.clip(1.0 - sw[shared].sum() / sw.sum(), 0.0, 1.0))
    else:
        color_contrast = lineage_contrast = 1.0
        presence = 0.0

    identity = presence * (0.65 * color_contrast + 0.20 * lineage_contrast)
    score = float(np.clip(1.0 - (1.0 - density_saliency) * (1.0 - identity), 0.0, 1.0))
    return DistinctnessMetrics(
        score=score,
        density_contrast_z=float(density_contrast_z),
        color_contrast_vs_surround=float(color_contrast),
        lineage_contrast_vs_surround=float(lineage_contrast),
        density_saliency=density_saliency,
    )


# ------------------------------------------------------------------------------------------------
# Coordinated agency, internal velocity dynamics & morphology
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VelocityDynamics:
    """Internal velocity coherence, rotational curl/shear, and sustained locomotion."""

    velocity_coherence: float = 0.0
    internal_curl: float = 0.0
    internal_flow_coherence: float = 0.0


def compute_component_velocity_dynamics(
    vx: np.ndarray,
    vy: np.ndarray,
    density: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    bx: float,
    by: float,
    width: int,
    height: int,
    mean_vx: float,
    mean_vy: float,
) -> VelocityDynamics:
    """Computes internal velocity polarization, rotational curl/swirl, and coherent internal flow."""
    occ = density > 0.0
    if int(occ.sum()) < 4:
        return VelocityDynamics()

    wt = density[occ].astype(np.float64)
    wt_sum = float(wt.sum())
    if wt_sum <= 1e-9:
        return VelocityDynamics()

    vx_o = vx[occ].astype(np.float64)
    vy_o = vy[occ].astype(np.float64)
    speeds = np.hypot(vx_o, vy_o)
    mean_speed = float(np.dot(wt, speeds) / wt_sum)

    # 1. Collective velocity polarization (all cells swimming together).
    vec_mag = math.hypot(float(np.dot(wt, vx_o)), float(np.dot(wt, vy_o)))
    denom = float(np.dot(wt, speeds))
    polarization = (vec_mag / denom) if denom > 1e-9 else 0.0
    velocity_coherence = float(np.clip(polarization * math.tanh(mean_speed / 0.06), 0.0, 1.0))

    # 2. Internal relative flow: rotational swirl/curl + spatial shear coherence.
    dvx = vx_o - mean_vx
    dvy = vy_o - mean_vy
    dv_mag = np.hypot(dvx, dvy)
    rms_internal = math.sqrt(float(np.dot(wt, dvx * dvx + dvy * dvy) / wt_sum))

    dx = np.asarray(wrap_delta(xs[occ] + 0.5 - bx, float(width)), dtype=np.float64)
    dy = np.asarray(wrap_delta(ys[occ] + 0.5 - by, float(height)), dtype=np.float64)
    r = np.hypot(dx, dy)
    ang_mom = abs(float(np.dot(wt, dx * dvy - dy * dvx)))
    ang_denom = float(np.dot(wt, r * dv_mag))
    raw_swirl = (ang_mom / ang_denom) if ang_denom > 1e-9 else 0.0
    internal_curl = float(np.clip(raw_swirl * math.tanh(rms_internal / 0.04), 0.0, 1.0))

    # 3. Spatial coherence of internal flow (separates coherent streaming/undulation from thermal jitter).
    internal_flow_coherence = internal_curl
    if rms_internal > 1e-4:
        rx_i = np.rint(dx).astype(np.int64)
        ry_i = np.rint(dy).astype(np.int64)
        min_x, max_x = int(rx_i.min()), int(rx_i.max())
        min_y, max_y = int(ry_i.min()), int(ry_i.max())
        gw, gh = max_x - min_x + 1, max_y - min_y + 1
        if 3 <= gw <= width and 3 <= gh <= height and gw * gh <= 65536:
            w_grid = np.zeros((gh, gw), dtype=np.float32)
            fx_grid = np.zeros((gh, gw), dtype=np.float32)
            fy_grid = np.zeros((gh, gw), dtype=np.float32)
            gy, gx = ry_i - min_y, rx_i - min_x
            np.add.at(w_grid, (gy, gx), wt.astype(np.float32))
            np.add.at(fx_grid, (gy, gx), (wt * dvx).astype(np.float32))
            np.add.at(fy_grid, (gy, gx), (wt * dvy).astype(np.float32))
            sw_grid = np.maximum(ndimage.gaussian_filter(w_grid, 1.2, mode="constant"), 1e-6)
            svx = ndimage.gaussian_filter(fx_grid, 1.2, mode="constant") / sw_grid
            svy = ndimage.gaussian_filter(fy_grid, 1.2, mode="constant") / sw_grid
            rms_smooth = math.sqrt(float(np.dot(wt, svx[gy, gx] ** 2 + svy[gy, gx] ** 2) / wt_sum))
            flow_ret = float(np.clip(rms_smooth / max(rms_internal, 1e-6), 0.0, 1.0))
            internal_flow_coherence = float(
                np.clip(max(internal_curl, flow_ret * math.tanh(rms_internal / 0.04)), 0.0, 1.0)
            )

    return VelocityDynamics(
        velocity_coherence=velocity_coherence,
        internal_curl=internal_curl,
        internal_flow_coherence=internal_flow_coherence,
    )


@dataclass(frozen=True)
class MorphologyMetrics:
    score: float = 0.0
    circularity: float = 1.0
    eccentricity: float = 0.0
    porosity: float = 0.0


def compute_morphology_metrics(
    mask_window: np.ndarray,
    density_window: np.ndarray,
    dx_bins: np.ndarray,
    dy_bins: np.ndarray,
    weights: np.ndarray,
) -> MorphologyMetrics:
    """Measures non-trivial morphology: boundary lobing, porosity/internal texture, and elongation."""
    area = int(mask_window.sum())
    if area < 4:
        return MorphologyMetrics()

    # 1. Isoperimetric circularity = 4*pi*A / P^2 (1.0 for disc, lower for winged/lobed/filamentous).
    eroded = ndimage.binary_erosion(mask_window, structure=np.ones((3, 3), dtype=bool), border_value=0)
    boundary = mask_window & ~eroded
    perim = float(boundary.sum())
    circularity = float(np.clip(4.0 * math.pi * area / max(perim * perim, 1.0), 0.0, 1.0))
    boundary_complexity = float(np.clip((0.92 - circularity) / 0.55, 0.0, 1.0))

    # 2. Porosity & internal reticulated density texture (captures lacy/hollow organisms!).
    filled = ndimage.binary_fill_holes(mask_window)
    filled_area = max(int(filled.sum()), area)
    hole_frac = float(filled_area - area) / float(filled_area)
    in_dens = density_window[mask_window]
    dens_cv = float(in_dens.std() / max(in_dens.mean(), 1e-6)) if len(in_dens) > 1 else 0.0
    porosity = float(np.clip(max(hole_frac * 2.5, (dens_cv - 0.15) / 0.90), 0.0, 1.0))

    # 3. Elongation / anisotropy from inertia eigenvalues.
    wt = np.maximum(weights, 1e-6).astype(np.float64)
    wt_sum = float(wt.sum())
    cxx = float(np.dot(wt, dx_bins * dx_bins) / wt_sum)
    cyy = float(np.dot(wt, dy_bins * dy_bins) / wt_sum)
    cxy = float(np.dot(wt, dx_bins * dy_bins) / wt_sum)
    tr = cxx + cyy
    det = max(cxx * cyy - cxy * cxy, 0.0)
    disc = math.sqrt(max(0.25 * tr * tr - det, 0.0))
    l1 = max(0.5 * tr + disc, 1e-9)
    l2 = max(0.5 * tr - disc, 0.0)
    eccentricity = math.sqrt(max(0.0, 1.0 - l2 / l1))
    anisotropy = float(np.clip((eccentricity - 0.25) / 0.65, 0.0, 1.0))

    score = float(np.clip(0.35 * boundary_complexity + 0.40 * porosity + 0.25 * anisotropy, 0.0, 1.0))
    return MorphologyMetrics(
        score=score,
        circularity=circularity,
        eccentricity=eccentricity,
        porosity=porosity,
    )


LAYOUT_RINGS = 4
LAYOUT_SECTORS = 8


def compute_layout_footprint(
    raw_rgb: np.ndarray, density: np.ndarray, dx: np.ndarray, dy: np.ndarray, radius_bins: float
) -> np.ndarray:
    """Where the body's mass and colors sit, in rings and sectors around its centroid.

    Returns `(LAYOUT_RINGS, LAYOUT_SECTORS, 4)`: mean color in `to_chroma_space` and the share
    of the body's mass, per cell of a polar grid that reaches 1.8 body radii.
    """
    out = np.zeros((LAYOUT_RINGS, LAYOUT_SECTORS, 4), dtype=np.float64)
    wt = np.asarray(density, dtype=np.float64)
    total = float(wt.sum())
    if total <= 1e-9:
        return out
    r = np.hypot(dx, dy) / max(1.8 * radius_bins, 1.0)
    ring = np.minimum((r * LAYOUT_RINGS).astype(np.int64), LAYOUT_RINGS - 1)
    sector = ((np.arctan2(dy, dx) % math.tau) / math.tau * LAYOUT_SECTORS).astype(np.int64)
    sector = np.minimum(sector, LAYOUT_SECTORS - 1)
    chroma = to_chroma_space(raw_rgb)
    for k in range(3):
        np.add.at(out[..., k], (ring, sector), wt * chroma[:, k])
    np.add.at(out[..., 3], (ring, sector), wt)
    filled = out[..., 3] > 0.0
    out[..., :3][filled] /= out[..., 3][filled][:, None]
    out[..., 3] /= total
    return out


def layout_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two layout footprints are, in [0, 1], allowing the body to have turned.

    Mass that sits in the same ring and sector with the same color counts fully; mass that
    moved to another place, or changed color, does not. The best of all rotations is returned.
    """
    if a.shape != b.shape or a.size == 0:
        return 0.0
    best = 0.0
    for shift in range(a.shape[1]):
        turned = np.roll(b, shift, axis=1)
        same_place = np.minimum(a[..., 3], turned[..., 3])
        same_color = np.exp(-np.linalg.norm(a[..., :3] - turned[..., :3], axis=-1) / 0.30)
        best = max(best, float((same_place * same_color).sum()))
    return float(np.clip(best, 0.0, 1.0))


def compute_density_footprint(
    density: np.ndarray, bx: float, by: float, radius_bins: float, size: int = 16
) -> np.ndarray:
    """Extracts a centered, L2-normalized `(size, size)` density signature for body-frame stability."""
    h, w = density.shape
    span = max(radius_bins * 1.6, 3.0)
    offsets = np.linspace(-span, span, size, dtype=np.float32)
    ys = (by + offsets) % h
    xs = (bx + offsets) % w
    iy = np.floor(ys).astype(np.intp) % h
    ix = np.floor(xs).astype(np.intp) % w
    patch = density[np.ix_(iy, ix)].astype(np.float32)
    norm = float(np.linalg.norm(patch))
    if norm <= 1e-8:
        return np.zeros((size, size), dtype=np.float32)
    return patch / norm


# ------------------------------------------------------------------------------------------------
# Fission / budding detection & biological richness score
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FissionEvent:
    """Detected reproductive split: 1 parent track -> 2 surviving nearby tracks."""

    tick: int
    parent_index: int
    child_indices: tuple[int, ...]
    parent_mass: float
    child_masses: tuple[float, ...]
    separation: float
    mode: str  # "budding" or "binary_fission"
    #: Snapshot before the split and where the parent was then (world texels).
    prev_tick: int = 0
    parent_xy: tuple[float, float] = (0.0, 0.0)
    parent_radius: float = 0.0
    #: Where the two daughters are at `tick`.
    child_xys: tuple[tuple[float, float], ...] = ()

    def to_json(self) -> dict:
        return {
            "tick": self.tick,
            "mode": self.mode,
            "parent_mass": round(self.parent_mass, 1),
            "child_masses": [round(m, 1) for m in self.child_masses],
            "separation": round(self.separation, 2),
            "prev_tick": self.prev_tick,
            "parent_xy": [round(v, 2) for v in self.parent_xy],
            "parent_radius": round(self.parent_radius, 2),
            "child_xys": [[round(v, 2) for v in xy] for xy in self.child_xys],
        }


def _local_mask(index: np.ndarray, cx: float, cy: float, shape: tuple[int, int], half: int) -> np.ndarray:
    """The bins `index` as a `(2 half + 1)^2` mask centered on bin position `(cx, cy)`."""
    h, w = shape
    ys, xs = np.divmod(np.asarray(index, dtype=np.int64), w)
    dx = np.rint(np.asarray(wrap_delta(xs + 0.5 - cx, float(w)))).astype(np.int64)
    dy = np.rint(np.asarray(wrap_delta(ys + 0.5 - cy, float(h)))).astype(np.int64)
    keep = (np.abs(dx) <= half) & (np.abs(dy) <= half)
    mask = np.zeros((2 * half + 1, 2 * half + 1), dtype=bool)
    mask[dy[keep] + half, dx[keep] + half] = True
    return mask


def _mask_half_width(index: np.ndarray, cx: float, cy: float, shape: tuple[int, int]) -> int:
    h, w = shape
    ys, xs = np.divmod(np.asarray(index, dtype=np.int64), w)
    dx = np.abs(np.asarray(wrap_delta(xs + 0.5 - cx, float(w))))
    dy = np.abs(np.asarray(wrap_delta(ys + 0.5 - cy, float(h))))
    return int(math.ceil(max(float(dx.max(initial=0.0)), float(dy.max(initial=0.0))))) + 1


def aligned_mask_iou(
    index_a: np.ndarray,
    center_a: tuple[float, float],
    index_b: np.ndarray,
    center_b: tuple[float, float],
    shape: tuple[int, int],
    search: int = 1,
) -> float:
    """Intersection over union of two bodies after their centroids are laid on top of each other.

    Centers are in bins. `search` allows that many bins of slack, because a centroid moves when a
    body grows on one side. A body that keeps its outline scores near 1 wherever it has moved to;
    two unrelated pieces of soup of similar area score about 0.2 to 0.4.
    """
    if len(index_a) == 0 or len(index_b) == 0:
        return 0.0
    half = max(_mask_half_width(index_a, *center_a, shape), _mask_half_width(index_b, *center_b, shape))
    half = min(half + search, max(shape) // 2)
    a = _local_mask(index_a, *center_a, shape, half)
    b = _local_mask(index_b, *center_b, shape, half)
    total = int(a.sum()) + int(b.sum())
    best = 0.0
    for sy in range(-search, search + 1):
        for sx in range(-search, search + 1):
            inter = int((a & np.roll(b, (sy, sx), axis=(0, 1))).sum())
            best = max(best, inter / max(total - inter, 1))
    return best


def detect_fission_events(
    tracks: Sequence[object],
    grid: float,
    *,
    last_tick: int,
    shape: tuple[int, int] | None = None,
    min_child_mass_ratio: float = 0.15,
    min_parent_mass: float = 1000.0,
    is_body: Callable[[object, bool], bool] | None = None,
    min_parent_history: int = 2,
    min_daughter_persistence: int = 3,
    min_reassembly_iou: float = 0.25,
) -> tuple[list[FissionEvent], dict[int, list[FissionEvent]]]:
    """Finds bodies that divide: one tracked body at one snapshot, two at the next.

    Thresholded components of crowded soup merge and split all the time, so every condition
    below must hold before a split counts as reproduction:

    - the parent was already a tracked body for `min_parent_history` snapshots,
    - mass is conserved: the two daughters together weigh 0.75 to 1.35 times the parent,
      each at least `min_child_mass_ratio` of it, and a parent that buds gets lighter,
    - laid back together, the daughters have the parent's outline
      (`aligned_mask_iou >= min_reassembly_iou`),
    - no other body of the daughter's size was already next to the parent before the split,
    - both daughters are still tracked `min_daughter_persistence` snapshots later (or at the
      newest snapshot); a split in the newest snapshot is never counted,
    - the parent has at least `min_parent_mass` cells and passes `is_body(parent, True)` (one
      cohesive piece that stands out by density), and each daughter passes
      `is_body(daughter, False)` (one cohesive piece). Smaller clusters do divide, but at one
      snapshot per 200 ticks that cannot be told from clusters regrouping.

    Each item of `tracks` has `.parts`: candidates with `.tick`, `.cx`, `.cy`, `.radius`, `.mass`,
    `.lineages` and `.index` (flat eval-map bins). `shape` is the eval map's `(height, width)`.
    Returns `(events, events_by_track_index)`.
    """
    events: list[FissionEvent] = []
    by_track: dict[int, list[FissionEvent]] = {}
    if len(tracks) < 2 or shape is None:
        return events, by_track
    bin_size = grid / shape[1]

    at_tick: list[dict[int, object]] = [
        {p.tick: p for p in t.parts} for t in tracks  # type: ignore[attr-defined]
    ]
    all_ticks = sorted({tick for mapping in at_tick for tick in mapping})
    if len(all_ticks) < 3:
        return events, by_track
    prev_tick_of = {all_ticks[i]: all_ticks[i - 1] for i in range(1, len(all_ticks))}

    def distance(a, b) -> float:
        return math.hypot(
            float(wrap_delta(a.cx - b.cx, grid)), float(wrap_delta(a.cy - b.cy, grid))
        )

    def persists(track_idx: int, first_tick: int) -> bool:
        parts = [p for p in tracks[track_idx].parts if p.tick >= first_tick]  # type: ignore[attr-defined]
        return len(parts) >= min_daughter_persistence or (
            len(parts) >= 2 and parts[-1].tick == last_tick
        )

    def history(track_idx: int, tick: int) -> int:
        return sum(p.tick <= tick for p in tracks[track_idx].parts)  # type: ignore[attr-defined]

    def reassembled_iou(parent, pieces) -> float:
        """Outline match between the parent and its daughters taken as one body.

        0 if the smallest daughter does not lie mostly within the parent's old outline (grown
        by half a body radius): a real daughter comes out of the parent, it does not appear
        somewhere near it.
        """
        total = sum(float(c.mass) for c in pieces)
        ref = pieces[0]
        ux = ref.cx + sum(float(c.mass) * float(wrap_delta(c.cx - ref.cx, grid)) for c in pieces) / total
        uy = ref.cy + sum(float(c.mass) * float(wrap_delta(c.cy - ref.cy, grid)) for c in pieces) / total
        union = np.unique(np.concatenate([np.asarray(c.index) for c in pieces]))
        center = (ux / bin_size, uy / bin_size)
        parent_center = (parent.cx / bin_size, parent.cy / bin_size)
        smallest = min(pieces, key=lambda c: c.mass)
        half = min(
            max(
                _mask_half_width(parent.index, *parent_center, shape),
                _mask_half_width(union, *center, shape),
            )
            + 2,
            max(shape) // 2,
        )
        outline = _local_mask(parent.index, *parent_center, shape, half)
        grow = max(3, round(0.5 * parent.radius / bin_size))
        outline = ndimage.binary_dilation(ndimage.binary_fill_holes(outline), iterations=grow)
        daughter = _local_mask(smallest.index, *center, shape, half)
        if (daughter & outline).sum() < 0.6 * max(len(smallest.index), 1):
            return 0.0
        return aligned_mask_iou(parent.index, parent_center, union, center, shape, search=2)

    def was_already_there(child, parent_idx: int, t_prev: int) -> bool:
        for idx, mapping in enumerate(at_tick):
            other = mapping.get(t_prev)
            if idx == parent_idx or other is None:
                continue
            if not 0.4 * child.mass <= other.mass <= 2.5 * child.mass:
                continue
            if distance(other, child) <= 1.5 * max(other.radius, child.radius) + 12.0:
                return True
        return False

    def bodies(p_idx: int, t_prev: int, *daughter_tracks: int) -> bool:
        """The parent before the split is a body that stands out; each daughter is one piece.

        The parent may pass in either of its last two snapshots: in the last one the halves
        can already be apart by less than the segmentation resolves. A daughter is not asked
        to stand out, because its sibling is still next to it.
        """
        if is_body is None:
            return True
        before = [p for p in tracks[p_idx].parts if p.tick <= t_prev][-2:]  # type: ignore[attr-defined]
        ends = [tracks[i].parts[-1] for i in daughter_tracks]  # type: ignore[attr-defined]
        return any(is_body(p, True) for p in before) and all(is_body(e, False) for e in ends)

    def register(ev: FissionEvent) -> None:
        events.append(ev)
        for tid in (ev.parent_index, *ev.child_indices):
            by_track.setdefault(tid, []).append(ev)

    used: set[int] = set()
    fresh_at: dict[int, list[int]] = {}
    for idx, track in enumerate(tracks):
        fresh_at.setdefault(track.parts[0].tick, []).append(idx)  # type: ignore[attr-defined]

    for p_idx, p_map in enumerate(at_tick):
        for t_split in sorted(fresh_at):
            t_prev = prev_tick_of.get(t_split)
            if t_prev is None or t_split == last_tick or t_prev not in p_map:
                continue
            if history(p_idx, t_prev) < min_parent_history:
                continue
            parent = p_map[t_prev]
            if parent.mass < min_parent_mass:
                # Clusters of a few dozen cells regroup all the time; that is not reproduction.
                continue
            reach = 2.0 * max(parent.radius, 8.0) + 12.0
            newcomers = [
                (c_idx, tracks[c_idx].parts[0])  # type: ignore[attr-defined]
                for c_idx in fresh_at[t_split]
                if c_idx != p_idx and c_idx not in used
            ]
            newcomers = [
                (c_idx, c)
                for c_idx, c in newcomers
                if c.mass >= min_child_mass_ratio * parent.mass
                and distance(c, parent) <= reach
                and (not parent.lineages or set(parent.lineages) & set(c.lineages))
                and persists(c_idx, t_split)
                and not was_already_there(c, p_idx, t_prev)
            ]
            if not newcomers:
                continue
            newcomers.sort(key=lambda item: -item[1].mass)

            kept = p_map.get(t_split)
            if kept is not None:
                # Budding (or an even split where the tracker followed one half).
                if not persists(p_idx, t_split):
                    continue
                c_idx, child = newcomers[0]
                ratio = (kept.mass + child.mass) / max(parent.mass, 1e-6)
                if not 0.75 <= ratio <= 1.35 or kept.mass > parent.mass - 0.5 * child.mass:
                    continue
                if reassembled_iou(parent, [kept, child]) < min_reassembly_iou:
                    continue
                if not bodies(p_idx, t_prev, p_idx, c_idx):
                    continue
                m_hi, m_lo = max(kept.mass, child.mass), min(kept.mass, child.mass)
                used.add(c_idx)
                register(
                    FissionEvent(
                        tick=t_split,
                        parent_index=p_idx,
                        child_indices=(c_idx,),
                        parent_mass=float(parent.mass),
                        child_masses=(float(kept.mass), float(child.mass)),
                        separation=distance(kept, child),
                        mode="binary_fission" if m_lo >= 0.6 * m_hi else "budding",
                        prev_tick=t_prev,
                        parent_xy=(float(parent.cx), float(parent.cy)),
                        parent_radius=float(parent.radius),
                        child_xys=((float(kept.cx), float(kept.cy)), (float(child.cx), float(child.cy))),
                    )
                )
            elif len(newcomers) >= 2 and tracks[p_idx].parts[-1].tick == t_prev:  # type: ignore[attr-defined]
                # The parent's track ends and two new bodies take its place.
                (i1, c1), (i2, c2) = newcomers[0], newcomers[1]
                ratio = (c1.mass + c2.mass) / max(parent.mass, 1e-6)
                if not 0.75 <= ratio <= 1.35:
                    continue
                if reassembled_iou(parent, [c1, c2]) < min_reassembly_iou:
                    continue
                if not bodies(p_idx, t_prev, i1, i2):
                    continue
                used.update((i1, i2))
                register(
                    FissionEvent(
                        tick=t_split,
                        parent_index=p_idx,
                        child_indices=(i1, i2),
                        parent_mass=float(parent.mass),
                        child_masses=(float(c1.mass), float(c2.mass)),
                        separation=distance(c1, c2),
                        mode="binary_fission",
                        prev_tick=t_prev,
                        parent_xy=(float(parent.cx), float(parent.cy)),
                        parent_radius=float(parent.radius),
                        child_xys=((float(c1.cx), float(c1.cy)), (float(c2.cx), float(c2.cy))),
                    )
                )

    return events, by_track


@dataclass(frozen=True)
class LifeformBreakdown:
    """The parts of one tracked organism's `lifeform_score`, each in [0, 1]."""

    lifeform_score: float = 0.0
    persistence_score: float = 0.0
    #: Median over consecutive snapshots of outline match times layout match: 1 for a body that
    #: keeps its shape and the arrangement of its colors, low for a track that shows something
    #: else in every snapshot.
    body_consistency: float = 0.0
    #: Median outline match between consecutive snapshots (`aligned_mask_iou`).
    shape_iou: float = 0.0
    #: Median `layout_similarity` between consecutive snapshots.
    layout_similarity: float = 0.0
    #: Share of the body's cells in its largest piece of touching cells; low for loose soup.
    cohesion: float = 0.0
    #: Live cells in the body at the newest snapshot.
    body_mass: float = 0.0
    body_stability_score: float = 0.0
    distinctness_score: float = 0.0
    multi_organ_score: float = 0.0
    replication_score: float = 0.0
    agency_dynamics_score: float = 0.0
    morphology_score: float = 0.0
    # Diagnostic sub-metrics
    radial_contrast: float = 0.0
    sector_contrast: float = 0.0
    color_coherence: float = 0.0
    locomotion_score: float = 0.0
    velocity_coherence: float = 0.0
    internal_curl: float = 0.0
    density_saliency: float = 0.0
    density_contrast_z: float = 0.0
    color_contrast_vs_surround: float = 0.0
    lineage_contrast_vs_surround: float = 0.0
    lineage_continuity: float = 0.0
    #: Mass at the newest snapshot over mass at the oldest, mapped to [0, 1] (1 = kept or grew).
    mass_retention: float = 0.0
    #: Share of the body's cells born since the previous snapshot, read from checkpoints.
    #: Negative while unknown (tracking alone sees eval maps, which carry no cell ages).
    young_cell_share: float = -1.0
    fission_count: int = 0
    fission_events: tuple[dict, ...] = field(default_factory=tuple)

    def to_json(self) -> dict:
        out = {
            name: round(float(getattr(self, name)), 4)
            for name in (
                "lifeform_score", "persistence_score", "body_consistency", "shape_iou",
                "layout_similarity", "cohesion", "body_mass", "body_stability_score",
                "distinctness_score", "multi_organ_score", "replication_score",
                "agency_dynamics_score", "morphology_score", "radial_contrast", "sector_contrast",
                "color_coherence", "locomotion_score", "velocity_coherence", "internal_curl",
                "density_saliency", "density_contrast_z", "color_contrast_vs_surround",
                "lineage_contrast_vs_surround", "lineage_continuity", "mass_retention",
                "young_cell_share",
            )
        }  # fmt: skip
        out["fission_count"] = self.fission_count
        out["fission_events"] = list(self.fission_events)
        return out


def compute_persistence_score(
    persistence: int, total_snapshots: int, target_persistence: int = 8
) -> float:
    """Rewards 6-10 snapshot survival while crushing 2-3 frame collisions when >=6 frames exist.

    Gracefully degrades on shorter sequences (3-5 snapshots) used in fast unit tests.
    """
    if persistence < 3:
        return 0.0
    if total_snapshots >= 6:
        # In a 6-10+ snapshot window, a 3-frame collision scores near 0.
        if persistence <= 3:
            return 0.04
        denom = max(min(total_snapshots, target_persistence) - 3.0, 2.0)
        frac = float(np.clip((persistence - 3.0) / denom, 0.0, 1.0))
        return float(0.08 + 0.92 * (frac ** 1.25))
    # Short window (3-5 snapshots): scale smoothly relative to available snapshots.
    frac = float(np.clip((persistence - 2.0) / max(total_snapshots - 2.0, 1.0), 0.0, 1.0))
    return float(0.35 + 0.65 * frac)


#: Outline match below which a track is a different thing in every snapshot, and the match at
#: which it counts as fully the same body. Measured on real runs: soup fragments 0.2-0.45,
#: bodies that keep their shape 0.6-0.9.
CONSISTENCY_FLOOR = 0.35
CONSISTENCY_FULL = 0.65
#: Largest-piece share below which a "body" is loose soup, and the share at which it is one tissue.
COHESION_FLOOR = 0.35
COHESION_FULL = 0.75
#: Cells a body needs for full credit.
FULL_BODY_MASS = 600.0
#: Share of cells younger than one snapshot interval that earns most of the replication credit.
YOUNG_SHARE_SCALE = 0.15


def replication_score(b: LifeformBreakdown) -> float:
    """Self-renewal: cells are born inside the body while it keeps its mass, plus real fission.

    Without checkpoints the birth share is unknown and only mass retention and lineage
    continuity are known, which earn at most half of the internal part.
    """
    if b.young_cell_share >= 0.0:
        internal = math.tanh(b.young_cell_share / YOUNG_SHARE_SCALE) * (0.4 + 0.6 * b.mass_retention)
    else:
        internal = 0.5 * b.mass_retention * (0.5 + 0.5 * b.lineage_continuity)
    fission = 1.0 if b.fission_count >= 1 else 0.0
    return float(np.clip(0.65 * internal + 0.35 * fission, 0.0, 1.0))


def combine_lifeform_score(b: LifeformBreakdown) -> float:
    """The primary score: three gates times a weighted sum of what makes a body interesting.

    Gates (any one near 0 removes the organism): it persisted, it stayed the same body, and it
    is distinct from its surroundings. Richness: organs first, then agency, replication and
    shape. A final factor holds down bodies without any organs (uniform blobs).
    """
    consistency_gate = float(
        np.clip(
            (b.body_consistency - CONSISTENCY_FLOOR) / (CONSISTENCY_FULL - CONSISTENCY_FLOOR),
            0.0,
            1.0,
        )
    )
    cohesion_gate = float(
        np.clip((b.cohesion - COHESION_FLOOR) / (COHESION_FULL - COHESION_FLOOR), 0.0, 1.0)
    )
    # A handful of cells cannot have organs; the full score needs a body of some hundred cells.
    size_factor = float(np.clip(b.body_mass / FULL_BODY_MASS, 0.0, 1.0)) ** 0.5
    identity_gate = (
        b.persistence_score
        * consistency_gate
        * cohesion_gate
        * size_factor
        * (0.5 + 0.5 * b.body_stability_score)
    )
    distinct_gate = max(0.0, b.distinctness_score) ** 0.7
    richness = (
        0.40 * b.multi_organ_score
        + 0.20 * b.agency_dynamics_score
        + 0.20 * b.replication_score
        + 0.12 * b.morphology_score
        + 0.08 * b.distinctness_score
    )
    # A body of one color keeps 15% of its score: enough to be listed, too little to pass as
    # a lifeform (`archive.LIFEFORM_PASS`) however well it holds together and moves.
    organ_mod = 0.15 + 0.85 * (b.multi_organ_score**0.6)
    return float(np.clip(1.6 * identity_gate * distinct_gate * richness * organ_mod, 0.0, 1.0))


def with_young_cell_share(b: LifeformBreakdown, share: float) -> LifeformBreakdown:
    """The breakdown once the birth share inside the body is known from checkpoints."""
    b = replace(b, young_cell_share=float(share))
    b = replace(b, replication_score=replication_score(b))
    return replace(b, lifeform_score=combine_lifeform_score(b))


def compute_lifeform_breakdown(
    *,
    persistence: int,
    total_snapshots: int,
    area_cv: float,
    masses: Sequence[float],
    eccentricities: Sequence[float],
    footprints: Sequence[np.ndarray],
    lineage_sets: Sequence[set[int]],
    distinctness: DistinctnessMetrics,
    multi_organ: MultiOrganMetrics,
    velocity_coherence: float,
    internal_curl: float,
    internal_flow_coherence: float,
    morphology_score: float,
    displacement: float,
    path_length: float,
    radius: float,
    body_consistency: float = 1.0,
    shape_iou: float = 1.0,
    layout_sim: float = 1.0,
    cohesion: float = 1.0,
    body_mass: float = 1e9,
    fission_events: Sequence[FissionEvent] = (),
    target_persistence: int = 8,
) -> LifeformBreakdown:
    """Turns the per-snapshot measurements of one track into its `LifeformBreakdown`."""
    persistence_score = compute_persistence_score(persistence, total_snapshots, target_persistence)

    # Body stability: footprint correlation, detrended mass, shape and lineage continuity.
    area_stab = float(np.clip(1.0 - area_cv / 0.55, 0.0, 1.0))
    m_arr = np.asarray(masses, dtype=np.float64)
    if len(m_arr) >= 3 and m_arr.mean() > 1e-6:
        t_idx = np.linspace(0.0, 1.0, len(m_arr))
        slope, intercept = np.polyfit(t_idx, m_arr, 1)
        resid = m_arr - (slope * t_idx + intercept)
        detrended_cv = float(resid.std() / max(m_arr.mean(), 1e-6))
    elif len(m_arr) >= 2 and m_arr.mean() > 1e-6:
        detrended_cv = float(m_arr.std() / m_arr.mean())
    else:
        detrended_cv = 0.0
    mass_stab = float(np.clip(1.0 - detrended_cv / 0.45, 0.0, 1.0))

    ecc_std = float(np.std(eccentricities)) if len(eccentricities) >= 2 else 0.0
    shape_stab = float(np.clip(1.0 - ecc_std / 0.35, 0.0, 1.0))

    fp_sims: list[float] = []
    for a, b in zip(footprints, footprints[1:], strict=False):
        if a.shape == b.shape and a.size > 0:
            fp_sims.append(float(np.clip(np.sum(a * b), 0.0, 1.0)))
    fp_sim = float(np.mean(fp_sims)) if fp_sims else 0.7

    lin_overlaps: list[float] = []
    for sa, sb in zip(lineage_sets, lineage_sets[1:], strict=False):
        union = sa | sb
        if union:
            lin_overlaps.append(len(sa & sb) / len(union))
    lineage_continuity = float(np.mean(lin_overlaps)) if lin_overlaps else 1.0

    body_stability = float(
        np.clip(
            0.30 * fp_sim
            + 0.25 * area_stab
            + 0.20 * mass_stab
            + 0.10 * shape_stab
            + 0.15 * lineage_continuity,
            0.0,
            1.0,
        )
    )

    # A body that divided gave mass away; that is not decay.
    mass_ratio = float(m_arr[-1] / max(m_arr[0], 1e-6)) if len(m_arr) >= 2 else 1.0
    if fission_events:
        mass_retention = max(float(np.clip((mass_ratio - 0.35) / 0.45, 0.0, 1.0)), 0.75)
    else:
        mass_retention = float(np.clip((mass_ratio - 0.35) / 0.55, 0.0, 1.0))

    # Agency: net travel in body radii, how straight the path is, and coordinated cell motion.
    net_ratio = displacement / max(radius, 1.0)
    locomotion_raw = math.tanh(net_ratio / 1.4)
    straightness = (displacement / max(path_length, 1e-6)) if path_length > 1e-3 else 0.0
    locomotion_score = float(np.clip(locomotion_raw * (0.55 + 0.45 * straightness), 0.0, 1.0))
    internal_dyn = max(internal_curl, internal_flow_coherence)
    agency_dynamics = float(
        np.clip(
            0.48 * locomotion_score + 0.28 * velocity_coherence + 0.24 * internal_dyn,
            0.0,
            1.0,
        )
    )

    breakdown = LifeformBreakdown(
        persistence_score=persistence_score,
        body_consistency=float(body_consistency),
        shape_iou=float(shape_iou),
        layout_similarity=float(layout_sim),
        cohesion=float(cohesion),
        body_mass=float(body_mass),
        body_stability_score=body_stability,
        distinctness_score=distinctness.score,
        multi_organ_score=multi_organ.score,
        agency_dynamics_score=agency_dynamics,
        morphology_score=morphology_score,
        radial_contrast=multi_organ.radial_contrast,
        sector_contrast=multi_organ.sector_contrast,
        color_coherence=multi_organ.color_coherence,
        locomotion_score=locomotion_score,
        velocity_coherence=velocity_coherence,
        internal_curl=internal_curl,
        density_saliency=distinctness.density_saliency,
        density_contrast_z=distinctness.density_contrast_z,
        color_contrast_vs_surround=distinctness.color_contrast_vs_surround,
        lineage_contrast_vs_surround=distinctness.lineage_contrast_vs_surround,
        lineage_continuity=lineage_continuity,
        mass_retention=mass_retention,
        fission_count=len(fission_events),
        fission_events=tuple(ev.to_json() for ev in fission_events),
    )
    breakdown = replace(breakdown, replication_score=replication_score(breakdown))
    return replace(breakdown, lifeform_score=combine_lifeform_score(breakdown))


def find_lifeforms(
    eval_maps: Sequence,
    *,
    top_k: int = 4,
    min_persistence: int = 5,
    target_persistence: int = 8,
    min_mass: float = 80.0,
    min_compactness: float = 0.18,
    min_distinctness: float = 0.22,
    min_lineage_purity: float = 0.35,
    min_color_regions: int = 1,
    require_current: bool = True,
) -> list:
    """High-level Behavior-First Lifeform Finder entry point.

    Runs lawn-aware multi-feature segmentation, 6-10 snapshot persistence tracking (gracefully
    degrading when fewer snapshots are passed), fission/budding detection, multi-organ
    differentiation scoring, and ranks organisms by `lifeform_score` descending.
    """
    from .roi import RoiConfig, track_rois

    n_maps = len({m.tick for m in eval_maps})
    eff_persistence = min_persistence if n_maps >= min_persistence else max(3, n_maps)
    cfg = RoiConfig(
        min_persistence=eff_persistence,
        target_persistence=target_persistence,
        min_lineage_purity=min_lineage_purity,
        min_color_regions=min_color_regions,
        min_mass=min_mass,
        min_compactness=min_compactness,
        lawn_aware=True,
        min_distinctness=min_distinctness,
        require_current=require_current,
    )
    rois = track_rois(eval_maps, cfg, top_k=top_k)
    rois.sort(key=lambda r: (r.lifeform_score, r.score), reverse=True)
    return rois
