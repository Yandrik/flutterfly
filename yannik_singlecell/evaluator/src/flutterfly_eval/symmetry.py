"""Motion-axis alignment and bilateral symmetry `S_sym` (spec.md section 7.3, item 1)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

#: Empty-world color of the Voronoi renderer.
BACKGROUND = (3, 5, 9)
#: Working resolution: small enough that individual Voronoi cells blur into tissue.
_SIZE = 128
_ANGLES = (45.0, 90.0, 135.0)


def align_crop_to_motion(img: Image.Image, heading_rad: float, out_size: int = 384) -> Image.Image:
    """Rotates a square crop so that the motion vector points straight up, then center-crops.

    Headings use image axes (+x right, +y down), so "up" is -pi/2. Seen on screen the heading
    points `-heading_rad` counter-clockwise from +x, and `Image.rotate` turns counter-clockwise, so
    reaching +90 degrees takes `90 + heading` degrees.

    The scale is unchanged. If `img` is at least sqrt(2) times `out_size` the result contains only
    rendered pixels; smaller inputs get background-colored corners.
    """
    img = img.convert("RGB")
    side = max(*img.size, math.ceil(out_size * math.sqrt(2.0)))
    side += side % 2 != out_size % 2  # Same parity, so the center crop is exactly centered.
    canvas = Image.new("RGB", (side, side), BACKGROUND)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    turned = canvas.rotate(
        90.0 + math.degrees(heading_rad), resample=Image.Resampling.BICUBIC, fillcolor=BACKGROUND
    )
    margin = (side - out_size) // 2
    return turned.crop((margin, margin, margin + out_size, margin + out_size))


#: Outer border strip width (in `_SIZE` pixels) checked for background isolation (~8% of frame).
_BORDER_PX = 10


@dataclass(frozen=True)
class SymmetryMetrics:
    #: Isolation-gated bilateral symmetry score: ~0 for discs, noise and full-frame wallpaper;
    #: high only for isolated left/right body plans against empty void.
    score: float
    #: Correlation with the left/right mirror image, over silhouette and color.
    mirror: float
    #: Mean correlation with copies rotated by 45, 90 and 135 degrees.
    isotropy: float
    silhouette_mirror: float
    color_mirror: float
    foreground_fraction: float
    #: Share of pixels in the outer ~8% border strip occupied by foreground cells.
    border_occupancy: float = 0.0
    #: Smooth [0, 1] crop isolation score (1 = compact organism in empty void, 0 = full-frame soup).
    isolation: float = 1.0
    #: Bilateral silhouette symmetry minus silhouette radial isotropy.
    silhouette_symmetry: float = 0.0
    #: Bilateral color symmetry minus color radial isotropy.
    color_symmetry: float = 0.0
    #: Pre-isolation bilateral symmetry score.
    raw_score: float = 0.0


def _crop_isolation(
    unblurred_lum: np.ndarray,
) -> tuple[float, float, float]:
    """Measures how cleanly an organism is isolated from the crop border.

    Compares the outer ~8% border against the interior body brightness (`p95`) without Gaussian
    smearing, so sparse single-cell dust stays faint while tissue/wallpaper/carpets hitting the
    frame edge drive isolation cleanly to 0.
    Returns `(border_ratio, border_occupancy, isolation)`.
    """
    border = np.ones(unblurred_lum.shape, dtype=bool)
    border[_BORDER_PX:-_BORDER_PX, _BORDER_PX:-_BORDER_PX] = False
    interior = ~border
    body_level = max(float(np.percentile(unblurred_lum[interior], 95)), 0.15)
    border_ratio = float(unblurred_lum[border].mean() / body_level)
    body_thresh = max(0.35 * body_level, 0.12)
    border_occupancy = float((unblurred_lum[border] > body_thresh).mean())
    body_fg = float((unblurred_lum > body_thresh).mean())

    ratio_factor = float(np.clip((0.50 - border_ratio) / 0.38, 0.0, 1.0))
    occ_factor = float(np.clip((0.58 - border_occupancy) / 0.43, 0.0, 1.0))
    fill_hi = float(np.clip((0.82 - body_fg) / 0.27, 0.0, 1.0))
    fill_lo = float(np.clip(body_fg / 0.02, 0.0, 1.0))
    return border_ratio, border_occupancy, ratio_factor * occ_factor * fill_hi * fill_lo


def compute_principal_axis_heading(img: np.ndarray | Image.Image) -> float:
    """Deterministic body-axis heading from the silhouette's 2nd-moment principal inertia axis.

    Unlike `align_crop_to_best_axis`, this does NOT search angles to maximize bilateral symmetry,
    so stationary amorphous blobs cannot cherry-pick a lucky symmetry angle. Returns a heading in
    `[-pi, pi)` with the heavier/brighter half pointing upward after `align_crop_to_motion`.
    """
    rgb = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    rgb = rgb[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * (255.0 if rgb.max(initial=0) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    small = Image.fromarray(rgb).resize((_SIZE, _SIZE), Image.Resampling.BOX)
    x_raw = np.asarray(small, dtype=np.float32) / 255.0
    x_raw = np.maximum(x_raw - np.array(BACKGROUND, dtype=np.float32) / 255.0, 0.0)
    x = ndimage.gaussian_filter(x_raw, (1.2, 1.2, 0))
    silhouette = np.clip(x.max(axis=2) / 0.25, 0.0, 1.0)
    silhouette[silhouette < 0.2] = 0.0
    total = float(silhouette.sum())
    if total <= 1e-6:
        return -math.pi / 2.0

    coords = np.arange(_SIZE, dtype=np.float64) - (_SIZE - 1) / 2.0
    cx = float((silhouette.sum(axis=0) * coords).sum() / total)
    cy = float((silhouette.sum(axis=1) * coords).sum() / total)
    dx = coords[None, :] - cx
    dy = coords[:, None] - cy
    cxx = float((silhouette * dx * dx).sum() / total)
    cyy = float((silhouette * dy * dy).sum() / total)
    cxy = float((silhouette * dx * dy).sum() / total)
    # Major axis angle (in image coords, +x right, +y down). For a winged/wide organism, the
    # symmetry axis is often perpendicular to the wingspan, while for an elongated swimmer it is
    # along the major axis. Use the consistent major axis without symmetry cherry-picking.
    heading = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
    # Orient the brighter/heavier pole consistently along +heading using 3rd-moment skewness.
    proj = dx * math.cos(heading) + dy * math.sin(heading)
    skew = float((silhouette * (proj**3)).sum())
    if skew < 0.0:
        heading += math.pi
    return float((heading + math.pi) % math.tau - math.pi)


def align_crop_to_best_axis(
    img: Image.Image, out_size: int = 384, steps: int = 8
) -> tuple[Image.Image, float]:
    """Finds the best bilateral symmetry axis for a slow or hovering organism.

    Tests `steps` axes spanning [0, pi) (a 180-degree flip shares the same vertical mirror axis),
    then orients the brighter half upward so the canonical crop stays consistent.
    """
    best_score = -math.inf
    best_crop: Image.Image | None = None
    best_heading = -math.pi / 2.0
    for i in range(steps):
        heading = -math.pi / 2.0 + i * (math.pi / steps)
        cand = align_crop_to_motion(img, heading, out_size)
        score = compute_bilateral_symmetry(cand).raw_score
        if score > best_score:
            best_score = score
            best_crop = cand
            best_heading = heading
    assert best_crop is not None
    # Prefer the pole with slightly more mass/brightness in the upper half for consistency.
    arr = np.asarray(best_crop, dtype=np.float32)
    half = arr.shape[0] // 2
    if arr[half:].mean() > arr[:half].mean():
        flipped_heading = best_heading + math.pi
        return align_crop_to_motion(img, flipped_heading, out_size), flipped_heading
    return best_crop, best_heading


def _correlation(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> float:
    """Weighted Pearson correlation of two `(H, W, C)` images, with per-channel means removed."""
    w = weight[..., None]
    total = float(weight.sum())
    if total <= 1e-9:
        return 0.0
    a = a - (a * w).sum(axis=(0, 1)) / total
    b = b - (b * w).sum(axis=(0, 1)) / total
    va = float((w * a * a).sum()) / total
    vb = float((w * b * b).sum()) / total
    # Less than ~1.5% contrast is a flat color, and flat colors carry no evidence either way.
    if min(va, vb) < 2e-4 * a.shape[-1]:
        return 0.0
    return float((w * a * b).sum() / total / math.sqrt(va * vb))


def compute_bilateral_symmetry(img: np.ndarray | Image.Image) -> SymmetryMetrics:
    """Symmetry of a motion-aligned crop across its vertical axis, minus its radial isotropy.

    The axis passes through the silhouette's centroid: the tracker's centroid is quantized to
    coarse bins, and an off-center axis would penalize perfectly symmetric organisms. Crops that
    fill the frame or bleed heavily across the outer border are gated down via `isolation`, and
    flat-silhouette crops smoothly attenuate color-only symmetry to avoid noise spikes.
    """
    rgb = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    rgb = rgb[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * (255.0 if rgb.max(initial=0) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    small = Image.fromarray(rgb).resize((_SIZE, _SIZE), Image.Resampling.BOX)
    x_raw = np.asarray(small, dtype=np.float32) / 255.0
    x_raw = np.maximum(x_raw - np.array(BACKGROUND, dtype=np.float32) / 255.0, 0.0)
    _, border_occupancy, isolation = _crop_isolation(x_raw.max(axis=2))

    x = ndimage.gaussian_filter(x_raw, (1.2, 1.2, 0))
    # Brightest channel instead of perceptual luminance, so blue tissue counts like yellow tissue.
    silhouette = np.clip(x.max(axis=2) / 0.25, 0.0, 1.0)
    silhouette[silhouette < 0.2] = 0.0
    foreground = float((silhouette > 0.5).mean())
    if foreground < 0.005:
        return SymmetryMetrics(
            score=0.0,
            mirror=0.0,
            isotropy=0.0,
            silhouette_mirror=0.0,
            color_mirror=0.0,
            foreground_fraction=foreground,
            border_occupancy=border_occupancy,
            isolation=0.0,
        )

    coords = np.arange(_SIZE) - (_SIZE - 1) / 2.0
    cx = float((silhouette.sum(axis=0) * coords).sum() / silhouette.sum())
    cy = float((silhouette.sum(axis=1) * coords).sum() / silhouette.sum())
    planes = np.concatenate([silhouette[..., None], x * (silhouette[..., None] > 0)], axis=2)
    planes = np.stack(
        [ndimage.shift(planes[..., k], (-cy, -cx), order=1) for k in range(4)], axis=2
    )
    # Compare inside the inscribed disc only: rotated copies have no pixels beyond it.
    radius = np.hypot(coords[:, None], coords[None, :])
    disc = np.clip(_SIZE / 2.0 - radius, 0.0, 1.0)

    def compare(other: np.ndarray) -> tuple[float, float]:
        shape = _correlation(planes[..., :1], other[..., :1], disc)
        # Colors are compared where both bodies overlap, so the outline is not counted twice.
        both = disc * np.minimum(planes[..., 0], other[..., 0])
        return shape, _correlation(planes[..., 1:], other[..., 1:], both)

    mirror_shape, mirror_color = compare(planes[:, ::-1])
    turned = [
        compare(ndimage.rotate(planes, angle, axes=(0, 1), reshape=False, order=1))
        for angle in _ANGLES
    ]
    iso_shape = float(np.mean([pair[0] for pair in turned]))
    iso_color = float(np.mean([pair[1] for pair in turned]))
    shape_sym = mirror_shape - max(iso_shape, 0.0)
    color_sym = mirror_color - max(iso_color, 0.0)
    mirror = 0.5 * (mirror_shape + mirror_color)
    isotropy = 0.5 * (iso_shape + iso_color)

    # Smooth ramp prevents a cliff at shape_sym == 0 (discs fluctuate around 0) while keeping
    # flat-silhouette color noise small.
    color_weight = 0.40 * float(np.clip(shape_sym / 0.05, 0.15, 1.0))
    raw_score = 0.60 * shape_sym + color_weight * color_sym
    score = float(raw_score * isolation) + 0.0
    return SymmetryMetrics(
        score=score,
        mirror=float(mirror),
        isotropy=float(isotropy),
        silhouette_mirror=float(mirror_shape),
        color_mirror=float(mirror_color),
        foreground_fraction=foreground,
        border_occupancy=border_occupancy,
        isolation=isolation,
        silhouette_symmetry=float(shape_sym),
        color_symmetry=float(color_sym),
        raw_score=float(raw_score) + 0.0,
    )
