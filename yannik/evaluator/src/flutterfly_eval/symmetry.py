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


@dataclass(frozen=True)
class SymmetryMetrics:
    #: `mirror - max(isotropy, 0)`: ~0 for discs and noise, high for left/right body plans.
    score: float
    #: Correlation with the left/right mirror image, over silhouette and color.
    mirror: float
    #: Mean correlation with copies rotated by 45, 90 and 135 degrees.
    isotropy: float
    silhouette_mirror: float
    color_mirror: float
    foreground_fraction: float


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
    coarse bins, and an off-center axis would penalize perfectly symmetric organisms.
    """
    rgb = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    rgb = rgb[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * (255.0 if rgb.max(initial=0) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    small = Image.fromarray(rgb).resize((_SIZE, _SIZE), Image.Resampling.BOX)
    x = np.asarray(small, dtype=np.float32) / 255.0
    x = np.maximum(x - np.array(BACKGROUND, dtype=np.float32) / 255.0, 0.0)
    x = ndimage.gaussian_filter(x, (1.2, 1.2, 0))

    # Brightest channel instead of perceptual luminance, so blue tissue counts like yellow tissue.
    silhouette = np.clip(x.max(axis=2) / 0.25, 0.0, 1.0)
    silhouette[silhouette < 0.2] = 0.0
    foreground = float((silhouette > 0.5).mean())
    if foreground < 0.005:
        return SymmetryMetrics(0.0, 0.0, 0.0, 0.0, 0.0, foreground)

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
    mirror = 0.5 * (mirror_shape + mirror_color)
    isotropy = float(np.mean(turned))
    return SymmetryMetrics(
        score=mirror - max(isotropy, 0.0),
        mirror=mirror,
        isotropy=isotropy,
        silhouette_mirror=mirror_shape,
        color_mirror=mirror_color,
        foreground_fraction=foreground,
    )
