"""Synthetic worlds and drawings, so the unit tests need no GPU, simulator or network."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from flutterfly_eval.flm import EvalMap, Tier0Metrics
from flutterfly_eval.symmetry import BACKGROUND

BINS = 256


def gini(values: np.ndarray) -> float:
    x = np.sort(values.ravel())
    n = len(x)
    return float(((2 * np.arange(1, n + 1) - n - 1) * x).sum() / (n * x.sum())) if x.sum() else 0.0


def world(cells: list[dict] | np.ndarray, tick: int = 200, grid: int = 512, **metrics) -> EvalMap:
    """Bins cells `{x, y, vx, vy, lineage, rgb}` (world texels) like `EvalMapExtractor`."""
    density = np.zeros((BINS, BINS), np.float32)
    vx, vy = np.zeros_like(density), np.zeros_like(density)
    rgb = np.zeros((BINS, BINS, 3), np.float64)
    lineage = np.zeros((BINS, BINS), np.uint32)
    for c in cells:
        x, y = int(c["x"] % grid * BINS / grid), int(c["y"] % grid * BINS / grid)
        density[y, x] += 1
        vx[y, x] += c.get("vx", 0.0)
        vy[y, x] += c.get("vy", 0.0)
        rgb[y, x] += c.get("rgb", (255, 0, 0))
        lineage[y, x] = c.get("lineage", 1)
    n = np.maximum(density, 1)
    live = int(density.sum())
    values = {
        "tick": tick,
        "live_count": live,
        "target_pop": live,
        "mean_speed": 0.2,
        "field_gini": gini(density),
        "occupied_bin_fraction": float((density > 0).mean()),
    } | metrics
    return EvalMap(
        BINS, BINS, tick, grid, Tier0Metrics(**values), density, lineage, vx / n, vy / n,
        (rgb / n[..., None]).round().astype(np.uint8),
    )  # fmt: skip


def blob(
    cx: float,
    cy: float,
    radius: float = 18.0,
    count: int = 600,
    colors: tuple = ((255, 0, 0), (0, 0, 255)),
    seed: int = 0,
    lineage: int = 7,
    **extra,
) -> list[dict]:
    """A disc of cells whose halves have different colors."""
    rng = np.random.default_rng(seed)
    r, a = radius * np.sqrt(rng.random(count)), math.tau * rng.random(count)
    return [
        {"x": cx + dx, "y": cy + dy, "rgb": colors[int(dx > 0) % len(colors)], "lineage": lineage}
        | extra
        for dx, dy in zip(r * np.cos(a), r * np.sin(a), strict=True)
    ]


def draw_butterfly(size: int = 384, hue: tuple = (230, 60, 200)) -> Image.Image:
    """Nose up: antennae at the top, big forewings above small hindwings."""
    im = Image.new("RGB", (size, size), BACKGROUND)
    d = ImageDraw.Draw(im)
    s = size / 384.0
    for side in (-1, 1):

        def box(x0, y0, x1, y1, side=side):
            xs = sorted((192 + side * x0, 192 + side * x1))
            return [xs[0] * s, y0 * s, xs[1] * s, y1 * s]

        d.ellipse(box(6, 80, 135, 210), fill=hue)
        d.ellipse(box(6, 190, 80, 285), fill=(250, 140, 30))
        d.ellipse(box(55, 120, 85, 150), fill=(40, 230, 90))
        d.line([192 * s, 100 * s, (192 + side * 30) * s, 45 * s], fill=(90, 220, 250), width=6)
    d.ellipse([180 * s, 90 * s, 204 * s, 300 * s], fill=(80, 90, 250))
    return im


def draw_circle(size: int = 384) -> Image.Image:
    im = Image.new("RGB", (size, size), BACKGROUND)
    d = ImageDraw.Draw(im)
    c = size / 2
    d.ellipse([c - 90, c - 90, c + 90, c + 90], fill=(60, 120, 240))
    d.ellipse([c - 45, c - 45, c + 45, c + 45], fill=(60, 230, 230))
    return im


def draw_noise(size: int = 384, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (size, size), BACKGROUND)
    d = ImageDraw.Draw(im)
    for _ in range(220):
        a, u = rng.random() * math.tau, math.sqrt(rng.random())
        r = 100 * u * (0.45 + 0.75 * max(math.sin(a + 0.8), 0) + 0.55 * max(math.cos(3 * a), 0))
        x, y = size / 2 + r * math.cos(a), size / 2 + r * math.sin(a)
        color = tuple(int(v) for v in rng.integers(0, 256, 3))
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=color)
    return im


@pytest.fixture
def butterfly() -> Image.Image:
    return draw_butterfly()
