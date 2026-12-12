import math

import numpy as np
import pytest
from conftest import draw_butterfly, draw_circle, draw_noise
from PIL import Image, ImageDraw

from flutterfly_eval.symmetry import BACKGROUND, align_crop_to_motion, compute_bilateral_symmetry


def sym(image) -> float:
    return compute_bilateral_symmetry(image).score


def point_along(image: Image.Image, heading: float) -> Image.Image:
    """Turns a nose-up drawing so that its nose points along `heading` (+y down).

    Maps pixels explicitly instead of calling `Image.rotate`, so that a sign error in
    `align_crop_to_motion` cannot cancel out.
    """
    src = np.asarray(image)
    size = len(src)
    c = (size - 1) / 2
    v, u = np.mgrid[:size, :size] - c
    fwd, right = (math.cos(heading), math.sin(heading)), (-math.sin(heading), math.cos(heading))
    forward = u * fwd[0] + v * fwd[1]
    lateral = u * right[0] + v * right[1]
    sx, sy = np.rint(c + lateral).astype(int), np.rint(c - forward).astype(int)
    inside = (sx >= 0) & (sx < size) & (sy >= 0) & (sy < size)
    out = np.full_like(src, BACKGROUND)
    out[inside] = src[sy[inside], sx[inside]]
    return Image.fromarray(out)


@pytest.mark.parametrize("heading", [-0.65, 0.0, 1.0, math.pi / 2, math.pi, -2.5])
def test_alignment_puts_the_tip_of_an_arrow_at_the_top(heading):
    image = Image.new("RGB", (557, 557), BACKGROUND)
    tip = (278 + 150 * math.cos(heading), 278 + 150 * math.sin(heading))
    side = (278 - 100 * math.sin(heading), 278 + 100 * math.cos(heading))  # right-hand side
    draw = ImageDraw.Draw(image)
    draw.ellipse([tip[0] - 9, tip[1] - 9, tip[0] + 9, tip[1] + 9], fill=(255, 0, 0))
    draw.ellipse([side[0] - 9, side[1] - 9, side[0] + 9, side[1] + 9], fill=(0, 255, 0))
    out = np.asarray(align_crop_to_motion(image, heading)).astype(int)
    assert out.shape == (384, 384, 3)
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert (xs.mean(), ys.mean()) == pytest.approx((191.5, 191.5 - 150), abs=2)
    ys, xs = np.nonzero(out[..., 1] > 128)
    assert (xs.mean(), ys.mean()) == pytest.approx((191.5 + 100, 191.5), abs=2)


def test_overscan_leaves_no_filled_corners():
    white = Image.new("RGB", (557, 557), (255, 255, 255))
    assert np.asarray(align_crop_to_motion(white, 0.7)).min() == 255
    corner = align_crop_to_motion(white.resize((384, 384)), 0.7).getpixel((0, 0))
    assert corner == BACKGROUND


def test_butterfly_beats_circle_and_noise(butterfly):
    best = sym(butterfly)
    assert best > 0.35
    assert abs(sym(draw_circle())) < 0.08
    noise = [sym(draw_noise(seed=s)) for s in range(6)]
    assert max(noise) < 0.2
    assert best > max(*noise, sym(draw_circle())) + 0.25


@pytest.mark.parametrize("heading", [-0.65, 0.4, 1.9, 3.0, -2.2])
def test_alignment_recovers_the_symmetry_of_any_heading(butterfly, heading):
    turned = point_along(butterfly, heading)
    aligned = align_crop_to_motion(turned, heading)
    assert sym(aligned) == pytest.approx(sym(butterfly), abs=0.08)
    # Nose up, not down: the aligned image matches the original, not its upside-down version.
    a, b = (np.asarray(i, dtype=float) for i in (aligned, butterfly))
    assert np.abs(a - b).mean() < 0.5 * np.abs(a - b[::-1]).mean()


def test_only_the_motion_axis_counts(butterfly):
    """Flying sideways (wings front and back) must not score as bilateral symmetry."""
    assert sym(align_crop_to_motion(point_along(butterfly, 0.0), math.radians(45))) < 0.2
    assert sym(butterfly) > sym(butterfly.rotate(90, fillcolor=BACKGROUND)) + 0.25


def test_off_center_organism_keeps_its_score(butterfly):
    moved = Image.new("RGB", butterfly.size, BACKGROUND)
    moved.paste(butterfly, (22, -14))
    assert sym(moved) == pytest.approx(sym(butterfly), abs=0.06)


def test_degenerate_inputs_score_zero():
    black = np.zeros((64, 64, 3), np.uint8)
    assert compute_bilateral_symmetry(black).score == 0.0
    flat = np.full((64, 64, 3), 200, np.uint8)
    assert compute_bilateral_symmetry(flat).score == pytest.approx(0.0, abs=0.05)
    floats = np.asarray(draw_butterfly(), dtype=np.float32) / 255
    assert sym(floats) == pytest.approx(sym(draw_butterfly()), abs=1e-3)
