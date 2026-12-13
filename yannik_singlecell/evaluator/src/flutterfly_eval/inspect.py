"""Contact sheets for judging the lifeform finder by eye.

`inspect_run` tracks one finished run directory (eval maps plus checkpoints) and draws every
tracked organism as one row: its scores, the eval-map view of every snapshot of the track with the
body mask outlined, and the rendered crop of every snapshot that still has a checkpoint. Ranking
errors, tracker jumps and false fission events are visible at a glance in these sheets; nothing
here feeds back into scoring.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .flm import EvalMap, load_flm_sequence
from .roi import RoiConfig, TrackedROI, track_rois
from .scoring import annotate_replication
from .sim import CropRequest, SimServer

THUMB = 112
CROP = 160
LABEL_WIDTH = 250
_BG = (3, 5, 9)


def eval_thumbnail(
    em: EvalMap, cx: float, cy: float, half_extent: float, mask: np.ndarray | None, size: int = THUMB
) -> Image.Image:
    """The eval map around `(cx, cy)` (world texels), body mask outlined in white."""
    bin_size = em.grid_size / em.width
    half = max(4, math.ceil(half_extent / bin_size))
    cols = (np.arange(-half, half + 1) + int(cx / bin_size)) % em.width
    rows = (np.arange(-half, half + 1) + int(cy / bin_size)) % em.height
    window = np.ix_(rows, cols)
    density = em.density[window]
    reference = max(float(np.percentile(em.density, 99.0)), 1e-3)
    gain = np.clip(density / reference, 0.0, 1.0) ** 0.5
    rgb = (em.rgb[window].astype(np.float32) * gain[..., None]).clip(0, 255).astype(np.uint8)
    if mask is not None and len(mask):
        body = np.zeros(em.width * em.height, dtype=bool)
        body[mask] = True
        body = body.reshape(em.height, em.width)[window]
        edge = body & ~ndimage.binary_erosion(body, border_value=1)
        rgb[edge] = (255, 255, 255)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)


def describe(roi: TrackedROI) -> list[str]:
    b = roi.lifeform_breakdown
    lines = [
        f"LIFEFORM {roi.lifeform_score:.3f}",
        f"persist {roi.persistence}  r={roi.radius:.0f} ext={roi.extent:.0f} m={roi.mass:.0f}",
        f"pers {b.persistence_score:.2f} CONS {b.body_consistency:.2f} (iou {b.shape_iou:.2f} lay {b.layout_similarity:.2f})",
        f"COH {b.cohesion:.2f} stab {b.body_stability_score:.2f}",
        f"DIST {b.distinctness_score:.2f} (sal {b.density_saliency:.2f} col {b.color_contrast_vs_surround:.2f})",
        f"organ {b.multi_organ_score:.2f} repl {b.replication_score:.2f} agen {b.agency_dynamics_score:.2f}",
        f"morph {b.morphology_score:.2f} colors {roi.color_regions} purity {roi.lineage_purity:.2f}",
        f"young {b.young_cell_share:.2f} keep {b.mass_retention:.2f} disp {roi.displacement:.0f}",
    ]
    for event in b.fission_events:
        masses = "+".join(f"{m:.0f}" for m in event["child_masses"])
        lines.append(f"{event['mode']} t={event['tick']} {event['parent_mass']:.0f}->{masses}")
    return lines


def inspect_run(
    run_dir: Path,
    sim: SimServer,
    out_dir: Path,
    *,
    config: RoiConfig = RoiConfig(),
    track_window: int = 10,
    top_k: int = 12,
    gpu: int = 0,
    name: str | None = None,
) -> list[dict]:
    """Writes `<name>.png` and `<name>.json` into `out_dir`; returns one dict per organism."""
    out_dir.mkdir(parents=True, exist_ok=True)
    name = name or run_dir.name
    maps = load_flm_sequence(run_dir)[-track_window:]
    by_tick = {m.tick: m for m in maps}
    checkpoints = {int(p.stem.split("_t")[1]): p for p in run_dir.glob("ckpt_t*.flf")}
    rois = track_rois(maps, config, top_k=top_k) if maps else []
    annotate_replication(rois, checkpoints, maps[0].width if maps else 256)
    rois.sort(key=lambda r: r.lifeform_score, reverse=True)

    crop_dir = out_dir / f"{name}_crops"
    crop_dir.mkdir(exist_ok=True)
    requests: list[CropRequest] = []
    for i, roi in enumerate(rois):
        zoom = roi.zoom * 1.45  # The scoring crops are over-scanned for rotation; these are not.
        for tick, cx, cy in roi.trajectory:
            if tick in checkpoints:
                requests.append(
                    CropRequest(checkpoints[tick], cx, cy, zoom, crop_dir / f"roi{i}_t{tick:06}.png", CROP)
                )
    if requests:
        sim.render_crops(requests, crop_dir / "crops.json", gpu)

    ticks = [m.tick for m in maps]
    row_h = THUMB + CROP + 6
    width = LABEL_WIDTH + len(ticks) * CROP
    macro = _macro_panel(run_dir, rois, maps[-1].grid_size if maps else 1, width)
    sheet = Image.new("RGB", (width, macro.height + max(len(rois), 1) * row_h), _BG)
    sheet.paste(macro, (0, 0))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=11)
    for i, roi in enumerate(rois):
        top = macro.height + i * row_h
        draw.line([(0, top), (width, top)], (60, 70, 90), 1)
        for k, line in enumerate([f"#{i} {name}", *describe(roi)]):
            draw.text((4, top + 4 + 13 * k), line, (215, 222, 235), font)
        track = {tick: (cx, cy, mask) for (tick, cx, cy), mask in zip(roi.trajectory, roi.masks, strict=True)}
        for column, tick in enumerate(ticks):
            if tick not in track:
                continue
            cx, cy, mask = track[tick]
            x = LABEL_WIDTH + column * CROP
            thumb = eval_thumbnail(by_tick[tick], cx, cy, 1.12 * roi.extent, mask)
            sheet.paste(thumb, (x + (CROP - THUMB) // 2, top + 2))
            crop_path = crop_dir / f"roi{i}_t{tick:06}.png"
            if crop_path.exists():
                with Image.open(crop_path) as crop:
                    sheet.paste(crop.convert("RGB").resize((CROP, CROP)), (x, top + THUMB + 4))
            draw.text((x + 3, top + 2), f"t={tick}", (160, 170, 190), font)
    if not rois:
        draw.text((4, macro.height + 4), f"{name}: no tracked organisms", (215, 222, 235), font)
    sheet.save(out_dir / f"{name}.png")
    records = [roi.to_json() | {"rank": i, "run": name} for i, roi in enumerate(rois)]
    (out_dir / f"{name}.json").write_text(json.dumps(records, indent=1))
    events = [e for r in records for e in r["lifeform_breakdown"]["fission_events"]]
    if events:
        fission_strips(run_dir, sim, out_dir, events, grid=float(maps[-1].grid_size), gpu=gpu, name=name)
    return records


def _macro_panel(run_dir: Path, rois: Sequence[TrackedROI], grid: float, width: int) -> Image.Image:
    """The newest whole-world image with every organism circled and numbered."""
    side = 384
    panel = Image.new("RGB", (width, side), _BG)
    macros = sorted(run_dir.glob("macro_t*.png"))
    if not macros:
        return panel
    with Image.open(macros[-1]) as image:
        world = image.convert("RGB").resize((side, side))
    draw = ImageDraw.Draw(world)
    font = ImageFont.load_default(size=13)
    scale = side / grid
    for i, roi in enumerate(rois):
        x, y, r = roi.cx * scale, roi.cy * scale, max(roi.extent * scale, 4.0)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255), width=1)
        draw.text((x + r + 2, y - 7), str(i), (255, 255, 255), font)
    panel.paste(world, (0, 0))
    return panel


def fission_strips(
    run_dir: Path,
    sim: SimServer,
    out_dir: Path,
    events: Sequence[dict],
    *,
    grid: float,
    gpu: int = 0,
    name: str | None = None,
    size: int = 224,
) -> Path | None:
    """One row per fission event: the same fixed view before the split and in the snapshots after.

    The view is centered on the parent's position before the split and wide enough to hold both
    daughters, so a real division shows one body, then two, in the same place.
    """
    name = name or run_dir.name
    checkpoints = {int(p.stem.split("_t")[1]): p for p in run_dir.glob("ckpt_t*.flf")}
    ticks = sorted(checkpoints)
    unique = {(e["tick"], tuple(e["parent_xy"])): e for e in events}
    rows: list[tuple[dict, list[tuple[int, Path]]]] = []
    requests: list[CropRequest] = []
    crop_dir = out_dir / f"{name}_fission"
    for k, event in enumerate(unique.values()):
        shown = [t for t in ticks if event["prev_tick"] <= t][:5]
        if event["prev_tick"] not in checkpoints or len(shown) < 2:
            continue
        crop_dir.mkdir(parents=True, exist_ok=True)
        half = 0.75 * event["separation"] + 1.8 * event["parent_radius"]
        zoom = grid / (2.0 * half)
        cx, cy = event["parent_xy"]
        frames = []
        for tick in shown:
            path = crop_dir / f"event{k}_t{tick:06}.png"
            requests.append(CropRequest(checkpoints[tick], cx, cy, zoom, path, size))
            frames.append((tick, path))
        rows.append((event, frames))
    if not rows:
        return None
    sim.render_crops(requests, crop_dir / "crops.json", gpu)
    sheet = Image.new("RGB", (LABEL_WIDTH + 5 * size, len(rows) * size), _BG)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=11)
    for i, (event, frames) in enumerate(rows):
        masses = " + ".join(f"{m:.0f}" for m in event["child_masses"])
        lines = [
            f"{name} {event['mode']}",
            f"split between t={event['prev_tick']} and t={event['tick']}",
            f"{event['parent_mass']:.0f} cells -> {masses}",
            f"daughters {event['separation']:.0f} texels apart",
        ]
        for k, line in enumerate(lines):
            draw.text((4, i * size + 4 + 13 * k), line, (215, 222, 235), font)
        for j, (tick, path) in enumerate(frames):
            with Image.open(path) as crop:
                sheet.paste(crop.convert("RGB").resize((size, size)), (LABEL_WIDTH + j * size, i * size))
            draw.text((LABEL_WIDTH + j * size + 4, i * size + 4), f"t={tick}", (235, 235, 245), font)
    out = out_dir / f"{name}_fission.png"
    sheet.save(out)
    return out
