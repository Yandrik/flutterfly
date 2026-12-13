"""Breeds the best organism into a hero world and films it (spec.md section 8, Milestone 4)."""

from __future__ import annotations

import json
import logging
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .archive import GENOME_BANK, _replace, entry_rank_key, now_ms
from .flm import load_flm
from .search_space import CLONAL_FOUNDERS
from .sim import SimError, SimServer, read_container_meta

log = logging.getLogger(__name__)

HERO_META = "hero_meta.json"
#: The exported box is this much larger than the tracked radius, so wing tips are not cut off.
SPECIMEN_MARGIN = 1.4
#: Limits of `sim-server`: `specimen_ring_centers`, `scale_config_to_hero` and the close-up camera.
MAX_COPIES = 16
MAX_TARGET_POP = 4_194_304 - 8_192
MAX_ZOOM = 200.0


# ------------------------------------------------------------------------------------------------
# Storyboard
# ------------------------------------------------------------------------------------------------


def build_hero_storyboard(
    cx: float,
    cy: float,
    grid_size: int = 1024,
    max_zoom: float = 26.0,
    include_dome_and_brightfield: bool = True,
) -> dict:
    """Five acts in the `Storyboard` schema of crates/sim-server/src/video.rs.

    The world is a torus, so at 1x every center shows all of it; the first act uses the middle of
    the grid. Without `include_dome_and_brightfield` all acts keep the stained-glass shader.
    """
    cx, cy, middle = float(cx) % grid_size, float(cy) % grid_size, grid_size / 2
    top = min(max(float(max_zoom), 1.0), MAX_ZOOM)
    dome, brightfield = (
        ("voronoi_dome", "brightfield")
        if include_dome_and_brightfield
        else ("stained_glass", "stained_glass")
    )

    def act(t: float, x: float, y: float, zoom: float, mode: str, contours: bool) -> dict:
        return {
            "t": t,
            "cx": x,
            "cy": y,
            "zoom": zoom,
            "mode": mode,
            "contours": contours,
            "contour_opacity": 0.38,
            "bloom": 0.0 if mode == "brightfield" else 0.32,
            "exposure": 1.15,
        }

    return {
        "keyframes": [
            act(0.00, middle, middle, 1.0, "stained_glass", True),
            act(0.25, cx, cy, min(8.0, top), "stained_glass", True),
            act(0.52, cx, cy, top, "stained_glass", False),
            act(0.76, cx, cy, top, dome, False),
            act(1.00, cx, cy, max(0.85 * top, 1.0), brightfield, True),
        ]
    }


# ------------------------------------------------------------------------------------------------
# Winner and its checkpoint
# ------------------------------------------------------------------------------------------------


def load_vlm_ranking(archive_dir: Path) -> list[dict]:
    """The verdicts of `vlm-judge`, best first; empty if it has not run."""
    path = archive_dir / "vlm_judge.json"
    return json.loads(path.read_text())["ranking"] if path.exists() else []


def pick_winner(archive_dir: Path, exp_id: str | None = None) -> dict:
    """The `archive.json` row to breed: `exp_id`, or else the best one with an organism.

    Entries with a stored checkpoint come first, as the others must be simulated again. Among
    them the VLM's ranking decides, and the butterfly score where the VLM judged none.
    """
    entries = json.loads((archive_dir / "archive.json").read_text())["entries"]
    if exp_id is not None:
        for entry in entries:
            if entry["exp_id"] == exp_id:
                return entry
        raise ValueError(f"{archive_dir / 'archive.json'} has no entry {exp_id}")

    with_organism = [e for e in entries if e.get("best_roi")]
    active = [e for e in with_organism if e["status"] == "active"]
    stored = [e for e in active if e.get("checkpoint_id")]
    candidates = stored or active or with_organism
    if not candidates:
        raise ValueError(f"no entry of {archive_dir / 'archive.json'} has a tracked organism")
    by_id = {e["exp_id"]: e for e in candidates}
    for verdict in load_vlm_ranking(archive_dir):
        if verdict["exp_id"] in by_id:
            return by_id[verdict["exp_id"]]
    return max(candidates, key=entry_rank_key)


def specimen_region(entry: dict) -> tuple[float, float, float]:
    """`(cx, cy, radius)` of the export box in world texels, inside what `sim-server` accepts."""
    roi, grid = entry.get("best_roi"), entry["grid_size"]
    if not roi:
        raise ValueError(f"{entry['exp_id']} has no tracked organism to breed")
    radius = min(max(roi["radius"] * SPECIMEN_MARGIN, 4.0), 0.45 * grid)
    return roi["cx"] % grid, roi["cy"] % grid, radius


def replay_config(entry: dict) -> dict:
    return entry["config"] | {"seed": entry["seed"]}


def genome_bank_candidates(archive_dir: Path, entry: dict) -> list[Path | None]:
    """What may have seeded the run, most likely first; `None` means no genome bank.

    Only legacy entries need the parent-bank heuristic.
    """
    if entry.get("used_founder_bank") is not None:
        if entry["used_founder_bank"]:
            return [archive_dir / "runs" / entry["exp_id"] / "founders.flgb"]
        return [None]
    if not entry.get("parent_exp_id"):
        return [None]
    bank = archive_dir / "runs" / entry["parent_exp_id"] / "genomes.flgb"
    if not bank.exists():
        return [None]
    config = entry["config"]
    if config["init_mode"] == "clonal":
        return [bank, None]
    if config["initial_pop"] == CLONAL_FOUNDERS:
        return [bank]
    if config["initial_pop"] == round(0.72 * config["target_pop"]):
        return [None]
    return [bank, None]


def _regenerate_checkpoint(
    archive_dir: Path, entry: dict, target: Path, scratch: Path, sim: SimServer, gpu: int
) -> None:
    """Replays the archived run up to its final tick. Replays are exact on the same GPU model."""
    tick = entry["tick"]
    config_path = scratch / "config.json"
    config_path.write_text(json.dumps(replay_config(entry)))
    for i, bank in enumerate(genome_bank_candidates(archive_dir, entry)):
        if bank is not None and not bank.is_file():
            raise FileNotFoundError(f"Missing archived founder bank: {bank}")
        run_dir = scratch / f"run{i}"
        sim.run_trial(
            config_path,
            run_dir,
            gpu=gpu,
            ticks=tick,
            eval_interval=tick,
            macro_interval=0,
            keep_checkpoints=1,
            genome_bank=bank,
        )
        checkpoint = run_dir / f"ckpt_t{tick:06}.flf"
        if not checkpoint.exists():
            continue  # The run ended early, so it is not the archived one.
        if expected := entry.get("initial_state_hash"):
            digest = run_dir / "initial_state_hash.txt"
            if not digest.exists() or digest.read_text().strip() != expected:
                raise SimError(f"Replay of {entry['exp_id']} failed tick-zero verification")
        metrics = load_flm(run_dir / f"eval_t{tick:06}.flm").metrics
        if all(
            math.isclose(getattr(metrics, key), entry[key], rel_tol=1e-6)
            for key in ("live_count", "field_gini", "mean_speed")
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            # Renamed into place, because sim-server may list this directory at any time.
            partial = target.with_name(f".{target.name}.tmp")
            shutil.move(checkpoint, partial)
            partial.replace(target)
            return
    raise SimError(
        f"replaying {entry['exp_id']} did not reproduce the archived world, so its organism is not "
        f"where it was found; replay it on the original GPU model ({entry['adapter_name']}) with "
        "unchanged compute shaders"
    )


def ensure_checkpoint(
    archive_dir: Path, checkpoints_dir: Path, entry: dict, out_dir: Path, sim: SimServer, gpu: int
) -> tuple[Path, bool]:
    """The entry's full checkpoint, and whether it had to be simulated again."""
    name = entry.get("checkpoint_id") or f"{entry['exp_id']}_t{entry['tick']:06}.flf"
    path = checkpoints_dir / name
    if path.exists():
        meta = read_container_meta(path)
        if (meta["seed"], meta["tick"]) != (entry["seed"], entry["tick"]):
            raise ValueError(
                f"{path} is from another run (seed {meta['seed']}, tick {meta['tick']}); pass the "
                "--checkpoints-dir that belongs to this archive"
            )
        return path, False
    log.info("%s is not stored, simulating %s again", path, entry["exp_id"])
    with tempfile.TemporaryDirectory(prefix=".replay-", dir=out_dir) as scratch:
        _regenerate_checkpoint(archive_dir, entry, path, Path(scratch), sim, gpu)
    return path, True


# ------------------------------------------------------------------------------------------------
# Breeding
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HeroResult:
    exp_id: str
    source_checkpoint: Path
    #: The source checkpoint was missing and has been simulated again.
    regenerated: bool
    specimen: Path
    hero_checkpoint: Path
    preview: Path
    storyboard: Path
    meta: Path
    video: Path | None


def run_breed_hero(
    archive_dir: Path,
    checkpoints_dir: Path,
    out_dir: Path,
    sim: SimServer,
    *,
    exp_id: str | None = None,
    gpu: int = 0,
    grid_size: int = 1024,
    target_pop: int = 1_000_000,
    copies: int = 4,
    warmup_ticks: int = 120,
    use_genome_bank: bool = False,
    render_video: bool = True,
    frames: int = 360,
    fps: int = 60,
    width: int = 1080,
    height: int = 1080,
    supersample: bool = True,
    follow_roi: bool = True,
    max_zoom: float = 26.0,
    crf: int = 16,
) -> HeroResult:
    """Exports the winner, breeds it into a hero world and films it.

    `hero_meta.json` is written to `out_dir` and to `archive_dir`, where the report looks for it.
    """
    if not 1 <= copies <= MAX_COPIES:
        raise ValueError(f"copies must be in 1..{MAX_COPIES}, got {copies}")
    if not 1 <= target_pop <= MAX_TARGET_POP:
        raise ValueError(f"target_pop must be in 1..{MAX_TARGET_POP}, got {target_pop}")
    if grid_size < 64 or grid_size % 8:
        raise ValueError(f"grid_size must be a multiple of 8 and at least 64, got {grid_size}")
    bank = archive_dir / GENOME_BANK if use_genome_bank else None
    if bank and not bank.exists():
        raise FileNotFoundError(f"{bank} does not exist")

    entry = pick_winner(archive_dir, exp_id)
    cx, cy, radius = specimen_region(entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    source, regenerated = ensure_checkpoint(archive_dir, checkpoints_dir, entry, out_dir, sim, gpu)

    specimen, hero = out_dir / "specimen.flsp", out_dir / "hero.flf"
    preview, storyboard = out_dir / "hero_preview_6x.png", out_dir / "storyboard.json"
    log.info("Breeding %d x %s into %d cells", copies, entry["exp_id"], target_pop)
    sim.export_specimen(source, cx, cy, radius, specimen, gpu)
    # The checkpoint holds the complete physics of the source world.
    sim.breed_hero(
        specimen,
        source,
        hero,
        preview_png=preview,
        gpu=gpu,
        grid_size=grid_size,
        target_pop=target_pop,
        copies=copies,
        warmup_ticks=warmup_ticks,
        genome_bank=bank,
    )

    # `breed-hero` puts the first copy in the middle of the world.
    center = grid_size / 2
    shots = build_hero_storyboard(center, center, grid_size, max_zoom)
    storyboard.write_text(json.dumps(shots, indent=1, allow_nan=False))

    meta = {
        "format_version": 1,
        "created_unix_ms": now_ms(),
        "exp_id": entry["exp_id"],
        "source_checkpoint": source.name,
        "source_regenerated": regenerated,
        "source_seed": entry["seed"],
        "source_tick": entry["tick"],
        "butterfly_score": entry["butterfly_score"],
        "specimen_region": {"cx": cx, "cy": cy, "radius": radius},
        "grid_size": grid_size,
        "target_pop": target_pop,
        "copies": copies,
        "warmup_ticks": warmup_ticks,
        "genome_bank": use_genome_bank,
        "gpu": gpu,
        # The files below are in this directory.
        "directory": str(out_dir.resolve()),
        "specimen": specimen.name,
        "hero_checkpoint": hero.name,
        "preview": preview.name,
        "storyboard": storyboard.name,
        "video": None,
    }

    def write_meta() -> None:
        data = json.dumps(meta, indent=1, allow_nan=False).encode()
        for directory in {out_dir.resolve(), archive_dir.resolve()}:
            _replace(directory / HERO_META, data)

    write_meta()
    video = None
    if render_video:
        video = out_dir / "hero_showcase.mp4"
        log.info("Rendering %d frames to %s", frames, video)
        sim.render_video(
            hero,
            video,
            gpu=gpu,
            frames=frames,
            fps=fps,
            width=width,
            height=height,
            supersample=supersample,
            cx=center,
            cy=center,
            follow_roi=follow_roi,
            storyboard=storyboard,
            crf=crf,
        )
        meta["video"] = video.name
        meta["video_settings"] = {
            "frames": frames, "fps": fps, "width": width, "height": height,
            "supersample": supersample, "follow_roi": follow_roi, "crf": crf,
        }  # fmt: skip
        write_meta()
    return HeroResult(
        entry["exp_id"], source, regenerated, specimen, hero, preview, storyboard,
        out_dir / HERO_META, video,
    )  # fmt: skip
