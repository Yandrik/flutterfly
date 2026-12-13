"""`flutterfly-eval` command line (100% local GPU/CPU discovery, DNA Lab & finetuning)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

from .search_space import (
    CLONAL_FOUNDERS,
    GRID_SIZE,
    MAX_TARGET_POP,
    MIN_TARGET_POP,
    SearchSpace,
    load_preset_config,
    load_preset_overrides,
    parse_override,
)
from .sim import _REPO, DEFAULT_SIM_SERVER, SimError, SimServer
from .steering import OBJECTIVES


def _gpu_list(text: str) -> list[int]:
    try:
        gpus = list(dict.fromkeys(int(part) for part in text.split(",") if part.strip()))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected indices like 0,1,2, got {text!r}") from None
    if not gpus or min(gpus) < 0:
        raise argparse.ArgumentTypeError(f"expected indices like 0,1,2, got {text!r}")
    return gpus


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _non_negative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def build_parser() -> argparse.ArgumentParser:
    formatter = argparse.ArgumentDefaultsHelpFormatter
    parser = argparse.ArgumentParser(prog="flutterfly-eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    switch = argparse.BooleanOptionalAction

    clip = argparse.ArgumentParser(add_help=False)
    clip.add_argument("--sim-server", type=Path, default=DEFAULT_SIM_SERVER)
    clip.add_argument("--clip-model", help="open_clip model (default: ViT-B-16-SigLIP)")
    clip.add_argument("--clip-pretrained", help="open_clip weights (default: webli)")
    clip.add_argument("--device", default="auto", help="auto, cuda (also ROCm), cuda:1, mps or cpu")

    # -- sweep -----------------------------------------------------------------------------------
    sweep = commands.add_parser(
        "sweep",
        parents=[clip],
        formatter_class=formatter,
        help="Behavior-First local-GPU discovery sweep with adjacent-idea DNA merging",
    )
    sweep.add_argument("--gpus", type=_gpu_list, default=[0], help="sim-server GPU indices")
    sweep.add_argument(
        "--workers-per-gpu", type=_positive, default=1, help="parallel trials per GPU"
    )
    sweep.add_argument("--trials", type=_positive, default=100, help="trials to add to the archive")
    sweep.add_argument("--ticks", type=_positive, default=4000)
    sweep.add_argument("--eval-interval", type=_positive, default=200)
    sweep.add_argument("--macro-interval", type=_positive, default=800)
    sweep.add_argument(
        "--preset-json",
        type=Path,
        default=None,
        help="optional base SimConfig JSON or .flf checkpoint (supports Approach A/B/C knobs)",
    )
    sweep.add_argument(
        "--grid-size",
        type=_positive,
        default=argparse.SUPPRESS,
        help=f"world grid resolution, multiple of 8 >= 64 (default: {GRID_SIZE})",
    )
    sweep.add_argument(
        "--target-pop",
        type=_positive,
        default=argparse.SUPPRESS,
        help="fixed target cell population for every trial (default: swept)",
    )
    sweep.add_argument(
        "--min-target-pop",
        type=_positive,
        default=argparse.SUPPRESS,
        help=f"lower bound of swept target_pop (default: {MIN_TARGET_POP})",
    )
    sweep.add_argument(
        "--max-target-pop",
        type=_positive,
        default=argparse.SUPPRESS,
        help=f"upper bound of swept target_pop (default: {MAX_TARGET_POP})",
    )
    sweep.add_argument(
        "--max-cells",
        type=_positive,
        default=argparse.SUPPRESS,
        help="fixed-slot cell capacity N_max (default: auto ~1.28 * target_pop)",
    )
    sweep.add_argument(
        "--initial-pop",
        type=_positive,
        default=argparse.SUPPRESS,
        help="fixed initial live cells for all modes (default: clonal-founders or 0.72 * target)",
    )
    sweep.add_argument(
        "--clonal-founders",
        type=_positive,
        default=CLONAL_FOUNDERS,
        help="initial live cells for clonal / genome-seeded trials",
    )
    sweep.add_argument(
        "--cell-diameter",
        type=float,
        default=argparse.SUPPRESS,
        help="cell diameter in fine texels (default: 1.0)",
    )
    sweep.add_argument(
        "--init-mode",
        choices=("clonal", "uniform"),
        default=argparse.SUPPRESS,
        help="pin init_mode instead of searching it (default: swept)",
    )
    sweep.add_argument(
        "--sensor-frame",
        choices=("polarity", "cartesian"),
        default=argparse.SUPPRESS,
        help="pin sensor_frame instead of searching it (default: swept)",
    )
    sweep.add_argument(
        "--set",
        dest="sim_overrides",
        action="append",
        default=argparse.SUPPRESS,
        metavar="KEY=VALUE",
        help="override any SimConfig field including Approach A/B/C extensions (repeatable)",
    )
    sweep.add_argument(
        "--ranges",
        type=Path,
        default=None,
        metavar="JSON",
        help="JSON object of search ranges replacing those of search_ranges.json, e.g. "
        '{"motor_strength": [0.1, 0.3], "predation": [true, false]}, or a settings file '
        "exported from the dashboard (its ranges and energy source; --set wins)",
    )
    sweep.add_argument(
        "--materials",
        action=switch,
        default=None,
        help="turn minerals, materials & crafting on in every trial and also search the "
        "materials.* ranges of search_ranges.json (default: on for --objective crafter, for "
        "materials.* ranges, or a settings file with \"materials\": true; otherwise off)",
    )
    sweep.add_argument(
        "--dense",
        action="store_true",
        help="connect every neuron to all others instead of at most 32",
    )
    sweep.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    sweep.add_argument("--checkpoints-dir", type=Path, default=_REPO / "checkpoints")
    sweep.add_argument("--work-dir", type=Path, default=Path("/dev/shm/flutterfly_work"))
    sweep.add_argument("--explore-trials", type=int, default=32, help="initial Sobol trials")
    sweep.add_argument(
        "--max-checkpoints",
        type=int,
        default=100,
        help="entries that keep their full .flf checkpoints (about 45 MB each for small worlds), besides those "
        "steer.json keeps; active entries by merit first, then retired ones",
    )
    sweep.add_argument(
        "--mid-checkpoint",
        type=float,
        default=0.5,
        metavar="SHARE",
        help="also keep a checkpoint after this share of each run for the same entries (0 = off)",
    )
    sweep.add_argument(
        "--final-image-size",
        type=int,
        default=4096,
        metavar="PX",
        help="edge of a high-resolution image of the whole world saved for admitted runs (0 = off)",
    )
    sweep.add_argument(
        "--novelty-threshold", type=float, default=0.08, help="cosine distance of a new niche"
    )
    sweep.add_argument("--seed", type=int, default=0, help="seed of the search itself")
    sweep.add_argument(
        "--track-window", type=_positive, default=10, help="newest eval maps used for tracking"
    )
    sweep.add_argument(
        "--merge-fraction",
        type=float,
        default=0.35,
        help="fraction of evolutionary trials that perform adjacent-idea DNA merges",
    )
    sweep.add_argument(
        "--lawn-aware",
        action=switch,
        default=True,
        help="detect distinct organisms even inside sparse or dense background lawns",
    )
    sweep.add_argument(
        "--objective",
        choices=tuple(OBJECTIVES),
        default="lifeform",
        help="what to optimize; an objective in the archive's steer.json takes precedence",
    )
    sweep.add_argument("--min-persistence", type=_positive, default=3)
    sweep.add_argument("--min-lineage-purity", type=float, default=0.35)
    sweep.add_argument("--max-void-ratio", type=float, default=0.20)
    sweep.add_argument(
        "--min-void-empty",
        type=float,
        default=0.50,
        help="minimum empty-void bin share around an organism when --no-lawn-aware",
    )
    sweep.add_argument("--min-color-regions", type=int, default=1)
    sweep.add_argument("--min-radius", type=float, default=4.0)
    sweep.add_argument("--max-radius", type=float, default=90.0)
    sweep.add_argument("--min-mass", type=float, default=100.0, help="live cells per organism")

    # -- harvest-dna -----------------------------------------------------------------------------
    harvest = commands.add_parser(
        "harvest-dna",
        formatter_class=formatter,
        help="harvest organism-mask DNA directly from a .flf checkpoint into a .flgb bank",
    )
    harvest.add_argument("--checkpoint", type=Path, required=True, help="source .flf checkpoint")
    harvest.add_argument("--output", type=Path, required=True, help="output .flgb genome bank")
    harvest.add_argument("--cx", type=float, default=None, help="organism center x (world texels)")
    harvest.add_argument("--cy", type=float, default=None, help="organism center y (world texels)")
    harvest.add_argument(
        "--radius", type=float, default=None, help="organism mask radius (world texels)"
    )
    harvest.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="run dir with eval_t*.flm maps to auto-detect top lifeform(s)",
    )
    harvest.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="archive dir to look up best_roi for --exp-id",
    )
    harvest.add_argument("--exp-id", default=None, help="archive entry ID for --archive-dir")
    harvest.add_argument(
        "--top-k", type=_positive, default=1, help="number of auto-detected organisms to harvest"
    )
    harvest.add_argument("--max-genomes", type=_positive, default=512)
    harvest.add_argument("--mask-scale", type=float, default=1.15)
    harvest.add_argument(
        "--hidden-out",
        type=Path,
        default=None,
        help="optional .npz sidecar saving harvested hidden states & relative cell positions",
    )

    # -- merge-dna -------------------------------------------------------------------------------
    merge = commands.add_parser(
        "merge-dna",
        formatter_class=formatter,
        help="merge 2+ organism .flgb packs via symbiotic co-seeding or Hungarian neural crossover",
    )
    merge.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="2 or more input .flgb genome banks",
    )
    merge.add_argument("--output", type=Path, required=True, help="output merged .flgb bank")
    merge.add_argument(
        "--mode",
        choices=("crossover", "symbiotic", "hybrid"),
        default="crossover",
        help="crossover (Hungarian-aligned 2-parent), symbiotic (2-4+ species), or hybrid",
    )
    merge.add_argument(
        "--proportions",
        default=None,
        help="comma-separated species weights for symbiotic mode (e.g. 0.5,0.5)",
    )
    merge.add_argument("--max-genomes", type=_positive, default=512)
    merge.add_argument("--hybrid-fraction", type=float, default=0.65)
    merge.add_argument("--mutation-rate", type=float, default=0.04)
    merge.add_argument("--mutation-sigma", type=float, default=2.5)
    merge.add_argument("--seed", type=int, default=0)

    # -- finetune --------------------------------------------------------------------------------
    ft = commands.add_parser(
        "finetune",
        parents=[clip],
        formatter_class=formatter,
        help="outer-loop DNA evolution on locked/curriculum physics optimizing lifeform or butterfly",
    )
    ft.add_argument(
        "--config",
        type=Path,
        required=True,
        help="locked world physics SimConfig JSON or .flf checkpoint",
    )
    ft.add_argument(
        "--seed-dna",
        type=Path,
        nargs="+",
        required=True,
        help="one or more harvested .flgb organism DNA packs",
    )
    ft.add_argument("--out-dir", type=Path, required=True, help="output directory for champion DNA")
    ft.add_argument("--work-dir", type=Path, default=Path("/dev/shm/flutterfly_finetune"))
    ft.add_argument("--gpus", type=_gpu_list, default=[0], help="sim-server GPU indices")
    ft.add_argument("--generations", type=_positive, default=5)
    ft.add_argument("--population", type=_positive, default=6)
    ft.add_argument("--elites", type=_positive, default=2)
    ft.add_argument("--ticks", type=_positive, default=4000)
    ft.add_argument("--eval-interval", type=_positive, default=200)
    ft.add_argument("--macro-interval", type=_positive, default=800)
    ft.add_argument(
        "--objective",
        choices=("lifeform", "butterfly"),
        default="lifeform",
        help="target objective (butterfly is ALWAYS gated on lifeform_score)",
    )
    ft.add_argument("--min-lifeform-gate", type=float, default=0.25)
    ft.add_argument(
        "--curriculum",
        action="append",
        default=[],
        metavar="KEY:START:END",
        help="ramp a scarcity/physics parameter linearly across generations (repeatable)",
    )
    ft.add_argument(
        "--set",
        dest="sim_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override any SimConfig field on top of --config (repeatable)",
    )
    ft.add_argument("--mutation-rate", type=float, default=0.05)
    ft.add_argument("--mutation-sigma", type=float, default=3.0)
    ft.add_argument("--max-genomes", type=_positive, default=512)
    ft.add_argument("--track-window", type=_positive, default=10)
    ft.add_argument(
        "--eval-seeds",
        type=_positive,
        default=3,
        help="worlds each candidate is run in per generation; its fitness is the mean",
    )
    ft.add_argument("--seed", type=int, default=0)

    inspect = commands.add_parser(
        "inspect",
        formatter_class=formatter,
        help="contact sheet of every tracked organism of one run, for judging the finder by eye",
    )
    inspect.add_argument("--sim-server", type=Path, default=DEFAULT_SIM_SERVER)
    source = inspect.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run-dir", type=Path, help="finished run: eval_t*.flm, ckpt_t*.flf and macro_t*.png"
    )
    source.add_argument(
        "--config", type=Path, help="SimConfig JSON to simulate first (10 checkpoints are kept)"
    )
    inspect.add_argument("--out-dir", type=Path, required=True)
    inspect.add_argument("--gpu", type=int, default=0)
    inspect.add_argument("--ticks", type=_positive, default=4000)
    inspect.add_argument("--eval-interval", type=_positive, default=200)
    inspect.add_argument("--track-window", type=_positive, default=10)
    inspect.add_argument("--top-k", type=_positive, default=12)

    # -- existing commands -----------------------------------------------------------------------
    verify = commands.add_parser(
        "verify-synthetic",
        parents=[clip],
        formatter_class=formatter,
        help="run the Milestone 3 gate",
    )
    verify.add_argument("--gpu", type=int, default=0, help="sim-server GPU index")
    verify.add_argument("--out-dir", type=Path, required=True)

    judge = commands.add_parser(
        "vlm-judge", formatter_class=formatter, help="legacy optional VLM captioner (not Tier 1)"
    )
    judge.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    judge.add_argument("--top", type=_positive, default=30)
    judge.add_argument("--duel-rounds", type=int, default=3)
    judge.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    judge.add_argument("--model", required=True, help="vision model name at that endpoint")

    hero = commands.add_parser(
        "breed-hero", formatter_class=formatter, help="breed the best organism and film it"
    )
    hero.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    hero.add_argument("--checkpoints-dir", type=Path, default=_REPO / "checkpoints")
    hero.add_argument("--sim-server", type=Path, default=DEFAULT_SIM_SERVER)
    hero.add_argument("--out-dir", type=Path, help="(default: hero/ in the archive directory)")
    hero.add_argument("--exp-id", help="entry to breed (default: the best one)")
    hero.add_argument("--gpu", type=int, default=0, help="sim-server GPU index")
    hero.add_argument("--grid-size", type=_positive, default=1024)
    hero.add_argument("--target-pop", type=_positive, default=1_000_000)
    hero.add_argument("--copies", type=_positive, default=4, help="organisms to transplant")
    hero.add_argument("--warmup-ticks", type=_non_negative, default=120)
    hero.add_argument(
        "--genome-bank",
        action=switch,
        default=False,
        help="fill the background from the archive's genome bank",
    )
    hero.add_argument("--render-video", action=switch, default=True)
    hero.add_argument("--frames", type=_positive, default=360)
    hero.add_argument("--fps", type=_positive, default=60)
    hero.add_argument("--width", type=_positive, default=1080)
    hero.add_argument("--height", type=_positive, default=1080)
    hero.add_argument("--supersample", action=switch, default=True, help="render at 2x")
    hero.add_argument("--follow-roi", action=switch, default=True, help="track the organism")
    hero.add_argument("--max-zoom", type=float, default=26.0)
    hero.add_argument(
        "--crf", type=_non_negative, default=16, help="H.264 quality, lower is better"
    )

    report = commands.add_parser(
        "report", formatter_class=formatter, help="write an HTML showcase of the archive"
    )
    report.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    report.add_argument("--output", type=Path, required=True, help="HTML file to write")
    report.add_argument("--top", type=_positive, default=20, help="entries with a card")
    report.add_argument(
        "--embed-images", action="store_true", help="put the images into the HTML file"
    )
    return parser


def _build_search_space(args: argparse.Namespace) -> SearchSpace:
    structural_from_preset: dict[str, object] = {}
    overrides: dict[str, object] = {}
    preset_json = getattr(args, "preset_json", None)
    if preset_json is not None:
        structural_from_preset, overrides = load_preset_overrides(preset_json, allow_unknown=True)

    ranges, energy, settings_materials = _load_ranges(getattr(args, "ranges", None))
    for key, value in energy.items():
        overrides[key] = value
    for item in getattr(args, "sim_overrides", ()):
        key, value = parse_override(item, allow_unknown=True)
        overrides[key] = value

    def take_structural(field_name: str, cli_value, flag: str):
        if field_name in overrides:
            if cli_value is not None:
                raise ValueError(f"cannot specify both {flag} and --set {field_name}=...")
            return overrides.pop(field_name)
        if cli_value is not None:
            return cli_value
        return structural_from_preset.get(field_name)

    grid_size = take_structural("grid_size", getattr(args, "grid_size", None), "--grid-size")
    max_cells = take_structural("max_cells", getattr(args, "max_cells", None), "--max-cells")
    initial_pop = take_structural(
        "initial_pop", getattr(args, "initial_pop", None), "--initial-pop"
    )
    target_pop = take_structural("target_pop", getattr(args, "target_pop", None), "--target-pop")
    min_arg = getattr(args, "min_target_pop", None)
    max_arg = getattr(args, "max_target_pop", None)

    if target_pop is not None:
        if min_arg is not None or max_arg is not None:
            raise ValueError(
                "cannot combine --target-pop with --min-target-pop or --max-target-pop"
            )
        min_pop = max_pop = int(target_pop)
    else:
        min_pop = MIN_TARGET_POP if min_arg is None else min_arg
        max_pop = MAX_TARGET_POP if max_arg is None else max_arg

    for key, cli_value, flag in (
        ("cell_diameter_texels", getattr(args, "cell_diameter", None), "--cell-diameter"),
        ("init_mode", getattr(args, "init_mode", None), "--init-mode"),
        ("sensor_frame", getattr(args, "sensor_frame", None), "--sensor-frame"),
    ):
        if cli_value is not None:
            if key in overrides and preset_json is None:
                raise ValueError(f"cannot specify both {flag} and --set {key}=...")
            overrides[key] = cli_value

    if args.dense:
        if "rnn_fan_in" in overrides:
            raise ValueError("cannot specify both --dense and --set rnn_fan_in=...")
        overrides["rnn_fan_in"] = overrides.get("rnn_hidden", 8)

    return SearchSpace(
        materials=_materials_on(args, ranges, settings_materials),
        grid_size=GRID_SIZE if grid_size is None else int(grid_size),
        min_target_pop=min_pop,
        max_target_pop=max_pop,
        max_cells=None if max_cells is None else int(max_cells),
        initial_pop=None if initial_pop is None else int(initial_pop),
        clonal_founders=args.clonal_founders,
        overrides=overrides,
        ranges=ranges,
    )


#: `SimConfig` switches of the dashboard's energy sources.
_ENERGY_SOURCES = {
    "fields": {"food_particles": False, "replace_energy": False},
    "food": {"food_particles": True, "replace_energy": True},
    "mix": {"food_particles": True, "replace_energy": False},
}


def _load_ranges(
    path: Path | None,
) -> tuple[dict[str, object], dict[str, object], bool | None]:
    """`(ranges, energy overrides, materials)` of a ranges file or a dashboard settings export.

    `materials` is the optional `"materials": true|false` of a settings export, else None.
    """
    if path is None:
        return {}, {}, None
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: search ranges must be a JSON object")
    if not isinstance(data.get("ranges"), dict):
        return data, {}, None
    energy = data.get("energy")
    if energy is not None and energy not in _ENERGY_SOURCES:
        raise ValueError(f"{path}: unknown energy source {energy!r}")
    materials = data.get("materials")
    if materials is not None and not isinstance(materials, bool):
        raise ValueError(f"{path}: materials must be true or false, got {materials!r}")
    return data["ranges"], dict(_ENERGY_SOURCES.get(energy, {})), materials


def _materials_on(
    args: argparse.Namespace, ranges: dict[str, object], from_settings: bool | None
) -> bool:
    """`--materials`/`--no-materials`, else the settings file, else whether anything asks for
    materials: ranges of `materials.*` levers or an objective with a craft weight."""
    flag = getattr(args, "materials", None)
    if flag is not None:
        return bool(flag)
    if from_settings is not None:
        return from_settings
    if any(key.startswith("materials.") for key in ranges):
        return True
    objective = OBJECTIVES.get(getattr(args, "objective", None) or "")
    return objective is not None and objective.craft > 0.0


def _sweep(args: argparse.Namespace) -> int:
    from .embedder import create_embedder
    from .roi import RoiConfig
    from .sweep import Sweep, SweepConfig

    if args.ticks < 3 * args.eval_interval:
        raise SystemExit("error: --ticks must cover at least three --eval-interval snapshots")
    search_space = _build_search_space(args)
    roi = replace(
        RoiConfig(),
        min_persistence=args.min_persistence,
        min_lineage_purity=args.min_lineage_purity,
        max_void_margin_ratio=args.max_void_ratio,
        min_void_empty_fraction=args.min_void_empty,
        lawn_aware=args.lawn_aware,
        min_color_regions=args.min_color_regions,
        min_radius=args.min_radius,
        max_radius=args.max_radius,
        min_mass=args.min_mass,
    )
    config = SweepConfig(
        archive_dir=args.archive_dir,
        checkpoints_dir=args.checkpoints_dir,
        work_dir=args.work_dir,
        gpus=args.gpus,
        workers_per_gpu=args.workers_per_gpu,
        trials=args.trials,
        ticks=args.ticks,
        eval_interval=args.eval_interval,
        macro_interval=args.macro_interval,
        explore_trials=args.explore_trials,
        base_seed=args.seed,
        max_checkpoints=args.max_checkpoints,
        mid_checkpoint=args.mid_checkpoint,
        final_image_size=args.final_image_size,
        novelty_threshold=args.novelty_threshold,
        track_window=args.track_window,
        merge_fraction=args.merge_fraction,
        roi=roi,
        search_space=search_space,
        objective=OBJECTIVES[args.objective],
    )
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sim = SimServer(args.sim_server)
    embedder = create_embedder(args.clip_model, args.clip_pretrained, args.device)
    return 0 if Sweep(config, sim, embedder).run() else 130


def _harvest_dna(args: argparse.Namespace) -> int:
    from .dna_lab import OrganismMask, harvest_organism_dna, organism_mask
    from .flm import load_flm_sequence
    from .lifeform import find_lifeforms

    masks: list[OrganismMask] = []
    if args.cx is not None or args.cy is not None or args.radius is not None:
        if args.cx is None or args.cy is None or args.radius is None:
            raise ValueError("--cx, --cy, and --radius must all be specified together")
        masks.append(OrganismMask(args.cx, args.cy, args.radius))
    elif args.eval_dir is not None:
        maps = load_flm_sequence(args.eval_dir)
        rois = find_lifeforms(maps[-10:], top_k=args.top_k)
        if not rois:
            raise ValueError(f"no persistent lifeforms detected in {args.eval_dir}")
        masks = [organism_mask(r, maps[-1].width) for r in rois]
    elif args.archive_dir is not None:
        data = json.loads((args.archive_dir / "archive.json").read_text())
        entries = data["entries"]
        if args.exp_id:
            match = [e for e in entries if e["exp_id"] == args.exp_id]
            if not match:
                raise ValueError(f"archive has no entry {args.exp_id}")
            entry = match[0]
        else:
            from .archive import entry_rank_key

            with_roi = [e for e in entries if e.get("best_roi") and e.get("status") == "active"]
            if not with_roi:
                raise ValueError("no active entry with best_roi in archive")
            entry = max(with_roi, key=entry_rank_key)
        roi = entry.get("best_roi")
        if not roi:
            raise ValueError(f"{entry['exp_id']} has no best_roi")
        masks.append(OrganismMask(roi["cx"], roi["cy"], roi["radius"], roi.get("extent")))
    else:
        raise ValueError("specify --cx/--cy/--radius, --eval-dir, or --archive-dir")

    res = harvest_organism_dna(
        args.checkpoint,
        masks,
        max_genomes=args.max_genomes,
        mask_scale=args.mask_scale,
        output_path=args.output,
        hidden_sidecar_path=args.hidden_out,
    )
    print(
        f"Harvested {len(res.bank.entries)} genomes ({res.unique_lineages} lineages) from "
        f"{res.matched_mask_cells}/{res.total_live_cells} live cells -> {res.output_path}"
    )
    return 0


def _merge_dna(args: argparse.Namespace) -> int:
    from .dna_lab import (
        load_genome_bank,
        merge_hungarian_crossover,
        merge_symbiotic_dna,
        save_genome_bank,
    )

    if len(args.inputs) < 2:
        raise ValueError("--inputs requires at least 2 .flgb genome banks")
    banks = [load_genome_bank(p) for p in args.inputs]
    proportions = None
    if args.proportions:
        proportions = [float(x.strip()) for x in args.proportions.split(",") if x.strip()]

    if args.mode == "symbiotic":
        merged = merge_symbiotic_dna(
            banks,
            proportions=proportions,
            max_genomes=args.max_genomes,
            seed=args.seed,
        )
        save_genome_bank(args.output, merged)
        print(f"Symbiotic co-seeding ({len(banks)} species) -> {len(merged.entries)} genomes in {args.output}")
        return 0

    if args.mode == "crossover":
        if len(banks) != 2:
            raise ValueError("--mode crossover requires exactly 2 input banks (use symbiotic or hybrid for 3+)")
        merged, stats = merge_hungarian_crossover(
            banks[0],
            banks[1],
            max_genomes=args.max_genomes,
            hybrid_fraction=args.hybrid_fraction,
            mutation_rate=args.mutation_rate,
            mutation_sigma_i8=args.mutation_sigma,
            seed=args.seed,
        )
        save_genome_bank(args.output, merged)
        print(
            f"Hungarian-aligned crossover -> {len(merged.entries)} genomes "
            f"({stats.hybrid_count} hybrids, align_cost={stats.mean_alignment_cost:.3f}) in {args.output}"
        )
        return 0

    # hybrid: Hungarian crossover of top 2 + symbiotic co-seeding with remaining banks.
    xover, stats = merge_hungarian_crossover(
        banks[0],
        banks[1],
        max_genomes=args.max_genomes,
        hybrid_fraction=args.hybrid_fraction,
        mutation_rate=args.mutation_rate,
        mutation_sigma_i8=args.mutation_sigma,
        seed=args.seed,
    )
    if len(banks) > 2:
        merged = merge_symbiotic_dna(
            [xover, *banks[2:]],
            proportions=proportions,
            max_genomes=args.max_genomes,
            seed=args.seed,
        )
    else:
        merged = xover
    save_genome_bank(args.output, merged)
    print(
        f"Hybrid DNA merge ({len(banks)} inputs, align_cost={stats.mean_alignment_cost:.3f}) -> "
        f"{len(merged.entries)} genomes in {args.output}"
    )
    return 0


def _finetune(args: argparse.Namespace) -> int:
    from .embedder import create_embedder
    from .finetune import FinetuneConfig, Finetuner, parse_curriculum

    if args.ticks < 3 * args.eval_interval:
        raise SystemExit("error: --ticks must cover at least three --eval-interval snapshots")
    base_config = load_preset_config(args.config)
    for item in args.sim_overrides:
        key, value = parse_override(item, allow_unknown=True)
        base_config[key] = value
    curriculum = tuple(parse_curriculum(item) for item in args.curriculum)

    cfg = FinetuneConfig(
        base_config=base_config,
        seed_dna_paths=tuple(args.seed_dna),
        out_dir=args.out_dir,
        work_dir=args.work_dir,
        gpus=args.gpus,
        generations=args.generations,
        population=args.population,
        elites=args.elites,
        ticks=args.ticks,
        eval_interval=args.eval_interval,
        macro_interval=args.macro_interval,
        objective=args.objective,
        min_lifeform_gate=args.min_lifeform_gate,
        curriculum=curriculum,
        mutation_rate=args.mutation_rate,
        mutation_sigma_i8=args.mutation_sigma,
        max_genomes=args.max_genomes,
        track_window=args.track_window,
        base_seed=args.seed,
        eval_seeds=args.eval_seeds,
    )
    sim = SimServer(args.sim_server)
    embedder = create_embedder(args.clip_model, args.clip_pretrained, args.device)
    res = Finetuner(cfg, sim, embedder).run()
    print(
        f"Finetuning finished ({res.generations_completed} gens, objective={cfg.objective}): "
        f"best fitness={res.best_fitness:.3f} (lifeform={res.best_lifeform_score:.3f}, "
        f"butterfly={res.best_butterfly_score:.3f}) -> {res.best_dna_path}"
    )
    return 0


def _verify(args: argparse.Namespace) -> int:
    from .embedder import create_embedder
    from .verify import format_checks, verify_synthetic

    sim = SimServer(args.sim_server)
    embedder = create_embedder(args.clip_model, args.clip_pretrained, args.device)
    checks = verify_synthetic(sim, embedder, args.out_dir, args.gpu)
    print(format_checks(checks, embedder.name))
    return 0 if all(c.passed for c in checks) else 1


def _judge(args: argparse.Namespace) -> int:
    from .vlm_judge import VlmClient, run_vlm_judge

    client = VlmClient(args.base_url, args.model, os.environ.get("OPENAI_API_KEY"))
    verdicts = run_vlm_judge(args.archive_dir, client, args.top, args.duel_rounds)
    if not verdicts:
        print("No active archive entry has an organism crop to judge")
    for rank, verdict in enumerate(verdicts, 1):
        print(f"{rank:3}. {verdict.exp_id}  {verdict.summary()}")
    return 0


def _breed_hero(args: argparse.Namespace) -> int:
    from .hero import run_breed_hero

    result = run_breed_hero(
        args.archive_dir,
        args.checkpoints_dir,
        args.out_dir or args.archive_dir / "hero",
        SimServer(args.sim_server),
        exp_id=args.exp_id,
        gpu=args.gpu,
        grid_size=args.grid_size,
        target_pop=args.target_pop,
        copies=args.copies,
        warmup_ticks=args.warmup_ticks,
        use_genome_bank=args.genome_bank,
        render_video=args.render_video,
        frames=args.frames,
        fps=args.fps,
        width=args.width,
        height=args.height,
        supersample=args.supersample,
        follow_roi=args.follow_roi,
        max_zoom=args.max_zoom,
        crf=args.crf,
    )
    print(f"Bred {result.exp_id}")
    for path in (result.hero_checkpoint, result.preview, result.storyboard, result.video):
        if path:
            print(f"  {path}")
    return 0


def _report(args: argparse.Namespace) -> int:
    from .report import generate_showcase_report

    print(
        generate_showcase_report(
            args.archive_dir, args.output, top=args.top, embed_images=args.embed_images
        )
    )
    return 0


def _inspect(args: argparse.Namespace) -> int:
    from .inspect import inspect_run

    sim = SimServer(args.sim_server)
    run_dir = args.run_dir
    if run_dir is None:
        run_dir = args.out_dir / "run"
        sim.run_trial(
            args.config, run_dir, gpu=args.gpu, ticks=args.ticks,
            eval_interval=args.eval_interval, macro_interval=4 * args.eval_interval,
            keep_checkpoints=args.track_window,
        )  # fmt: skip
    records = inspect_run(
        run_dir, sim, args.out_dir, track_window=args.track_window, top_k=args.top_k, gpu=args.gpu
    )
    for record in records:
        print(f"#{record['rank']} lifeform {record['lifeform_score']:.3f} at "
              f"({record['cx']:.0f}, {record['cy']:.0f}) radius {record['radius']:.0f}")  # fmt: skip
    print(f"{len(records)} organisms -> {args.out_dir / (run_dir.name + '.png')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("flutterfly_eval").setLevel(logging.INFO)
    handler = {
        "sweep": _sweep,
        "harvest-dna": _harvest_dna,
        "merge-dna": _merge_dna,
        "finetune": _finetune,
        "inspect": _inspect,
        "verify-synthetic": _verify,
        "vlm-judge": _judge,
        "breed-hero": _breed_hero,
        "report": _report,
    }[args.command]
    try:
        return handler(args)
    except (SimError, RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
