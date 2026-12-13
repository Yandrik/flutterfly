"""`flutterfly-eval` command line."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

from .genome import DEFAULT_RNN_HIDDEN
from .search_space import (
    CELL_DIAMETER,
    CLONAL_FOUNDERS,
    GRID_SIZE,
    MAX_TARGET_POP,
    MIN_TARGET_POP,
    WORLD_PRESETS,
    SearchSpace,
    parse_override,
)
from .sim import _REPO, DEFAULT_SIM_SERVER, SimError, SimServer


#: Trial length as (ticks, eval_interval, macro_interval).
_TRIAL = (1600, 160, 400)
_FAST_TRIAL = (800, 100, 200)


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

    clip = argparse.ArgumentParser(add_help=False)
    clip.add_argument("--sim-server", type=Path, default=DEFAULT_SIM_SERVER)
    clip.add_argument("--clip-model", help="open_clip model (default: ViT-B-16-SigLIP)")
    clip.add_argument("--clip-pretrained", help="open_clip weights (default: webli)")
    clip.add_argument("--device", default="auto", help="auto, cuda (also ROCm), cuda:1, mps or cpu")

    sweep = commands.add_parser(
        "sweep", parents=[clip], formatter_class=formatter, help="search for organisms"
    )
    sweep.add_argument("--gpus", type=_gpu_list, default=[0], help="sim-server GPU indices")
    sweep.add_argument(
        "--workers-per-gpu", type=_positive, default=1, help="parallel trials per GPU"
    )
    sweep.add_argument("--trials", type=_positive, default=100, help="trials to add to the archive")
    presets = sweep.add_argument_group(
        "presets", "Explicit flags win over a preset. --fast combines with any world size."
    )
    presets.add_argument("--fast", action="store_true", help="half-length trials")
    worlds = presets.add_mutually_exclusive_group()
    for name, (grid, pop, _) in WORLD_PRESETS.items():
        worlds.add_argument(
            f"--{name}",
            dest="world",
            action="store_const",
            const=name,
            default=argparse.SUPPRESS,
            help=f"{pop:,} cells on a {grid} x {grid} grid",
        )
    for flag, normal, fast in zip(
        ("--ticks", "--eval-interval", "--macro-interval"), _TRIAL, _FAST_TRIAL, strict=True
    ):
        sweep.add_argument(
            flag,
            type=_positive,
            default=argparse.SUPPRESS,
            help=f"(default: {normal}, with --fast {fast})",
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
        default=argparse.SUPPRESS,
        help=f"initial live cells of clonal trials (default: {CLONAL_FOUNDERS} or the preset's)",
    )
    sweep.add_argument(
        "--cell-diameter",
        type=float,
        default=argparse.SUPPRESS,
        help=f"cell diameter in fine texels (default: {CELL_DIAMETER})",
    )
    sweep.add_argument(
        "--init-mode",
        choices=("clonal", "uniform"),
        default=argparse.SUPPRESS,
        help="pin init_mode instead of searching it (default: swept)",
    )
    sweep.add_argument(
        "--sensor-frame",
        choices=("bilateral", "polar", "cartesian", "polarity"),
        default=argparse.SUPPRESS,
        help="pin sensor_frame instead of searching it (default: swept)",
    )
    sweep.add_argument(
        "--set",
        dest="sim_overrides",
        action="append",
        default=argparse.SUPPRESS,
        metavar="KEY=VALUE",
        help="override any SimConfig field (repeatable, e.g. --set num_oases=4)",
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
    sweep.add_argument("--max-checkpoints", type=int, default=12, help="full .flf files to keep")
    sweep.add_argument(
        "--novelty-threshold", type=float, default=0.08, help="cosine distance of a new niche"
    )
    sweep.add_argument("--seed", type=int, default=0, help="seed of the search itself")
    sweep.add_argument(
        "--no-atlas", action="store_true", help="do not record trials in <archive-dir>/atlas"
    )
    sweep.add_argument("--min-persistence", type=_positive, default=3)
    sweep.add_argument("--min-lineage-purity", type=float, default=0.45)
    sweep.add_argument("--max-void-ratio", type=float, default=0.20)
    sweep.add_argument(
        "--min-void-empty",
        type=float,
        default=0.50,
        help="minimum empty-void bin share around an organism",
    )
    sweep.add_argument("--min-color-regions", type=int, default=1)
    sweep.add_argument("--min-radius", type=float, default=4.0)
    sweep.add_argument("--max-radius", type=float, default=120.0)
    sweep.add_argument("--min-mass", type=float, default=100.0, help="live cells per organism")

    verify = commands.add_parser(
        "verify-synthetic",
        parents=[clip],
        formatter_class=formatter,
        help="run the Milestone 3 gate",
    )
    verify.add_argument("--gpu", type=int, default=0, help="sim-server GPU index")
    verify.add_argument("--out-dir", type=Path, required=True)

    judge = commands.add_parser(
        "vlm-judge", formatter_class=formatter, help="let a VLM judge the best archive entries"
    )
    judge.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    judge.add_argument("--top", type=_positive, default=30)
    judge.add_argument("--duel-rounds", type=int, default=3)
    judge.add_argument(
        "--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    judge.add_argument("--model", required=True, help="vision model name at that endpoint")

    switch = argparse.BooleanOptionalAction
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
    atlas = commands.add_parser(
        "atlas", formatter_class=formatter, help="query the Genome Atlas of behaviours"
    )
    atlas.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    actions = atlas.add_subparsers(dest="atlas_command", required=True)
    actions.add_parser("summary", help="classes, how often they were seen and confirmed")
    query = actions.add_parser(
        "query", formatter_class=formatter, help="recipes that grow structures of given classes"
    )
    query.add_argument(
        "--class", dest="classes", action="append", required=True,
        help="behaviour class, repeat for structures with several (see `atlas classes`)",
    )  # fmt: skip
    query.add_argument("--min-reliability", type=float, default=0.0)
    query.add_argument("--min-confidence", type=float, default=None)
    query.add_argument("--top", type=_positive, default=10)
    show = actions.add_parser("show", help="one observation with its descriptor and classes")
    show.add_argument("obs_id", type=int)
    export = actions.add_parser(
        "export", help="write genome.json + preset.json of a recipe for sim-server"
    )
    export.add_argument("recipe_id", type=int)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument(
        "--observation", type=int, help="take seed and world size from this observation's trial"
    )
    actions.add_parser("reclassify", help="re-label stored descriptors with the current rules")
    actions.add_parser("classes", help="list the behaviour classes")
    return parser


def _build_search_space(args: argparse.Namespace) -> SearchSpace:
    default_grid, default_founders = GRID_SIZE, CLONAL_FOUNDERS
    default_min_pop, default_max_pop = MIN_TARGET_POP, MAX_TARGET_POP
    if world := getattr(args, "world", None):
        default_grid, default_min_pop, default_founders = WORLD_PRESETS[world]
        default_max_pop = default_min_pop

    overrides: dict[str, object] = {}
    for item in getattr(args, "sim_overrides", ()):
        key, value = parse_override(item)
        overrides[key] = value

    def take_structural(field_name: str, cli_value, flag: str):
        if field_name in overrides:
            if cli_value is not None:
                raise ValueError(f"cannot specify both {flag} and --set {field_name}=...")
            return overrides.pop(field_name)
        return cli_value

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
        min_pop = default_min_pop if min_arg is None else min_arg
        max_pop = default_max_pop if max_arg is None else max_arg

    for key, cli_value, flag in (
        ("cell_diameter_texels", getattr(args, "cell_diameter", None), "--cell-diameter"),
        ("init_mode", getattr(args, "init_mode", None), "--init-mode"),
        ("sensor_frame", getattr(args, "sensor_frame", None), "--sensor-frame"),
    ):
        if cli_value is not None:
            if key in overrides:
                raise ValueError(f"cannot specify both {flag} and --set {key}=...")
            overrides[key] = cli_value

    if args.dense:
        if "rnn_fan_in" in overrides:
            raise ValueError("cannot specify both --dense and --set rnn_fan_in=...")
        overrides["rnn_fan_in"] = overrides.get("rnn_hidden", DEFAULT_RNN_HIDDEN)

    return SearchSpace(
        grid_size=default_grid if grid_size is None else int(grid_size),
        min_target_pop=min_pop,
        max_target_pop=max_pop,
        max_cells=None if max_cells is None else int(max_cells),
        initial_pop=None if initial_pop is None else int(initial_pop),
        clonal_founders=getattr(args, "clonal_founders", default_founders),
        overrides=overrides,
    )


def _sweep(args: argparse.Namespace) -> int:
    from .embedder import create_embedder
    from .roi import RoiConfig
    from .sweep import Sweep, SweepConfig

    trial = _FAST_TRIAL if args.fast else _TRIAL
    ticks = getattr(args, "ticks", trial[0])
    eval_interval = getattr(args, "eval_interval", trial[1])
    macro_interval = getattr(args, "macro_interval", trial[2])
    if ticks < 3 * eval_interval:
        raise SystemExit("error: --ticks must cover at least three --eval-interval snapshots")
    search_space = _build_search_space(args)
    roi = replace(
        RoiConfig(),
        min_persistence=args.min_persistence,
        min_lineage_purity=args.min_lineage_purity,
        max_void_margin_ratio=args.max_void_ratio,
        min_void_empty_fraction=args.min_void_empty,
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
        ticks=ticks,
        eval_interval=eval_interval,
        macro_interval=macro_interval,
        explore_trials=args.explore_trials,
        base_seed=args.seed,
        max_checkpoints=args.max_checkpoints,
        novelty_threshold=args.novelty_threshold,
        atlas=not args.no_atlas,
        roi=roi,
        search_space=search_space,
    )
    # A plain `kill` should also stop the simulations and clean the work directory.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sim = SimServer(args.sim_server)
    embedder = create_embedder(args.clip_model, args.clip_pretrained, args.device)
    return 0 if Sweep(config, sim, embedder).run() else 130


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


def _atlas(args: argparse.Namespace) -> int:
    from .atlas import ATLAS_DIR, Atlas
    from .taxonomy import CLASSES, CONFIDENT, TAXONOMY_VERSION

    if args.atlas_command == "classes":
        for name, meaning in CLASSES.items():
            print(f"{name:15} {meaning}")
        return 0
    if not (args.archive_dir / ATLAS_DIR).is_dir():
        raise FileNotFoundError(f"no atlas in {args.archive_dir} (run a sweep first)")
    with Atlas.for_archive(args.archive_dir) as atlas:
        if args.atlas_command == "summary":
            counts = atlas.counts()
            print(
                f"{counts['trial']} trials, {counts['genome']} genomes, {counts['recipe']} recipes,"
                f" {counts['observation']} structures (taxonomy v{TAXONOMY_VERSION})"
            )
            print(f"{'class':15} {'structures':>10} {'recipes':>8} {'confirmed':>9}")
            for row in atlas.summary():
                print(f"{row.name:15} {row.observations:>10} {row.recipes:>8} {row.confirmed:>9}")
        elif args.atlas_command == "query":
            unknown = sorted(set(args.classes) - set(CLASSES))
            if unknown:
                raise ValueError(f"unknown class(es) {', '.join(unknown)}; see `atlas classes`")
            hits = atlas.query(
                args.classes,
                min_reliability=args.min_reliability,
                min_confidence=CONFIDENT if args.min_confidence is None else args.min_confidence,
                top=args.top,
            )
            if not hits:
                print("No recipe has grown such a structure yet")
            for hit in hits:
                print(hit.summary())
        elif args.atlas_command == "show":
            import json

            obs = atlas.observation(args.obs_id)
            print(json.dumps({k: obs[k] for k in (
                "id", "exp_id", "recipe_id", "slot", "context", "classes", "butterfly_score",
                "organism_score", "descriptor", "track",
            )}, indent=2))  # fmt: skip
        elif args.atlas_command == "export":
            for path in atlas.export_recipe(args.recipe_id, args.out, args.observation):
                print(path)
        elif args.atlas_command == "reclassify":
            print(f"Re-labelled {atlas.reclassify()} structures (taxonomy v{TAXONOMY_VERSION})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Only our own progress: model loading logs every HTTP request and weight file at INFO.
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("flutterfly_eval").setLevel(logging.INFO)
    handler = {
        "sweep": _sweep,
        "verify-synthetic": _verify,
        "vlm-judge": _judge,
        "breed-hero": _breed_hero,
        "report": _report,
        "atlas": _atlas,
    }[args.command]
    try:
        return handler(args)
    except (SimError, RuntimeError, FileNotFoundError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
