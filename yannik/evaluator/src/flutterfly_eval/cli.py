"""`flutterfly-eval` command line."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

from .sim import _REPO, DEFAULT_SIM_SERVER, SimError, SimServer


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
    sweep.add_argument("--trials", type=_positive, default=100, help="trials to add to the archive")
    sweep.add_argument("--ticks", type=_positive, default=4000)
    sweep.add_argument("--eval-interval", type=_positive, default=200)
    sweep.add_argument("--macro-interval", type=_positive, default=800)
    sweep.add_argument("--archive-dir", type=Path, default=_REPO / "archive")
    sweep.add_argument("--checkpoints-dir", type=Path, default=_REPO / "checkpoints")
    sweep.add_argument("--work-dir", type=Path, default=Path("/dev/shm/flutterfly_work"))
    sweep.add_argument("--explore-trials", type=int, default=32, help="initial Sobol trials")
    sweep.add_argument("--max-checkpoints", type=int, default=12, help="full .flf files to keep")
    sweep.add_argument(
        "--novelty-threshold", type=float, default=0.08, help="cosine distance of a new niche"
    )
    sweep.add_argument("--seed", type=int, default=0, help="seed of the search itself")
    sweep.add_argument("--min-persistence", type=_positive, default=3)
    sweep.add_argument("--min-lineage-purity", type=float, default=0.45)
    sweep.add_argument("--max-void-ratio", type=float, default=0.35)
    sweep.add_argument("--min-color-regions", type=int, default=2)
    sweep.add_argument("--min-radius", type=float, default=4.0)
    sweep.add_argument("--max-radius", type=float, default=90.0)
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
    return parser


def _sweep(args: argparse.Namespace) -> int:
    from .embedder import create_embedder
    from .roi import RoiConfig
    from .sweep import Sweep, SweepConfig

    if args.ticks < 3 * args.eval_interval:
        raise SystemExit("error: --ticks must cover at least three --eval-interval snapshots")
    roi = replace(
        RoiConfig(),
        min_persistence=args.min_persistence,
        min_lineage_purity=args.min_lineage_purity,
        max_void_margin_ratio=args.max_void_ratio,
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
        trials=args.trials,
        ticks=args.ticks,
        eval_interval=args.eval_interval,
        macro_interval=args.macro_interval,
        explore_trials=args.explore_trials,
        base_seed=args.seed,
        max_checkpoints=args.max_checkpoints,
        novelty_threshold=args.novelty_threshold,
        roi=roi,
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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Only our own progress: model loading logs every HTTP request and weight file at INFO.
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )
    logging.getLogger("flutterfly_eval").setLevel(logging.INFO)
    handler = {"sweep": _sweep, "verify-synthetic": _verify, "vlm-judge": _judge}[args.command]
    try:
        return handler(args)
    except (SimError, RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
