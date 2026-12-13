"""Thin wrapper around the `sim-server` command line (crates/sim-server/src/main.rs)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
DEFAULT_SIM_SERVER = _REPO / "target" / "release" / "sim-server"


#: Names of the "write checkpoints only in the final window" flag, newest first.
TAIL_CHECKPOINT_FLAGS = ("--tail-checkpoints", "--final-window-only")


class SimError(RuntimeError):
    """`sim-server` failed or is missing."""


@dataclass(frozen=True)
class CropRequest:
    checkpoint: Path
    cx: float
    cy: float
    zoom: float
    out: Path
    size: int = 384


class SimServer:
    def __init__(self, binary: str | Path = DEFAULT_SIM_SERVER):
        self.binary = Path(binary)
        if not os.access(self.binary, os.X_OK):
            raise SimError(
                f"{self.binary} is not an executable; run `cargo build --release -p sim-server`"
            )
        # The flag that limits checkpoints to the final window was renamed between simulator
        # builds. The name that this binary accepts is learnt from the first trial (see
        # `run_trial`); the lock keeps concurrent GPU workers from learning it twice.
        self._tail_flags: tuple[str, ...] = TAIL_CHECKPOINT_FLAGS
        self._tail_lock = threading.Lock()

    def _call(self, *args: object, timeout: float = 300.0) -> None:
        command = [str(self.binary), *map(str, args)]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as error:
            raise SimError(f"sim-server {args[0]} timed out after {timeout:.0f} s") from error
        if done.returncode != 0:
            tail = (done.stderr + done.stdout).strip()[-2000:]
            raise SimError(f"sim-server {args[0]} exited with {done.returncode}:\n{tail}")

    def tissue_metrics(
        self, checkpoint: Path, later: Path | None = None, timeout: float = 300.0
    ) -> dict:
        """Flat digest of `sim-server tissue-metrics --summary` (CPU only, no GPU): bodies of
        bonded cells, the adhesion types in them and, given a later checkpoint of the same run,
        how cells and bodies moved. See `sim_core::tissue` for the definitions."""
        args = [checkpoint] if later is None else [checkpoint, later]
        command = [str(self.binary), "tissue-metrics", *map(str, args), "--summary"]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as error:
            raise SimError(f"sim-server tissue-metrics timed out after {timeout:.0f} s") from error
        if done.returncode != 0:
            tail = (done.stderr + done.stdout).strip()[-2000:]
            raise SimError(f"sim-server tissue-metrics exited with {done.returncode}:\n{tail}")
        try:
            return json.loads(done.stdout)
        except json.JSONDecodeError as error:
            raise SimError(f"sim-server tissue-metrics printed no JSON: {error}") from error

    def render_synthetic(self, out_dir: Path, gpu: int = 0, count: int = 16) -> None:
        self._call("render-synthetic", "--out-dir", out_dir, "--gpu", gpu, "--count", count)

    def render_crops(self, crops: Iterable[CropRequest], spec_path: Path, gpu: int = 0) -> None:
        """Renders all crops in one process; each checkpoint is loaded once."""
        specs = [
            {
                "checkpoint": str(c.checkpoint),
                "cx": c.cx,
                "cy": c.cy,
                "zoom": c.zoom,
                "width": c.size,
                "height": c.size,
                "contours": False,
                "out": str(c.out),
            }
            for c in crops
        ]
        if not specs:
            return
        spec_path.write_text(json.dumps(specs))
        self._call("render-crops", "--crops", spec_path, "--gpu", gpu)

    def export_specimen(
        self, checkpoint: Path, cx: float, cy: float, radius: float, output: Path, gpu: int = 0
    ) -> None:
        """Cuts the organism around `(cx, cy)` out of a `.flf` checkpoint into a `.flsp` file."""
        output.parent.mkdir(parents=True, exist_ok=True)
        self._call(
            "export-specimen", "--checkpoint", checkpoint, "--cx", cx, "--cy", cy,
            "--radius", radius, "--output", output, "--gpu", gpu,
        )  # fmt: skip

    def breed_hero(
        self,
        specimen: Path,
        config: str | Path,
        output: Path,
        *,
        preview_png: Path | None = None,
        gpu: int = 0,
        grid_size: int = 1024,
        target_pop: int = 1_000_000,
        copies: int = 4,
        seed: int | None = None,
        warmup_ticks: int = 120,
        genome_bank: Path | None = None,
    ) -> None:
        """Transplants a specimen into a hero world whose physics are scaled from `config`.

        `config` is a preset name, a JSON config or a `.flf` checkpoint.
        """
        args: list[object] = [
            "breed-hero", "--specimen", specimen, "--config", config, "--output", output,
            "--gpu", gpu, "--grid-size", grid_size, "--target-pop", target_pop,
            "--copies", copies, "--warmup-ticks", warmup_ticks,
        ]  # fmt: skip
        if preview_png is not None:
            args += ["--preview-png", preview_png]
            preview_png.parent.mkdir(parents=True, exist_ok=True)
        if seed is not None:
            args += ["--seed", seed]
        if genome_bank is not None:
            args += ["--genome-bank", genome_bank]
        output.parent.mkdir(parents=True, exist_ok=True)
        self._call(*args, timeout=600.0 + warmup_ticks)

    def render_video(
        self,
        input_path: str | Path,
        output: Path,
        *,
        gpu: int = 0,
        warmup_ticks: int = 0,
        frames: int = 360,
        ticks_per_frame: int = 2,
        fps: int = 60,
        width: int = 1080,
        height: int = 1080,
        supersample: bool = True,
        cx: float | None = None,
        cy: float | None = None,
        zoom_start: float = 1.0,
        zoom_end: float = 18.0,
        mode: str = "stained-glass",
        contours: bool = True,
        follow_roi: bool = False,
        storyboard: Path | None = None,
        crf: int = 16,
        x264_preset: str = "medium",
    ) -> None:
        """Exports an H.264 video of a preset or `.flf` checkpoint.

        A `storyboard` replaces the zoom, mode and contour arguments. `follow_roi` replaces the
        camera center, also the storyboard's, by the organism tracked from `(cx, cy)`.
        """
        args: list[object] = [
            "render", "--input", input_path, "--output", output, "--gpu", gpu,
            "--warmup-ticks", warmup_ticks, "--frames", frames,
            "--ticks-per-frame", ticks_per_frame, "--fps", fps, "--width", width,
            "--height", height, "--zoom-start", zoom_start, "--zoom-end", zoom_end,
            "--mode", mode, "--crf", crf, "--x264-preset", x264_preset,
        ]  # fmt: skip
        if cx is not None:
            args += ["--cx", cx]
        if cy is not None:
            args += ["--cy", cy]
        if storyboard is not None:
            args += ["--storyboard", storyboard]
        if not supersample:
            args.append("--no-supersample")
        if not contours:
            args.append("--no-contours")
        if follow_roi:
            args.append("--follow-roi")
        output.parent.mkdir(parents=True, exist_ok=True)
        self._call(*args, timeout=600.0 + warmup_ticks + 10.0 * frames)

    def run_trial(
        self,
        config_path: Path,
        out_dir: Path,
        *,
        gpu: int,
        ticks: int,
        eval_interval: int,
        macro_interval: int,
        keep_checkpoints: int = 4,
        genome_bank: Path | None = None,
        export_genome_bank: Path | None = None,
        keep_checkpoint_at: int | None = None,
        final_image_size: int = 0,
        should_stop: Callable[[], bool] = lambda: False,
        poll_seconds: float = 0.25,
        timeout: float = 1800.0,
    ) -> bool:
        """Runs one headless trial. `should_stop` is polled; returns False if it ended the run."""
        base: list[object] = [
            self.binary, "run", "--preset", config_path, "--out-dir", out_dir, "--gpu", gpu,
            "--ticks", ticks, "--eval-interval", eval_interval, "--macro-interval", macro_interval,
            "--keep-last-checkpoints", keep_checkpoints,
        ]  # fmt: skip
        if genome_bank:
            base += ["--genome-bank", genome_bank]
        if export_genome_bank:
            base += ["--export-genome-bank", export_genome_bank]
        if keep_checkpoint_at:
            base += ["--keep-checkpoint-at", keep_checkpoint_at]
        if final_image_size:
            base += ["--final-image-size", final_image_size]
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        while True:
            with self._tail_lock:
                flags = self._tail_flags
            command = [*base, *flags[:1]]
            code = self._run_process(command, log_path, should_stop, poll_seconds, timeout)
            if code is None:
                return False
            if code == 0:
                return True
            tail = log_path.read_text(errors="replace").strip()[-2000:]
            # An argument parser that does not know the flag exits at once, before any output
            # exists, so the same trial is started again with the other name. No separate
            # `--help` probe: every started process is a trial that `should_stop` can end.
            if flags and f"unexpected argument '{flags[0]}'" in tail:
                with self._tail_lock:
                    if self._tail_flags == flags:
                        self._tail_flags = flags[1:]
                continue
            raise SimError(f"sim-server run exited with {code}:\n{tail}")

    @staticmethod
    def _run_process(
        command: list[object],
        log_path: Path,
        should_stop: Callable[[], bool],
        poll_seconds: float,
        timeout: float,
    ) -> int | None:
        """Exit code of the trial process, or None if `should_stop` ended it."""
        with log_path.open("wb") as log_file:
            # In its own session, so Ctrl-C reaches only us and the trial ends through `finally`.
            process = subprocess.Popen(
                list(map(str, command)),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                waited = 0.0
                while True:
                    try:
                        process.wait(poll_seconds)
                        break
                    except subprocess.TimeoutExpired:
                        waited += poll_seconds
                    if should_stop():
                        return None
                    if waited > timeout:
                        raise SimError(f"sim-server run timed out after {timeout:.0f} s")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        return process.returncode


def read_container_meta(path: Path) -> dict:
    """Uncompressed JSON header of a `.flf` or `.flgb` file (crates/sim-core/src/checkpoint.rs)."""
    with path.open("rb") as file:
        magic, length = struct.unpack("<4sI", file.read(8))
        if magic not in (b"FLF1", b"FLGB"):
            raise ValueError(f"{path}: unexpected magic {magic!r}")
        return json.loads(file.read(length))
