"""Cosine-kNN novelty archive (spec.md section 7.4).

`archive.json` is what `sim-server` serves at `/api/archive`. The macro embeddings and the running
target statistics live next to it in `embeddings.npz`. The archive directory may be written by one
sweep at a time, while other processes may add captions through `update_captions`.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .embedder import l2_normalize
from .symmetry import BACKGROUND

FORMAT_VERSION = 1
TARGET_NAME = "synthetic_voronoi_butterfly"
GENOME_BANK = "genome_bank.flgb"

SYMMETRY_WEIGHT = 3.5
TARGET_Z_WEIGHT = 0.65
OE_MERIT_SCALE = 4.0
MIN_SIGMA = 0.02
#: `target_z` of runs without a tracked organism: there is no crop to compare with a butterfly, so
#: they rank below every run that has one and can only compete on novelty and `oe_score`.
NO_ROI_Z = -3.0


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def media_url(relative: str) -> str:
    return f"/api/archive/media/{relative}"


@dataclass
class ArchiveEntry:
    """One row of `archive.json`; field names and order are the schema."""

    exp_id: str
    generation: int = 0
    parent_exp_id: str | None = None
    status: str = "active"
    preset_name: str = ""
    seed: int = 0
    tick: int = 0
    grid_size: int = 512
    adapter_name: str = ""
    shader_hash: str = ""
    pc1: float = 0.0
    pc2: float = 0.0
    butterfly_score: float = 0.0
    target_sim: float = 0.0
    target_z: float = 0.0
    symmetry_score: float = 0.0
    oe_score: float = 0.0
    oe_trend: float = 0.0
    oe_lag: float = 0.0
    oe_pop: float = 0.0
    oe_self: float = 0.0
    live_count: int = 0
    target_pop: int = 0
    field_gini: float = 0.0
    mean_speed: float = 0.0
    roi_count: int = 0
    best_roi: dict | None = None
    thumb_url: str = ""
    best_crop_url: str | None = None
    motion_strip_url: str | None = None
    checkpoint_id: str | None = None
    config: dict = field(default_factory=dict)
    vlm_caption: str | None = None
    created_unix_ms: int = field(default_factory=now_ms)

    @property
    def merit(self) -> float:
        return max(self.butterfly_score, OE_MERIT_SCALE * self.oe_score)


@dataclass(frozen=True)
class Admission:
    admitted: bool
    #: "seed", "novel", "replaced" or "rejected".
    reason: str
    min_distance: float
    replaced: str | None = None


@contextlib.contextmanager
def _file_lock(path: Path, blocking: bool = True) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


@contextlib.contextmanager
def exclusive_sweep(archive_dir: Path) -> Iterator[None]:
    """Guards against two sweeps overwriting each other's archive."""
    lock = _file_lock(archive_dir / ".sweep.lock", blocking=False)
    try:
        lock.__enter__()
    except BlockingIOError:
        raise RuntimeError(f"another sweep is already writing to {archive_dir}") from None
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def _replace(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Archive:
    """Not thread-safe: callers serialize access."""

    def __init__(
        self,
        directory: str | Path,
        embedder_model: str,
        novelty_threshold: float = 0.08,
        min_seed_entries: int = 4,
    ):
        self.directory = Path(directory)
        self.embedder_model = embedder_model
        self.novelty_threshold = novelty_threshold
        self.min_seed_entries = min_seed_entries
        self.entries: list[ArchiveEntry] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self.total_evaluated = 0
        self.total_early_stopped = 0
        self.total_admitted = 0
        # Welford accumulator over `target_sim` of every evaluated run with an organism.
        self._sim_count = 0
        self._sim_mean = 0.0
        self._sim_m2 = 0.0
        if self.json_path.exists():
            self._load()

    @property
    def json_path(self) -> Path:
        return self.directory / "archive.json"

    @property
    def npz_path(self) -> Path:
        return self.directory / "embeddings.npz"

    def _load(self) -> None:
        data = json.loads(self.json_path.read_text())
        if data["format_version"] != FORMAT_VERSION:
            raise ValueError(f"{self.json_path}: unsupported format {data['format_version']}")
        if data["embedder_model"] != self.embedder_model:
            raise ValueError(
                f"{self.json_path} holds {data['embedder_model']} embeddings, which cannot be "
                f"compared with {self.embedder_model}; pick another --archive-dir or model"
            )
        known = {f.name for f in fields(ArchiveEntry)}
        self.entries = [
            ArchiveEntry(**{k: v for k, v in row.items() if k in known}) for row in data["entries"]
        ]
        self.total_evaluated = data["total_evaluated"]
        self.total_early_stopped = data["total_early_stopped"]
        self.total_admitted = data["total_admitted"]
        with np.load(self.npz_path) as npz:
            count, mean, m2 = npz["target_stats"]
            rows = {str(exp): i for i, exp in enumerate(npz["exp_ids"])}
            # The arrays are written first, so after a crash they may be one entry ahead.
            picked = np.array([rows[e.exp_id] for e in self.entries], dtype=np.intp)
            self.embeddings = npz["embeddings"][picked]
        self._sim_count, self._sim_mean, self._sim_m2 = int(count), float(mean), float(m2)

    # -- scores ----------------------------------------------------------------------------------

    @property
    def target_stats(self) -> tuple[float, float]:
        """Mean and floored standard deviation of `target_sim` over evaluated runs."""
        variance = self._sim_m2 / self._sim_count if self._sim_count else 0.0
        return self._sim_mean, max(math.sqrt(max(variance, 0.0)), MIN_SIGMA)

    def observe_target_sim(self, value: float) -> None:
        self._sim_count += 1
        delta = value - self._sim_mean
        self._sim_mean += delta / self._sim_count
        self._sim_m2 += delta * (value - self._sim_mean)

    def rescore(self, entry: ArchiveEntry) -> None:
        mean, sigma = self.target_stats
        has_organism = entry.best_roi is not None
        entry.target_z = (entry.target_sim - mean) / sigma if has_organism else NO_ROI_Z
        entry.butterfly_score = (
            TARGET_Z_WEIGHT * entry.target_z + SYMMETRY_WEIGHT * entry.symmetry_score
        )
        if entry.best_roi is not None:
            # The dashboard's ROI panel reads the scores from here.
            entry.best_roi |= {
                "symmetry_score": entry.symmetry_score,
                "target_sim": entry.target_sim,
                "target_z": entry.target_z,
            }

    # -- admission -------------------------------------------------------------------------------

    def active(self) -> list[ArchiveEntry]:
        return [e for e in self.entries if e.status == "active"]

    def record_early_stop(self) -> None:
        self.total_evaluated += 1
        self.total_early_stopped += 1

    def submit(self, entry: ArchiveEntry, embedding: np.ndarray) -> Admission:
        """Counts an evaluated run, scores it against the running statistics and maybe admits it.

        All entries are z-scored against the same current statistics before they are compared, so
        an early entry keeps no advantage from the few runs known at its time. That changes scores
        only: an entry is retired when a better neighbor replaces it and never otherwise.
        """
        embedding = l2_normalize(np.asarray(embedding).reshape(-1))
        self.total_evaluated += 1
        if entry.best_roi is not None:
            self.observe_target_sim(entry.target_sim)
        for known in (*self.entries, entry):
            self.rescore(known)

        active = [i for i, e in enumerate(self.entries) if e.status == "active"]
        # A finite stand-in for "no neighbor": 2 is the largest possible cosine distance.
        distance, nearest, replaced = 2.0, None, None
        if active:
            distances = 1.0 - self.embeddings[active] @ embedding
            best = int(np.argmin(distances))
            distance, nearest = float(distances[best]), self.entries[active[best]]

        if nearest is None or len(active) < self.min_seed_entries:
            reason = "seed"
        elif distance > self.novelty_threshold:
            reason = "novel"
        elif entry.merit > nearest.merit:
            reason = "replaced"
            nearest.status = "retired"
            replaced = nearest.exp_id
        else:
            return Admission(False, "rejected", distance)

        entry.status = "active"
        self.entries.append(entry)
        row = embedding[None]
        self.embeddings = np.concatenate([self.embeddings, row]) if len(self.embeddings) else row
        self.total_admitted += 1
        return Admission(True, reason, distance, replaced)

    # -- persistence -----------------------------------------------------------------------------

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for entry, (pc1, pc2) in zip(self.entries, pca_2d(self.embeddings), strict=True):
            entry.pc1, entry.pc2 = float(pc1), float(pc2)
        with _file_lock(self.directory / ".archive.lock"):
            self._merge_captions()
            tmp = self.npz_path.with_name(f".embeddings.{os.getpid()}.tmp.npz")
            np.savez(
                tmp,
                embeddings=self.embeddings,
                exp_ids=np.array([e.exp_id for e in self.entries], dtype=np.str_),
                target_stats=np.array([self._sim_count, self._sim_mean, self._sim_m2]),
            )
            os.replace(tmp, self.npz_path)
            payload = {
                "format_version": FORMAT_VERSION,
                "updated_unix_ms": now_ms(),
                "target_name": TARGET_NAME,
                "embedder_model": self.embedder_model,
                "total_evaluated": self.total_evaluated,
                "total_early_stopped": self.total_early_stopped,
                "total_admitted": self.total_admitted,
                "genome_bank_path": GENOME_BANK,
                "entries": [asdict(e) for e in self.entries],
            }
            # allow_nan=False: browsers reject NaN, so fail here instead of in the dashboard.
            _replace(self.json_path, json.dumps(payload, indent=1, allow_nan=False).encode())

    def _merge_captions(self) -> None:
        """Keeps captions that `vlm-judge` added since this process last read the file."""
        if not self.json_path.exists():
            return
        on_disk = {
            row["exp_id"]: row["vlm_caption"]
            for row in json.loads(self.json_path.read_text())["entries"]
        }
        for entry in self.entries:
            entry.vlm_caption = on_disk.get(entry.exp_id) or entry.vlm_caption


def update_captions(directory: str | Path, captions: dict[str, str]) -> None:
    """Writes `vlm_caption` for the given experiments; safe while a sweep is running."""
    directory = Path(directory)
    path = directory / "archive.json"
    with _file_lock(directory / ".archive.lock"):
        data = json.loads(path.read_text())
        for row in data["entries"]:
            if row["exp_id"] in captions:
                row["vlm_caption"] = captions[row["exp_id"]]
        data["updated_unix_ms"] = now_ms()
        _replace(path, json.dumps(data, indent=1, allow_nan=False).encode())


def pca_2d(embeddings: np.ndarray) -> np.ndarray:
    """First two principal components `(N, 2)`, for display only. Missing components are 0."""
    n = len(embeddings)
    out = np.zeros((n, 2))
    if n < 2:
        return out
    centered = embeddings.astype(np.float64) - embeddings.mean(axis=0, dtype=np.float64)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    for k in range(min(2, len(s))):
        if s[k] <= 1e-9:
            break
        # An SVD is free to flip signs; fix them so the scatter plot does not mirror on updates.
        sign = 1.0 if vt[k][np.argmax(np.abs(vt[k]))] >= 0.0 else -1.0
        out[:, k] = sign * u[:, k] * s[k]
    return out


def compose_motion_strip(
    frames: Sequence[Image.Image], ticks: Sequence[int], size: int = 384, slots: int = 4
) -> Image.Image:
    """The last `slots` aligned crops side by side, oldest first. Unused slots stay empty."""
    strip = Image.new("RGB", (size * slots, size), BACKGROUND)
    draw = ImageDraw.Draw(strip)
    font = ImageFont.load_default(size=max(12, size // 24))
    for i, (frame, tick) in enumerate(list(zip(frames, ticks, strict=True))[-slots:]):
        strip.paste(frame.convert("RGB").resize((size, size)), (i * size, 0))
        draw.text((i * size + 10, size - size // 24 - 12), f"t={tick}", (185, 195, 215), font)
        if i:
            draw.line([(i * size, 0), (i * size, size)], (45, 52, 66), 1)
    return strip
