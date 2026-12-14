"""Cosine-kNN novelty archive (spec.md section 7.4).

`archive.json` is what `sim-server` serves at `/api/archive`. The macro embeddings and the running
target statistics live next to it in `embeddings.npz`. The archive directory may be written by one
sweep at a time, while other processes may add captions through `update_captions`.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import math
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .embedder import Embedder, TargetBank, calibrate_target_score, l2_normalize, score_against_target
from .steering import (
    DEFAULT_OBJECTIVE,
    OE_LIFEFORM_WEIGHT,
    ORGANISM_MERIT_WEIGHT,
    Objective,
    population_fit,
)
from .symmetry import BACKGROUND, compute_bilateral_symmetry

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
SCORING_VERSION = 3
TARGET_NAME = "lifeform_and_butterfly"
GENOME_BANK = "genome_bank.flgb"

#: `lifeform_score` an organism needs before its butterfly score is reported at all. The
#: butterfly score is a tag on lifeforms; below this an entry's `butterfly_score` is 0.
LIFEFORM_PASS = 0.10
#: Aligned crops (snapshots) an organism must have before it can carry a butterfly tag.
MIN_BUTTERFLY_FRAMES = 3
MIN_SIGMA = 0.02
#: `target_z` of runs without a tracked organism: there is no crop to compare with a butterfly, so
#: they rank below every run that has one and can only compete on novelty and `oe_score`.
NO_ROI_Z = -3.0


def compute_butterfly_score(target_cal: float, raw_symmetry: float, isolation: float) -> float:
    """Absolute calibrated butterfly score on ~[0, 1+].

    Takes pre-isolation `raw_symmetry` so `isolation` is applied exactly once. Never inflates
    noise when every run in a sweep is soup:
    - Wall-to-wall crops (`isolation == 0`) score exactly 0.0.
    - Isolated circles / noise (`target_cal <= 0`, `raw_symmetry <= 0`) score ~0.0.
    - Bilateral non-butterfly shapes earn a modest stepping-stone score (~0.10–0.25).
    - True isolated bilaterally symmetric butterfly organisms score ~0.75–1.05.
    """
    iso = max(0.0, min(1.0, float(isolation)))
    if iso <= 0.0:
        return 0.0
    t_cal = float(target_cal)
    t_pos = max(0.0, t_cal)
    s_pos = max(0.0, float(raw_symmetry))
    s_norm = min(s_pos / 0.65, 1.2)
    s_gate = 0.35 + 0.65 * max(0.0, min(1.0, (t_cal + 0.30) / 0.80))
    return float(iso * (0.55 * t_pos + 0.45 * s_norm * s_gate)) + 0.0


def compute_organism_score(roi_score: float, isolation: float) -> float:
    """Stage-1 organism quality score in [0, 1]: clean isolated organisms in void beat soup."""
    return float(max(0.0, min(1.0, float(roi_score))) * max(0.0, min(1.0, float(isolation)))) + 0.0


def _entry_scores(entry: ArchiveEntry | Mapping[str, object]) -> tuple[float, float, float, float]:
    if isinstance(entry, Mapping):
        lf = float(entry.get("lifeform_score", 0.0) or 0.0)
        bf = float(entry.get("butterfly_score", 0.0) or 0.0)
        org = float(entry.get("organism_score", 0.0) or 0.0)
        oe = float(entry.get("oe_score", 0.0) or 0.0)
    else:
        lf, bf, org, oe = (
            entry.lifeform_score,
            entry.butterfly_score,
            entry.organism_score,
            entry.oe_score,
        )
    return lf, bf, org, oe


def lifeform_rank_key(entry: ArchiveEntry | Mapping[str, object]) -> tuple[float, float, float, float]:
    """Primary Behavior-First leaderboard key: `lifeform_score` + `OE`, butterfly as tiebreak."""
    lf, bf, org, oe = _entry_scores(entry)
    return (lf + OE_LIFEFORM_WEIGHT * oe, lf, oe, bf + ORGANISM_MERIT_WEIGHT * org)


def butterfly_rank_key(entry: ArchiveEntry | Mapping[str, object]) -> tuple[float, float, float, float]:
    """Secondary Butterfly Lens leaderboard key: `butterfly_score` first, then `lifeform_score`."""
    lf, bf, org, oe = _entry_scores(entry)
    return (bf, lf, org, oe)


def entry_rank_key(
    entry: ArchiveEntry | Mapping[str, object], *, lens: str = "primary"
) -> tuple[float, float, float, float]:
    """Dual-lens ranking key shared across hero, VLM judge and report.

    A sweep ranks with `Archive.rank_key`, which follows its objective and steering.

    - `lens="lifeform"`: primary Behavior-First `lifeform_score` + `OE`.
    - `lens="butterfly"`: secondary Butterfly Lens `butterfly_score` leaderboard.
    - `lens="primary"` (default): `lifeform_score` with a little open-endedness; the butterfly
      tag only breaks ties. Entries of archives from before the lifeform score (no
      `lifeform_breakdown`) keep their old `butterfly + 0.6*organism` order.
    """
    if lens == "lifeform":
        return lifeform_rank_key(entry)
    if lens == "butterfly":
        return butterfly_rank_key(entry)
    lf, bf, org, oe = _entry_scores(entry)
    scored = (
        entry.get("lifeform_breakdown") if isinstance(entry, Mapping) else entry.lifeform_breakdown
    ) is not None
    if lf > 0.0 or scored:
        # A body the finder scored 0 stays at 0: its old ROI score must not lift it past lifeforms.
        return (lf + 0.15 * oe, lf, bf, oe)
    return (bf + ORGANISM_MERIT_WEIGHT * org, bf, org, oe)


def _has_lifeform(entry: ArchiveEntry) -> bool:
    """True for entries scored by the lifeform finder (older archives have no breakdown)."""
    return entry.lifeform_breakdown is not None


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
    organism_score: float = 0.0
    target_sim: float = 0.0
    target_cal: float = 0.0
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
    # Behavior-First Dual-Lens & DNA Lab extensions (appended for dashboard backward compatibility).
    lifeform_score: float = 0.0
    lifeform_breakdown: dict | None = None
    dna_parents: list[str] = field(default_factory=list)
    dna_merge_op: str | None = None
    # None means an older run whose actual input was not recorded.
    used_founder_bank: bool | None = None
    initial_state_hash: str | None = None
    #: Whole world at the end of the run in high resolution, for admitted entries.
    hires_url: str | None = None
    #: A second checkpoint from part-way through the run, kept with `checkpoint_id`.
    mid_checkpoint_id: str | None = None
    mid_tick: int | None = None
    #: Tissue metrics of the final checkpoint and of the motion since the mid-run one (bodies of
    #: bonded cells, adhesion types, persistence; see `SimServer.tissue_metrics`). Reported only,
    #: not scored. None when they could not be measured.
    tissue: dict | None = None
    #: Tags of the sweep that made this entry (`--tags`); the dashboard shows them as its tags
    #: until someone edits the entry's tags there.
    run_tags: list[str] = field(default_factory=list)

    @property
    def selection_score(self) -> float:
        """Fitness for parent selection under the default objective: the lifeform score alone.

        An entry from before the lifeform score stands in with `butterfly + 0.6 * organism`.
        A sweep uses `Archive.selection_of`, which follows its objective and steering.
        """
        return DEFAULT_OBJECTIVE.selection_score(self)

    @property
    def merit(self) -> float:
        """Niche merit under the default objective: lifeform score plus open-endedness.

        The butterfly score has no part in it. A sweep uses `Archive.merit_of`.
        """
        return DEFAULT_OBJECTIVE.merit(self)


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
        objective: Objective = DEFAULT_OBJECTIVE,
    ):
        self.directory = Path(directory)
        #: What admission and the elites are judged by. A running sweep may replace both.
        self.objective = objective
        #: Manual bonus per `exp_id`, added to merit and selection score.
        self.boosts: Mapping[str, float] = {}
        #: Live population to breed towards; scales merit and selection score by the distance.
        self.pop_goal: int | None = None
        self.embedder_model = embedder_model
        self.novelty_threshold = novelty_threshold
        self.min_seed_entries = min_seed_entries
        self.entries: list[ArchiveEntry] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self._projected_count = -1
        self.total_evaluated = 0
        self.total_early_stopped = 0
        self.total_admitted = 0
        self.scoring_version = SCORING_VERSION
        self.calibration: dict | None = None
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
        self.scoring_version = int(data.get("scoring_version", 1))
        self.calibration = data.get("calibration")
        with np.load(self.npz_path) as npz:
            count, mean, m2 = npz["target_stats"]
            rows = {str(exp): i for i, exp in enumerate(npz["exp_ids"])}
            # The arrays are written first, so after a crash they may be one entry ahead.
            picked = np.array([rows[e.exp_id] for e in self.entries], dtype=np.intp)
            self.embeddings = npz["embeddings"][picked]
        self._sim_count, self._sim_mean, self._sim_m2 = int(count), float(mean), float(m2)
        # Re-apply current scoring rules immediately on load so legacy unmeasured soup never sits
        # on inflated pre-calibration scores before the first new submission.
        for known in self.entries:
            self.rescore(known)

    # -- scores & migration ----------------------------------------------------------------------

    def needs_migration(self) -> bool:
        if self.scoring_version < SCORING_VERSION:
            return True
        return any(
            e.best_roi is not None and "crop_isolation" not in e.best_roi for e in self.entries
        )

    def configure_calibration(self, embedder: Embedder, bank: TargetBank) -> None:
        """Records target-bank calibration provenance and migrates legacy archives on resume."""
        new_cal = {
            "bank_hash": bank.bank_hash,
            "butterfly_ref": round(bank.butterfly_ref, 5),
            "distractor_ref": round(bank.distractor_ref, 5),
        }
        if self.needs_migration():
            self._migrate_legacy(embedder, bank)
        elif (
            self.calibration is not None
            and self.calibration.get("bank_hash")
            and bank.bank_hash
            and self.calibration.get("bank_hash") != bank.bank_hash
        ):
            log.warning(
                "Resuming archive calibrated with bank %s using bank %s; scores across generations "
                "may use slightly different target anchors",
                self.calibration.get("bank_hash"),
                bank.bank_hash,
            )
        self.calibration = new_cal
        self.scoring_version = SCORING_VERSION

    def _migrate_legacy(self, embedder: Embedder, bank: TargetBank) -> None:
        """Recomputes isolation, symmetry and calibrated target from saved crops for v1 entries."""
        log.info(
            "Migrating %d legacy archive entries from scoring_version=%d to %d",
            len(self.entries),
            self.scoring_version,
            SCORING_VERSION,
        )
        self._sim_count = 0
        self._sim_mean = 0.0
        self._sim_m2 = 0.0
        prefix = media_url("")
        migrated = 0
        for entry in self.entries:
            if entry.best_roi is None:
                continue
            crop_path: Path | None = None
            if entry.best_crop_url:
                rel = entry.best_crop_url.removeprefix(prefix)
                cand = (self.directory / rel).resolve()
                if cand.is_file() and cand.is_relative_to(self.directory.resolve()):
                    crop_path = cand
            if crop_path is None:
                cand = self.directory / "runs" / entry.exp_id / "best_crop.png"
                if cand.is_file():
                    crop_path = cand
            if crop_path is not None:
                with Image.open(crop_path) as image:
                    img = image.convert("RGB")
                sym = compute_bilateral_symmetry(img)
                emb = embedder.embed_images([img])[0]
                margin = score_against_target(emb, bank)
                cal = calibrate_target_score(margin, bank)
                entry.symmetry_score = sym.score
                entry.target_sim = margin
                entry.target_cal = cal
                entry.best_roi["crop_isolation"] = round(sym.isolation, 4)
                entry.best_roi["raw_symmetry"] = round(sym.raw_score, 4)
                self.observe_target_sim(margin)
                migrated += 1
            else:
                entry.symmetry_score = 0.0
                entry.target_sim = 0.0
                entry.target_cal = 0.0
                entry.best_roi["crop_isolation"] = 0.0
                entry.best_roi["raw_symmetry"] = 0.0
        self.scoring_version = SCORING_VERSION
        for entry in self.entries:
            self.rescore(entry)
        log.info("Migrated %d organism crops onto calibrated scoring v%d", migrated, SCORING_VERSION)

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
        if not has_organism:
            entry.target_z = NO_ROI_Z
            entry.target_cal = 0.0
            entry.organism_score = 0.0
            entry.butterfly_score = 0.0
            entry.lifeform_score = 0.0
            return
        entry.target_z = (entry.target_sim - mean) / sigma
        if "lifeform_score" in entry.best_roi and entry.lifeform_score == 0.0:
            entry.lifeform_score = float(entry.best_roi["lifeform_score"] or 0.0)
        if "lifeform_breakdown" in entry.best_roi and entry.lifeform_breakdown is None:
            entry.lifeform_breakdown = entry.best_roi["lifeform_breakdown"]
        # Never fabricate crop_isolation=1.0 for unmeasured legacy entries: missing isolation scores
        # 0.0 until migrated from the saved crop.
        has_isolation = "crop_isolation" in entry.best_roi
        if not has_isolation:
            entry.organism_score = 0.0
            entry.butterfly_score = 0.0
            entry.best_roi |= {"target_z": entry.target_z}
            return
        isolation = float(entry.best_roi["crop_isolation"])
        raw_symmetry = float(entry.best_roi.get("raw_symmetry", entry.symmetry_score))
        if "score" in entry.best_roi:
            entry.organism_score = compute_organism_score(float(entry.best_roi["score"]), isolation)
        entry.butterfly_score = compute_butterfly_score(entry.target_cal, raw_symmetry, isolation)
        if _has_lifeform(entry):
            # A tag on lifeforms: nothing that fails as a lifeform, and nothing seen in fewer
            # than `MIN_BUTTERFLY_FRAMES` snapshots, carries a butterfly score.
            frames = int(entry.best_roi.get("butterfly_frames", MIN_BUTTERFLY_FRAMES))
            if entry.lifeform_score < LIFEFORM_PASS or frames < MIN_BUTTERFLY_FRAMES:
                entry.butterfly_score = 0.0
        # The dashboard's ROI panel reads the scores from here.
        entry.best_roi |= {
            "symmetry_score": entry.symmetry_score,
            "raw_symmetry": round(raw_symmetry, 4),
            "target_sim": entry.target_sim,
            "target_cal": entry.target_cal,
            "target_z": entry.target_z,
            "crop_isolation": round(isolation, 4),
            "organism_score": round(entry.organism_score, 4),
            "lifeform_score": round(entry.lifeform_score, 4),
            "butterfly_score": round(entry.butterfly_score, 4),
        }

    # -- admission & dual-lens views -------------------------------------------------------------

    def selection_of(self, entry: ArchiveEntry) -> float:
        """Fitness for parent selection under the current objective and manual boosts."""
        return self._steered(entry, self.objective.selection_score(entry))

    def merit_of(self, entry: ArchiveEntry) -> float:
        """Niche merit under the current objective and manual boosts."""
        return self._steered(entry, self.objective.merit(entry))

    def rank_key(self, entry: ArchiveEntry) -> tuple[float, ...]:
        key = self.objective.rank_key(entry)
        return (self._steered(entry, key[0]), *key[1:])

    def _steered(self, entry: ArchiveEntry, score: float) -> float:
        fit = population_fit(entry.live_count, self.pop_goal)
        return score * fit + self.boosts.get(entry.exp_id, 0.0)

    def record_out_of_range(self) -> None:
        """Counts a run that ended outside the steered population range."""
        self.total_evaluated += 1

    def retire(self, exp_ids: frozenset[str] | set[str]) -> list[str]:
        """Retires the given active entries by hand. Returns the ones that changed."""
        changed = [e for e in self.entries if e.status == "active" and e.exp_id in exp_ids]
        for entry in changed:
            entry.status = "retired"
        return [e.exp_id for e in changed]

    def active(self) -> list[ArchiveEntry]:
        return [e for e in self.entries if e.status == "active"]

    def active_with_embeddings(self) -> tuple[list[ArchiveEntry], np.ndarray]:
        """Returns active archive entries alongside their aligned `(N_active, D)` embedding rows."""
        idx = [i for i, e in enumerate(self.entries) if e.status == "active"]
        if not idx:
            return [], np.zeros((0, 0), dtype=np.float32)
        return [self.entries[i] for i in idx], self.embeddings[idx]

    def leaderboard(self, lens: str = "lifeform") -> list[ArchiveEntry]:
        """Active entries sorted by `lifeform` (primary), `butterfly` (secondary), or `primary`."""
        return sorted(self.active(), key=lambda e: entry_rank_key(e, lens=lens), reverse=True)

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
        elif self.merit_of(entry) > self.merit_of(nearest):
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
        # Embeddings are append-only, including retired entries. A rejection or early stop
        # updates archive statistics but leaves every point in the dashboard unchanged.
        if len(self.entries) != self._projected_count:
            for entry, (pc1, pc2) in zip(self.entries, pca_2d(self.embeddings), strict=True):
                entry.pc1, entry.pc2 = float(pc1), float(pc2)
            self._projected_count = len(self.entries)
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
                "scoring_version": self.scoring_version,
                "updated_unix_ms": now_ms(),
                "target_name": TARGET_NAME,
                "embedder_model": self.embedder_model,
                "calibration": self.calibration,
                "objective": asdict(self.objective),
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
            row["exp_id"]: row.get("vlm_caption")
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
