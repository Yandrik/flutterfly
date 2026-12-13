"""Genome Atlas: which recipes (genome + physics) grow which behaviours, and how reliably.

behavior_atlas_spec.md sections 7 to 9. The atlas lives in `<archive>/atlas/`:

- `atlas.sqlite`, the source of truth (WAL mode, one writer, many readers),
- `genomes/<hash[:2]>/<hash>.json.gz`, every genome stored once by its `WorldGenome.digest()`.

Unlike the novelty archive it never turns an observation away: a run that was not novel enough
for `archive.json` may still be the most reliable producer of a behaviour.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sqlite3
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from .behavior import DESCRIPTOR_VERSION, Behavior
from .genome import WorldGenome
from .taxonomy import CONFIDENT, TAXONOMY_VERSION, labels

ATLAS_DIR = "atlas"
DB_NAME = "atlas.sqlite"
#: Wilson lower bound at which a recipe counts as confirmed for a class: 3 hits in 3 seeds
#: (0.44) pass, 2 in 3 (0.21) do not.
CONFIRMED_RELIABILITY = 0.4

#: Config keys that set the conditions of a run rather than its dynamics. They are left out of
#: `physics_hash`, so the same recipe tried on another seed or world size is the same recipe.
CONDITION_KEYS = frozenset(
    {
        "seed",
        "preset_name",
        "grid_size",
        "target_pop",
        "max_cells",
        "initial_pop",
        "clonal_founders",
        "init_mode",
        "num_genomes",
    }
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS genome (
    hash TEXT PRIMARY KEY,
    rnn_hidden INTEGER NOT NULL,
    rnn_fan_in INTEGER NOT NULL,
    stored INTEGER NOT NULL,
    parent_hash TEXT,
    parent_b_hash TEXT,
    op TEXT,
    first_seen_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS recipe (
    id INTEGER PRIMARY KEY,
    genome_hash TEXT NOT NULL REFERENCES genome(hash),
    physics_hash TEXT NOT NULL,
    physics_json TEXT NOT NULL,
    UNIQUE (genome_hash, physics_hash)
);
CREATE TABLE IF NOT EXISTS trial (
    exp_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    seed INTEGER NOT NULL,
    grid_size INTEGER NOT NULL,
    target_pop INTEGER NOT NULL,
    init_mode TEXT,
    num_genomes INTEGER NOT NULL,
    ticks INTEGER NOT NULL,
    adapter_name TEXT,
    shader_hash TEXT,
    config_json TEXT NOT NULL,
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_genome (
    exp_id TEXT NOT NULL REFERENCES trial(exp_id),
    slot INTEGER NOT NULL,
    recipe_id INTEGER NOT NULL REFERENCES recipe(id),
    PRIMARY KEY (exp_id, slot)
);
CREATE TABLE IF NOT EXISTS observation (
    id INTEGER PRIMARY KEY,
    exp_id TEXT NOT NULL REFERENCES trial(exp_id),
    recipe_id INTEGER REFERENCES recipe(id),
    slot INTEGER NOT NULL,
    context TEXT NOT NULL,
    track_json TEXT NOT NULL,
    descriptor_json TEXT NOT NULL,
    descriptor_version INTEGER NOT NULL,
    butterfly_score REAL,
    organism_score REAL
);
CREATE TABLE IF NOT EXISTS observation_class (
    obs_id INTEGER NOT NULL REFERENCES observation(id),
    class TEXT NOT NULL,
    confidence REAL NOT NULL,
    taxonomy_version INTEGER NOT NULL,
    PRIMARY KEY (obs_id, class)
);
CREATE TABLE IF NOT EXISTS label (
    obs_id INTEGER NOT NULL REFERENCES observation(id),
    class TEXT NOT NULL,
    author TEXT,
    created_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS observation_recipe ON observation(recipe_id);
CREATE INDEX IF NOT EXISTS observation_class_by_class ON observation_class(class, confidence);
CREATE INDEX IF NOT EXISTS trial_genome_recipe ON trial_genome(recipe_id);
"""


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def physics_of(config: Mapping[str, object]) -> dict:
    return {k: config[k] for k in sorted(config) if k not in CONDITION_KEYS}


def physics_hash(config: Mapping[str, object]) -> str:
    canonical = json.dumps(physics_of(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def wilson_lower_bound(hits: int, n: int, z: float = 1.96) -> float:
    """Lower end of the 95 % Wilson interval, so 1/1 ranks below 9/10."""
    if n <= 0:
        return 0.0
    p = hits / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / (1 + z * z / n))


@dataclass(frozen=True)
class RecipeHit:
    """One answer to `Atlas.query`."""

    recipe_id: int
    genome_hash: str
    seeds_tested: int
    seeds_hit: int
    reliability: float
    best_obs_id: int
    best_exp_id: str
    best_confidence: float

    def summary(self) -> str:
        return (
            f"recipe {self.recipe_id:>5}  genome {self.genome_hash[:12]}  "
            f"{self.seeds_hit}/{self.seeds_tested} seeds  reliability {self.reliability:.2f}  "
            f"best obs {self.best_obs_id} in {self.best_exp_id} ({self.best_confidence:.2f})"
        )


@dataclass(frozen=True)
class ClassSummary:
    name: str
    observations: int
    recipes: int
    confirmed: int


class Atlas:
    """Thread-safe handle on one atlas directory."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.directory / DB_NAME, check_same_thread=False, timeout=30.0)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.executescript(_SCHEMA)

    @classmethod
    def for_archive(cls, archive_dir: str | Path) -> Atlas:
        return cls(Path(archive_dir) / ATLAS_DIR)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- genomes & recipes -----------------------------------------------------------------------

    def genome_path(self, digest: str) -> Path:
        return self.directory / "genomes" / digest[:2] / f"{digest}.json.gz"

    def store_genome(
        self,
        genome: WorldGenome,
        *,
        keep_weights: bool = True,
        parent_hash: str | None = None,
        parent_b_hash: str | None = None,
        op: str | None = None,
    ) -> str:
        """Records a genome (and, with `keep_weights`, its weights) and returns its hash."""
        digest = genome.digest()
        path = self.genome_path(digest)
        if keep_weights and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(genome.to_dict(), separators=(",", ":")).encode()
            partial = path.with_name(f".{path.name}.tmp")
            partial.write_bytes(gzip.compress(payload, mtime=0))
            partial.replace(path)
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO genome VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (digest, genome.rnn_hidden, genome.rnn_fan_in, int(keep_weights),
                 parent_hash, parent_b_hash, op, now_ms()),
            )  # fmt: skip
            if keep_weights:
                self._db.execute("UPDATE genome SET stored = 1 WHERE hash = ?", (digest,))
        return digest

    def load_genome(self, digest: str) -> WorldGenome:
        path = self.genome_path(digest)
        if not path.exists():
            raise FileNotFoundError(f"the atlas has no weights for genome {digest}")
        data = json.loads(gzip.decompress(path.read_bytes()))
        return WorldGenome(
            rnn_hidden=int(data["rnn_hidden"]),
            rnn_fan_in=int(data["rnn_fan_in"]),
            weights=data["weights"],
            format_version=int(data.get("format_version", 2)),
        )

    def recipe_id(self, genome_hash: str, config: Mapping[str, object]) -> int:
        """The recipe of a genome under the physics of `config` (conditions ignored)."""
        physics = physics_of(config)
        digest = physics_hash(config)
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO recipe (genome_hash, physics_hash, physics_json)"
                " VALUES (?, ?, ?)",
                (genome_hash, digest, json.dumps(physics, sort_keys=True)),
            )
            row = self._db.execute(
                "SELECT id FROM recipe WHERE genome_hash = ? AND physics_hash = ?",
                (genome_hash, digest),
            ).fetchone()
        return int(row["id"])

    # -- recording -------------------------------------------------------------------------------

    def record_trial(
        self,
        exp_id: str,
        config: Mapping[str, object],
        *,
        status: str,
        ticks: int,
        recipes: Mapping[int, int],
        mode: str = "sweep",
        adapter_name: str = "",
        shader_hash: str = "",
    ) -> None:
        """One simulated world. `recipes` maps genome number (1-based) to recipe id.

        Early-stopped trials are recorded too: a recipe that dies on a seed failed on that seed.
        Recording a trial again replaces it and its observations.
        """
        with self._lock, self._db:
            self._delete_trial(exp_id)
            self._db.execute(
                "INSERT INTO trial VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    exp_id, mode, status, int(config.get("seed", 0)),
                    int(config.get("grid_size", 0)), int(config.get("target_pop", 0)),
                    config.get("init_mode"), int(config.get("num_genomes", 1) or 1), int(ticks),
                    adapter_name, shader_hash or None, json.dumps(config, sort_keys=True),
                    now_ms(),
                ),
            )  # fmt: skip
            self._db.executemany(
                "INSERT INTO trial_genome VALUES (?, ?, ?)",
                [(exp_id, slot, rid) for slot, rid in sorted(recipes.items())],
            )

    def _delete_trial(self, exp_id: str) -> None:
        ids = [
            r[0] for r in self._db.execute("SELECT id FROM observation WHERE exp_id = ?", (exp_id,))
        ]
        for table in ("observation_class", "label"):
            self._db.executemany(f"DELETE FROM {table} WHERE obs_id = ?", [(i,) for i in ids])
        for table in ("observation", "trial_genome", "trial"):
            self._db.execute(f"DELETE FROM {table} WHERE exp_id = ?", (exp_id,))

    def record_observation(
        self,
        exp_id: str,
        behavior: Behavior,
        track: Mapping[str, object],
        *,
        butterfly_score: float | None = None,
        organism_score: float | None = None,
    ) -> int:
        """One structure of a recorded trial, classified on the way in. Returns its id.

        It is credited to the recipe of its genome; chimeras (several genomes) to none.
        """
        classes = labels(behavior, butterfly_score)
        with self._lock, self._db:
            trial = self._db.execute(
                "SELECT num_genomes FROM trial WHERE exp_id = ?", (exp_id,)
            ).fetchone()
            if trial is None:
                raise KeyError(f"record trial {exp_id} before its observations")
            row = self._db.execute(
                "SELECT recipe_id FROM trial_genome WHERE exp_id = ? AND slot = ?",
                (exp_id, behavior.genome),
            ).fetchone()
            if "chimera" in classes:
                context, recipe = "chimera", None
            else:
                context = "solo" if trial["num_genomes"] == 1 else "shared"
                recipe = row["recipe_id"] if row else None
            cursor = self._db.execute(
                "INSERT INTO observation (exp_id, recipe_id, slot, context, track_json,"
                " descriptor_json, descriptor_version, butterfly_score, organism_score)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    exp_id, recipe, behavior.genome, context, json.dumps(track),
                    json.dumps(behavior.to_json()), DESCRIPTOR_VERSION, butterfly_score,
                    organism_score,
                ),
            )  # fmt: skip
            obs_id = int(cursor.lastrowid)
            self._db.executemany(
                "INSERT INTO observation_class VALUES (?, ?, ?, ?)",
                [(obs_id, name, conf, TAXONOMY_VERSION) for name, conf in classes.items()],
            )
        return obs_id

    def reclassify(self) -> int:
        """Re-labels every stored descriptor with the current taxonomy. Returns the count."""
        with self._lock, self._db:
            rows = self._db.execute(
                "SELECT id, descriptor_json, butterfly_score FROM observation"
            ).fetchall()
            self._db.execute("DELETE FROM observation_class")
            for row in rows:
                behavior = Behavior.from_json(json.loads(row["descriptor_json"]))
                self._db.executemany(
                    "INSERT INTO observation_class VALUES (?, ?, ?, ?)",
                    [
                        (row["id"], name, conf, TAXONOMY_VERSION)
                        for name, conf in labels(behavior, row["butterfly_score"]).items()
                    ],
                )
        return len(rows)

    # -- queries ---------------------------------------------------------------------------------

    def query(
        self,
        classes: Sequence[str],
        *,
        min_reliability: float = 0.0,
        min_confidence: float = CONFIDENT,
        top: int = 10,
    ) -> list[RecipeHit]:
        """Recipes that produced one structure with *all* `classes`, most reliable first.

        A seed counts as tested if the recipe ran alone in a world with it (also when that world
        died early), and as a hit if one of that world's structures had every class at
        `min_confidence` or more. Shared-world sightings do not count as evidence yet.
        """
        if not classes:
            raise ValueError("name at least one class")
        placeholders = ",".join("?" * len(classes))
        with self._lock:
            matches = self._db.execute(
                f"""
                SELECT o.id, o.exp_id, o.recipe_id, t.seed, MIN(c.confidence) AS confidence
                FROM observation o
                JOIN observation_class c ON c.obs_id = o.id
                JOIN trial t ON t.exp_id = o.exp_id
                WHERE o.recipe_id IS NOT NULL AND o.context = 'solo'
                  AND c.class IN ({placeholders}) AND c.confidence >= ?
                GROUP BY o.id
                HAVING COUNT(DISTINCT c.class) = ?
                """,
                (*classes, min_confidence, len(set(classes))),
            ).fetchall()
            hits: dict[int, set[int]] = {}
            best: dict[int, sqlite3.Row] = {}
            for m in matches:
                hits.setdefault(m["recipe_id"], set()).add(m["seed"])
                if (
                    m["recipe_id"] not in best
                    or m["confidence"] > best[m["recipe_id"]]["confidence"]
                ):
                    best[m["recipe_id"]] = m
            out = []
            for recipe_id, seeds in hits.items():
                tested = self._seeds_tested(recipe_id)
                n = max(len(tested), len(seeds))
                reliability = wilson_lower_bound(len(seeds), n)
                if reliability < min_reliability:
                    continue
                b = best[recipe_id]
                genome = self._db.execute(
                    "SELECT genome_hash FROM recipe WHERE id = ?", (recipe_id,)
                ).fetchone()["genome_hash"]
                out.append(
                    RecipeHit(
                        recipe_id, genome, n, len(seeds), reliability, int(b["id"]),
                        b["exp_id"], float(b["confidence"]),
                    )
                )  # fmt: skip
        out.sort(key=lambda h: (h.reliability, h.seeds_hit, h.best_confidence), reverse=True)
        return out[:top]

    def _seeds_tested(self, recipe_id: int) -> set[int]:
        rows = self._db.execute(
            "SELECT DISTINCT t.seed FROM trial t JOIN trial_genome g ON g.exp_id = t.exp_id"
            " WHERE g.recipe_id = ? AND t.num_genomes = 1",
            (recipe_id,),
        )
        return {r[0] for r in rows}

    def summary(self) -> list[ClassSummary]:
        """Per class: confident observations, recipes that showed it, recipes confirmed for it."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT c.class, COUNT(*) AS n, COUNT(DISTINCT o.recipe_id) AS recipes
                FROM observation_class c JOIN observation o ON o.id = c.obs_id
                WHERE c.confidence >= ?
                GROUP BY c.class ORDER BY n DESC
                """,
                (CONFIDENT,),
            ).fetchall()
        return [
            ClassSummary(
                r["class"], r["n"], r["recipes"],
                len(self.query([r["class"]], min_reliability=CONFIRMED_RELIABILITY, top=1_000_000)),
            )
            for r in rows
        ]  # fmt: skip

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                table: self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("genome", "recipe", "trial", "observation")
            }

    def observation(self, obs_id: int) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM observation WHERE id = ?", (obs_id,)).fetchone()
            if row is None:
                raise KeyError(f"no observation {obs_id}")
            classes = self._db.execute(
                "SELECT class, confidence FROM observation_class WHERE obs_id = ?"
                " ORDER BY confidence DESC",
                (obs_id,),
            ).fetchall()
        return dict(row) | {
            "descriptor": json.loads(row["descriptor_json"]),
            "track": json.loads(row["track_json"]),
            "classes": {c["class"]: c["confidence"] for c in classes},
        }

    def export_recipe(
        self, recipe_id: int, out_dir: str | Path, obs_id: int | None = None
    ) -> tuple[Path, Path]:
        """Writes `genome.json` and `preset.json` for `sim-server run --genome ... --preset ...`.

        The preset takes the recipe's physics and the conditions (seed, world size, ...) of the
        trial that showed observation `obs_id`, or of the recipe's newest trial.
        """
        out = Path(out_dir)
        with self._lock:
            recipe = self._db.execute("SELECT * FROM recipe WHERE id = ?", (recipe_id,)).fetchone()
            if recipe is None:
                raise KeyError(f"no recipe {recipe_id}")
            if obs_id is not None:
                trial = self._db.execute(
                    "SELECT t.config_json FROM observation o JOIN trial t ON t.exp_id = o.exp_id"
                    " WHERE o.id = ? AND o.recipe_id = ?",
                    (obs_id, recipe_id),
                ).fetchone()
                if trial is None:
                    raise KeyError(f"observation {obs_id} does not belong to recipe {recipe_id}")
            else:
                trial = self._db.execute(
                    "SELECT t.config_json FROM trial t JOIN trial_genome g ON g.exp_id = t.exp_id"
                    " WHERE g.recipe_id = ? ORDER BY t.created_ms DESC, t.rowid DESC LIMIT 1",
                    (recipe_id,),
                ).fetchone()
        genome = self.load_genome(recipe["genome_hash"])
        conditions = json.loads(trial["config_json"]) if trial else {}
        preset = {k: v for k, v in conditions.items() if k in CONDITION_KEYS}
        preset |= json.loads(recipe["physics_json"])
        out.mkdir(parents=True, exist_ok=True)
        genome_path, preset_path = out / "genome.json", out / "preset.json"
        genome.save(genome_path)
        preset_path.write_text(json.dumps(preset, indent=2, sort_keys=True) + "\n")
        return genome_path, preset_path


def record_world(
    atlas: Atlas,
    exp_id: str,
    config: Mapping[str, object],
    genomes: Mapping[int, WorldGenome],
    observations: Iterable[tuple[Behavior, Mapping[str, object], float | None, float | None]],
    *,
    status: str,
    ticks: int,
    shader_hash: str = "",
    adapter_name: str = "",
    mode: str = "sweep",
    lineage: Mapping[int, tuple[str | None, str | None, str | None]] | None = None,
) -> list[int]:
    """Records a whole trial: its genomes, recipes, the trial and every observation.

    `genomes` maps genome number (1-based) to DNA; `observations` yields `(behavior, track json,
    butterfly score, organism score)`; `lineage` maps genome number to `(parent hash, mate hash,
    operation)`. Weights of early-stopped worlds are not kept, only their hashes.
    """
    keep = status == "evaluated"
    recipes = {}
    for slot, genome in genomes.items():
        parent, mate, op = (lineage or {}).get(slot, (None, None, None))
        digest = atlas.store_genome(
            genome, keep_weights=keep, parent_hash=parent, parent_b_hash=mate, op=op
        )
        recipes[slot] = atlas.recipe_id(digest, config)
    atlas.record_trial(
        exp_id, config, status=status, ticks=ticks, recipes=recipes, mode=mode,
        adapter_name=adapter_name, shader_hash=shader_hash,
    )  # fmt: skip
    return [
        atlas.record_observation(exp_id, b, track, butterfly_score=bf, organism_score=org)
        for b, track, bf, org in observations
    ]
