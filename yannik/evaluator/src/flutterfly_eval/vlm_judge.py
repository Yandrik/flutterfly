"""Tier-2 batch verification of the best archive entries by a vision-language model
(spec.md section 7.4), through any OpenAI-compatible `/chat/completions` endpoint.

The order of the stages guards against prompt inflation: the model first describes the picture
without knowing what is searched for, then picks from a shuffled list, and only then compares
pairs, where a win counts only if it survives swapping the two pictures.
"""

from __future__ import annotations

import base64
import json
import logging
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from .archive import media_url, now_ms, update_captions

log = logging.getLogger(__name__)

TARGET_CHOICE = "a butterfly or moth"
DISTRACTOR_CHOICES = (
    "a round blob or single cell",
    "random noise or confetti",
    "a fish or tadpole",
    "a flower or plant",
    "a worm or filament",
    "none of these",
)
CAPTION_PROMPT = (
    "Describe in one short sentence what the shape in this image most looks like. Mention its "
    "outline, symmetry and any distinct parts. Do not guess how the image was made."
)
DUEL_PROMPT = (
    "Which image shows a shape that looks more like a butterfly, with a central body and paired "
    "wings: the first or the second? Reply with only 1 or 2, or 0 if neither looks like one."
)


class VlmClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/", headers=headers, timeout=120.0,
            transport=transport or httpx.HTTPTransport(retries=3),
        )  # fmt: skip

    def ask(self, prompt: str, images: list[bytes]) -> str:
        content: list[dict] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64.b64encode(i).decode()}"},
            }
            for i in images
        ]
        content.append({"type": "text", "text": prompt})
        response = self._http.post(
            "chat/completions",
            json={"model": self.model, "messages": [{"role": "user", "content": content}]},
        )
        response.raise_for_status()
        return (response.json()["choices"][0]["message"]["content"] or "").strip()


@dataclass
class Judgement:
    exp_id: str
    caption: str = ""
    #: Forced choices that picked the butterfly, out of two differently shuffled lists.
    forced_hits: int = 0
    forced_answers: list[str] = field(default_factory=list)
    duel_points: float = 0.0
    duels: int = 0

    @property
    def rank_key(self) -> tuple[float, float]:
        return self.forced_hits, self.duel_points / max(self.duels, 1)

    def summary(self) -> str:
        duels = f", duels {self.duel_points:g}/{self.duels}" if self.duels else ""
        return f"{self.caption} [butterfly {self.forced_hits}/2{duels}]"


def _forced_choice(client: VlmClient, image: bytes, rng: random.Random) -> str:
    options = [TARGET_CHOICE, *DISTRACTOR_CHOICES]
    rng.shuffle(options)
    listing = "\n".join(f"{chr(65 + i)}) {option}" for i, option in enumerate(options))
    answer = client.ask(
        f"What does the shape in this image look like most?\n{listing}\n"
        "Reply with only the letter.",
        [image],
    )
    match = re.search(rf"\b([A-{chr(64 + len(options))}])\b", answer.upper())
    return options[ord(match[1]) - 65] if match else f"unparsed: {answer[:80]}"


def _duel(client: VlmClient, a: bytes, b: bytes) -> float:
    """1 if `a` wins in both orders, 0 if `b` does, otherwise a draw."""

    def winner(first: bytes, second: bytes) -> int:
        match = re.search(r"[012]", client.ask(DUEL_PROMPT, [first, second]))
        return int(match[0]) if match else 0

    votes = (winner(a, b), winner(b, a))
    return {(1, 2): 1.0, (2, 1): 0.0}.get(votes, 0.5)


def judge_images(
    client: VlmClient, images: dict[str, bytes], duel_rounds: int = 3, seed: int = 0
) -> list[Judgement]:
    """Judges `{exp_id: png}` and returns the verdicts, best first."""
    rng = random.Random(seed)
    results = {exp_id: Judgement(exp_id) for exp_id in images}
    for exp_id, image in images.items():
        result = results[exp_id]
        result.caption = " ".join(client.ask(CAPTION_PROMPT, [image]).split())
        result.forced_answers = [_forced_choice(client, image, rng) for _ in range(2)]
        result.forced_hits = result.forced_answers.count(TARGET_CHOICE)
        log.info("%s: %s", exp_id, result.summary())

    # Swiss rounds: neighbors in the current ranking meet, without rematches.
    met: set[frozenset[str]] = set()
    for _ in range(duel_rounds):
        waiting = sorted(results.values(), key=lambda r: r.rank_key, reverse=True)
        while waiting:
            a = waiting.pop(0)
            b = next((r for r in waiting if frozenset((a.exp_id, r.exp_id)) not in met), None)
            if b is None:
                continue
            waiting.remove(b)
            met.add(frozenset((a.exp_id, b.exp_id)))
            points = _duel(client, images[a.exp_id], images[b.exp_id])
            a.duel_points += points
            b.duel_points += 1.0 - points
            a.duels += 1
            b.duels += 1
    return sorted(results.values(), key=lambda r: r.rank_key, reverse=True)


def select_candidates(archive_dir: Path, top: int) -> dict[str, bytes]:
    """Best crops of the active entries with the highest butterfly scores."""
    entries = json.loads((archive_dir / "archive.json").read_text())["entries"]
    ranked = sorted(
        (e for e in entries if e["status"] == "active" and e["best_crop_url"]),
        key=lambda e: e["butterfly_score"],
        reverse=True,
    )
    prefix = media_url("")
    return {
        e["exp_id"]: (archive_dir / e["best_crop_url"].removeprefix(prefix)).read_bytes()
        for e in ranked[:top]
    }


def run_vlm_judge(
    archive_dir: Path, client: VlmClient, top: int = 30, duel_rounds: int = 3
) -> list[Judgement]:
    """Judges the archive's leaders, writes their captions and a full `vlm_judge.json` report."""
    images = select_candidates(archive_dir, top)
    if not images:
        return []
    verdicts = judge_images(client, images, duel_rounds)
    update_captions(archive_dir, {v.exp_id: v.summary() for v in verdicts})
    report = {
        "model": client.model,
        "created_unix_ms": now_ms(),
        "ranking": [asdict(v) for v in verdicts],
    }
    (archive_dir / "vlm_judge.json").write_text(json.dumps(report, indent=1))
    return verdicts
