"""Local SigLIP / OpenCLIP embeddings, the synthetic butterfly target bank and Open-Endedness
(spec.md section 7.3, items 2 and 3)."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

DEFAULT_MODEL = ("ViT-B-16-SigLIP", "webli")
FALLBACK_MODEL = ("ViT-B-32", "laion2b_s34b_b79k")
TARGET_PROMPT = (
    "a colorful bilaterally symmetric butterfly organism with paired wings and central body"
)


class Embedder(Protocol):
    name: str

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def embed_text(self, prompts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def pick_device(requested: str = "auto") -> str:
    """`cuda` (also what ROCm builds of PyTorch report), then `mps`, then `cpu`."""
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class OpenClipEmbedder:
    """Thread-safe `open_clip` model. Returns L2-normalized float32 rows."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL[0],
        pretrained: str = DEFAULT_MODEL[1],
        device: str = "auto",
        batch_size: int = 32,
    ):
        import open_clip
        import torch

        self.name = f"{model}/{pretrained}"
        self.device = pick_device(device)
        self.batch_size = batch_size
        self._torch = torch
        self._lock = threading.Lock()
        net, _, self._preprocess = open_clip.create_model_and_transforms(
            model, pretrained=pretrained, device=self.device
        )
        self._model = net.eval()
        self._tokenizer = open_clip.get_tokenizer(model)
        log.info("Loaded %s on %s", self.name, self.device)

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        inputs = [self._preprocess(image.convert("RGB")) for image in images]
        return self._encode(inputs, self._model.encode_image)

    def embed_text(self, prompts: Sequence[str]) -> np.ndarray:
        return self._encode(list(self._tokenizer(list(prompts))), self._model.encode_text)

    def _encode(self, inputs: list, encode) -> np.ndarray:
        if not inputs:
            raise ValueError("nothing to embed")
        torch = self._torch
        rows = []
        with self._lock, torch.inference_mode():
            for start in range(0, len(inputs), self.batch_size):
                batch = torch.stack(inputs[start : start + self.batch_size]).to(self.device)
                rows.append(encode(batch).float().cpu().numpy())
        return l2_normalize(np.concatenate(rows))


class MockEmbedder:
    """Downsampled pixels as embeddings. For offline unit tests only."""

    name = "mock"

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        rows = [np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32) for im in images]
        return l2_normalize(np.stack(rows).reshape(len(rows), -1) + 1.0)

    def embed_text(self, prompts: Sequence[str]) -> np.ndarray:
        seeds = [int.from_bytes(hashlib.sha256(p.encode()).digest()[:8]) for p in prompts]
        return l2_normalize(np.stack([np.random.default_rng(s).normal(size=192) for s in seeds]))


def create_embedder(
    model: str | None = None, pretrained: str | None = None, device: str = "auto"
) -> OpenClipEmbedder:
    """Loads the requested model. Only the default choice may fall back to `FALLBACK_MODEL`."""
    if model is not None:
        if pretrained is None:
            known = dict([DEFAULT_MODEL, FALLBACK_MODEL])
            if model not in known:
                raise ValueError(f"--clip-pretrained is required for model {model!r}")
            pretrained = known[model]
        return OpenClipEmbedder(model, pretrained, device)
    if pretrained is not None:
        raise ValueError("--clip-pretrained needs --clip-model")
    try:
        return OpenClipEmbedder(*DEFAULT_MODEL, device)
    except Exception as error:  # Download, cache and tokenizer failures have no common type.
        log.warning("Cannot load %s (%s); falling back to %s", DEFAULT_MODEL, error, FALLBACK_MODEL)
        return OpenClipEmbedder(*FALLBACK_MODEL, device)


# ------------------------------------------------------------------------------------------------
# Synthetic Voronoi butterfly targets
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetBank:
    names: list[str]
    #: One normalized row per synthetic butterfly.
    embeddings: np.ndarray
    #: Normalized mean of the rows, gently pulled towards the text prompt.
    prototype: np.ndarray
    #: Optional normalized mean of synthetic Voronoi distractors (circles + noise) to cancel
    #: shared Voronoi texture bias so shape & morphology drive `target_sim`.
    distractor_prototype: np.ndarray | None = None
    distractor_weight: float = 0.75


def build_butterfly_target_bank(
    synthetic_dir: str | Path,
    embedder: Embedder,
    text_weight: float = 0.1,
    distractor_weight: float = 0.75,
) -> TargetBank:
    """Embeds `butterflies/*.png` (and optional `distractors/*.png` baseline) of a
    `sim-server render-synthetic` output directory."""
    paths = sorted(Path(synthetic_dir, "butterflies").glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no butterflies/*.png in {synthetic_dir}")
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    embeddings = embedder.embed_images(images)
    prototype = l2_normalize(embeddings.mean(axis=0))
    if text_weight > 0.0:
        text = embedder.embed_text([TARGET_PROMPT])[0]
        prototype = l2_normalize((1.0 - text_weight) * prototype + text_weight * text)

    distractor_prototype: np.ndarray | None = None
    dist_paths = sorted(Path(synthetic_dir, "distractors").glob("*.png"))
    if dist_paths and distractor_weight > 0.0:
        dist_images = []
        for path in dist_paths:
            with Image.open(path) as image:
                dist_images.append(image.convert("RGB"))
        dist_embs = embedder.embed_images(dist_images)
        distractor_prototype = l2_normalize(dist_embs.mean(axis=0))

    return TargetBank(
        [p.name for p in paths],
        embeddings,
        prototype,
        distractor_prototype=distractor_prototype,
        distractor_weight=distractor_weight,
    )


def score_against_target(emb: np.ndarray, bank: TargetBank) -> float:
    """Half similarity to the prototype, half mean similarity to the three closest variants,
    minus a contrastive Voronoi-distractor baseline when available."""
    emb = l2_normalize(emb)
    closest = np.sort(bank.embeddings @ emb)[-3:]
    pos = 0.5 * (bank.prototype @ emb) + 0.5 * closest.mean()
    if bank.distractor_prototype is not None and bank.distractor_weight > 0.0:
        neg = float(bank.distractor_prototype @ emb)
        return float(pos - bank.distractor_weight * neg)
    return float(pos)


# ------------------------------------------------------------------------------------------------
# Open-Endedness
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenEndedness:
    score: float = 0.0
    trend: float = 0.0
    lag: float = 0.0
    pop: float = 0.0
    self_delta: float = 0.0


def compute_open_endedness(
    trajectory: np.ndarray, archive_embeddings: np.ndarray | None = None
) -> OpenEndedness:
    """Scores L2-normalized macro embeddings `(T, D)` of one run, oldest first.

    `trend` is the slope over the run's normalized time, so it does not depend on the number of
    snapshots. The first point is left out of the fit when possible: its distance to itself is 0 by
    definition, which would make a run that jumps once and then freezes look like steady growth.
    """
    e = l2_normalize(np.atleast_2d(trajectory))
    steps = len(e)
    pop = 0.0
    if archive_embeddings is not None and len(archive_embeddings):
        pop = max(0.0, 1.0 - float(np.max(archive_embeddings @ e[-1])))
    if steps < 2:
        return OpenEndedness(score=0.20 * pop, pop=pop)

    self_delta = float(np.mean(1.0 - np.sum(e[1:] * e[:-1], axis=1)))
    lag = float(np.mean(1.0 - e[:-1] @ e[-1]))
    from_start = 1.0 - e @ e[0]
    time = np.linspace(0.0, 1.0, steps)
    first = 1 if steps >= 4 else 0
    trend = float(np.polyfit(time[first:], from_start[first:], 1)[0])
    score = 0.45 * lag + 0.30 * max(trend, 0.0) + 0.20 * pop + 0.05 * self_delta
    return OpenEndedness(score, trend, lag, pop, self_delta)
