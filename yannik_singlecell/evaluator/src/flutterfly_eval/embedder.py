"""Local SigLIP / OpenCLIP embeddings, the synthetic butterfly target bank and Open-Endedness
(spec.md section 7.3, items 2 and 3)."""

from __future__ import annotations

import colorsys
import hashlib
import logging
import math
import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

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
    build = "ROCm" if getattr(torch.version, "hip", None) else "CUDA" if torch.version.cuda else "CPU"
    log.warning(
        "No GPU for torch %s (%s build): embedding on the CPU, which is slow. An AMD card needs "
        "the ROCm build, which ../run_eval.sh installs",
        torch.__version__,
        build,
    )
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
# Synthetic Voronoi butterfly targets & calibrated failure-mode distractors
# ------------------------------------------------------------------------------------------------

_OBSIDIAN_RGB = np.array([3.0, 5.0, 9.0], dtype=np.float32)


def _hsv_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty((len(h), 3), dtype=np.float32)
    for i in range(len(h)):
        out[i] = colorsys.hsv_to_rgb(float(h[i] % 1.0), float(s[i]), float(v[i]))
    return out


def _render_voronoi_stained_glass(
    centers: np.ndarray,
    colors: np.ndarray,
    splat_radius: float,
    size: int = 256,
    bokeh_gamma: float = 1.75,
    seam_strength: float = 0.85,
) -> Image.Image:
    """Renders a 2D cell cloud through the same depth-Voronoi stained-glass look as sim-core."""
    ys, xs = np.mgrid[0:size, 0:size]
    pts = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], axis=1)
    tree = cKDTree(centers)
    dists, idx = tree.query(pts, workers=1)
    dists = dists.reshape(size, size).astype(np.float32)
    ids = idx.reshape(size, size) + 1
    r_norm = dists / max(splat_radius, 1e-3)
    inside = r_norm <= 1.0
    ids = np.where(inside, ids, 0)

    # 1px dark Voronoi seam where neighboring pixels belong to different live cells.
    right = np.pad(ids[:, 1:], ((0, 0), (0, 1)), mode="edge")
    below = np.pad(ids[1:, :], ((0, 1), (0, 0)), mode="edge")
    seam = inside & (((right != ids) & (right != 0)) | ((below != ids) & (below != 0)))

    falloff = np.where(inside, np.power(np.clip(1.0 - r_norm, 0.0, 1.0), bokeh_gamma), 0.0)
    rgb = colors[np.clip(ids - 1, 0, len(colors) - 1)]
    lit = rgb * falloff[..., None] * np.where(seam, 1.0 - seam_strength, 1.0)[..., None]
    out = np.clip(_OBSIDIAN_RGB + lit * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out)


def generate_failure_distractors(
    size: int = 256, seed_offset: int = 0
) -> dict[str, list[Image.Image]]:
    """In-style Voronoi distractors covering real simulator failure modes.

    Includes wall-to-wall Voronoi mosaics/confetti, diagonal wavy filaments/ridges, radial
    oasis rosettes embedded in background carpets, plus isolated circle/noise fallbacks.
    Pass a nonzero `seed_offset` to generate held-out variants for out-of-sample evaluation.
    """
    out: dict[str, list[Image.Image]] = {"mosaic": [], "filament": [], "rosette": []}
    s = float(size)

    # 1. Wall-to-wall colorful Voronoi mosaics & rainbow confetti.
    for i in range(4):
        rng = np.random.default_rng(7100 + seed_offset + i)
        count = 140 + 180 * i
        centers = rng.random((count, 2)) * s
        if i % 2 == 0:
            hues = rng.random(count)
        else:
            # Patchy color domains (like dense mosaic crops).
            base = rng.random()
            hues = (
                base
                + 0.35 * np.sin(centers[:, 0] * 0.03 + i)
                + 0.35 * np.cos(centers[:, 1] * 0.03 - i)
                + 0.08 * rng.normal(size=count)
            )
        colors = _hsv_rgb(hues, np.full(count, 0.92), rng.uniform(0.75, 1.0, count))
        splat = max(s / math.sqrt(count) * 2.2, 18.0)
        out["mosaic"].append(_render_voronoi_stained_glass(centers, colors, splat, size=size))

    # 2. Diagonal / curved wavy Voronoi ribbons and crushed ridges.
    for i in range(4):
        rng = np.random.default_rng(7200 + seed_offset + i)
        angle = (i * 0.72 + 0.35 + 0.13 * seed_offset) * math.pi
        ca, sa = math.cos(angle), math.sin(angle)
        n_ridge, n_flank = 420, 260
        u = rng.uniform(-0.75, 0.75, n_ridge) * s
        wave = 0.08 * s * np.sin(u * 0.035 + i * 1.4)
        v = wave + rng.normal(0.0, 0.045 * s, n_ridge)
        # Second parallel band so ridges look like wave trains.
        shift = (rng.integers(0, 2, n_ridge) * 2 - 1) * 0.24 * s
        v_band = v + shift
        rx = 0.5 * s + u * ca - v_band * sa
        ry = 0.5 * s + u * sa + v_band * ca
        fx = rng.random(n_flank) * s
        fy = rng.random(n_flank) * s
        centers = np.vstack([np.stack([rx, ry], axis=1), np.stack([fx, fy], axis=1)])
        h0 = (0.17 * i + 0.35 + 0.07 * seed_offset) % 1.0
        hues = np.concatenate([
            h0 + 0.14 * np.sin(u * 0.02) + 0.06 * rng.normal(size=n_ridge),
            (h0 + 0.30 + 0.25 * rng.random(n_flank)),
        ])
        vals = np.concatenate([rng.uniform(0.8, 1.0, n_ridge), rng.uniform(0.55, 0.95, n_flank)])
        colors = _hsv_rgb(hues, np.full(len(centers), 0.92), vals)
        out["filament"].append(_render_voronoi_stained_glass(centers, colors, 28.0, size=size))

    # 3. Radial concentric oasis rosettes surrounded by a background cell carpet.
    for i in range(4):
        rng = np.random.default_rng(7300 + seed_offset + i)
        n_core, n_bg = 520, 480
        ang = rng.uniform(0.0, math.tau, n_core)
        rad = 0.38 * s * np.sqrt(rng.random(n_core))
        rad *= 1.0 + 0.12 * np.sin(5 * ang + i) + 0.07 * np.cos(9 * ang)
        cx = 0.5 * s + rad * np.cos(ang)
        cy = 0.5 * s + rad * np.sin(ang)
        bx = rng.random(n_bg) * s
        by = rng.random(n_bg) * s
        centers = np.vstack([np.stack([cx, cy], axis=1), np.stack([bx, by], axis=1)])
        h_core = (0.78 + 0.18 * i + 0.11 * seed_offset) % 1.0
        h_bg = (h_core + 0.28) % 1.0
        hues = np.concatenate([
            h_core - 0.16 * (rad / (0.38 * s)) + 0.03 * rng.normal(size=n_core),
            h_bg + 0.03 * rng.normal(size=n_bg),
        ])
        vals = np.concatenate([
            np.clip(1.0 - 0.35 * (rad / (0.38 * s)), 0.55, 1.0),
            rng.uniform(0.55, 0.78, n_bg),
        ])
        colors = _hsv_rgb(hues, np.full(len(centers), 0.90), vals)
        out["rosette"].append(_render_voronoi_stained_glass(centers, colors, 22.0, size=size))

    # 4. Isolated circular blobs & amorphous noise blobs (fallback when distractors/ lacks them).
    out["circle"] = []
    for i in range(4):
        rng = np.random.default_rng(7400 + seed_offset + i)
        n = 260
        r_max = (0.24 + 0.03 * i) * s
        rad = r_max * np.sqrt(rng.random(n))
        ang = rng.uniform(0.0, math.tau, n)
        centers = np.stack([0.5 * s + rad * np.cos(ang), 0.5 * s + rad * np.sin(ang)], axis=1)
        h0 = (0.58 + 0.21 * i + 0.09 * seed_offset) % 1.0
        hues = np.where(rad < 0.55 * r_max, h0, (h0 + 0.12) % 1.0)
        colors = _hsv_rgb(hues, np.full(n, 0.88), np.where(rad < 0.55 * r_max, 0.95, 0.84))
        out["circle"].append(_render_voronoi_stained_glass(centers, colors, 18.0, size=size))

    out["noise"] = []
    for i in range(4):
        rng = np.random.default_rng(7500 + seed_offset + i)
        n = 220
        ang = rng.uniform(0.0, math.tau, n)
        asym = (
            0.45
            + 0.75 * np.maximum(np.sin(ang + 0.8 + i), 0.0)
            + 0.55 * np.maximum(np.cos(3.0 * ang - 0.5), 0.0)
        )
        rad = (0.20 + 0.02 * i) * s * np.sqrt(rng.random(n)) * asym
        centers = np.stack([0.5 * s + rad * np.cos(ang), 0.5 * s + rad * np.sin(ang)], axis=1)
        colors = _hsv_rgb(rng.random(n), np.full(n, 0.90), np.full(n, 0.92))
        out["noise"].append(_render_voronoi_stained_glass(centers, colors, 18.0, size=size))

    return out


def _distractor_family(path: Path) -> str:
    stem = path.stem
    prefix = stem.rsplit("_", 1)[0]
    return prefix if prefix else stem


@dataclass(frozen=True)
class TargetBank:
    names: list[str]
    #: One normalized row per synthetic butterfly.
    embeddings: np.ndarray
    #: Normalized mean of the rows, gently pulled towards the text prompt.
    prototype: np.ndarray
    #: Mean normalized distractor embedding (kept for backward compatibility).
    distractor_prototype: np.ndarray | None = None
    #: Per-family normalized distractor prototypes `(K, D)`: circles, noise, mosaics, filaments,
    #: rosettes. Scoring subtracts the strongest distractor match (`max`), not a diluted average.
    distractor_prototypes: np.ndarray | None = None
    distractor_names: tuple[str, ...] = ()
    distractor_weight: float = 1.0
    #: Calibration anchors on the contrastive margin scale: `butterfly_ref` (~mean leave-one-out
    #: butterfly margin) maps to 1.0; `distractor_ref` (>= 0, held-out distractor ceiling) maps to 0.0.
    butterfly_ref: float = 0.12
    distractor_ref: float = 0.0
    #: Short SHA-256 fingerprint of the embedder, prototypes and anchors for archive provenance.
    bank_hash: str = ""


def _raw_positive(emb: np.ndarray, embeddings: np.ndarray, prototype: np.ndarray) -> float:
    sims = embeddings @ emb
    k = min(3, len(sims))
    closest = np.sort(sims)[-k:]
    return float(0.5 * (prototype @ emb) + 0.5 * closest.mean())


def _max_distractor(emb: np.ndarray, bank: TargetBank) -> float:
    if bank.distractor_prototypes is not None and len(bank.distractor_prototypes):
        return float(np.max(bank.distractor_prototypes @ emb))
    if bank.distractor_prototype is not None:
        return float(bank.distractor_prototype @ emb)
    return 0.0


def build_butterfly_target_bank(
    synthetic_dir: str | Path,
    embedder: Embedder,
    text_weight: float = 0.1,
    distractor_weight: float = 1.0,
    include_failure_distractors: bool = True,
) -> TargetBank:
    """Embeds `butterflies/*.png`, on-disk `distractors/*.png`, and built-in Voronoi failure
    distractors, then calibrates butterfly vs. distractor margin anchors on the active embedder."""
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

    families: dict[str, list[Image.Image]] = defaultdict(list)
    if distractor_weight > 0.0:
        for path in sorted(Path(synthetic_dir, "distractors").glob("*.png")):
            with Image.open(path) as image:
                families[_distractor_family(path)].append(image.convert("RGB"))
        if include_failure_distractors:
            for family, imgs in generate_failure_distractors().items():
                if family in families:
                    log.info(
                        "On-disk distractor family %r overrides built-in failure distractor",
                        family,
                    )
                else:
                    families[family].extend(imgs)

    distractor_names: list[str] = []
    proto_rows: list[np.ndarray] = []
    family_embs: list[np.ndarray] = []
    for family in sorted(families):
        embs = embedder.embed_images(families[family])
        family_embs.append(embs)
        distractor_names.append(family)
        proto_rows.append(l2_normalize(embs.mean(axis=0)))

    distractor_prototypes = np.stack(proto_rows, axis=0) if proto_rows else None
    distractor_prototype = (
        l2_normalize(np.concatenate(family_embs, axis=0).mean(axis=0)) if family_embs else None
    )

    prelim = TargetBank(
        names=[p.name for p in paths],
        embeddings=embeddings,
        prototype=prototype,
        distractor_prototype=distractor_prototype,
        distractor_prototypes=distractor_prototypes,
        distractor_names=tuple(distractor_names),
        distractor_weight=distractor_weight,
    )

    # Leave-one-out butterfly reference margin so calibration does not overfit to exact self-match.
    bf_margins: list[float] = []
    for i in range(len(embeddings)):
        emb = embeddings[i]
        if len(embeddings) > 1:
            others = np.delete(embeddings, i, axis=0)
            other_proto = l2_normalize(others.mean(axis=0))
            if text_weight > 0.0:
                other_proto = l2_normalize((1.0 - text_weight) * other_proto + text_weight * text)
            pos = _raw_positive(emb, others, other_proto)
        else:
            pos = _raw_positive(emb, embeddings, prototype)
        neg = _max_distractor(emb, prelim) if distractor_weight > 0.0 else 0.0
        bf_margins.append(pos - distractor_weight * neg)

    # Leave-one-image-out distractor margins so calibration is out-of-sample (never trivially
    # depressed by matching a distractor against a prototype containing itself).
    dist_margins: list[float] = []
    if distractor_prototypes is not None and distractor_weight > 0.0:
        for f_idx, embs in enumerate(family_embs):
            other_protos = np.delete(distractor_prototypes, f_idx, axis=0)
            for j, emb in enumerate(embs):
                pos = _raw_positive(emb, embeddings, prototype)
                candidates = [float(np.max(other_protos @ emb))] if len(other_protos) else []
                if len(embs) > 1:
                    loo_proto = l2_normalize(np.delete(embs, j, axis=0).mean(axis=0))
                    candidates.append(float(loo_proto @ emb))
                neg = max(candidates) if candidates else 0.0
                dist_margins.append(pos - distractor_weight * neg)

    # Semantic zero point: anything closer to a distractor than a butterfly (margin <= 0), or
    # below the 90th-percentile leave-one-out distractor margin, calibrates to <= 0.0.
    distractor_ref = max(0.0, float(np.percentile(dist_margins, 90))) if dist_margins else 0.0
    raw_bf_ref = float(np.mean(bf_margins))
    if raw_bf_ref < distractor_ref + 0.05:
        log.warning(
            "Target bank separation is weak (butterfly_ref=%.4f vs distractor_ref=%.4f); "
            "flooring calibration span to 0.05",
            raw_bf_ref,
            distractor_ref,
        )
    butterfly_ref = max(raw_bf_ref, distractor_ref + 0.05)

    hasher = hashlib.sha256()
    hasher.update(embedder.name.encode())
    hasher.update(f"|w={distractor_weight:.4f}|bf={butterfly_ref:.4f}|dr={distractor_ref:.4f}|".encode())
    hasher.update(",".join(prelim.names).encode())
    hasher.update(b"|")
    hasher.update(",".join(distractor_names).encode())
    hasher.update(np.round(prototype, 4).astype(np.float32).tobytes())
    if distractor_prototypes is not None:
        hasher.update(np.round(distractor_prototypes, 4).astype(np.float32).tobytes())
    bank_hash = hasher.hexdigest()[:16]

    return TargetBank(
        names=prelim.names,
        embeddings=embeddings,
        prototype=prototype,
        distractor_prototype=distractor_prototype,
        distractor_prototypes=distractor_prototypes,
        distractor_names=tuple(distractor_names),
        distractor_weight=distractor_weight,
        butterfly_ref=butterfly_ref,
        distractor_ref=distractor_ref,
        bank_hash=bank_hash,
    )


def score_against_target(emb: np.ndarray, bank: TargetBank) -> float:
    """Contrastive butterfly margin: similarity to synthetic butterflies minus strongest match
    among all distractor families (circles, noise, Voronoi mosaics, filaments, rosettes)."""
    emb = l2_normalize(emb)
    pos = _raw_positive(emb, bank.embeddings, bank.prototype)
    if bank.distractor_weight > 0.0 and (
        bank.distractor_prototypes is not None or bank.distractor_prototype is not None
    ):
        neg = _max_distractor(emb, bank)
        return float(pos - bank.distractor_weight * neg)
    return float(pos)


def calibrate_target_score(margin: float, bank: TargetBank) -> float:
    """Maps a contrastive `target_sim` margin onto an absolute calibrated scale where 0.0 is the
    distractor ceiling and 1.0 is the leave-one-out synthetic butterfly mean."""
    span = max(bank.butterfly_ref - bank.distractor_ref, 0.03)
    return float(np.clip((margin - bank.distractor_ref) / span, -1.0, 1.5))


# ------------------------------------------------------------------------------------------------
# Look+Motion macro embeddings & Open-Endedness
# ------------------------------------------------------------------------------------------------


def make_motion_frame(
    prev_image: Image.Image, curr_image: Image.Image, gain: float = 2.5
) -> tuple[Image.Image, float]:
    """Builds a signed temporal frame-difference RGB map and its normalized motion energy.

    - R channel: newly arrived mass / leading edge (`max(curr - prev, 0)`).
    - G channel: total frame-to-frame flux (`|curr - prev|`).
    - B channel: departed wake / trailing edge (`max(prev - curr, 0)`).

    A frozen crystal maps to pure black `(0, 0, 0)` with energy 0; migrating organisms produce
    crisp red-leading / blue-trailing arcs; random static flicker produces uniform snow.
    """
    a = np.asarray(prev_image.convert("RGB"), dtype=np.float32)
    b = np.asarray(curr_image.convert("RGB"), dtype=np.float32)
    if a.shape != b.shape:
        b = np.asarray(
            curr_image.convert("RGB").resize((a.shape[1], a.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    diff = b - a
    pos = np.maximum(diff, 0.0).mean(axis=-1)
    neg = np.maximum(-diff, 0.0).mean(axis=-1)
    mag = np.abs(diff).mean(axis=-1)
    energy = float(mag.mean() / 255.0)
    rgb = np.clip(np.stack([pos, mag, neg], axis=-1) * gain, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgb), energy


def embed_look_and_motion(
    embedder: Embedder,
    frames: Sequence[Image.Image],
    *,
    motion_weight: float = 0.35,
    motion_gain: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes L2-normalized Look+Motion embeddings `(T, 2*D)` and per-step motion energies `(T,)`.

    Concatenates `[sqrt(1 - w) * E_look, sqrt(w) * E_motion]` so cosine similarity decomposes
    cleanly into `(1 - w) * look_sim + w * motion_sim` with zero cross-terms, separating living
    dynamics from frozen crystals and static flicker in both novelty archive and Open-Endedness.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    w = float(np.clip(motion_weight, 0.0, 1.0))
    look_embs = embedder.embed_images(frames)
    if w == 0.0:
        return look_embs, np.zeros(len(frames), dtype=np.float32)

    motion_imgs: list[Image.Image] = []
    energies: list[float] = []
    if len(frames) == 1:
        black = Image.new("RGB", frames[0].size, (0, 0, 0))
        motion_imgs.append(black)
        energies.append(0.0)
    else:
        for i in range(1, len(frames)):
            m_img, energy = make_motion_frame(frames[i - 1], frames[i], gain=motion_gain)
            motion_imgs.append(m_img)
            energies.append(energy)
        # Repeat the earliest transition for t=0 so look and motion trajectories share length T.
        motion_imgs.insert(0, motion_imgs[0])
        energies.insert(0, energies[0])

    motion_embs = embedder.embed_images(motion_imgs)
    combined = np.concatenate(
        [math.sqrt(1.0 - w) * look_embs, math.sqrt(w) * motion_embs], axis=-1
    )
    return l2_normalize(combined), np.asarray(energies, dtype=np.float32)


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
