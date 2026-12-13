"""Shared developmental DNA (`WorldGenome`) creation, JSON I/O, mutation, and whole-neuron crossover.

Mirrors `crates/sim-core/src/genome.rs` and `crates/sim-core/src/rnn.rs` bit-for-bit in layout:
`W_in`, `W_rec`, `b_h`, `b_leak`, `W_out`, `b_out`, identity gain map, identity bias map,
adhesion matrix, packed flat in `vec4<f32>` order.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GENOME_FORMAT_VERSION = 2
IDENTITY_DIM = 16
ADHESION_DIM = 4
RNN_INPUTS = 56
# Outputs that act on the world; the remaining `IDENTITY_DIM` outputs write the identity.
BEHAVIOR_OUTPUTS = 24
RNN_OUTPUTS = BEHAVIOR_OUTPUTS + IDENTITY_DIM
DEFAULT_RNN_HIDDEN = 16
DEFAULT_FAN_IN = 32
MAX_RNN_HIDDEN = 4096


@dataclass(frozen=True)
class RnnOffsets:
    """`vec4<f32>` offsets matching `sim_core::rnn::Offsets`."""

    w_rec: int
    b_h: int
    b_leak: int
    w_out: int
    b_out: int
    id_gain: int
    id_bias: int
    adhesion: int
    total: int

    @property
    def num_floats(self) -> int:
        return self.total * 4


def resolve_shape(rnn_hidden: int = DEFAULT_RNN_HIDDEN, rnn_fan_in: int = 0) -> tuple[int, int]:
    """Validates and resolves `(rnn_hidden, rnn_fan_in)` just like `RnnShape::new`."""
    if not (8 <= rnn_hidden <= MAX_RNN_HIDDEN and rnn_hidden % 8 == 0):
        raise ValueError(
            f"rnn_hidden ({rnn_hidden}) must be a multiple of 8 in [8, {MAX_RNN_HIDDEN}]"
        )
    fan_in = min(rnn_hidden, DEFAULT_FAN_IN) if rnn_fan_in == 0 else rnn_fan_in
    if not (4 <= fan_in <= rnn_hidden and fan_in % 4 == 0):
        raise ValueError(
            f"rnn_fan_in ({fan_in}) must be 0 or a multiple of 4 in [4, {rnn_hidden}]"
        )
    return rnn_hidden, fan_in


def compute_offsets(rnn_hidden: int, rnn_fan_in: int) -> RnnOffsets:
    groups = rnn_hidden // 4
    taps = rnn_fan_in // 4
    w_rec = rnn_hidden * (RNN_INPUTS // 4)
    b_h = w_rec + rnn_hidden * taps
    b_leak = b_h + groups
    w_out = b_leak + groups
    b_out = w_out + RNN_OUTPUTS * groups
    id_gain = b_out + RNN_OUTPUTS // 4
    id_bias = id_gain + BEHAVIOR_OUTPUTS * (IDENTITY_DIM // 4)
    adhesion = id_bias + BEHAVIOR_OUTPUTS * (IDENTITY_DIM // 4)
    return RnnOffsets(
        w_rec=w_rec,
        b_h=b_h,
        b_leak=b_leak,
        w_out=w_out,
        b_out=b_out,
        id_gain=id_gain,
        id_bias=id_bias,
        adhesion=adhesion,
        total=adhesion + ADHESION_DIM,
    )


@dataclass
class WorldGenome:
    """One shared full-`f32` developmental RNN weight vector."""

    rnn_hidden: int
    rnn_fan_in: int
    weights: np.ndarray
    format_version: int = GENOME_FORMAT_VERSION

    def __post_init__(self) -> None:
        self.rnn_hidden, self.rnn_fan_in = resolve_shape(self.rnn_hidden, self.rnn_fan_in)
        self.weights = np.asarray(self.weights, dtype=np.float32).reshape(-1)
        self.validate()

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rnn_hidden, self.rnn_fan_in)

    @property
    def offsets(self) -> RnnOffsets:
        return compute_offsets(self.rnn_hidden, self.rnn_fan_in)

    def validate(self) -> None:
        if self.format_version != GENOME_FORMAT_VERSION:
            raise ValueError(
                f"unsupported genome format_version {self.format_version}, "
                f"expected {GENOME_FORMAT_VERSION}"
            )
        expected = self.offsets.num_floats
        if self.weights.size != expected:
            raise ValueError(
                f"genome has {self.weights.size} floats, expected {expected} for {self.shape}"
            )
        if not np.isfinite(self.weights).all():
            raise ValueError("genome contains non-finite weights")

    def digest(self) -> str:
        """Deterministic hex fingerprint of shape + f32 weight bytes."""
        h = hashlib.sha256()
        h.update(self.rnn_hidden.to_bytes(4, "little"))
        h.update(self.rnn_fan_in.to_bytes(4, "little"))
        h.update(self.weights.astype("<f4").tobytes())
        return h.hexdigest()

    def to_dict(self) -> dict:
        return {
            "format_version": self.format_version,
            "rnn_hidden": self.rnn_hidden,
            "rnn_fan_in": self.rnn_fan_in,
            "weights": [float(v) for v in self.weights.tolist()],
        }

    def save(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False).encode()
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, dest)

    @classmethod
    def load(cls, path: str | Path) -> WorldGenome:
        data = json.loads(Path(path).read_text())
        return cls(
            rnn_hidden=int(data["rnn_hidden"]),
            rnn_fan_in=int(data["rnn_fan_in"]),
            weights=np.asarray(data["weights"], dtype=np.float32),
            format_version=int(data.get("format_version", GENOME_FORMAT_VERSION)),
        )

    @classmethod
    def zero(cls, rnn_hidden: int = DEFAULT_RNN_HIDDEN, rnn_fan_in: int = 0) -> WorldGenome:
        h, k = resolve_shape(rnn_hidden, rnn_fan_in)
        off = compute_offsets(h, k)
        return cls(h, k, np.zeros(off.num_floats, dtype=np.float32))

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        rnn_hidden: int = DEFAULT_RNN_HIDDEN,
        rnn_fan_in: int = 0,
        *,
        init_weight_std: float = 0.34,
        init_rec_gain: float = 1.25,
        init_out_gain: float = 1.15,
        init_sparsity: float = 0.20,
        init_leak_min: float = -1.2,
        init_leak_max: float = 1.2,
        init_identity_gain: float = 1.0,
        init_adhesion_std: float = 1.0,
    ) -> WorldGenome:
        h, k = resolve_shape(rnn_hidden, rnn_fan_in)
        off = compute_offsets(h, k)
        w = np.zeros(off.num_floats, dtype=np.float32)
        base = init_weight_std * 4.0
        sp = min(max(init_sparsity, 0.0), 0.95)

        def fill(lo_v4: int, hi_v4: int, scale: float, sparse: bool) -> None:
            lo, hi = lo_v4 * 4, hi_v4 * 4
            vals = rng.normal(0.0, scale, size=hi - lo).astype(np.float32)
            if sparse and sp > 0.0:
                vals[rng.random(hi - lo) < sp] = 0.0
            w[lo:hi] = np.clip(vals, -12.0, 12.0)

        fill(0, off.w_rec, base, True)
        fill(off.w_rec, off.b_h, base * init_rec_gain, True)
        fill(off.b_h, off.b_leak, base * 0.5, False)
        lo_l, hi_l = min(init_leak_min, init_leak_max), max(init_leak_min, init_leak_max)
        w[off.b_leak * 4 : off.w_out * 4] = rng.uniform(
            lo_l, hi_l, size=(off.w_out - off.b_leak) * 4
        ).astype(np.float32)
        fill(off.w_out, off.b_out, base * init_out_gain, True)
        fill(off.b_out, off.id_gain, base * 0.5, False)
        # How strongly a cell's identity scales and shifts its outputs.
        fill(off.id_gain, off.adhesion, init_identity_gain * 0.35, True)
        # Like sticks to like on average; the random cross terms need not be symmetric.
        adhesion = 0.7 * np.eye(ADHESION_DIM) + rng.normal(0.0, 0.7, (ADHESION_DIM, ADHESION_DIM))
        w[off.adhesion * 4 :] = (init_adhesion_std * adhesion).astype(np.float32).reshape(-1)
        return cls(h, k, w)

    def mutate(
        self,
        rng: np.random.Generator,
        *,
        sigma: float = 0.14,
        frac: float = 0.22,
        macro_prob: float = 0.15,
    ) -> WorldGenome:
        """Gaussian weight mutation with occasional macro-jump or gentle dense polish."""
        roll = float(rng.random())
        if roll < macro_prob:
            eff_sigma, eff_frac = sigma * 2.0, min(1.0, max(frac * 2.0, 0.45))
        elif roll < macro_prob + 0.25:
            # Fine dense polish across all weights for gradual organ refinement.
            eff_sigma, eff_frac = sigma * 0.40, 1.0
        else:
            eff_sigma, eff_frac = sigma, frac

        out = self.weights.copy()
        n = out.size
        mask = rng.random(n) < eff_frac if eff_frac < 1.0 else np.ones(n, dtype=bool)
        if not mask.any():
            mask[int(rng.integers(0, n))] = True

        off = self.offsets
        step = rng.normal(0.0, eff_sigma, size=n).astype(np.float32)
        # Keep leak-rate adjustments gentler so developmental timescales evolve smoothly.
        leak_lo, leak_hi = off.b_leak * 4, off.w_out * 4
        step[leak_lo:leak_hi] *= 0.5
        out[mask] += step[mask]
        np.clip(out, -12.0, 12.0, out=out)
        # sigmoid(-8) keeps a neuron for ~3000 ticks; slower would never move in snorm16.
        np.clip(out[leak_lo:leak_hi], -8.0, 4.0, out=out[leak_lo:leak_hi])
        return WorldGenome(self.rnn_hidden, self.rnn_fan_in, out)


def crossover_genomes(
    parent_a: WorldGenome, parent_b: WorldGenome, rng: np.random.Generator
) -> WorldGenome:
    """Whole-neuron crossover preserving per-neuron input/recurrent/leak/output coherence.

    Only combine genomes with identical `(rnn_hidden, rnn_fan_in)` and a shared recent ancestor so
    neuron indices remain aligned with both sparse ring wiring and the fixed color projection.
    """
    if parent_a.shape != parent_b.shape:
        raise ValueError(f"cannot crossover shapes {parent_a.shape} and {parent_b.shape}")
    h, k = parent_a.shape
    off = parent_a.offsets
    wa = parent_a.weights
    wb = parent_b.weights
    out = wa.copy()

    # Pick which parent supplies each hidden neuron `i` (all 5 blocks for neuron `i` together).
    take_b = rng.random(h) < 0.5
    if not take_b.any():
        take_b[int(rng.integers(0, h))] = True
    elif take_b.all():
        take_b[int(rng.integers(0, h))] = False

    w_in_a = wa[: off.w_rec * 4].reshape(h, RNN_INPUTS)
    w_in_b = wb[: off.w_rec * 4].reshape(h, RNN_INPUTS)
    w_in_out = out[: off.w_rec * 4].reshape(h, RNN_INPUTS)
    w_in_out[take_b] = w_in_b[take_b]

    w_rec_lo, w_rec_hi = off.w_rec * 4, off.b_h * 4
    w_rec_b = wb[w_rec_lo:w_rec_hi].reshape(h, k)
    w_rec_out = out[w_rec_lo:w_rec_hi].reshape(h, k)
    w_rec_out[take_b] = w_rec_b[take_b]

    bh_lo, bh_hi = off.b_h * 4, off.b_leak * 4
    out[bh_lo:bh_hi][take_b] = wb[bh_lo:bh_hi][take_b]

    bl_lo, bl_hi = off.b_leak * 4, off.w_out * 4
    out[bl_lo:bl_hi][take_b] = wb[bl_lo:bl_hi][take_b]

    w_out_lo, w_out_hi = off.w_out * 4, off.b_out * 4
    w_out_b = wb[w_out_lo:w_out_hi].reshape(RNN_OUTPUTS, h)
    w_out_out = out[w_out_lo:w_out_hi].reshape(RNN_OUTPUTS, h)
    w_out_out[:, take_b] = w_out_b[:, take_b]

    # Output biases: coin flip per readout channel.
    bo_lo, bo_hi = off.b_out * 4, off.id_gain * 4
    take_bo = rng.random(RNN_OUTPUTS) < 0.5
    out[bo_lo:bo_hi][take_bo] = wb[bo_lo:bo_hi][take_bo]
    # A behaviour output keeps its identity gain and bias rows together with its bias.
    for lo, hi in ((off.id_gain * 4, off.id_bias * 4), (off.id_bias * 4, off.adhesion * 4)):
        rows_b = wb[lo:hi].reshape(BEHAVIOR_OUTPUTS, IDENTITY_DIM)
        rows_out = out[lo:hi].reshape(BEHAVIOR_OUTPUTS, IDENTITY_DIM)
        rows_out[take_bo[:BEHAVIOR_OUTPUTS]] = rows_b[take_bo[:BEHAVIOR_OUTPUTS]]
    # The adhesion matrix only makes sense as a whole: take it from one parent.
    if rng.random() < 0.5:
        out[off.adhesion * 4 :] = wb[off.adhesion * 4 :]
    _ = w_in_a  # clarity
    return WorldGenome(h, k, out)


def share_recent_ancestor(
    exp_a: str,
    exp_b: str,
    parents: dict[str, str | None],
    max_depth: int = 4,
) -> bool:
    """True if `exp_a` and `exp_b` share an ancestor within `max_depth` generations."""
    if exp_a == exp_b:
        return False

    def lineage(exp_id: str) -> set[str]:
        seen: set[str] = set()
        cur: str | None = exp_id
        for _ in range(max_depth + 1):
            if cur is None or cur in seen:
                break
            seen.add(cur)
            cur = parents.get(cur)
        return seen

    return bool(lineage(exp_a) & lineage(exp_b))


def numpy_rng_from_python(rng: random.Random) -> np.random.Generator:
    """Deterministic `np.random.Generator` seeded from a stdlib `random.Random`."""
    seed = rng.getrandbits(64)
    return np.random.default_rng(seed)
