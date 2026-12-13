"""Organism DNA Lab: pure-Python `.flf` checkpoint harvesting & adjacent-idea `.flgb` DNA merging.

Bit-compatible with `crates/sim-core/src/checkpoint.rs`, `layout.rs`, and `rnn.rs`:
1. Parses `.flf` checkpoints (zstd-compressed binary format v1/v2/v3) directly in Python.
2. Harvests ONLY live cells physically inside tracked organism toroidal mask(s) — preserving
   exact quantized int8 RNN weights, packed traits, lineage IDs, and decoded hidden states.
3. Merges adjacent-idea organism DNA packs via two complementary evolutionary operators:
   - Symbiotic / ecological co-seeding (`merge_symbiotic_dna`): multi-species interleaved founder
     banks with distinct remapped lineage IDs and preserved species proportions.
   - Hungarian-aligned neural DNA crossover (`merge_hungarian_crossover`): computes functional
     hidden-neuron descriptors `[W_in[i], W_out[:, i], b_h[i], b_leak[i]]`, solves optimal
     neuron bijection via `scipy.optimize.linear_sum_assignment`, performs whole-neuron crossover
     + trait blending, re-quantizes to int8, and writes hybrid + parent genomes into a child `.flgb`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import math
import os
import struct
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .lifeform import wrap_delta

# ------------------------------------------------------------------------------------------------
# Exact constants from crates/sim-core/src/{checkpoint.rs, layout.rs, rnn.rs}
# ------------------------------------------------------------------------------------------------

CHECKPOINT_MAGIC = b"FLF1"
GENOME_BANK_MAGIC = b"FLGB"
SPECIMEN_MAGIC = b"FLSP"
#: Genome banks and specimens. Since 4 a genome also holds the weights of the contact inputs and
#: adhesion outputs; older files are read with those at zero, which is how such cells behave.
FORMAT_VERSION = 4
#: Checkpoints. Since 6 they hold the longer genomes and the adhesion values of every cell.
CHECKPOINT_VERSION = 6
ZSTD_LEVEL = 3
MAX_META_LEN = 16 * 1024 * 1024

RNN_INPUTS = 24
RNN_OUTPUTS = 16
#: Contact adhesion: inputs and outputs whose weights follow the genome as it was before.
RNN_CONTACT_INPUTS = 8
RNN_ADHESION_OUTPUTS = 4
CELL_HIDDEN = 8
MAX_RNN_HIDDEN = 256
DEFAULT_FAN_IN = 32
ALIVE_BIT = 0x0100_0000
SIM_STATS_BYTES = 48

#: Exact 64-byte little-endian layout of `sim_core::layout::Cell`.
CELL_DTYPE = np.dtype(
    [
        ("pos", "<f4", (2,)),
        ("vel", "<f4", (2,)),
        ("polarity", "<f4", (2,)),
        ("energy", "<f4"),
        ("age", "<f4"),
        ("hidden_packed", "<u4", (4,)),
        ("traits_packed", "<u4", (2,)),
        ("lineage_id", "<u4"),
        ("flags_color", "<u4"),
    ]
)
assert CELL_DTYPE.itemsize == 64


# ------------------------------------------------------------------------------------------------
# Zero-extra-dependency Zstd codec (zstandard -> libzstd ctypes -> zstd CLI)
# ------------------------------------------------------------------------------------------------


class _ZstdInBuffer(ctypes.Structure):
    _fields_ = [
        ("src", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


class _ZstdOutBuffer(ctypes.Structure):
    _fields_ = [
        ("dst", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("pos", ctypes.c_size_t),
    ]


_LIBZSTD: ctypes.CDLL | None = None
_LIBZSTD_PROBED = False


def _load_libzstd() -> ctypes.CDLL | None:
    global _LIBZSTD, _LIBZSTD_PROBED
    if _LIBZSTD_PROBED:
        return _LIBZSTD
    _LIBZSTD_PROBED = True
    name = ctypes.util.find_library("zstd") or "libzstd.so.1"
    try:
        lib = ctypes.CDLL(name)
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
        lib.ZSTD_getErrorName.restype = ctypes.c_char_p
        lib.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
        lib.ZSTD_compressBound.restype = ctypes.c_size_t
        lib.ZSTD_compress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.ZSTD_compress.restype = ctypes.c_size_t
        lib.ZSTD_createDStream.argtypes = []
        lib.ZSTD_createDStream.restype = ctypes.c_void_p
        lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_freeDStream.restype = ctypes.c_size_t
        lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
        lib.ZSTD_initDStream.restype = ctypes.c_size_t
        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZstdOutBuffer),
            ctypes.POINTER(_ZstdInBuffer),
        ]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t
        _LIBZSTD = lib
    except (OSError, AttributeError):
        _LIBZSTD = None
    return _LIBZSTD


def zstd_compress(data: bytes, level: int = ZSTD_LEVEL) -> bytes:
    """Compresses raw bytes as a single standard zstd frame."""
    try:
        import zstandard  # type: ignore[import-not-found]

        return zstandard.ZstdCompressor(level=level).compress(data)
    except ImportError:
        pass
    lib = _load_libzstd()
    if lib is not None:
        src = ctypes.create_string_buffer(data, len(data)) if data else ctypes.create_string_buffer(1)
        bound = int(lib.ZSTD_compressBound(len(data)))
        dst = ctypes.create_string_buffer(bound)
        written = int(lib.ZSTD_compress(dst, bound, src, len(data), level))
        if lib.ZSTD_isError(written):
            msg = lib.ZSTD_getErrorName(written).decode("utf-8", errors="replace")
            raise RuntimeError(f"libzstd compress failed: {msg}")
        return dst.raw[:written]
    done = subprocess.run(["zstd", f"-{level}", "-q", "-c"], input=data, capture_output=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"zstd compress failed: {done.stderr.decode(errors='replace')}")
    return done.stdout


def zstd_decompress(data: bytes) -> bytes:
    """Decompresses a zstd stream (including frames without an embedded content size)."""
    try:
        import zstandard  # type: ignore[import-not-found]

        with zstandard.ZstdDecompressor().stream_reader(data) as reader:
            return reader.read()
    except ImportError:
        pass
    lib = _load_libzstd()
    if lib is not None:
        dstream = lib.ZSTD_createDStream()
        if not dstream:
            raise RuntimeError("libzstd: ZSTD_createDStream returned NULL")
        try:
            init_rc = int(lib.ZSTD_initDStream(dstream))
            if lib.ZSTD_isError(init_rc):
                msg = lib.ZSTD_getErrorName(init_rc).decode("utf-8", errors="replace")
                raise RuntimeError(f"libzstd init failed: {msg}")
            src_buf = ctypes.create_string_buffer(data, len(data)) if data else ctypes.create_string_buffer(1)
            in_buf = _ZstdInBuffer(ctypes.addressof(src_buf), len(data), 0)
            chunk_size = 256 * 1024
            out_raw = ctypes.create_string_buffer(chunk_size)
            out_ptr = ctypes.addressof(out_raw)
            chunks: list[bytes] = []
            while True:
                out_buf = _ZstdOutBuffer(out_ptr, chunk_size, 0)
                ret = int(lib.ZSTD_decompressStream(dstream, ctypes.byref(out_buf), ctypes.byref(in_buf)))
                if lib.ZSTD_isError(ret):
                    msg = lib.ZSTD_getErrorName(ret).decode("utf-8", errors="replace")
                    raise RuntimeError(f"libzstd decompress failed: {msg}")
                if out_buf.pos > 0:
                    chunks.append(out_raw.raw[: out_buf.pos])
                if in_buf.pos >= in_buf.size and ret == 0:
                    break
                if in_buf.pos >= in_buf.size and out_buf.pos == 0:
                    raise RuntimeError("truncated zstd stream")
            return b"".join(chunks)
        finally:
            lib.ZSTD_freeDStream(dstream)
    done = subprocess.run(["zstd", "-dc", "-q"], input=data, capture_output=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"zstd decompress failed: {done.stderr.decode(errors='replace')}")
    return done.stdout


# ------------------------------------------------------------------------------------------------
# Exact RNN geometry & weight/trait/hidden packing (matches sim-core/src/{rnn.rs, layout.rs})
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RnnShape:
    hidden: int = CELL_HIDDEN
    fan_in: int = CELL_HIDDEN

    def __post_init__(self) -> None:
        if not (8 <= self.hidden <= MAX_RNN_HIDDEN and self.hidden % 8 == 0):
            raise ValueError(f"rnn_hidden ({self.hidden}) must be a multiple of 8 in 8..{MAX_RNN_HIDDEN}")
        fan_in = min(self.hidden, DEFAULT_FAN_IN) if self.fan_in == 0 else self.fan_in
        if not (4 <= fan_in <= self.hidden and fan_in % 4 == 0):
            raise ValueError(f"rnn_fan_in ({fan_in}) must be a multiple of 4 in 4..{self.hidden}")
        object.__setattr__(self, "fan_in", fan_in)

    @property
    def groups(self) -> int:
        return self.hidden // 4

    @property
    def taps(self) -> int:
        return self.fan_in // 4

    @property
    def hidden_ext_words(self) -> int:
        return (self.hidden - CELL_HIDDEN) // 2

    @property
    def offsets(self) -> dict[str, int]:
        w_rec = self.hidden * (RNN_INPUTS // 4)
        b_h = w_rec + self.hidden * self.taps
        b_leak = b_h + self.groups
        w_out = b_leak + self.groups
        b_out = w_out + RNN_OUTPUTS * self.groups
        core = b_out + RNN_OUTPUTS // 4
        x_out = core + self.hidden * (RNN_CONTACT_INPUTS // 4)
        x_b = x_out + RNN_ADHESION_OUTPUTS * self.groups
        return {
            "w_in": 0,
            "w_rec": w_rec,
            "b_h": b_h,
            "b_leak": b_leak,
            "w_out": w_out,
            "b_out": b_out,
            "core": core,
            "x_in": core,
            "x_out": x_out,
            "x_b": x_b,
            "total": x_b + RNN_ADHESION_OUTPUTS // 4,
        }

    @property
    def weight_words(self) -> int:
        return self.offsets["total"]

    @property
    def core_weight_words(self) -> int:
        """Words of a genome from before contact adhesion; the rest was appended."""
        return self.offsets["core"]

    def sources(self, group: int) -> list[int]:
        """Exact mirror of `RnnShape::sources` in crates/sim-core/src/rnn.rs."""
        if self.taps == self.groups:
            return list(range(self.groups))
        distances = [0]
        d = 1
        while d < self.groups:
            distances.append(d)
            d *= 2
        for cand in range(self.groups):
            if cand not in distances:
                distances.append(cand)
        return [(group + dist) % self.groups for dist in distances[: self.taps]]


def unpack2x16snorm(v: np.ndarray | int) -> tuple[np.ndarray, np.ndarray]:
    """Unpacks little-endian u32 word(s) matching WGSL `unpack2x16snorm`."""
    arr = np.asarray(v, dtype=np.uint32)
    lo = (arr & np.uint32(0xFFFF)).astype(np.uint16).view(np.int16).astype(np.float32) / 32767.0
    hi = ((arr >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.int16).astype(np.float32) / 32767.0
    return np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)


def pack2x16snorm(a: float, b: float) -> int:
    """Packs two floats in [-1, 1] into one u32 matching WGSL `pack2x16snorm`."""
    qa = int(round(max(-1.0, min(1.0, float(a))) * 32767.0)) & 0xFFFF
    qb = int(round(max(-1.0, min(1.0, float(b))) * 32767.0)) & 0xFFFF
    return qa | (qb << 16)


def unpack_traits(traits_packed: Sequence[int]) -> np.ndarray:
    """Decodes `[traits_packed[0], traits_packed[1]]` to `[aff_x, aff_y, aff_z, target_mu]`."""
    a0, a1 = unpack2x16snorm(int(traits_packed[0]))
    a2, mu = unpack2x16snorm(int(traits_packed[1]))
    return np.array([float(a0), float(a1), float(a2), float(mu)], dtype=np.float32)


def pack_traits(traits: Sequence[float]) -> tuple[int, int]:
    return (
        pack2x16snorm(float(traits[0]), float(traits[1])),
        pack2x16snorm(float(traits[2]), float(traits[3])),
    )


def unpack_hidden_state(
    hidden_packed: np.ndarray, hidden_ext: np.ndarray | None, shape: RnnShape
) -> np.ndarray:
    """Decodes a cell's full hidden activation vector `(shape.hidden,)` in [-1, 1]."""
    words = np.asarray(hidden_packed, dtype=np.uint32).reshape(-1)
    if hidden_ext is not None and len(hidden_ext) > 0:
        words = np.concatenate([words, np.asarray(hidden_ext, dtype=np.uint32).reshape(-1)])
    lo, hi = unpack2x16snorm(words)
    out = np.empty(len(words) * 2, dtype=np.float32)
    out[0::2] = lo
    out[1::2] = hi
    return out[: shape.hidden]


@dataclass
class DecodedRnn:
    """Unpacked normalized float32 weights in `[-1, 1]` (int8 / 127.0) for one cell genome."""

    w_in: np.ndarray  # (H, 24)
    w_rec: np.ndarray  # (H, F) in exact tap order
    b_h: np.ndarray  # (H,)
    b_leak: np.ndarray  # (H,)
    w_out: np.ndarray  # (16, H)
    b_out: np.ndarray  # (16,)
    x_in: np.ndarray  # (H, 8) contact inputs
    x_out: np.ndarray  # (4, H) adhesion outputs
    x_b: np.ndarray  # (4,)


def upgrade_weights(words: np.ndarray, shape: RnnShape) -> np.ndarray:
    """Genomes `(..., words)` in the current layout; ones from before adhesion get zeros appended."""
    w = np.asarray(words, dtype="<u4")
    if w.shape[-1] == shape.weight_words:
        return w
    if w.shape[-1] != shape.core_weight_words:
        raise ValueError(
            f"expected {shape.weight_words} or {shape.core_weight_words} weight words, got {w.shape}"
        )
    pad = np.zeros((*w.shape[:-1], shape.weight_words - shape.core_weight_words), dtype="<u4")
    return np.concatenate([w, pad], axis=-1)


def decode_weights(words: np.ndarray, shape: RnnShape) -> DecodedRnn:
    """Unpacks the uint32 words of one genome into structured float32 RNN parameter arrays."""
    w = np.asarray(words, dtype="<u4")
    if w.ndim != 1:
        raise ValueError(f"expected one genome of {shape.weight_words} weight words, got {w.shape}")
    w = np.ascontiguousarray(upgrade_weights(w, shape))
    raw = w.view(np.int8).astype(np.float32) / 127.0
    raw = np.clip(raw, -1.0, 1.0)
    off = shape.offsets
    h, f = shape.hidden, shape.fan_in
    w_in = raw[off["w_in"] * 4 : off["w_rec"] * 4].reshape(h, RNN_INPUTS).copy()
    w_rec = raw[off["w_rec"] * 4 : off["b_h"] * 4].reshape(h, f).copy()
    b_h = raw[off["b_h"] * 4 : off["b_leak"] * 4].copy()
    b_leak = raw[off["b_leak"] * 4 : off["w_out"] * 4].copy()
    w_out = raw[off["w_out"] * 4 : off["b_out"] * 4].reshape(RNN_OUTPUTS, h).copy()
    b_out = raw[off["b_out"] * 4 : off["core"] * 4].copy()
    x_in = raw[off["x_in"] * 4 : off["x_out"] * 4].reshape(h, RNN_CONTACT_INPUTS).copy()
    x_out = raw[off["x_out"] * 4 : off["x_b"] * 4].reshape(RNN_ADHESION_OUTPUTS, h).copy()
    x_b = raw[off["x_b"] * 4 : off["total"] * 4].copy()
    return DecodedRnn(
        w_in=w_in, w_rec=w_rec, b_h=b_h, b_leak=b_leak, w_out=w_out, b_out=b_out,
        x_in=x_in, x_out=x_out, x_b=x_b,
    )


def encode_weights(rnn: DecodedRnn, shape: RnnShape) -> np.ndarray:
    """Quantizes structured float32 weights in `[-1, 1]` back to exact packed `uint32` words."""
    parts = [
        rnn.w_in.reshape(-1),
        rnn.w_rec.reshape(-1),
        rnn.b_h.reshape(-1),
        rnn.b_leak.reshape(-1),
        rnn.w_out.reshape(-1),
        rnn.b_out.reshape(-1),
        rnn.x_in.reshape(-1),
        rnn.x_out.reshape(-1),
        rnn.x_b.reshape(-1),
    ]
    flat = np.concatenate(parts).astype(np.float32)
    q = np.clip(np.rint(flat * 127.0), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q).view("<u4").copy()


def w_rec_to_dense(w_rec: np.ndarray, shape: RnnShape) -> np.ndarray:
    """Expands tap-ordered `(H, F)` recurrent weights into a dense `(H, H)` matrix."""
    if shape.fan_in == shape.hidden:
        return w_rec.copy()
    dense = np.zeros((shape.hidden, shape.hidden), dtype=np.float32)
    for g in range(shape.groups):
        srcs = shape.sources(g)
        for t_idx, src_g in enumerate(srcs):
            dense[g * 4 : (g + 1) * 4, src_g * 4 : (src_g + 1) * 4] = w_rec[
                g * 4 : (g + 1) * 4, t_idx * 4 : (t_idx + 1) * 4
            ]
    return dense


def dense_to_w_rec(dense: np.ndarray, shape: RnnShape) -> np.ndarray:
    """Projects a dense `(H, H)` matrix onto the active sparse ring taps `(H, F)`."""
    if shape.fan_in == shape.hidden:
        return dense.copy()
    out = np.zeros((shape.hidden, shape.fan_in), dtype=np.float32)
    for g in range(shape.groups):
        srcs = shape.sources(g)
        for t_idx, src_g in enumerate(srcs):
            out[g * 4 : (g + 1) * 4, t_idx * 4 : (t_idx + 1) * 4] = dense[
                g * 4 : (g + 1) * 4, src_g * 4 : (src_g + 1) * 4
            ]
    return out


# ------------------------------------------------------------------------------------------------
# Container I/O for `.flf` checkpoints and `.flgb` genome banks
# ------------------------------------------------------------------------------------------------


def _write_atomic(path: Path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path


def _read_container(path: Path, expected_magic: bytes) -> tuple[dict, bytes]:
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: truncated container header")
    magic, meta_len = struct.unpack_from("<4sI", raw, 0)
    if magic != expected_magic:
        raise ValueError(f"{path}: bad magic {magic!r}, expected {expected_magic!r}")
    if meta_len > MAX_META_LEN or 8 + meta_len > len(raw):
        raise ValueError(f"{path}: corrupt metadata length {meta_len}")
    meta = json.loads(raw[8 : 8 + meta_len].decode("utf-8"))
    body = zstd_decompress(raw[8 + meta_len :])
    return meta, body


def _write_container(path: Path, magic: bytes, meta: dict, body: bytes) -> Path:
    meta_bytes = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(meta_bytes) > MAX_META_LEN:
        raise ValueError("metadata exceeds MAX_META_LEN")
    compressed = zstd_compress(body, level=ZSTD_LEVEL)
    payload = magic + struct.pack("<I", len(meta_bytes)) + meta_bytes + compressed
    return _write_atomic(path, payload)


@dataclass
class GenomeRecord:
    """One heritable cell genome, optionally enriched with harvested hidden state & location."""

    traits_packed: tuple[int, int]
    lineage_id: int
    weights: np.ndarray  # dtype uint32, shape (weight_words,)
    hidden_state: np.ndarray | None = None  # dtype float32, shape (rnn_hidden,)
    energy: float = 0.0
    rel_pos: tuple[float, float] = (0.0, 0.0)


@dataclass
class GenomeBank:
    """In-memory representation of a `.flgb` genome bank."""

    shape: RnnShape
    entries: list[GenomeRecord]
    source_preset: str = "dna_lab"
    source_seed: int = 0
    source_tick: int = 0
    @property
    def meta(self) -> dict:
        return {
            "format_version": FORMAT_VERSION,
            "source_preset": self.source_preset,
            "source_seed": int(self.source_seed),
            "source_tick": int(self.source_tick),
            "count": len(self.entries),
            "rnn_hidden": self.shape.hidden,
            "rnn_fan_in": self.shape.fan_in,
        }


def load_genome_bank(path: str | Path) -> GenomeBank:
    """Loads a `.flgb` genome bank written by `sim-server` or `dna_lab`."""
    meta, body = _read_container(Path(path), GENOME_BANK_MAGIC)
    hidden = int(meta.get("rnn_hidden", CELL_HIDDEN))
    fan_in = int(meta.get("rnn_fan_in", 0))
    if meta.get("format_version", 1) == 1 and fan_in == 0:
        fan_in = hidden
    shape = RnnShape(hidden, fan_in)
    count = int(meta["count"])
    version = int(meta.get("format_version", 1))
    words = shape.weight_words if version >= FORMAT_VERSION else shape.core_weight_words
    rec_bytes = (3 + words) * 4
    expected_bytes = count * rec_bytes
    if len(body) != expected_bytes:
        raise ValueError(f"{path}: payload size {len(body)} != expected {expected_bytes}")
    raw = np.frombuffer(body, dtype="<u4").reshape(count, 3 + words)
    entries = [
        GenomeRecord(
            traits_packed=(int(raw[i, 0]), int(raw[i, 1])),
            lineage_id=int(raw[i, 2]),
            weights=upgrade_weights(raw[i, 3:], shape).copy(),
        )
        for i in range(count)
    ]
    return GenomeBank(
        shape=shape,
        entries=entries,
        source_preset=str(meta.get("source_preset", "")),
        source_seed=int(meta.get("source_seed", 0)),
        source_tick=int(meta.get("source_tick", 0)),
    )


def save_genome_bank(path: str | Path, bank: GenomeBank) -> Path:
    """Writes a `.flgb` file bit-compatible with `sim-core::checkpoint::load_genome_bank`."""
    if not bank.entries:
        raise ValueError("cannot save an empty genome bank")
    words = bank.shape.weight_words
    table = np.empty((len(bank.entries), 3 + words), dtype="<u4")
    for i, rec in enumerate(bank.entries):
        if rec.weights.shape != (words,):
            raise ValueError(f"entry {i}: expected {words} weight words, got {rec.weights.shape}")
        table[i, 0] = np.uint32(rec.traits_packed[0])
        table[i, 1] = np.uint32(rec.traits_packed[1])
        table[i, 2] = np.uint32(rec.lineage_id)
        table[i, 3:] = rec.weights.astype("<u4", copy=False)
    return _write_container(Path(path), GENOME_BANK_MAGIC, bank.meta, table.tobytes())


@dataclass
class CheckpointCells:
    """Decoded cell table, sharded weight tables, and extended hidden state from a `.flf` file."""

    meta: dict
    tick: int
    grid_size: int
    max_cells: int
    shape: RnnShape
    cells: np.ndarray  # structured array of CELL_DTYPE, shape (max_cells,)
    weights_lo: np.ndarray  # uint32, shape (weight_words, lo)
    weights_hi: np.ndarray  # uint32, shape (weight_words, max_cells - lo)
    hidden_ext: np.ndarray  # uint32, shape (hidden_ext_words, max_cells)

    def genome_words_for(self, slots: np.ndarray) -> np.ndarray:
        """Unscrambles SoA weight shards into `(len(slots), weight_words)` uint32 rows."""
        slots = np.asarray(slots, dtype=np.intp)
        lo = self.weights_lo.shape[1]
        words = self.weights_lo.shape[0]
        out = np.empty((len(slots), words), dtype="<u4")
        in_lo = slots < lo
        if in_lo.any():
            out[in_lo] = self.weights_lo[:, slots[in_lo]].T
        if (~in_lo).any():
            out[~in_lo] = self.weights_hi[:, slots[~in_lo] - lo].T
        return out

    def hidden_states_for(self, slots: np.ndarray) -> np.ndarray:
        """Extracts full decoded hidden states `(len(slots), rnn_hidden)` for the given slots."""
        slots = np.asarray(slots, dtype=np.intp)
        out = np.empty((len(slots), self.shape.hidden), dtype=np.float32)
        base_packed = self.cells["hidden_packed"][slots]
        has_ext = self.hidden_ext.shape[0] > 0
        ext_slice = self.hidden_ext[:, slots].T if has_ext else None
        for i in range(len(slots)):
            out[i] = unpack_hidden_state(
                base_packed[i], ext_slice[i] if ext_slice is not None else None, self.shape
            )
        return out


def load_checkpoint_cells(path: str | Path) -> CheckpointCells:
    """Parses a `.flf` checkpoint (v1–v6) in pure Python without launching `sim-server`.

    Genomes come back in the current layout whatever the file's age, see `upgrade_weights`.
    """
    meta, body = _read_container(Path(path), CHECKPOINT_MAGIC)
    fmt_ver = int(meta.get("format_version", 1))
    if not (1 <= fmt_ver <= CHECKPOINT_VERSION):
        raise ValueError(f"{path}: unsupported checkpoint format_version {fmt_ver}")

    cfg = meta.get("config", {})
    grid_size = int(meta["grid_size"])
    max_cells = int(meta["max_cells"])
    hidden = int(cfg.get("rnn_hidden", CELL_HIDDEN))
    fan_in = int(cfg.get("rnn_fan_in", 0))
    if fan_in == 0:
        fan_in = hidden
    shape = RnnShape(hidden, fan_in)

    off = 0
    if len(body) < 4 + SIM_STATS_BYTES + 7 * 4:
        raise ValueError(f"{path}: truncated checkpoint payload")
    (tick,) = struct.unpack_from("<I", body, off)
    off += 4
    # A grazing count follows the stats of files with a food plane: v4 and v5 always have one,
    # later files when pellets are on.
    food = cfg.get("food_particles", False) if fmt_ver >= CHECKPOINT_VERSION else fmt_ver >= 4
    off += SIM_STATS_BYTES + (4 if food else 0)

    if fmt_ver == 1:
        n_cells, n_wlo, n_whi, *_ = struct.unpack_from("<7I", body, off)
        off += 7 * 4
        n_hext = 0
    elif fmt_ver == 2:
        n_cells, n_wlo, n_whi, n_hext, *_ = struct.unpack_from("<8I", body, off)
        off += 8 * 4
    elif fmt_ver < CHECKPOINT_VERSION:
        n_cells, n_wlo, n_whi, n_hext, *_ = struct.unpack_from("<9I", body, off)
        off += 9 * 4
    else:  # the adhesion values come last
        n_cells, n_wlo, n_whi, n_hext, *_ = struct.unpack_from("<10I", body, off)
        off += 10 * 4

    if n_cells != max_cells:
        raise ValueError(f"{path}: cells section length {n_cells} != max_cells {max_cells}")
    lo = (max_cells + 1) // 2
    hi = max_cells - lo
    words = shape.weight_words if fmt_ver >= CHECKPOINT_VERSION else shape.core_weight_words
    expected_wlo, expected_whi = lo * words, hi * words
    expected_hext = max_cells * shape.hidden_ext_words
    if (n_wlo, n_whi, n_hext) != (expected_wlo, expected_whi, expected_hext):
        raise ValueError(
            f"{path}: weight/hidden lengths {(n_wlo, n_whi, n_hext)} != "
            f"expected {(expected_wlo, expected_whi, expected_hext)}"
        )

    cells_bytes = n_cells * CELL_DTYPE.itemsize
    wlo_bytes = n_wlo * 4
    whi_bytes = n_whi * 4
    hext_bytes = n_hext * 4
    if off + cells_bytes + wlo_bytes + whi_bytes + hext_bytes > len(body):
        raise ValueError(f"{path}: truncated cell/weight sections")

    cells = np.frombuffer(body, dtype=CELL_DTYPE, count=n_cells, offset=off).copy()
    off += cells_bytes
    weights_lo = np.frombuffer(body, dtype="<u4", count=n_wlo, offset=off).reshape(words, lo).copy()
    off += wlo_bytes
    weights_hi = np.frombuffer(body, dtype="<u4", count=n_whi, offset=off).reshape(words, hi).copy()
    off += whi_bytes
    weights_lo = np.ascontiguousarray(upgrade_weights(weights_lo.T, shape).T)
    weights_hi = np.ascontiguousarray(upgrade_weights(weights_hi.T, shape).T)
    if n_hext > 0:
        hidden_ext = (
            np.frombuffer(body, dtype="<u4", count=n_hext, offset=off)
            .reshape(shape.hidden_ext_words, max_cells)
            .copy()
        )
    else:
        hidden_ext = np.zeros((0, max_cells), dtype="<u4")

    return CheckpointCells(
        meta=meta,
        tick=tick,
        grid_size=grid_size,
        max_cells=max_cells,
        shape=shape,
        cells=cells,
        weights_lo=weights_lo,
        weights_hi=weights_hi,
        hidden_ext=hidden_ext,
    )


# ------------------------------------------------------------------------------------------------
# Organism-Mask DNA Harvesting (`.flf` -> `.flgb` + optional hidden-state sidecar)
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OrganismMask:
    """Toroidal circular mask around a tracked organism (world texels)."""

    cx: float
    cy: float
    radius: float
    extent: float | None = None
    #: Flat eval-map bins of the tracked body. When given, only cells in these bins (and their
    #: direct neighbors) are harvested, so soup that merely lies inside the circle is left out.
    bins: np.ndarray | None = None
    #: Width of the (square) eval map that `bins` index into.
    map_width: int = 0

    @property
    def effective_radius(self) -> float:
        return max(self.extent if self.extent is not None else self.radius, self.radius, 1.0)

    def body_grid(self) -> np.ndarray | None:
        """`(map_width, map_width)` bool map of the body, grown by one bin, or None."""
        if self.bins is None or self.map_width <= 0 or len(self.bins) == 0:
            return None
        grid = np.zeros(self.map_width * self.map_width, dtype=bool)
        grid[np.asarray(self.bins, dtype=np.int64)] = True
        grid = grid.reshape(self.map_width, self.map_width)
        out = grid.copy()
        for axis in (0, 1):
            for shift in (-1, 1):
                out |= np.roll(grid, shift, axis=axis)
        return out


def organism_mask(roi: object, map_width: int = 256) -> OrganismMask:
    """Harvest mask of a tracked organism: its circle, narrowed to its body bins when known."""
    masks = getattr(roi, "masks", None)
    bins = masks[-1] if masks else None
    return OrganismMask(roi.cx, roi.cy, roi.radius, roi.extent, bins=bins, map_width=map_width)  # type: ignore[attr-defined]


def cell_bins(ckpt: CheckpointCells, map_width: int) -> tuple[np.ndarray, np.ndarray]:
    """`(alive, flat_bin)` for every cell slot of a checkpoint on a `map_width^2` eval grid."""
    alive = (ckpt.cells["flags_color"] & np.uint32(ALIVE_BIT)) != 0
    scale = map_width / float(ckpt.grid_size)
    bx = np.floor(ckpt.cells["pos"][:, 0] * scale).astype(np.int64) % map_width
    by = np.floor(ckpt.cells["pos"][:, 1] * scale).astype(np.int64) % map_width
    return alive, by * map_width + bx


def young_cell_share(
    ckpt: CheckpointCells, bins: np.ndarray, map_width: int, max_age: float
) -> tuple[float, int]:
    """Share of the live cells inside `bins` that are at most `max_age` ticks old, and their count.

    A cell's age restarts at birth, so with `max_age` set to the snapshot interval this is the
    share of the body that was born inside it (or moved in as a newborn) since the last snapshot.
    """
    alive, flat = cell_bins(ckpt, map_width)
    body = np.zeros(map_width * map_width, dtype=bool)
    body[np.asarray(bins, dtype=np.int64)] = True
    inside = alive & body[flat]
    count = int(inside.sum())
    if count == 0:
        return 0.0, 0
    return float((ckpt.cells["age"][inside] <= max_age).mean()), count


@dataclass
class HarvestResult:
    bank: GenomeBank
    total_live_cells: int
    matched_mask_cells: int
    unique_lineages: int
    output_path: Path | None = None
    hidden_sidecar_path: Path | None = None


def _stratified_select_slots(
    slots: np.ndarray,
    energies: np.ndarray,
    lineages: np.ndarray,
    dists: np.ndarray,
    max_genomes: int,
) -> np.ndarray:
    """Round-robin lineage-preserving selection balancing high energy across core and rim zones."""
    if len(slots) <= max_genomes:
        # Still order by lineage dominance + energy so bank order is clean.
        max_genomes = len(slots)

    # Group slots by lineage; within each lineage interleave core (<= median r) and rim (> median r)
    # sorted by energy descending so internal differentiated cell types both survive sampling.
    r_med = float(np.median(dists)) if len(dists) else 0.0
    uniq, inv = np.unique(lineages, return_inverse=True)
    counts = np.bincount(inv)
    lineage_order = np.argsort(-counts, kind="stable")

    queues: list[list[int]] = []
    for lin_idx in lineage_order:
        members = np.flatnonzero(inv == lin_idx)
        core = members[dists[members] <= r_med]
        rim = members[dists[members] > r_med]
        core = core[np.argsort(-energies[core], kind="stable")]
        rim = rim[np.argsort(-energies[rim], kind="stable")]
        interleaved: list[int] = []
        ci = ri = 0
        while ci < len(core) or ri < len(rim):
            if ci < len(core):
                interleaved.append(int(core[ci]))
                ci += 1
            if ri < len(rim):
                interleaved.append(int(rim[ri]))
                ri += 1
        queues.append(interleaved)

    picked: list[int] = []
    rank = 0
    while len(picked) < max_genomes:
        added = False
        for q in queues:
            if rank < len(q):
                picked.append(q[rank])
                added = True
                if len(picked) >= max_genomes:
                    break
        if not added:
            break
        rank += 1
    return np.asarray(picked, dtype=np.intp)


def harvest_organism_dna(
    checkpoint: str | Path | CheckpointCells,
    masks: Sequence[OrganismMask],
    *,
    max_genomes: int = 512,
    mask_scale: float = 1.15,
    output_path: str | Path | None = None,
    hidden_sidecar_path: str | Path | None = None,
) -> HarvestResult:
    """Extracts ONLY live cells inside the toroidal organism mask(s) from a `.flf` checkpoint.

    Preserves exact quantized RNN weights, packed traits, lineage IDs, and decoded hidden states.
    Writes a `sim-server`-compatible `.flgb` file when `output_path` is provided, and an optional
    `.npz` sidecar with hidden activations & relative body coordinates when `hidden_sidecar_path`
    is provided.
    """
    if not masks:
        raise ValueError("at least one OrganismMask is required")
    if max_genomes < 1:
        raise ValueError(f"max_genomes must be >= 1, got {max_genomes}")

    ckpt = checkpoint if isinstance(checkpoint, CheckpointCells) else load_checkpoint_cells(checkpoint)
    alive_mask = (ckpt.cells["flags_color"] & np.uint32(ALIVE_BIT)) != 0
    total_live = int(alive_mask.sum())
    if total_live == 0:
        raise ValueError("checkpoint has no live cells")

    g = float(ckpt.grid_size)
    pos_x = ckpt.cells["pos"][:, 0]
    pos_y = ckpt.cells["pos"][:, 1]

    selected_mask = np.zeros(ckpt.max_cells, dtype=bool)
    min_dist = np.full(ckpt.max_cells, np.inf, dtype=np.float32)
    best_dx = np.zeros(ckpt.max_cells, dtype=np.float32)
    best_dy = np.zeros(ckpt.max_cells, dtype=np.float32)

    for m in masks:
        r_cut = float(m.effective_radius * mask_scale)
        dx = np.asarray(wrap_delta(pos_x - float(m.cx), g), dtype=np.float32)
        dy = np.asarray(wrap_delta(pos_y - float(m.cy), g), dtype=np.float32)
        dist = np.hypot(dx, dy)
        inside = alive_mask & (dist <= r_cut)
        if (body := m.body_grid()) is not None:
            inside &= body.ravel()[cell_bins(ckpt, m.map_width)[1]]
        closer = inside & (dist < min_dist)
        min_dist[closer] = dist[closer]
        best_dx[closer] = dx[closer]
        best_dy[closer] = dy[closer]
        selected_mask |= inside

    matched_slots = np.flatnonzero(selected_mask)
    if len(matched_slots) == 0:
        raise ValueError("no live cells found inside the specified organism mask(s)")

    local_order = _stratified_select_slots(
        matched_slots,
        ckpt.cells["energy"][matched_slots],
        ckpt.cells["lineage_id"][matched_slots],
        min_dist[matched_slots],
        max_genomes,
    )
    chosen_slots = matched_slots[local_order]
    weights = ckpt.genome_words_for(chosen_slots)
    hiddens = ckpt.hidden_states_for(chosen_slots)

    entries: list[GenomeRecord] = []
    for i, slot in enumerate(chosen_slots):
        cell = ckpt.cells[slot]
        entries.append(
            GenomeRecord(
                traits_packed=(int(cell["traits_packed"][0]), int(cell["traits_packed"][1])),
                lineage_id=int(cell["lineage_id"]),
                weights=weights[i].copy(),
                hidden_state=hiddens[i].copy(),
                energy=float(cell["energy"]),
                rel_pos=(float(best_dx[slot]), float(best_dy[slot])),
            )
        )

    bank = GenomeBank(
        shape=ckpt.shape,
        entries=entries,
        source_preset=f"harvest:{ckpt.meta.get('preset_name', '')}",
        source_seed=int(ckpt.meta.get("seed", 0)),
        source_tick=ckpt.tick,
    )

    saved_path = save_genome_bank(output_path, bank) if output_path is not None else None
    saved_sidecar: Path | None = None
    if hidden_sidecar_path is not None:
        sidecar = Path(hidden_sidecar_path)
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            sidecar,
            hidden_states=hiddens,
            rel_pos=np.array([e.rel_pos for e in entries], dtype=np.float32),
            energies=np.array([e.energy for e in entries], dtype=np.float32),
            lineage_ids=np.array([e.lineage_id for e in entries], dtype=np.uint32),
            rnn_shape=np.array([ckpt.shape.hidden, ckpt.shape.fan_in], dtype=np.int32),
        )
        saved_sidecar = sidecar

    return HarvestResult(
        bank=bank,
        total_live_cells=total_live,
        matched_mask_cells=len(matched_slots),
        unique_lineages=len({e.lineage_id for e in entries}),
        output_path=saved_path,
        hidden_sidecar_path=saved_sidecar,
    )


# ------------------------------------------------------------------------------------------------
# Adjacent-Idea DNA Merging: (1) Symbiotic Co-Seeding & (2) Hungarian-Aligned Neural Crossover
# ------------------------------------------------------------------------------------------------


def _remap_lineage_id(lineage_id: int, salt: int) -> int:
    """Deterministic 32-bit mixing so merged species from different runs never collide."""
    x = (int(lineage_id) ^ ((salt + 1) * 0x9E37_79B9)) & 0xFFFF_FFFF
    x = ((x ^ (x >> 16)) * 0x85EB_CA6B) & 0xFFFF_FFFF
    x = ((x ^ (x >> 13)) * 0xC2B2_AE35) & 0xFFFF_FFFF
    x = (x ^ (x >> 16)) & 0xFFFF_FFFF
    return x or 1


def _rotate_lineage_id(lineage_id: int, turn: float) -> int:
    """Shifts a lineage's hue by `turn` of the color wheel (`lineage_id / 2^32` is the hue).

    All lineages of one donor move together, so its organs keep their colors relative to each
    other. Hashing every lineage on its own turned a two-colored body into confetti, which costs
    lifeform score for the same cells (measured: -0.04 on average over 16 paired runs).
    """
    return (int(lineage_id) + round(turn * (1 << 32))) & 0xFFFF_FFFF or 1


def merge_symbiotic_dna(
    banks: Sequence[GenomeBank],
    *,
    proportions: Sequence[float] | None = None,
    max_genomes: int = 512,
    seed: int = 0,
    remap_lineages: bool = True,
) -> GenomeBank:
    """Ecological / symbiotic co-seeding merge of 2..N organism genome banks into one founder `.flgb`.

    Preserves distinct species proportions using deficit-interleaved scheduling so every batch of
    founder pockets seeded by `sim-server` contains all species together, and turns the hues of
    each source bank as a whole so species stay apart while each keeps its own color layout.
    """
    if len(banks) < 2:
        raise ValueError("merge_symbiotic_dna requires at least 2 genome banks")
    shape = banks[0].shape
    for i, b in enumerate(banks[1:], 1):
        if b.shape != shape:
            raise ValueError(f"bank {i} has shape {b.shape}, expected {shape}")
        if not b.entries:
            raise ValueError(f"bank {i} is empty")
    if not banks[0].entries:
        raise ValueError("bank 0 is empty")

    if proportions is None:
        weights = np.full(len(banks), 1.0 / len(banks), dtype=np.float64)
    else:
        if len(proportions) != len(banks):
            raise ValueError("proportions length must match number of banks")
        weights = np.asarray(proportions, dtype=np.float64)
        if np.any(weights <= 0.0) or not np.isfinite(weights).all():
            raise ValueError("proportions must be finite positive numbers")
        weights /= weights.sum()

    total_out = min(max_genomes, sum(len(b.entries) for b in banks))
    total_out = max(total_out, len(banks))

    # Deficit (largest-remainder / smooth stride) interleaving guarantees exact proportions
    # even on short prefixes of the genome bank.
    cursors = [0] * len(banks)
    emitted = np.zeros(len(banks), dtype=np.float64)
    merged: list[GenomeRecord] = []
    for step in range(total_out):
        deficits = (step + 1) * weights - emitted
        idx = int(np.argmax(deficits))
        src_bank = banks[idx]
        rec = src_bank.entries[cursors[idx] % len(src_bank.entries)]
        cursors[idx] += 1
        emitted[idx] += 1.0
        # The first donor keeps its colors; the others are turned evenly around the wheel.
        lin = _rotate_lineage_id(rec.lineage_id, idx / len(banks)) if remap_lineages else rec.lineage_id
        merged.append(
            GenomeRecord(
                traits_packed=rec.traits_packed,
                lineage_id=lin,
                weights=rec.weights.copy(),
                hidden_state=rec.hidden_state.copy() if rec.hidden_state is not None else None,
                energy=rec.energy,
                rel_pos=rec.rel_pos,
            )
        )

    return GenomeBank(
        shape=shape,
        entries=merged,
        source_preset=f"symbiotic_{len(banks)}sp",
        source_seed=seed,
        source_tick=max(b.source_tick for b in banks),
    )


def neuron_functional_descriptors(rnn: DecodedRnn) -> np.ndarray:
    """Computes `(H, 54)` permutation-invariant functional descriptors: what goes into neuron `i`
    and what it drives, `[W_in[i], W_out[:, i], b_h[i], b_leak[i], X_in[i], X_out[:, i]]`."""
    return np.concatenate(
        [
            rnn.w_in,  # (H, 24)
            rnn.w_out.T,  # (H, 16)
            rnn.b_h[:, None],  # (H, 1)
            rnn.b_leak[:, None],  # (H, 1)
            rnn.x_in,  # (H, 8)
            rnn.x_out.T,  # (H, 4)
        ],
        axis=1,
    )


def permute_rnn_neurons(rnn: DecodedRnn, perm: np.ndarray, shape: RnnShape) -> DecodedRnn:
    """Permutes hidden neurons of `rnn` so new neuron `i` takes old neuron `perm[i]`."""
    p = np.asarray(perm, dtype=np.intp)
    w_in = rnn.w_in[p].copy()
    b_h = rnn.b_h[p].copy()
    b_leak = rnn.b_leak[p].copy()
    w_out = rnn.w_out[:, p].copy()
    dense_rec = w_rec_to_dense(rnn.w_rec, shape)
    dense_perm = dense_rec[np.ix_(p, p)]
    w_rec = dense_to_w_rec(dense_perm, shape)
    return DecodedRnn(
        w_in=w_in,
        w_rec=w_rec,
        b_h=b_h,
        b_leak=b_leak,
        w_out=w_out,
        b_out=rnn.b_out.copy(),
        x_in=rnn.x_in[p].copy(),
        x_out=rnn.x_out[:, p].copy(),
        x_b=rnn.x_b.copy(),
    )


def align_rnn_hungarian(
    rnn_a: DecodedRnn, rnn_b: DecodedRnn, shape: RnnShape
) -> tuple[DecodedRnn, np.ndarray, float]:
    """Aligns `rnn_b`'s hidden neurons to `rnn_a` via optimal Hungarian assignment.

    Returns `(aligned_b, perm, mean_cost)` where `aligned_b` neuron `i` corresponds to `rnn_b`
    neuron `perm[i]`. For dense networks (`fan_in == hidden`), if `rnn_b` is any hidden-neuron
    permutation of `rnn_a`, `aligned_b` recovers `rnn_a` identically with `mean_cost == 0`.
    """
    desc_a = neuron_functional_descriptors(rnn_a)
    desc_b = neuron_functional_descriptors(rnn_b)
    # Pairwise Euclidean distance matrix (H, H).
    diff = desc_a[:, None, :] - desc_b[None, :, :]
    cost = np.linalg.norm(diff, axis=-1)
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.empty(shape.hidden, dtype=np.intp)
    perm[row_ind] = col_ind
    mean_cost = float(cost[row_ind, col_ind].mean())
    aligned_b = permute_rnn_neurons(rnn_b, perm, shape)
    return aligned_b, perm, mean_cost


def _mutate_decoded_rnn(
    rnn: DecodedRnn,
    rng: np.random.Generator,
    mutation_rate: float,
    mutation_sigma_i8: float,
) -> DecodedRnn:
    """Applies sparse discrete-equivalent Gaussian weight perturbations in normalized [-1, 1] space."""
    if mutation_rate <= 0.0 or mutation_sigma_i8 <= 0.0:
        return rnn
    sigma = float(mutation_sigma_i8) / 127.0

    def perturb(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        mask = rng.random(out.shape) < mutation_rate
        if mask.any():
            out[mask] = np.clip(out[mask] + rng.normal(0.0, sigma, size=int(mask.sum())), -1.0, 1.0)
        return out

    return DecodedRnn(
        w_in=perturb(rnn.w_in),
        w_rec=perturb(rnn.w_rec),
        b_h=perturb(rnn.b_h),
        b_leak=perturb(rnn.b_leak),
        w_out=perturb(rnn.w_out),
        b_out=perturb(rnn.b_out),
        x_in=perturb(rnn.x_in),
        x_out=perturb(rnn.x_out),
        x_b=perturb(rnn.x_b),
    )


def crossover_genomes(
    genome_a: GenomeRecord,
    genome_b: GenomeRecord,
    shape: RnnShape,
    rng: np.random.Generator,
    *,
    swap_prob: float = 0.5,
    weight_blend: float = 0.0,
    mutation_rate: float = 0.04,
    mutation_sigma_i8: float = 2.5,
    trait_mutation_sigma: float = 0.02,
    lineage_id: int | None = None,
) -> tuple[GenomeRecord, float]:
    """Hungarian-aligned whole-neuron crossover + trait blending between two parent genomes.

    Returns `(child_genome, mean_alignment_cost)`.
    """
    rnn_a = decode_weights(genome_a.weights, shape)
    rnn_b = decode_weights(genome_b.weights, shape)
    aligned_b, _, align_cost = align_rnn_hungarian(rnn_a, rnn_b, shape)

    h = shape.hidden
    take_b = rng.random(h) < swap_prob
    # Ensure genuine recombination (not a trivial clone of one parent) whenever H >= 2.
    if h >= 2 and (take_b.all() or not take_b.any()):
        flip = int(rng.integers(0, h))
        take_b[flip] = not take_b[flip]

    if weight_blend > 0.0:
        alpha = float(np.clip(weight_blend, 0.0, 1.0))
        w_in = (1.0 - alpha) * rnn_a.w_in + alpha * aligned_b.w_in
        w_rec = (1.0 - alpha) * rnn_a.w_rec + alpha * aligned_b.w_rec
        b_h = (1.0 - alpha) * rnn_a.b_h + alpha * aligned_b.b_h
        b_leak = (1.0 - alpha) * rnn_a.b_leak + alpha * aligned_b.b_leak
        w_out = (1.0 - alpha) * rnn_a.w_out + alpha * aligned_b.w_out
        b_out = (1.0 - alpha) * rnn_a.b_out + alpha * aligned_b.b_out
        x_in = (1.0 - alpha) * rnn_a.x_in + alpha * aligned_b.x_in
        x_out = (1.0 - alpha) * rnn_a.x_out + alpha * aligned_b.x_out
        x_b = (1.0 - alpha) * rnn_a.x_b + alpha * aligned_b.x_b
    else:
        # Whole-neuron crossover: each hidden neuron brings its full receptive field, recurrent
        # row, biases, and output projections cleanly from one aligned parent.
        w_in = np.where(take_b[:, None], aligned_b.w_in, rnn_a.w_in)
        w_rec = np.where(take_b[:, None], aligned_b.w_rec, rnn_a.w_rec)
        b_h = np.where(take_b, aligned_b.b_h, rnn_a.b_h)
        b_leak = np.where(take_b, aligned_b.b_leak, rnn_a.b_leak)
        w_out = np.where(take_b[None, :], aligned_b.w_out, rnn_a.w_out)
        # Blend output biases smoothly across aligned parents.
        b_mix = float(rng.uniform(0.3, 0.7))
        b_out = (1.0 - b_mix) * rnn_a.b_out + b_mix * aligned_b.b_out
        x_in = np.where(take_b[:, None], aligned_b.x_in, rnn_a.x_in)
        x_out = np.where(take_b[None, :], aligned_b.x_out, rnn_a.x_out)
        x_b = (1.0 - b_mix) * rnn_a.x_b + b_mix * aligned_b.x_b

    child_rnn = DecodedRnn(
        w_in=w_in, w_rec=w_rec, b_h=b_h, b_leak=b_leak, w_out=w_out, b_out=b_out,
        x_in=x_in, x_out=x_out, x_b=x_b,
    )
    child_rnn = _mutate_decoded_rnn(child_rnn, rng, mutation_rate, mutation_sigma_i8)
    child_words = encode_weights(child_rnn, shape)

    # Smooth trait blending + optional light trait mutation.
    ta = unpack_traits(genome_a.traits_packed)
    tb = unpack_traits(genome_b.traits_packed)
    t_mix = float(rng.uniform(0.25, 0.75))
    t_child = (1.0 - t_mix) * ta + t_mix * tb
    if trait_mutation_sigma > 0.0:
        t_child = np.clip(t_child + rng.normal(0.0, trait_mutation_sigma, size=4), -1.0, 1.0)
    traits_packed = pack_traits(t_child)

    lin = (
        int(lineage_id)
        if lineage_id is not None
        else _remap_lineage_id(genome_a.lineage_id ^ genome_b.lineage_id, int(rng.integers(1, 1 << 30)))
    )
    return GenomeRecord(traits_packed=traits_packed, lineage_id=lin, weights=child_words), align_cost


@dataclass(frozen=True)
class CrossoverStats:
    hybrid_count: int
    parent_a_count: int
    parent_b_count: int
    mean_alignment_cost: float


def merge_hungarian_crossover(
    bank_a: GenomeBank,
    bank_b: GenomeBank,
    *,
    max_genomes: int = 512,
    hybrid_fraction: float = 0.65,
    mutation_rate: float = 0.04,
    mutation_sigma_i8: float = 2.5,
    trait_mutation_sigma: float = 0.02,
    seed: int = 0,
) -> tuple[GenomeBank, CrossoverStats]:
    """Produces a child `.flgb` containing Hungarian-aligned neural hybrids + both parent elites."""
    if bank_a.shape != bank_b.shape:
        raise ValueError(f"incompatible network shapes: {bank_a.shape} vs {bank_b.shape}")
    if not bank_a.entries or not bank_b.entries:
        raise ValueError("both parent genome banks must be non-empty")

    rng = np.random.default_rng(seed)
    shape = bank_a.shape
    total = max(3, min(max_genomes, max(len(bank_a.entries), len(bank_b.entries)) * 2))
    h_frac = float(np.clip(hybrid_fraction, 0.1, 0.95))
    n_hybrids = max(1, int(round(total * h_frac)))
    rem = total - n_hybrids
    n_a = max(1, rem // 2) if rem >= 2 else rem
    n_b = max(0, rem - n_a)

    hybrids: list[GenomeRecord] = []
    costs: list[float] = []
    # Give hybrids a small cohort of clean distinct lineage IDs so clones form cohesive pockets.
    n_hybrid_lineages = min(max(4, n_hybrids // 8), 32)
    hybrid_lineages = [
        _remap_lineage_id(0x4B1D_0000 + k, seed * 97 + k) for k in range(n_hybrid_lineages)
    ]

    for i in range(n_hybrids):
        ga = bank_a.entries[int(rng.integers(0, len(bank_a.entries)))]
        gb = bank_b.entries[int(rng.integers(0, len(bank_b.entries)))]
        # Mix mostly whole-neuron crossover (80%) with occasional smooth aligned interpolation (20%).
        blend = float(rng.uniform(0.35, 0.65)) if (i % 5 == 4) else 0.0
        child, cost = crossover_genomes(
            ga,
            gb,
            shape,
            rng,
            swap_prob=float(rng.uniform(0.3, 0.7)),
            weight_blend=blend,
            mutation_rate=mutation_rate,
            mutation_sigma_i8=mutation_sigma_i8,
            trait_mutation_sigma=trait_mutation_sigma,
            lineage_id=hybrid_lineages[i % n_hybrid_lineages],
        )
        hybrids.append(child)
        costs.append(cost)

    parents_a = [
        GenomeRecord(
            traits_packed=bank_a.entries[i % len(bank_a.entries)].traits_packed,
            lineage_id=bank_a.entries[i % len(bank_a.entries)].lineage_id,
            weights=bank_a.entries[i % len(bank_a.entries)].weights.copy(),
        )
        for i in range(n_a)
    ]
    parents_b = [
        GenomeRecord(
            traits_packed=bank_b.entries[i % len(bank_b.entries)].traits_packed,
            lineage_id=_rotate_lineage_id(bank_b.entries[i % len(bank_b.entries)].lineage_id, 0.5),
            weights=bank_b.entries[i % len(bank_b.entries)].weights.copy(),
        )
        for i in range(n_b)
    ]

    # Interleave hybrids + parents so founder pockets immediately include all 3 cohorts.
    cohorts = [c for c in (hybrids, parents_a, parents_b) if c]
    weights = np.array([len(c) for c in cohorts], dtype=np.float64)
    weights /= weights.sum()
    cursors = [0] * len(cohorts)
    emitted = np.zeros(len(cohorts), dtype=np.float64)
    entries: list[GenomeRecord] = []
    for step in range(sum(len(c) for c in cohorts)):
        avail = np.array([cursors[k] < len(cohorts[k]) for k in range(len(cohorts))])
        deficits = np.where(avail, (step + 1) * weights - emitted, -1e9)
        idx = int(np.argmax(deficits))
        entries.append(cohorts[idx][cursors[idx]])
        cursors[idx] += 1
        emitted[idx] += 1.0

    child_bank = GenomeBank(
        shape=shape,
        entries=entries,
        source_preset="hungarian_crossover",
        source_seed=seed,
        source_tick=max(bank_a.source_tick, bank_b.source_tick),
    )
    stats = CrossoverStats(
        hybrid_count=len(hybrids),
        parent_a_count=len(parents_a),
        parent_b_count=len(parents_b),
        mean_alignment_cost=float(np.mean(costs)) if costs else 0.0,
    )
    return child_bank, stats


def mutate_genome_bank(
    bank: GenomeBank,
    *,
    mutation_rate: float = 0.05,
    mutation_sigma_i8: float = 3.0,
    trait_mutation_sigma: float = 0.03,
    elite_keep_fraction: float = 0.15,
    crossover_fraction: float = 0.20,
    max_genomes: int | None = None,
    seed: int = 0,
) -> GenomeBank:
    """Generates a targeted mutated + intra-bank crossed child genome bank for DNA finetuning."""
    if not bank.entries:
        raise ValueError("cannot mutate an empty genome bank")
    rng = np.random.default_rng(seed)
    shape = bank.shape
    total = len(bank.entries) if max_genomes is None else max(1, min(max_genomes, max(len(bank.entries), max_genomes)))
    n_keep = max(1, int(round(total * float(np.clip(elite_keep_fraction, 0.0, 0.8)))))
    n_cross = int(round(total * float(np.clip(crossover_fraction, 0.0, 0.8)))) if len(bank.entries) >= 2 else 0
    n_mut = max(0, total - n_keep - n_cross)

    out: list[GenomeRecord] = []
    # 1. Exact elites preserved unchanged.
    for i in range(n_keep):
        src = bank.entries[i % len(bank.entries)]
        out.append(
            GenomeRecord(
                traits_packed=src.traits_packed,
                lineage_id=src.lineage_id,
                weights=src.weights.copy(),
            )
        )
    # 2. Targeted weight + trait mutated variants.
    for i in range(n_mut):
        src = bank.entries[int(rng.integers(0, len(bank.entries)))]
        rnn = decode_weights(src.weights, shape)
        mut_rnn = _mutate_decoded_rnn(rnn, rng, mutation_rate, mutation_sigma_i8)
        traits = unpack_traits(src.traits_packed)
        if trait_mutation_sigma > 0.0:
            traits = np.clip(traits + rng.normal(0.0, trait_mutation_sigma, size=4), -1.0, 1.0)
        out.append(
            GenomeRecord(
                traits_packed=pack_traits(traits),
                lineage_id=src.lineage_id,
                weights=encode_weights(mut_rnn, shape),
            )
        )
    # 3. Intra-bank Hungarian-aligned recombination.
    for i in range(n_cross):
        ga = bank.entries[int(rng.integers(0, len(bank.entries)))]
        gb = bank.entries[int(rng.integers(0, len(bank.entries)))]
        child, _ = crossover_genomes(
            ga,
            gb,
            shape,
            rng,
            mutation_rate=mutation_rate * 0.7,
            mutation_sigma_i8=mutation_sigma_i8,
            trait_mutation_sigma=trait_mutation_sigma,
            lineage_id=ga.lineage_id,
        )
        out.append(child)

    return GenomeBank(
        shape=shape,
        entries=out,
        source_preset=f"mut:{bank.source_preset}",
        source_seed=seed,
        source_tick=bank.source_tick,
    )


def write_synthetic_checkpoint(
    path: str | Path,
    *,
    cells: np.ndarray,
    weights_by_slot: np.ndarray,
    shape: RnnShape = RnnShape(8, 8),
    grid_size: int = 512,
    tick: int = 1000,
    seed: int = 42,
    preset_name: str = "synthetic",
    hidden_ext_by_slot: np.ndarray | None = None,
    format_version: int = CHECKPOINT_VERSION,
) -> Path:
    """Helper that writes a `.flf` checkpoint laid out like `checkpoint.rs` does, for unit tests.

    `format_version` 3 gives a file from before contact adhesion: genomes without the appended
    weights and no adhesion values.
    """
    if format_version not in (3, CHECKPOINT_VERSION):
        raise ValueError(f"cannot write checkpoint format_version {format_version}")
    current = format_version == CHECKPOINT_VERSION
    max_cells = len(cells)
    words = shape.weight_words
    if weights_by_slot.shape != (max_cells, words):
        raise ValueError(f"weights_by_slot shape {weights_by_slot.shape} != {(max_cells, words)}")
    if not current:
        weights_by_slot = weights_by_slot[:, : shape.core_weight_words]
    lo = (max_cells + 1) // 2
    hi = max_cells - lo
    weights_lo = np.ascontiguousarray(weights_by_slot[:lo].T, dtype="<u4")
    weights_hi = np.ascontiguousarray(weights_by_slot[lo:].T, dtype="<u4")
    if shape.hidden_ext_words > 0:
        if hidden_ext_by_slot is None:
            hidden_ext = np.zeros((shape.hidden_ext_words, max_cells), dtype="<u4")
        else:
            hidden_ext = np.ascontiguousarray(hidden_ext_by_slot.T, dtype="<u4")
    else:
        hidden_ext = np.zeros((0, max_cells), dtype="<u4")

    live_count = int(((cells["flags_color"] & np.uint32(ALIVE_BIT)) != 0).sum())
    fine = grid_size * grid_size
    med = (grid_size // 2) ** 2
    coarse = (grid_size // 8) ** 2
    lengths = [
        max_cells,
        weights_lo.size,
        weights_hi.size,
        hidden_ext.size,
        fine,
        fine,
        med,
        coarse,
        max_cells,
        *([max_cells] if current else []),
    ]
    meta = {
        "format_version": format_version,
        "preset_name": preset_name,
        "seed": seed,
        "tick": tick,
        "grid_size": grid_size,
        "max_cells": max_cells,
        "live_count": live_count,
        "adapter_name": "synthetic",
        "compute_shader_hash": "synthetic",
        "render_shader_hash": "synthetic",
        "state_hash": "0" * 64,
        "created_unix_ms": 0,
        "config": {
            "grid_size": grid_size,
            "max_cells": max_cells,
            "rnn_hidden": shape.hidden,
            "rnn_fan_in": shape.fan_in,
        },
    }
    body = b"".join(
        [
            struct.pack("<I", tick),
            bytes(SIM_STATS_BYTES),
            struct.pack(f"<{len(lengths)}I", *lengths),
            np.ascontiguousarray(cells, dtype=CELL_DTYPE).tobytes(),
            weights_lo.tobytes(),
            weights_hi.tobytes(),
            hidden_ext.tobytes(),
            bytes(fine * 16),
            bytes(fine * 16),
            bytes(med * 16),
            bytes(coarse * 16),
            bytes(max_cells * 4),
            bytes(max_cells * 4 if current else 0),
        ]
    )
    return _write_container(Path(path), CHECKPOINT_MAGIC, meta, body)
