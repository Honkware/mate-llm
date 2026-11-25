"""Pure-Python GGUF v2/v3 binary reader, minimal writer, and CPTC-TQIR converter."""
from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch

from ._gguf_tables import KSIGNS_IQ2XS, KVALUES_FP4_E2M1, KVALUES_IQ4NL, get_iq_grid
from .hf import QuantReport
from .moe import RoleQuantPolicy, classify_module_role
from .quantize import QuantizedMatrix, quantize_matrix, save_checkpoint

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_MXFP4 = 39
GGML_TYPE_NVFP4 = 40
GGML_TYPE_Q1_0 = 41
GGML_TYPE_Q2_0 = 42
GGML_TYPE_F8_E4M3 = 43

# (name, block_elems, block_bytes) matching ggml/src/ggml-common.h layouts.
_GGML_TYPE_SPECS: dict[int, tuple[str, int, int]] = {
    GGML_TYPE_F32: ("F32", 1, 4),
    GGML_TYPE_F16: ("F16", 1, 2),
    GGML_TYPE_Q4_0: ("Q4_0", 32, 18),
    GGML_TYPE_Q4_1: ("Q4_1", 32, 20),
    GGML_TYPE_Q5_0: ("Q5_0", 32, 22),
    GGML_TYPE_Q5_1: ("Q5_1", 32, 24),
    GGML_TYPE_Q8_0: ("Q8_0", 32, 34),
    GGML_TYPE_Q8_1: ("Q8_1", 32, 36),
    GGML_TYPE_Q2_K: ("Q2_K", 256, 84),
    GGML_TYPE_Q3_K: ("Q3_K", 256, 110),
    GGML_TYPE_Q4_K: ("Q4_K", 256, 144),
    GGML_TYPE_Q5_K: ("Q5_K", 256, 176),
    GGML_TYPE_Q6_K: ("Q6_K", 256, 210),
    GGML_TYPE_Q8_K: ("Q8_K", 256, 292),
    GGML_TYPE_IQ2_XXS: ("IQ2_XXS", 256, 66),
    GGML_TYPE_IQ2_XS: ("IQ2_XS", 256, 74),
    GGML_TYPE_IQ3_XXS: ("IQ3_XXS", 256, 98),
    GGML_TYPE_IQ1_S: ("IQ1_S", 256, 50),
    GGML_TYPE_IQ4_NL: ("IQ4_NL", 32, 18),
    GGML_TYPE_IQ3_S: ("IQ3_S", 256, 110),
    GGML_TYPE_IQ2_S: ("IQ2_S", 256, 82),
    GGML_TYPE_IQ4_XS: ("IQ4_XS", 256, 136),
    GGML_TYPE_I8: ("I8", 1, 1),
    GGML_TYPE_I16: ("I16", 1, 2),
    GGML_TYPE_I32: ("I32", 1, 4),
    GGML_TYPE_I64: ("I64", 1, 8),
    GGML_TYPE_F64: ("F64", 1, 8),
    GGML_TYPE_IQ1_M: ("IQ1_M", 256, 56),
    GGML_TYPE_BF16: ("BF16", 1, 2),
    GGML_TYPE_TQ1_0: ("TQ1_0", 256, 54),
    GGML_TYPE_TQ2_0: ("TQ2_0", 256, 66),
    GGML_TYPE_MXFP4: ("MXFP4", 32, 17),
    GGML_TYPE_NVFP4: ("NVFP4", 64, 36),
    GGML_TYPE_Q1_0: ("Q1_0", 128, 18),
    GGML_TYPE_Q2_0: ("Q2_0", 64, 18),
    GGML_TYPE_F8_E4M3: ("F8_E4M3", 1, 1),
}

_SUPPORTED_TYPES_STR = ", ".join(f"{lbl}={tid}" for tid, (lbl, _, _) in _GGML_TYPE_SPECS.items())

_SCALAR_FMTS: dict[int, str] = {
    GGUF_TYPE_UINT8: "B",
    GGUF_TYPE_INT8: "b",
    GGUF_TYPE_UINT16: "H",
    GGUF_TYPE_INT16: "h",
    GGUF_TYPE_UINT32: "I",
    GGUF_TYPE_INT32: "i",
    GGUF_TYPE_FLOAT32: "f",
    GGUF_TYPE_UINT64: "Q",
    GGUF_TYPE_INT64: "q",
    GGUF_TYPE_FLOAT64: "d",
}

_ALL_META_TYPES = set(_SCALAR_FMTS) | {GGUF_TYPE_BOOL, GGUF_TYPE_STRING, GGUF_TYPE_ARRAY}
_Q8_0_BLOCK_ELEMS = 32


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"truncated GGUF stream: expected {n} bytes, got {len(buf)}")
    return buf


def _read_u32(f: BinaryIO, endian: str) -> int:
    return struct.unpack(endian + "I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO, endian: str) -> int:
    return struct.unpack(endian + "Q", _read_exact(f, 8))[0]


def _read_string(f: BinaryIO, endian: str) -> str:
    n = _read_u64(f, endian)
    return _read_exact(f, n).decode("utf-8")


def _read_value(f: BinaryIO, vtype: int, endian: str) -> object:
    if vtype in _SCALAR_FMTS:
        fmt = endian + _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_BOOL:
        return _read_exact(f, 1)[0] != 0
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f, endian)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type = _read_u32(f, endian)
        count = _read_u64(f, endian)
        if count == 0:
            return []
        if elem_type in _SCALAR_FMTS:
            code = _SCALAR_FMTS[elem_type]
            size = struct.calcsize(endian + code) * count
            return list(struct.unpack(f"{endian}{count}{code}", _read_exact(f, size)))
        if elem_type == GGUF_TYPE_BOOL:
            raw = _read_exact(f, count)
            return [b != 0 for b in raw]
        return [_read_value(f, elem_type, endian) for _ in range(count)]
    raise ValueError(f"unknown GGUF metadata value type: {vtype}")


@dataclass(slots=True)
class GGUFTensorInfo:
    name: str
    shape: tuple[int, ...]  # row-major (out, in) order, reversed from GGUF's ne[0], ne[1], ...
    ggml_type: int
    offset: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        spec = _GGML_TYPE_SPECS.get(self.ggml_type)
        if spec is None:
            raise NotImplementedError(
                f"unsupported GGUF tensor type {self.ggml_type} for {self.name!r} "
                f"(supported: {_SUPPORTED_TYPES_STR})"
            )
        label, block_elems, block_bytes = spec
        n = self.numel
        if n % block_elems != 0:
            raise ValueError(
                f"{label} tensor {self.name!r} has {n} elements, not divisible by {block_elems}"
            )
        return (n // block_elems) * block_bytes


def _unpack_k4_scales(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 6-bit scales and 8 6-bit mins from 12 bytes (ggml get_scale_min_k4)."""
    n_blocks = s.shape[0]
    sc = np.empty((n_blocks, 8), dtype=np.float32)
    m = np.empty((n_blocks, 8), dtype=np.float32)
    sc[:, 0:4] = s[:, 0:4] & 0x3F
    m[:, 0:4] = s[:, 4:8] & 0x3F
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, m


def _unpack_sign_bits(sign_bytes: np.ndarray) -> np.ndarray:
    """Expand each uint8 byte into 8 float32 signs (+1.0 for 0, -1.0 for 1)."""
    shifts = np.arange(8, dtype=np.uint8)
    bits = (sign_bytes[..., None] >> shifts) & np.uint8(1)
    return np.where(bits == 0, np.float32(1.0), np.float32(-1.0))


def _decode_q2_k(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("scales", "u1", (16,)),
        ("qs", "u1", (64,)),
        ("d", f"{endian}f2"),
        ("dmin", f"{endian}f2"),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    dmin = blocks["dmin"].astype(np.float32)[:, None]
    sc = blocks["scales"]
    dl = (d * (sc & 0x0F).astype(np.float32))[:, :, None]
    ml = (dmin * (sc >> 4).astype(np.float32))[:, :, None]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    qs = ((blocks["qs"].reshape(n_blocks, 2, 1, 32) >> shifts) & np.uint8(3)).reshape(n_blocks, 16, 16)
    return (dl * qs.astype(np.float32) - ml).reshape(n_blocks, 256)


def _decode_q3_k(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("hmask", "u1", (32,)),
        ("qs", "u1", (64,)),
        ("scales", "u1", (12,)),
        ("d", f"{endian}f2"),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    s = blocks["scales"]
    ls = (s[:, :8].reshape(n_blocks, 1, 8) >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(n_blocks, 16)
    hs = (s[:, 8:12].reshape(n_blocks, 1, 4) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(n_blocks, 16)
    sc = (((ls & np.uint8(0x0F)) | ((hs & np.uint8(0x03)) << np.uint8(4))).astype(np.int8) - np.int8(32)).astype(np.float32)
    dl = (d * sc)[:, :, None]

    ql = (blocks["qs"].reshape(n_blocks, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1))
    ql = (ql.reshape(n_blocks, 16, 16) & np.uint8(3)).astype(np.int8)
    qh = (blocks["hmask"].reshape(n_blocks, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1))
    qh = ((qh.reshape(n_blocks, 16, 16) & np.uint8(1)) ^ np.uint8(1)).astype(np.int8)
    q = (ql - (qh << np.int8(2))).astype(np.float32)
    return (dl * q).reshape(n_blocks, 256)


def _decode_q4_k(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("dmin", f"{endian}f2"),
        ("scales", "u1", (12,)),
        ("qs", "u1", (128,)),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)
    dmin = blocks["dmin"].astype(np.float32)
    sc, m = _unpack_k4_scales(blocks["scales"])

    # 4 chunks of 32 bytes each: low nibbles form sub-block 2c, high nibbles form sub-block 2c+1.
    qs = blocks["qs"].reshape(n_blocks, 4, 32)
    q_lo = (qs & 0x0F).astype(np.float32)
    q_hi = (qs >> 4).astype(np.float32)
    quants = np.stack([q_lo, q_hi], axis=2).reshape(n_blocks, 8, 32)

    d_sub = (d[:, None] * sc)[:, :, None]
    m_sub = (dmin[:, None] * m)[:, :, None]
    return (quants * d_sub - m_sub).reshape(n_blocks, 256)


def _decode_q5_k(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("dmin", f"{endian}f2"),
        ("scales", "u1", (12,)),
        ("qh", "u1", (32,)),
        ("qs", "u1", (128,)),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)
    dmin = blocks["dmin"].astype(np.float32)
    sc, m = _unpack_k4_scales(blocks["scales"])

    qs = blocks["qs"].reshape(n_blocks, 4, 32)
    ql = np.stack([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=2).reshape(n_blocks, 8, 32)
    qh = (blocks["qh"].reshape(n_blocks, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)) & np.uint8(1)
    quants = (ql | (qh << np.uint8(4))).astype(np.float32)

    d_sub = (d[:, None] * sc)[:, :, None]
    m_sub = (dmin[:, None] * m)[:, :, None]
    return (quants * d_sub - m_sub).reshape(n_blocks, 256)


def _decode_q6_k(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("ql", "u1", (128,)),
        ("qh", "u1", (64,)),
        ("scales", "i1", (16,)),
        ("d", f"{endian}f2"),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    ql = blocks["ql"].reshape(n_blocks, 2, 2, 32)
    qh = blocks["qh"].reshape(n_blocks, 2, 32)

    # Each 128-weight half unpacks 4x32 6-bit signed values aligned sequentially to 8 int8 scales.
    q1 = ((ql[:, :, 0, :] & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int8) - 32
    q2 = ((ql[:, :, 1, :] & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int8) - 32
    q3 = ((ql[:, :, 0, :] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int8) - 32
    q4 = ((ql[:, :, 1, :] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int8) - 32

    quants = np.concatenate([q1, q2, q3, q4], axis=2).reshape(n_blocks, 16, 16).astype(np.float32)
    sc = blocks["scales"].astype(np.float32)[:, :, None]
    d = blocks["d"].astype(np.float32)[:, None, None]
    return (d * sc * quants).reshape(n_blocks, 256)


def _decode_iq2_xxs(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    group_dt = np.dtype([("idx", "u1", (4,)), ("signs_scale", f"{endian}u4")])
    dt = np.dtype([("d", f"{endian}f2"), ("groups", group_dt, (8,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    ss = blocks["groups"]["signs_scale"].astype(np.uint32)
    db = (d * (np.float32(0.5) + (ss >> np.uint32(28)).astype(np.float32)) * np.float32(0.25))[:, :, None, None]

    sign_idx = (ss[:, :, None] >> np.array([0, 7, 14, 21], dtype=np.uint32)) & np.uint32(0x7F)
    signs = _unpack_sign_bits(KSIGNS_IQ2XS[sign_idx])
    grid = get_iq_grid("iq2_xxs")[blocks["groups"]["idx"]]
    return (db * grid * signs).reshape(n_blocks, 256)


def _decode_iq2_xs(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([("d", f"{endian}f2"), ("qs", f"{endian}u2", (32,)), ("scales", "u1", (8,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    sc = (blocks["scales"][:, :, None] >> np.array([0, 4], dtype=np.uint8)).reshape(n_blocks, 16) & np.uint8(0x0F)
    db = (d * (np.float32(0.5) + sc.astype(np.float32)) * np.float32(0.25))[:, :, None, None]

    qs = blocks["qs"].astype(np.uint16)
    signs = _unpack_sign_bits(KSIGNS_IQ2XS[qs >> np.uint16(9)]).reshape(n_blocks, 16, 2, 8)
    grid = get_iq_grid("iq2_xs")[qs & np.uint16(511)].reshape(n_blocks, 16, 2, 8)
    return (db * grid * signs).reshape(n_blocks, 256)


def _decode_iq2_s(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("qs", "u1", (32,)),
        ("signs", "u1", (32,)),
        ("qh", "u1", (8,)),
        ("scales", "u1", (8,)),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    sc = (blocks["scales"][:, :, None] >> np.array([0, 4], dtype=np.uint8)).reshape(n_blocks, 16) & np.uint8(0x0F)
    db = (d * (np.float32(0.5) + sc.astype(np.float32)) * np.float32(0.25))[:, :, None, None]

    signs = _unpack_sign_bits(blocks["signs"]).reshape(n_blocks, 16, 2, 8)
    qh = ((blocks["qh"][:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & np.uint8(3)).reshape(n_blocks, 32)
    idx = blocks["qs"].astype(np.uint16) | (qh.astype(np.uint16) << np.uint16(8))
    grid = get_iq_grid("iq2_s")[idx].reshape(n_blocks, 16, 2, 8)
    return (db * grid * signs).reshape(n_blocks, 256)


def _decode_iq3_xxs(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("qs", "u1", (64,)),
        ("scales", f"{endian}u4", (8,)),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    sc = blocks["scales"].astype(np.uint32)
    db = (d * (np.float32(0.5) + (sc >> np.uint32(28)).astype(np.float32)) * np.float32(0.5))[:, :, None, None]

    sign_idx = (sc[:, :, None] >> np.array([0, 7, 14, 21], dtype=np.uint32)) & np.uint32(0x7F)
    signs = _unpack_sign_bits(KSIGNS_IQ2XS[sign_idx])
    grid = get_iq_grid("iq3_xxs")[blocks["qs"]].reshape(n_blocks, 8, 4, 8)
    return (db * grid * signs).reshape(n_blocks, 256)


def _decode_iq3_s(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("qs", "u1", (64,)),
        ("qh", "u1", (8,)),
        ("signs", "u1", (32,)),
        ("scales", "u1", (4,)),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    sc = (blocks["scales"][:, :, None] >> np.array([0, 4], dtype=np.uint8)).reshape(n_blocks, 8) & np.uint8(0x0F)
    db = (d * (np.float32(1.0) + np.float32(2.0) * sc.astype(np.float32)))[:, :, None, None]

    signs = _unpack_sign_bits(blocks["signs"]).reshape(n_blocks, 8, 4, 8)
    qh = ((blocks["qh"][:, :, None] >> np.arange(8, dtype=np.uint8)) & np.uint8(1)).reshape(n_blocks, 64)
    idx = blocks["qs"].astype(np.uint16) | (qh.astype(np.uint16) << np.uint16(8))
    grid = get_iq_grid("iq3_s")[idx].reshape(n_blocks, 8, 4, 8)
    return (db * grid * signs).reshape(n_blocks, 256)


def _decode_iq1_s(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([("d", f"{endian}f2"), ("qs", "u1", (32,)), ("qh", f"{endian}u2", (8,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    qh = blocks["qh"].astype(np.uint16)
    dl = (d * (np.float32(2.0) * ((qh >> np.uint16(12)) & np.uint16(7)).astype(np.float32) + np.float32(1.0)))[:, :, None, None]
    delta = np.where((qh & np.uint16(0x8000)) == 0, np.float32(0.125), np.float32(-0.125))[:, :, None, None]

    qh_hi = ((qh[:, :, None] >> np.array([0, 3, 6, 9], dtype=np.uint16)) & np.uint16(7)).reshape(n_blocks, 32)
    idx = blocks["qs"].astype(np.uint16) | (qh_hi << np.uint16(8))
    grid = get_iq_grid("iq1_s")[idx].reshape(n_blocks, 8, 4, 8)
    return (dl * (grid + delta)).reshape(n_blocks, 256)


def _decode_iq1_m(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([("qs", "u1", (32,)), ("qh", "u1", (16,)), ("scales", f"{endian}u2", (4,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    scales = blocks["scales"].astype(np.uint16)

    # FP16 super-scale d is split across the top nibbles of the 4 uint16 scale words.
    d_nib = (scales & np.uint16(0xF000)) >> np.array([12, 8, 4, 0], dtype=np.uint16)
    d_u16 = d_nib[:, 0] | d_nib[:, 1] | d_nib[:, 2] | d_nib[:, 3]
    d = d_u16.view(np.float16).astype(np.float32)[:, None]

    sub_sc = ((scales[:, :, None] >> np.array([0, 3, 6, 9], dtype=np.uint16)) & np.uint16(7)).reshape(n_blocks, 16)
    dl = (d * (np.float32(2.0) * sub_sc.astype(np.float32) + np.float32(1.0))).reshape(n_blocks, 8, 2, 1, 1)

    qh_nib = (blocks["qh"][:, :, None] >> np.array([0, 4], dtype=np.uint8)).reshape(n_blocks, 32)
    idx = blocks["qs"].astype(np.uint16) | ((qh_nib & np.uint8(7)).astype(np.uint16) << np.uint16(8))
    delta = np.where((qh_nib & np.uint8(8)) == 0, np.float32(0.125), np.float32(-0.125)).reshape(n_blocks, 8, 2, 2, 1)
    grid = get_iq_grid("iq1_s")[idx].reshape(n_blocks, 8, 2, 2, 8)
    return (dl * (grid + delta)).reshape(n_blocks, 256)


def _decode_iq4_xs(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([
        ("d", f"{endian}f2"),
        ("scales_h", f"{endian}u2"),
        ("scales_l", "u1", (4,)),
        ("qs", "u1", (128,)),
    ])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    sc_l = (blocks["scales_l"][:, :, None] >> np.array([0, 4], dtype=np.uint8)).reshape(n_blocks, 8) & np.uint8(0x0F)
    sc_h = ((blocks["scales_h"].astype(np.uint16)[:, None] >> np.arange(0, 16, 2, dtype=np.uint16)) & np.uint16(3)).astype(np.uint8)
    sc = ((sc_l | (sc_h << np.uint8(4))).astype(np.int8) - np.int8(32)).astype(np.float32)
    dl = (d * sc)[:, :, None]

    qs = blocks["qs"].reshape(n_blocks, 8, 16)
    nib = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=2)
    return (dl * KVALUES_IQ4NL[nib]).reshape(n_blocks, 256)


def _decode_tq1_0(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([("qs", "u1", (48,)), ("qh", "u1", (4,)), ("d", f"{endian}f2")])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    p5 = np.array([1, 3, 9, 27, 81], dtype=np.uint8).reshape(1, 5, 1)
    p4 = np.array([1, 3, 9, 27], dtype=np.uint8).reshape(1, 4, 1)
    qs0 = (blocks["qs"][:, None, :32] * p5).reshape(n_blocks, 160)
    qs1 = (blocks["qs"][:, None, 32:] * p5).reshape(n_blocks, 80)
    qh = (blocks["qh"][:, None, :] * p4).reshape(n_blocks, 16)
    comb = np.concatenate([qs0, qs1, qh], axis=1)
    trits = (((comb.astype(np.uint16) * np.uint16(3)) >> np.uint16(8)).astype(np.int8) - np.int8(1)).astype(np.float32)
    return d * trits


def _decode_tq2_0(raw: bytes | memoryview, n_blocks: int, endian: str) -> np.ndarray:
    dt = np.dtype([("qs", "u1", (64,)), ("d", f"{endian}f2")])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    d = blocks["d"].astype(np.float32)[:, None]
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    qs = ((blocks["qs"].reshape(n_blocks, 2, 1, 32) >> shifts) & np.uint8(3)).reshape(n_blocks, 256)
    return d * (qs.astype(np.int8) - np.int8(1)).astype(np.float32)


def _decode_mxfp4(raw: bytes | memoryview, n_blocks: int, _endian: str) -> np.ndarray:
    dt = np.dtype([("e", "u1"), ("qs", "u1", (16,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    e = blocks["e"].astype(np.uint32)
    bits = np.where(e < 2, np.uint32(0x00200000) << e, (e - np.uint32(1)) << np.uint32(23))
    d = bits.view(np.float32)[:, None]
    qs = blocks["qs"]
    nib = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=1)
    return d * KVALUES_FP4_E2M1[nib]


def _decode_nvfp4(raw: bytes | memoryview, n_blocks: int, _endian: str) -> np.ndarray:
    dt = np.dtype([("d", "u1", (4,)), ("qs", "u1", (32,))])
    blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
    x = blocks["d"]
    exp = ((x >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
    man = (x & np.uint8(0x07)).astype(np.float32)
    sc_raw = np.where(exp == 0, man * (2.0 ** -9), (1.0 + man / 8.0) * np.power(2.0, exp - 7))
    d = np.where((x == 0) | (x == 0x7F), 0.0, sc_raw * 0.5).astype(np.float32)[:, :, None]
    qs = blocks["qs"].reshape(n_blocks, 4, 8)
    nib = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=2)
    return (d * KVALUES_FP4_E2M1[nib]).reshape(n_blocks, 64)


_BLOCK_DECODERS = {
    GGML_TYPE_Q2_K: _decode_q2_k,
    GGML_TYPE_Q3_K: _decode_q3_k,
    GGML_TYPE_Q4_K: _decode_q4_k,
    GGML_TYPE_Q5_K: _decode_q5_k,
    GGML_TYPE_Q6_K: _decode_q6_k,
    GGML_TYPE_IQ2_XXS: _decode_iq2_xxs,
    GGML_TYPE_IQ2_XS: _decode_iq2_xs,
    GGML_TYPE_IQ2_S: _decode_iq2_s,
    GGML_TYPE_IQ3_XXS: _decode_iq3_xxs,
    GGML_TYPE_IQ3_S: _decode_iq3_s,
    GGML_TYPE_IQ1_S: _decode_iq1_s,
    GGML_TYPE_IQ1_M: _decode_iq1_m,
    GGML_TYPE_IQ4_XS: _decode_iq4_xs,
    GGML_TYPE_TQ1_0: _decode_tq1_0,
    GGML_TYPE_TQ2_0: _decode_tq2_0,
    GGML_TYPE_MXFP4: _decode_mxfp4,
    GGML_TYPE_NVFP4: _decode_nvfp4,
}


def decode_gguf_tensor(
    raw: bytes | memoryview,
    shape: tuple[int, ...],
    ggml_type: int,
    name: str = "",
    endian: str = "<",
) -> np.ndarray:
    """Decode raw GGUF tensor bytes into a native C-contiguous float32 array."""
    spec = _GGML_TYPE_SPECS.get(ggml_type)
    if spec is None:
        raise NotImplementedError(
            f"unsupported GGUF tensor type {ggml_type} for {name!r} "
            f"(supported: {_SUPPORTED_TYPES_STR})"
        )
    label, block_elems, _ = spec
    n = math.prod(shape)
    if n % block_elems != 0:
        raise ValueError(f"{label} tensor {name!r} has {n} elements, not divisible by {block_elems}")

    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=f"{endian}f4", count=n).astype(np.float32, copy=True).reshape(shape)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=f"{endian}f2", count=n).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_BF16:
        u32 = np.frombuffer(raw, dtype=f"{endian}u2", count=n).astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_F64:
        return np.frombuffer(raw, dtype=f"{endian}f8", count=n).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_I8:
        return np.frombuffer(raw, dtype="i1", count=n).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_I16:
        return np.frombuffer(raw, dtype=f"{endian}i2", count=n).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_I32:
        return np.frombuffer(raw, dtype=f"{endian}i4", count=n).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_I64:
        return np.frombuffer(raw, dtype=f"{endian}i8", count=n).astype(np.float32).reshape(shape)
    if ggml_type == GGML_TYPE_F8_E4M3:
        x = np.frombuffer(raw, dtype=np.uint8, count=n)
        sign = np.where((x & np.uint8(0x80)) != 0, np.float32(-1.0), np.float32(1.0))
        exp = ((x >> np.uint8(3)) & np.uint8(0x0F)).astype(np.int32)
        man = (x & np.uint8(0x07)).astype(np.float32)
        mag = np.where(
            exp == 0,
            man * np.float32(2.0 ** -9),
            (np.float32(1.0) + man * np.float32(0.125)) * np.power(np.float32(2.0), (exp - 7).astype(np.float32)),
        )
        out = np.where((x & np.uint8(0x7F)) == np.uint8(0x7F), np.float32(np.nan), sign * mag)
        return np.ascontiguousarray(out, dtype=np.float32).reshape(shape)

    n_blocks = n // block_elems
    decoder = _BLOCK_DECODERS.get(ggml_type)
    if decoder is not None:
        vals = decoder(raw, n_blocks, endian)
    elif ggml_type == GGML_TYPE_Q4_0:
        dt = np.dtype([("d", f"{endian}f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        qs = blocks["qs"]
        vals = np.concatenate([(qs & 0x0F).astype(np.int8) - 8, (qs >> 4).astype(np.int8) - 8], axis=1).astype(np.float32) * d
    elif ggml_type == GGML_TYPE_Q4_1:
        dt = np.dtype([("d", f"{endian}f2"), ("m", f"{endian}f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        m = blocks["m"].astype(np.float32)[:, None]
        qs = blocks["qs"]
        vals = np.concatenate([(qs & 0x0F).astype(np.float32), (qs >> 4).astype(np.float32)], axis=1) * d + m
    elif ggml_type == GGML_TYPE_Q5_0:
        dt = np.dtype([("d", f"{endian}f2"), ("qh", f"{endian}u4"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        qh = blocks["qh"].astype(np.uint32)[:, None]
        qs = blocks["qs"]
        shifts = np.arange(16, dtype=np.uint32)
        xh_0 = ((qh >> shifts) & np.uint32(1)) << np.uint32(4)
        xh_1 = ((qh >> (shifts + np.uint32(16))) & np.uint32(1)) << np.uint32(4)
        lo = ((qs & 0x0F).astype(np.int32) | xh_0.astype(np.int32)) - 16
        hi = ((qs >> 4).astype(np.int32) | xh_1.astype(np.int32)) - 16
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
    elif ggml_type == GGML_TYPE_Q5_1:
        dt = np.dtype([("d", f"{endian}f2"), ("m", f"{endian}f2"), ("qh", f"{endian}u4"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        m = blocks["m"].astype(np.float32)[:, None]
        qh = blocks["qh"].astype(np.uint32)[:, None]
        qs = blocks["qs"]
        shifts = np.arange(16, dtype=np.uint32)
        xh_0 = ((qh >> shifts) & np.uint32(1)) << np.uint32(4)
        xh_1 = ((qh >> (shifts + np.uint32(16))) & np.uint32(1)) << np.uint32(4)
        lo = (qs & 0x0F).astype(np.int32) | xh_0.astype(np.int32)
        hi = (qs >> 4).astype(np.int32) | xh_1.astype(np.int32)
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d + m
    elif ggml_type == GGML_TYPE_Q8_0:
        dt = np.dtype([("d", f"{endian}f2"), ("qs", "i1", (32,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        vals = blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]
    elif ggml_type == GGML_TYPE_Q8_1:
        dt = np.dtype([("d", f"{endian}f2"), ("s", f"{endian}f2"), ("qs", "i1", (32,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        vals = blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]
    elif ggml_type == GGML_TYPE_Q8_K:
        dt = np.dtype([("d", f"{endian}f4"), ("qs", "i1", (256,)), ("bsums", f"{endian}i2", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        vals = blocks["qs"].astype(np.float32) * blocks["d"].astype(np.float32)[:, None]
    elif ggml_type == GGML_TYPE_IQ4_NL:
        dt = np.dtype([("d", f"{endian}f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        qs = blocks["qs"]
        nib = np.concatenate([qs & np.uint8(0x0F), qs >> np.uint8(4)], axis=1)
        vals = KVALUES_IQ4NL[nib] * d
    elif ggml_type == GGML_TYPE_Q1_0:
        dt = np.dtype([("d", f"{endian}f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        bits = np.unpackbits(blocks["qs"], axis=1, bitorder="little")
        vals = np.where(bits != 0, d, -d)
    elif ggml_type == GGML_TYPE_Q2_0:
        dt = np.dtype([("d", f"{endian}f2"), ("qs", "u1", (16,))])
        blocks = np.frombuffer(raw, dtype=dt, count=n_blocks)
        d = blocks["d"].astype(np.float32)[:, None]
        shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
        qs = ((blocks["qs"][:, :, None] >> shifts) & np.uint8(3)).reshape(n_blocks, 64)
        vals = (qs.astype(np.int8) - np.int8(1)).astype(np.float32) * d
    else:
        raise NotImplementedError(f"unsupported GGUF tensor type {ggml_type} for {name!r}")

    return np.ascontiguousarray(vals.reshape(shape), dtype=np.float32)


def encode_q8_0(arr: np.ndarray, endian: str = "<") -> bytes:
    """Quantize a float array into GGUF Q8_0 blocks (FP16 scale + 32 int8 values)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % _Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    grouped = flat.reshape(-1, _Q8_0_BLOCK_ELEMS)
    amax = np.max(np.abs(grouped), axis=1)
    scales = np.where(amax > 0.0, amax / 127.0, 0.0).astype(f"{endian}f2")
    scales_f32 = scales.astype(np.float32)
    inv_scales = np.zeros_like(scales_f32)
    nz = scales_f32 != 0.0
    inv_scales[nz] = 1.0 / scales_f32[nz]
    qs = np.clip(np.rint(grouped * inv_scales[:, None]), -127, 127).astype(np.int8)
    dt = np.dtype([("d", f"{endian}f2"), ("qs", "i1", (_Q8_0_BLOCK_ELEMS,))])
    blocks = np.empty(grouped.shape[0], dtype=dt)
    blocks["d"] = scales
    blocks["qs"] = qs
    return blocks.tobytes()


class GGUFReader:
    """Zero-dependency binary reader for GGUF v2 (LE) and GGUF v3 (LE/BE) files."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.version: int = 0
        self.endian: str = "<"
        self.metadata: dict[str, object] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self._fp: BinaryIO | None = None
        with self.path.open("rb") as f:
            self._parse_header(f)

    def _parse_header(self, f: BinaryIO) -> None:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"invalid GGUF magic {magic!r} in {self.path}")

        raw_ver = _read_exact(f, 4)
        ver_le = struct.unpack("<I", raw_ver)[0]
        if ver_le in (2, 3):
            self.version = ver_le
            self.endian = "<"
        elif struct.unpack(">I", raw_ver)[0] == 3:
            self.version = 3
            self.endian = ">"
        else:
            raise ValueError(f"unsupported GGUF version {ver_le} in {self.path} (expected 2 or 3)")

        end = self.endian
        tensor_count = _read_u64(f, end)
        kv_count = _read_u64(f, end)

        for _ in range(kv_count):
            key = _read_string(f, end)
            vtype = _read_u32(f, end)
            self.metadata[key] = _read_value(f, vtype, end)

        align_val = self.metadata.get("general.alignment")
        if isinstance(align_val, int) and align_val > 0:
            self.alignment = align_val

        for _ in range(tensor_count):
            name = _read_string(f, end)
            n_dims = _read_u32(f, end)
            gguf_dims = struct.unpack(f"{end}{n_dims}Q", _read_exact(f, 8 * n_dims))
            ggml_type = _read_u32(f, end)
            offset = _read_u64(f, end)
            # GGUF stores innermost dimension first; reversing restores row-major layout.
            shape = tuple(int(d) for d in reversed(gguf_dims))
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                shape=shape,
                ggml_type=ggml_type,
                offset=offset,
            )

        self.data_offset = _align_up(f.tell(), self.alignment)

    def __enter__(self) -> GGUFReader:
        self._fp = self.path.open("rb")
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def read_tensor(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        byte_len = info.nbytes
        pos = self.data_offset + info.offset
        if self._fp is not None:
            self._fp.seek(pos)
            raw = _read_exact(self._fp, byte_len)
        else:
            with self.path.open("rb") as f:
                f.seek(pos)
                raw = _read_exact(f, byte_len)
        return decode_gguf_tensor(raw, info.shape, info.ggml_type, name=info.name, endian=self.endian)


@dataclass(slots=True)
class GGUFValue:
    """Explicit GGUF metadata type wrapper for write_minimal_gguf."""

    vtype: int
    value: object


def _pack_string(s: str, endian: str = "<") -> bytes:
    raw = s.encode("utf-8")
    return struct.pack(endian + "Q", len(raw)) + raw


def _infer_int_type(val: int) -> int:
    if val >= 0:
        return GGUF_TYPE_UINT32 if val <= 0xFFFFFFFF else GGUF_TYPE_UINT64
    return GGUF_TYPE_INT32 if -0x80000000 <= val <= 0x7FFFFFFF else GGUF_TYPE_INT64


def _infer_meta_type(val: object) -> tuple[int, object]:
    if isinstance(val, GGUFValue):
        if val.vtype not in _ALL_META_TYPES:
            raise ValueError(f"unknown GGUF metadata type: {val.vtype}")
        return val.vtype, val.value
    if isinstance(val, bool):
        return GGUF_TYPE_BOOL, val
    if isinstance(val, int):
        return _infer_int_type(val), val
    if isinstance(val, float):
        return GGUF_TYPE_FLOAT32, val
    if isinstance(val, str):
        return GGUF_TYPE_STRING, val
    if isinstance(val, (list, tuple)):
        return GGUF_TYPE_ARRAY, list(val)
    raise TypeError(f"unsupported GGUF metadata value: {val!r}")


def _infer_array_elem_type(items: list[object]) -> int:
    if not items:
        return GGUF_TYPE_UINT32
    first = items[0]
    if isinstance(first, GGUFValue):
        return first.vtype
    if isinstance(first, str):
        return GGUF_TYPE_STRING
    if isinstance(first, bool):
        return GGUF_TYPE_BOOL
    if isinstance(first, (list, tuple)):
        return GGUF_TYPE_ARRAY
    if any(isinstance(x, float) for x in items):
        return GGUF_TYPE_FLOAT32
    if all(isinstance(x, int) and not isinstance(x, bool) for x in items):
        lo = min(items)  # type: ignore[type-var]
        hi = max(items)  # type: ignore[type-var]
        if lo >= 0:
            return GGUF_TYPE_UINT32 if hi <= 0xFFFFFFFF else GGUF_TYPE_UINT64
        return GGUF_TYPE_INT32 if lo >= -0x80000000 and hi <= 0x7FFFFFFF else GGUF_TYPE_INT64
    raise TypeError(f"cannot infer GGUF array element type for {items!r}")


def _write_meta_value(buf: io.BytesIO, vtype: int, val: object, endian: str = "<") -> None:
    if isinstance(val, GGUFValue):
        val = val.value
    if vtype in _SCALAR_FMTS:
        buf.write(struct.pack(endian + _SCALAR_FMTS[vtype], val))
        return
    if vtype == GGUF_TYPE_BOOL:
        buf.write(struct.pack("<B", 1 if val else 0))
        return
    if vtype == GGUF_TYPE_STRING:
        buf.write(_pack_string(str(val), endian))
        return
    if vtype == GGUF_TYPE_ARRAY:
        items = list(val)  # type: ignore[arg-type]
        elem_type = _infer_array_elem_type(items)
        buf.write(struct.pack(endian + "IQ", elem_type, len(items)))
        for item in items:
            _write_meta_value(buf, elem_type, item, endian)
        return
    raise ValueError(f"unsupported GGUF metadata type {vtype}")


def write_minimal_gguf(
    path: str | Path,
    tensors: dict[str, tuple[np.ndarray, int] | tuple[bytes | bytearray, tuple[int, ...], int] | np.ndarray],
    metadata: dict[str, object] | None = None,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
    version: int = 3,
    endian: str = "<",
) -> Path:
    """Write a valid GGUF v2/v3 file from numpy arrays or pre-encoded GGML block bytes."""
    if version not in (2, 3):
        raise ValueError(f"GGUF version must be 2 or 3, got {version}")
    if endian not in ("<", ">"):
        raise ValueError(f"endian must be '<' or '>', got {endian!r}")
    if endian == ">" and version != 3:
        raise ValueError("big-endian encoding requires GGUF version 3")
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")

    meta: dict[str, object] = dict(metadata or {})
    if "general.alignment" in meta:
        raw_align = meta["general.alignment"]
        align_int = raw_align.value if isinstance(raw_align, GGUFValue) else raw_align
        if not isinstance(align_int, int) or align_int <= 0:
            raise ValueError(f"invalid general.alignment metadata: {align_int!r}")
        alignment = align_int
    elif alignment != GGUF_DEFAULT_ALIGNMENT:
        meta["general.alignment"] = GGUFValue(GGUF_TYPE_UINT32, alignment)

    encoded_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for name, spec in tensors.items():
        if isinstance(spec, tuple) and len(spec) == 3 and isinstance(spec[0], (bytes, bytearray)):
            raw_bytes, shape_raw, ggml_type = spec
            shape = tuple(int(d) for d in shape_raw)
            if not shape:
                raise ValueError(f"GGUF tensor {name!r} must have at least 1 dimension")
            encoded_tensors.append((name, shape, int(ggml_type), bytes(raw_bytes)))
            continue

        if isinstance(spec, tuple):
            arr, ggml_type = spec  # type: ignore[misc]
        else:
            arr = spec
            ggml_type = GGML_TYPE_F16 if arr.dtype == np.float16 else GGML_TYPE_F32

        arr = np.ascontiguousarray(arr)
        if arr.ndim == 0:
            raise ValueError(f"GGUF tensor {name!r} must have at least 1 dimension")

        if ggml_type == GGML_TYPE_F32:
            raw = np.ascontiguousarray(arr, dtype=f"{endian}f4").tobytes()
        elif ggml_type == GGML_TYPE_F16:
            raw = np.ascontiguousarray(arr, dtype=f"{endian}f2").tobytes()
        elif ggml_type == GGML_TYPE_BF16:
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
            raw = ((u32 + rounding) >> np.uint32(16)).astype(f"{endian}u2").tobytes()
        elif ggml_type == GGML_TYPE_Q8_0:
            if arr.shape[-1] % _Q8_0_BLOCK_ELEMS != 0:
                raise ValueError(
                    f"Q8_0 tensor {name!r} innermost dim {arr.shape[-1]} must be divisible by 32"
                )
            raw = encode_q8_0(arr, endian=endian)
        else:
            raise ValueError(
                f"array encoding for GGML type {ggml_type} not built in for {name!r}; "
                "pass pre-encoded (bytes, shape, ggml_type)"
            )

        encoded_tensors.append((name, tuple(int(d) for d in arr.shape), ggml_type, raw))

    header = io.BytesIO()
    header.write(GGUF_MAGIC)
    header.write(struct.pack(endian + "IQQ", version, len(encoded_tensors), len(meta)))

    for key, raw_val in meta.items():
        vtype, val = _infer_meta_type(raw_val)
        header.write(_pack_string(key, endian))
        header.write(struct.pack(endian + "I", vtype))
        _write_meta_value(header, vtype, val, endian)

    rel_offset = 0
    offsets: list[int] = []
    for name, shape, ggml_type, raw in encoded_tensors:
        offsets.append(rel_offset)
        gguf_dims = tuple(reversed(shape))
        header.write(_pack_string(name, endian))
        header.write(struct.pack(endian + "I", len(gguf_dims)))
        header.write(struct.pack(f"{endian}{len(gguf_dims)}Q", *gguf_dims))
        header.write(struct.pack(endian + "IQ", ggml_type, rel_offset))
        rel_offset = _align_up(rel_offset + len(raw), alignment)

    header_bytes = header.getvalue()
    data_start = _align_up(len(header_bytes), alignment)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header_bytes)
        if data_start > len(header_bytes):
            f.write(b"\x00" * (data_start - len(header_bytes)))
        for (_, _, _, raw), off in zip(encoded_tensors, offsets):
            cur = f.tell() - data_start
            if off > cur:
                f.write(b"\x00" * (off - cur))
            f.write(raw)

    return out_path


_MTP_TENSOR_KEYWORDS: tuple[str, ...] = (
    "mtp",
    "drafter",
    "dspark",
    "nextn",
)

_MULTIMODAL_TENSOR_KEYWORDS: tuple[str, ...] = (
    "vision",
    "visual",
    "mmproj",
    "mm_projector",
    "multi_modal",
    "audio",
    "v_proj_mm",
)


def _is_mtp_tensor(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _MTP_TENSOR_KEYWORDS)


def _is_preserved_head(name: str, role: str) -> bool:
    if role == "head":
        return True
    low = name.lower()
    if any(k in low for k in _MULTIMODAL_TENSOR_KEYWORDS):
        return True
    if any(k in low for k in _MTP_TENSOR_KEYWORDS):
        return True
    return (
        "token_embd" in low
        or "position_embd" in low
        or low in ("output.weight", "output")
        or "_conv" in low
        or "_clip" in low
        or "_bias" in low
        or "gate_inp" in low
        or "router" in low
        or "sink_proj" in low
    )


def _is_3d_moe_experts(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 3:
        return False
    low = name.lower()
    return ("exps" in low or "experts" in low) and min(shape[1], shape[2]) >= 64


def _quantize_3d_expert_stack(
    tensor: torch.Tensor,
    bits: int,
    trellis_depth: int,
    mode: str,
    beam_width: int,
    seed: int,
    chunk_experts: int = 32,
) -> QuantizedMatrix:
    """Quantize a 3D [n_exp, out_f, in_f] MoE expert stack in bounded-memory chunks."""
    n_exp, out_f, in_f = tensor.shape
    from .quantize import TILE_LEN, choose_subspace_dim

    b = choose_subspace_dim(in_f)
    tile_rows = TILE_LEN // b
    if out_f % tile_rows != 0 or n_exp <= chunk_experts:
        return quantize_matrix(
            tensor.reshape(n_exp * out_f, in_f),
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            beam_width=beam_width,
            seed=seed,
            role="routed_expert",
        )

    packed_parts: list[torch.Tensor] = []
    scale_parts: list[torch.Tensor] = []
    first_qm: QuantizedMatrix | None = None
    for e0 in range(0, n_exp, chunk_experts):
        e1 = min(n_exp, e0 + chunk_experts)
        sub = tensor[e0:e1].reshape((e1 - e0) * out_f, in_f)
        qm_c = quantize_matrix(
            sub,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            beam_width=beam_width,
            seed=seed,
            role="routed_expert",
        )
        if first_qm is None:
            first_qm = qm_c
        packed_parts.append(qm_c.packed)
        scale_parts.append(qm_c.tile_scales)

    assert first_qm is not None
    return QuantizedMatrix(
        out_features=n_exp * out_f,
        in_features=in_f,
        padded_in=first_qm.padded_in,
        bits=first_qm.bits,
        trellis_depth=first_qm.trellis_depth,
        a0=first_qm.a0,
        a1=first_qm.a1,
        i8_scale=first_qm.i8_scale,
        packed=torch.cat(packed_parts, dim=0),
        tile_scales=torch.cat(scale_parts, dim=0),
        lut_f32=first_qm.lut_f32,
        lut_i8=first_qm.lut_i8,
        lut_e2m5=first_qm.lut_e2m5,
        signs_in=first_qm.signs_in,
        role="routed_expert",
        subspace_dim=first_qm.subspace_dim,
    )


def quantize_gguf_to_loom(
    gguf_path: str | Path,
    out_safetensors: str | Path,
    policy: RoleQuantPolicy | None = None,
    mode: str = "mse",
    seed: int = 0,
    drop_mtp: bool = False,
    mmproj_gguf: str | Path | None = None,
) -> QuantReport:
    """Convert a GGUF v2/v3 file into a loom CPTC-TQIR Safetensors checkpoint.

    Vision, audio, multimodal projector, and MTP/drafter tensors are preserved in
    BF16/FP16 by default unless drop_mtp=True. An optional companion mmproj GGUF
    file can also be bundled into extra_tensors.
    """
    pol = policy or RoleQuantPolicy()
    qms: dict[str, QuantizedMatrix] = {}
    extra: dict[str, torch.Tensor] = {}
    moe_3d_shapes: dict[str, list[int]] = {}
    orig_bytes = 0
    quant_bytes = 0
    by_role: dict[str, int] = {}
    layers_quantized = 0
    dropped_mtp = 0

    with GGUFReader(gguf_path) as reader:
        for idx, name in enumerate(reader.tensors):
            if drop_mtp and _is_mtp_tensor(name):
                dropped_mtp += 1
                continue

            arr = reader.read_tensor(name)
            tensor = torch.from_numpy(arr)

            if _is_3d_moe_experts(name, arr.shape):
                layer_name = name[:-7] if name.endswith(".weight") else name
                orig_bytes += arr.size * 2
                by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
                layers_quantized += 1
                qm = _quantize_3d_expert_stack(
                    tensor,
                    bits=pol.routed_expert_bits,
                    trellis_depth=pol.trellis_depth,
                    mode=mode,
                    beam_width=pol.beam_width,
                    seed=seed + idx,
                )
                qms[layer_name] = qm
                moe_3d_shapes[layer_name] = list(arr.shape)
                quant_bytes += qm.compressed_bytes
                del arr, tensor
                continue

            if arr.ndim != 2 or min(arr.shape) < 64:
                extra[name] = tensor
                continue

            role = classify_module_role(name)
            if _is_preserved_head(name, role):
                if tensor.is_floating_point() and tensor.numel() >= 1_000_000:
                    extra[name] = tensor.to(torch.bfloat16)
                else:
                    extra[name] = tensor
                continue

            layer_name = name[:-7] if name.endswith(".weight") else name
            orig_bytes += arr.size * 2  # FP16 baseline matching loom.hf.QuantReport
            by_role[role] = by_role.get(role, 0) + 1
            layers_quantized += 1

            if role == "shared_expert" and pol.shared_expert_bits >= 8:
                amax = tensor.abs().amax(dim=1).clamp(min=1e-8)
                scales = amax / 127.0
                qw = torch.clamp(torch.round(tensor / scales.unsqueeze(1)), -127, 127).to(torch.int8)
                extra[f"{layer_name}.int8_qweight"] = qw
                extra[f"{layer_name}.int8_scales"] = scales
                quant_bytes += qw.numel() + scales.numel() * 4
                continue

            if role == "routed_expert":
                bits = pol.routed_expert_bits
            elif role == "shared_expert":
                bits = pol.shared_expert_bits
            else:
                bits = pol.dense_bits

            qm = quantize_matrix(
                tensor,
                bits=bits,
                trellis_depth=pol.trellis_depth,
                mode=mode,
                beam_width=pol.beam_width,
                seed=seed + idx,
                role=role,
            )
            qms[layer_name] = qm
            quant_bytes += qm.compressed_bytes

        model_meta: dict[str, object] = {
            "source_format": "gguf",
            "gguf_version": reader.version,
        }
        if moe_3d_shapes:
            model_meta["moe_3d_shapes"] = moe_3d_shapes
        if dropped_mtp > 0:
            model_meta["dropped_mtp_tensors"] = dropped_mtp
        for k, v in reader.metadata.items():
            if k.startswith("general.") and isinstance(v, (str, int, float, bool)):
                model_meta[k] = v

    if mmproj_gguf is not None:
        mm_count = 0
        with GGUFReader(mmproj_gguf) as mm_reader:
            for name in mm_reader.tensors:
                arr = mm_reader.read_tensor(name)
                tensor = torch.from_numpy(arr)
                key = name if name.startswith(("mmproj.", "v.", "a.", "vision.", "visual.", "audio.")) else f"mmproj.{name}"
                if tensor.is_floating_point() and tensor.numel() >= 1_000_000:
                    extra[key] = tensor.to(torch.bfloat16)
                else:
                    extra[key] = tensor
                mm_count += 1
        model_meta["mmproj_source"] = Path(mmproj_gguf).name
        model_meta["mmproj_tensors"] = mm_count

    out_path = Path(out_safetensors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_path, qms, extra_tensors=extra, model_meta=model_meta)

    return QuantReport(
        layers_quantized=layers_quantized,
        original_bytes=orig_bytes,
        quantized_bytes=quant_bytes,
        by_role=by_role,
    )
