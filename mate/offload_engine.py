"""3-Tier Strictly-Lossless GPU Doorbell MoE Offload Engine for MATE.

Implements:
  1. 4 KiB-aligned contiguous ``experts.mate`` container (single pread / io_uring
     read per NVMe cache miss packing [gate | up | down] CPTC trellis weights + scales).
  2. Strictly-exclusive 3-tier lossless hierarchy:
       Tier 1: VRAM Hot Pool (with arrival-slack + loop_count non-uniform slot sizing
               and Rimuru prompt-buffer lending)
       Tier 2: Strictly-Exclusive Pinned Host-RAM Victim Cache (MOE_DROP_MMAP invariant)
       Tier 3: 4 KiB-aligned NVMe ``experts.mate`` backing store
  3. FreeToken ``q*`` adaptive cold-miss partitioning between PCIe DMA->GPU and
     CPU Mojo HRQ co-execution with single-CUDA-Graph KICK/WAIT GPU doorbell and
     deterministic ascending logical expert_id PSR merge (0.000e+00 diff vs resident).
  4. Dual-Horizon Lossless Oracle Prefetch:
       Horizon 1: Specter speculative draft lookahead
       Horizon 2: Compact online-trained Learned Residual Lookahead Predictor (~5.1 MB)
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import ctypes
import heapq
import math
import mmap
import os
from pathlib import Path
import platform
import struct
import threading
import time
from typing import Any, Iterator
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _bridge
from .cuda_ext._ops_doorbell import (
    DOORBELL_OFF_DONE_SEQ,
    DOORBELL_OFF_KICK_SEQ,
    alloc_doorbell_mailbox,
    build_graph_slot_ids,
    complete_mailbox_seq,
    doorbell_kick,
    doorbell_wait,
    psr_merge_partials,
    read_mailbox_misses,
)
from .cuda_ext._ops_offload import (
    OFFLOAD_TIER_NONE,
    OFFLOAD_TIER_NVME,
    OFFLOAD_TIER_RAM,
    OFFLOAD_TIER_VRAM,
    MateAsyncOffloadManager,
    create_async_offload_manager,
    has_offload_async_ops,
)
from .linear import TrellisLinear
from .moe import (
    FreeTokenCoExecutor,
    QuantizedExpertFFN,
    RimuruPagePool,
    compute_freetoken_q_star,
)
from .quantize import QuantizedMatrix

EXPERTS_MATE_MAGIC: bytes = b"MATEEXP1"
EXPERTS_MATE_VERSION: int = 1
EXPERTS_MATE_ALIGNMENT: int = 4096

# File header: magic(8s), version(I), alignment(I), num_layers(I), num_experts_per_layer(I),
# num_entries(I), flags(I), index_offset(Q), index_bytes(Q), data_offset(Q) = 56 bytes.
_HEADER_STRUCT = struct.Struct("<8sIIIIIIQQQ")
# Index entry: layer_id(I), expert_id(I), file_offset(Q), payload_bytes(Q),
# aligned_bytes(Q), bits(I), checksum_crc32(I) = 40 bytes.
_INDEX_ENTRY_STRUCT = struct.Struct("<IIQQQII")
# Expert blob sub-header: magic(4s), version(I), num_projs(I), reserved(I) = 16 bytes.
_BLOB_HEADER_STRUCT = struct.Struct("<4sIII")
_BLOB_MAGIC: bytes = b"EXP1"
# Per-projection header: out_features(I), in_features(I), padded_in(I), bits(I),
# trellis_depth(I), a0(I), a1(I), subspace_dim(I), compute_mode(I), has_bias(I),
# packed_len(I), scales_len(I), signs_len(I), bias_len(I), i8_scale(d) = 64 bytes.
_PROJ_HEADER_STRUCT = struct.Struct("<IIIIIIIIIIIIIId")

_SLOT_ID_MASK: int = (1 << 29) - 1
_BITS_CODE_SHIFT: int = 29


def align_up_4k(n: int, alignment: int = EXPERTS_MATE_ALIGNMENT) -> int:
    """Round byte length up to a multiple of alignment (default 4096 bytes)."""
    if n < 0:
        raise ValueError(f"size must be non-negative, got {n}")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    return (int(n) + alignment - 1) & ~(alignment - 1)


def encode_mixed_slot_entry(slot: int, bits: int = 2) -> int:
    """Encode physical slot and bitwidth {2,3,4} into a single int32 slot_table word."""
    if slot < 0:
        return -1
    if slot > _SLOT_ID_MASK:
        raise ValueError(f"physical slot {slot} exceeds 29-bit range")
    bits_code = {2: 0, 3: 1, 4: 2}.get(int(bits), 0)
    return int(slot) | (bits_code << _BITS_CODE_SHIFT)


def decode_mixed_slot_entry(entry: int) -> tuple[int, int]:
    """Decode (physical_slot, bits) from a mixed-bit slot_table word; (-1, 0) when cold."""
    val = int(entry)
    if val < 0:
        return -1, 0
    slot = val & _SLOT_ID_MASK
    bits_code = (val >> _BITS_CODE_SHIFT) & 0x3
    bits = {0: 2, 1: 3, 2: 4}.get(bits_code, 2)
    return slot, bits


def _serialize_trellis_proj(mod: TrellisLinear) -> bytes:
    if not isinstance(mod, TrellisLinear):
        raise TypeError(f"experts.mate expects TrellisLinear projections, got {type(mod)}")
    qm = mod.to_quantized_matrix()
    packed_u8 = qm.packed.detach().cpu().to(torch.uint8).contiguous().reshape(-1)
    scales_f32 = qm.tile_scales.detach().cpu().to(torch.float32).contiguous().reshape(-1)
    lut_f32 = qm.lut_f32.detach().cpu().to(torch.float32).contiguous().reshape(64)
    lut_i8 = qm.lut_i8.detach().cpu().to(torch.int8).contiguous().reshape(64)
    lut_e2m5 = qm.lut_e2m5.detach().cpu().to(torch.uint8).contiguous().reshape(64)
    signs_i8 = qm.signs_in.detach().cpu().to(torch.int8).contiguous().reshape(qm.padded_in)

    has_bias = 1 if mod.bias is not None else 0
    bias_bytes = (
        mod.bias.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        if mod.bias is not None
        else b""
    )
    packed_bytes = packed_u8.numpy().tobytes()
    scales_bytes = scales_f32.numpy().tobytes()
    lut_f32_bytes = lut_f32.numpy().tobytes()
    lut_i8_bytes = lut_i8.numpy().tobytes()
    lut_e2m5_bytes = lut_e2m5.numpy().tobytes()
    signs_bytes = signs_i8.numpy().tobytes()

    cm_code = 1 if mod.compute_mode == "int8" else 0
    hdr = _PROJ_HEADER_STRUCT.pack(
        int(qm.out_features),
        int(qm.in_features),
        int(qm.padded_in),
        int(qm.bits),
        int(qm.trellis_depth),
        int(qm.a0),
        int(qm.a1),
        int(qm.subspace_dim),
        cm_code,
        has_bias,
        len(packed_bytes),
        len(scales_bytes),
        len(signs_bytes),
        len(bias_bytes),
        float(qm.i8_scale),
    )
    return b"".join(
        (
            hdr,
            packed_bytes,
            scales_bytes,
            lut_f32_bytes,
            lut_i8_bytes,
            lut_e2m5_bytes,
            signs_bytes,
            bias_bytes,
        )
    )


def _deserialize_trellis_proj(
    buf: memoryview,
    offset: int,
    device: torch.device,
) -> tuple[TrellisLinear, int]:
    (
        out_features,
        in_features,
        padded_in,
        bits,
        trellis_depth,
        a0,
        a1,
        subspace_dim,
        cm_code,
        has_bias,
        packed_len,
        scales_len,
        signs_len,
        bias_len,
        i8_scale,
    ) = _PROJ_HEADER_STRUCT.unpack_from(buf, offset)
    pos = offset + _PROJ_HEADER_STRUCT.size

    packed = torch.frombuffer(bytearray(buf[pos : pos + packed_len]), dtype=torch.uint8).clone()
    pos += packed_len
    tile_scales = torch.frombuffer(
        bytearray(buf[pos : pos + scales_len]), dtype=torch.float32
    ).clone()
    pos += scales_len
    lut_f32 = torch.frombuffer(bytearray(buf[pos : pos + 256]), dtype=torch.float32).clone()
    pos += 256
    lut_i8 = torch.frombuffer(bytearray(buf[pos : pos + 64]), dtype=torch.int8).clone()
    pos += 64
    lut_e2m5 = torch.frombuffer(bytearray(buf[pos : pos + 64]), dtype=torch.uint8).clone()
    pos += 64
    signs_in = torch.frombuffer(bytearray(buf[pos : pos + signs_len]), dtype=torch.int8).clone()
    pos += signs_len

    bias_t: torch.Tensor | None = None
    if has_bias and bias_len > 0:
        bias_t = torch.frombuffer(bytearray(buf[pos : pos + bias_len]), dtype=torch.float32).clone()
        pos += bias_len

    qm = QuantizedMatrix(
        out_features=int(out_features),
        in_features=int(in_features),
        padded_in=int(padded_in),
        bits=int(bits),
        trellis_depth=int(trellis_depth),
        a0=int(a0),
        a1=int(a1),
        i8_scale=float(i8_scale),
        packed=packed,
        tile_scales=tile_scales,
        lut_f32=lut_f32,
        lut_i8=lut_i8,
        lut_e2m5=lut_e2m5,
        signs_in=signs_in,
        role="routed_expert",
        subspace_dim=int(subspace_dim),
    )
    compute_mode = "int8" if cm_code == 1 else "fp32"
    mod = TrellisLinear(qm, bias=bias_t, compute_mode=compute_mode)
    if device.type != "cpu":
        mod = mod.to(device=device)
    return mod, pos


def serialize_expert_blob(expert: QuantizedExpertFFN) -> tuple[bytes, int]:
    """Pack [gate | up | down] CPTC trellis weights + scales into one contiguous byte blob."""
    g_bytes = _serialize_trellis_proj(expert.gate_proj)  # type: ignore[arg-type]
    u_bytes = _serialize_trellis_proj(expert.up_proj)  # type: ignore[arg-type]
    d_bytes = _serialize_trellis_proj(expert.down_proj)  # type: ignore[arg-type]
    hdr = _BLOB_HEADER_STRUCT.pack(_BLOB_MAGIC, EXPERTS_MATE_VERSION, 3, 0)
    bits = int(getattr(expert.gate_proj, "bits", 2))
    return b"".join((hdr, g_bytes, u_bytes, d_bytes)), bits


def deserialize_expert_blob(
    blob: bytes | bytearray | memoryview,
    *,
    device: str | torch.device = "cpu",
) -> QuantizedExpertFFN:
    """Reconstruct a QuantizedExpertFFN from a contiguous [gate | up | down] blob."""
    view = memoryview(blob)
    magic, ver, num_projs, _ = _BLOB_HEADER_STRUCT.unpack_from(view, 0)
    if magic != _BLOB_MAGIC or ver != EXPERTS_MATE_VERSION or num_projs != 3:
        raise ValueError(f"invalid expert blob header: magic={magic!r}, ver={ver}, projs={num_projs}")
    dev = torch.device(device)
    pos = _BLOB_HEADER_STRUCT.size
    gate_proj, pos = _deserialize_trellis_proj(view, pos, dev)
    up_proj, pos = _deserialize_trellis_proj(view, pos, dev)
    down_proj, pos = _deserialize_trellis_proj(view, pos, dev)
    return QuantizedExpertFFN(gate_proj, up_proj, down_proj)


@dataclass(slots=True, frozen=True)
class ExpertBlobDescriptor:
    """Index record for one 4 KiB-aligned [gate | up | down] expert in ``experts.mate``."""

    layer_id: int
    expert_id: int
    file_offset: int
    payload_bytes: int
    aligned_bytes: int
    bits: int
    checksum_crc32: int


class ExpertsMateWriter:
    """Streaming writer producing a 4 KiB-aligned contiguous ``experts.mate`` container.

    Layout:
      [0 .. 4096)                  : 4 KiB-aligned file header
      [4096 .. index_offset)       : contiguous 4 KiB-aligned [gate | up | down] blobs
      [index_offset .. EOF)        : 4 KiB-aligned binary descriptor table
    """

    def __init__(
        self,
        path: str | Path,
        *,
        num_layers: int,
        num_experts_per_layer: int,
        alignment: int = EXPERTS_MATE_ALIGNMENT,
    ) -> None:
        if int(num_layers) <= 0 or int(num_experts_per_layer) <= 0:
            raise ValueError("num_layers and num_experts_per_layer must be positive")
        if int(alignment) < EXPERTS_MATE_ALIGNMENT or (int(alignment) & (int(alignment) - 1)) != 0:
            raise ValueError(
                f"alignment must be a power of two >= {EXPERTS_MATE_ALIGNMENT}, got {alignment}"
            )
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.num_layers = int(num_layers)
        self.num_experts_per_layer = int(num_experts_per_layer)
        self.alignment = int(alignment)
        self._data_offset = self.alignment
        self._descriptors: dict[tuple[int, int], ExpertBlobDescriptor] = {}
        self._finalized = False

        self._fp = open(self.path, "wb")
        # Reserve the initial 4 KiB header page before streaming expert blobs.
        self._fp.write(b"\x00" * self._data_offset)
        self._cursor = self._data_offset

    def __enter__(self) -> ExpertsMateWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._finalized:
            if exc_type is None:
                self.finalize()
            else:
                self._fp.close()

    def add_expert(
        self,
        layer_id: int,
        expert_id: int,
        expert: QuantizedExpertFFN,
    ) -> ExpertBlobDescriptor:
        """Append one expert as a single 4 KiB-aligned contiguous [gate | up | down] blob."""
        if self._finalized:
            raise RuntimeError("ExpertsMateWriter already finalized")
        lid = int(layer_id)
        eid = int(expert_id)
        if not (0 <= lid < self.num_layers):
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")
        if not (0 <= eid < self.num_experts_per_layer):
            raise ValueError(f"expert_id {eid} out of range [0, {self.num_experts_per_layer})")
        key = (lid, eid)
        if key in self._descriptors:
            raise ValueError(f"duplicate expert entry for (layer={lid}, expert={eid})")

        payload, bits = serialize_expert_blob(expert)
        payload_bytes = len(payload)
        aligned_bytes = align_up_4k(payload_bytes, self.alignment)
        pad_len = aligned_bytes - payload_bytes
        checksum = zlib.crc32(payload) & 0xFFFFFFFF

        assert self._cursor % self.alignment == 0
        file_offset = self._cursor
        self._fp.write(payload)
        if pad_len > 0:
            self._fp.write(b"\x00" * pad_len)
        self._cursor += aligned_bytes

        desc = ExpertBlobDescriptor(
            layer_id=lid,
            expert_id=eid,
            file_offset=file_offset,
            payload_bytes=payload_bytes,
            aligned_bytes=aligned_bytes,
            bits=bits,
            checksum_crc32=checksum,
        )
        self._descriptors[key] = desc
        return desc

    def write_layers(
        self,
        layers: Sequence[Sequence[QuantizedExpertFFN]],
    ) -> dict[tuple[int, int], ExpertBlobDescriptor]:
        """Serialize all layers' experts in ascending (layer_id, expert_id) order."""
        for lid, layer_experts in enumerate(layers):
            for eid, exp in enumerate(layer_experts):
                self.add_expert(lid, eid, exp)
        return self.finalize()

    def finalize(self) -> dict[tuple[int, int], ExpertBlobDescriptor]:
        """Write the 4 KiB-aligned descriptor index and flush the container header."""
        if self._finalized:
            return dict(self._descriptors)

        assert self._cursor % self.alignment == 0
        index_offset = self._cursor
        entries_sorted = [self._descriptors[k] for k in sorted(self._descriptors.keys())]
        index_buf = bytearray(len(entries_sorted) * _INDEX_ENTRY_STRUCT.size)
        for i, d in enumerate(entries_sorted):
            _INDEX_ENTRY_STRUCT.pack_into(
                index_buf,
                i * _INDEX_ENTRY_STRUCT.size,
                d.layer_id,
                d.expert_id,
                d.file_offset,
                d.payload_bytes,
                d.aligned_bytes,
                d.bits,
                d.checksum_crc32,
            )
        index_bytes = len(index_buf)
        index_aligned = align_up_4k(index_bytes, self.alignment) if index_bytes > 0 else 0
        self._fp.write(index_buf)
        if index_aligned > index_bytes:
            self._fp.write(b"\x00" * (index_aligned - index_bytes))

        distinct_bits = {d.bits for d in entries_sorted}
        flags = 1 if len(distinct_bits) > 1 else 0
        hdr_bytes = _HEADER_STRUCT.pack(
            EXPERTS_MATE_MAGIC,
            EXPERTS_MATE_VERSION,
            self.alignment,
            self.num_layers,
            self.num_experts_per_layer,
            len(entries_sorted),
            flags,
            index_offset,
            index_bytes,
            self._data_offset,
        )
        self._fp.seek(0)
        self._fp.write(hdr_bytes)
        self._fp.flush()
        self._fp.close()
        self._finalized = True
        return dict(self._descriptors)


# Linux io_uring + O_DIRECT helpers for variable-length 4 KiB-aligned experts.mate blobs.
_SYS_IO_URING_SETUP = 425
_SYS_IO_URING_ENTER = 426
_IORING_OFF_SQ_RING = 0
_IORING_OFF_CQ_RING = 0x8000000
_IORING_OFF_SQES = 0x10000000
_IORING_ENTER_GETEVENTS = 1
_IORING_OP_READ = 22

_LIBC_CACHE: Any = None


def _get_libc() -> Any:
    global _LIBC_CACHE
    if _LIBC_CACHE is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_long]
        libc.pread.restype = ctypes.c_ssize_t
        _LIBC_CACHE = libc
    return _LIBC_CACHE


def _pread_direct_aligned(fd: int, nbytes: int, offset: int) -> bytes | None:
    """Read nbytes from fd at offset into a 4 KiB-aligned mmap buffer via libc pread."""
    if fd < 0 or nbytes <= 0 or (offset & 4095) != 0 or (nbytes & 4095) != 0:
        return None
    try:
        libc = _get_libc()
    except Exception:
        return None
    mm = mmap.mmap(-1, nbytes, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    buf: Any = None
    try:
        buf = (ctypes.c_char * nbytes).from_buffer(mm)
        base_addr = ctypes.addressof(buf)
        done = 0
        while done < nbytes:
            rc = int(libc.pread(fd, ctypes.c_void_p(base_addr + done), nbytes - done, offset + done))
            if rc < 0:
                err = ctypes.get_errno()
                if err == 4:  # EINTR
                    continue
                return None
            if rc == 0:
                return None
            done += rc
        return bytes(mm[:nbytes])
    except Exception:
        return None
    finally:
        if buf is not None:
            del buf
        mm.close()


class _IoUringBatchReader:
    """Self-contained Linux io_uring batch reader for variable-length 4 KiB-aligned blobs."""

    def __init__(self, entries: int = 64) -> None:
        if platform.system() != "Linux":
            raise OSError("io_uring is only supported on Linux")
        self._libc = _get_libc()
        self._lock = threading.Lock()
        self._closed = False
        self._ring_fd = -1
        self._sq_ring: mmap.mmap | None = None
        self._cq_ring: mmap.mmap | None = None
        self._sqes: mmap.mmap | None = None

        q_entries = 4
        while q_entries < int(entries):
            q_entries <<= 1
        params = (ctypes.c_ubyte * 120)()
        ring_fd = int(
            self._libc.syscall(
                ctypes.c_long(_SYS_IO_URING_SETUP),
                ctypes.c_uint(q_entries),
                ctypes.byref(params),
            )
        )
        if ring_fd < 0:
            raise OSError(ctypes.get_errno(), "io_uring_setup failed")
        self._ring_fd = ring_fd

        try:
            raw_p = bytes(params)
            sq_entries, cq_entries = struct.unpack_from("<II", raw_p, 0)
            # struct io_sqring_offsets starts at byte 40 (8x u32)
            (
                self._sq_off_head,
                self._sq_off_tail,
                self._sq_off_ring_mask,
                _sq_ring_entries,
                _sq_flags,
                _sq_dropped,
                self._sq_off_array,
                _sq_resv1,
            ) = struct.unpack_from("<8I", raw_p, 40)
            # struct io_cqring_offsets starts at byte 80 (8x u32)
            (
                self._cq_off_head,
                self._cq_off_tail,
                self._cq_off_ring_mask,
                _cq_ring_entries,
                _cq_overflow,
                self._cq_off_cqes,
                _cq_flags,
                _cq_resv1,
            ) = struct.unpack_from("<8I", raw_p, 80)

            self._sq_entries = int(sq_entries)
            self._cq_entries = int(cq_entries)
            sq_ring_sz = self._sq_off_array + self._sq_entries * 4
            cq_ring_sz = self._cq_off_cqes + self._cq_entries * 16
            sqes_sz = self._sq_entries * 64

            self._sq_ring = mmap.mmap(
                ring_fd,
                sq_ring_sz,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                offset=_IORING_OFF_SQ_RING,
            )
            self._cq_ring = mmap.mmap(
                ring_fd,
                cq_ring_sz,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                offset=_IORING_OFF_CQ_RING,
            )
            self._sqes = mmap.mmap(
                ring_fd,
                sqes_sz,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
                offset=_IORING_OFF_SQES,
            )
            self._sq_mask = struct.unpack_from("<I", self._sq_ring, self._sq_off_ring_mask)[0]
            self._cq_mask = struct.unpack_from("<I", self._cq_ring, self._cq_off_ring_mask)[0]
        except Exception:
            self.close()
            raise

    def read_batch(
        self,
        fd: int,
        specs: Sequence[tuple[int, int, int]],
    ) -> list[bytes] | None:
        """Submit batched IORING_OP_READ SQEs for (file_offset, aligned_bytes, payload_bytes)."""
        n = len(specs)
        if n == 0:
            return []
        if fd < 0 or self._closed or n > self._sq_entries:
            return None

        total_aligned = sum(int(s[1]) for s in specs)
        if total_aligned <= 0:
            return None

        with self._lock:
            if self._closed or self._sq_ring is None or self._cq_ring is None or self._sqes is None:
                return None
            staging = mmap.mmap(-1, total_aligned, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            buf_view: Any = None
            try:
                buf_view = (ctypes.c_char * total_aligned).from_buffer(staging)
                base_addr = ctypes.addressof(buf_view)

                sq_tail = struct.unpack_from("<I", self._sq_ring, self._sq_off_tail)[0]
                offsets_in_staging: list[int] = []
                cursor = 0
                for idx, (file_off, aligned_bytes, _payload_bytes) in enumerate(specs):
                    slot = (sq_tail + idx) & self._sq_mask
                    sqe_off = slot * 64
                    # Zero SQE (64 bytes) and populate IORING_OP_READ fields:
                    # opcode(u8)=0, flags(u8)=1, ioprio(u16)=2, fd(i32)=4,
                    # off(u64)=8, addr(u64)=16, len(u32)=24, rw_flags(u32)=28, user_data(u64)=32
                    sqe_bytes = struct.pack(
                        "<BBHiQQIIQ24x",
                        _IORING_OP_READ,
                        0,
                        0,
                        int(fd),
                        int(file_off),
                        int(base_addr + cursor),
                        int(aligned_bytes),
                        0,
                        int(idx),
                    )
                    self._sqes[sqe_off : sqe_off + 64] = sqe_bytes
                    struct.pack_into(
                        "<I",
                        self._sq_ring,
                        self._sq_off_array + slot * 4,
                        slot,
                    )
                    offsets_in_staging.append(cursor)
                    cursor += int(aligned_bytes)

                new_tail = (sq_tail + n) & 0xFFFFFFFF
                struct.pack_into("<I", self._sq_ring, self._sq_off_tail, new_tail)

                completed = 0
                submitted = 0
                had_error = False
                results: list[bytes | None] = [None] * n
                while completed < n:
                    to_submit = n - submitted
                    min_complete = n - completed
                    rc = int(
                        self._libc.syscall(
                            ctypes.c_long(_SYS_IO_URING_ENTER),
                            ctypes.c_uint(self._ring_fd),
                            ctypes.c_uint(to_submit),
                            ctypes.c_uint(min_complete),
                            ctypes.c_uint(_IORING_ENTER_GETEVENTS),
                            ctypes.c_void_p(0),
                            ctypes.c_size_t(0),
                        )
                    )
                    if rc < 0:
                        err = ctypes.get_errno()
                        if err == 4:  # EINTR
                            continue
                        # Unrecoverable io_uring_enter failure: close/invalidate ring
                        # so subsequent calls cannot observe stale or in-flight CQEs.
                        self._close_locked()
                        return None
                    submitted += rc

                    cq_head = struct.unpack_from("<I", self._cq_ring, self._cq_off_head)[0]
                    cq_tail = struct.unpack_from("<I", self._cq_ring, self._cq_off_tail)[0]
                    while cq_head != cq_tail:
                        cqe_slot = cq_head & self._cq_mask
                        cqe_off = self._cq_off_cqes + cqe_slot * 16
                        user_data, res, _flags = struct.unpack_from("<QiI", self._cq_ring, cqe_off)
                        cq_head = (cq_head + 1) & 0xFFFFFFFF
                        completed += 1
                        if user_data < 0 or user_data >= n:
                            had_error = True
                            continue
                        payload_len = int(specs[user_data][2])
                        if res < payload_len:
                            had_error = True
                            continue
                        if not had_error:
                            st_off = offsets_in_staging[user_data]
                            results[user_data] = bytes(staging[st_off : st_off + payload_len])
                    struct.pack_into("<I", self._cq_ring, self._cq_off_head, cq_head)

                if had_error or any(r is None for r in results):
                    return None
                return [r for r in results if r is not None]
            except Exception:
                self._close_locked()
                return None
            finally:
                if buf_view is not None:
                    del buf_view
                staging.close()

    def _close_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        for mm in (self._sqes, self._cq_ring, self._sq_ring):
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._sqes = None
        self._cq_ring = None
        self._sq_ring = None
        if self._ring_fd >= 0:
            try:
                os.close(self._ring_fd)
            except OSError:
                pass
            self._ring_fd = -1

    def close(self) -> None:
        with self._lock:
            self._close_locked()


class ExpertsMateReader:
    """Random-access 4 KiB-aligned pread / io_uring / O_DIRECT reader for ``experts.mate`` containers."""

    def __init__(
        self,
        path: str | Path,
        *,
        use_direct_io: bool = False,
        use_io_uring: bool = False,
    ) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._fd_direct: int = -1
        self.direct_io_active: bool = False
        self._io_uring_reader: _IoUringBatchReader | None = None
        self.io_uring_active: bool = False
        self._lock = threading.Lock()
        self.pread_count = 0
        self.bytes_read = 0
        self.direct_io_reads = 0
        self.io_uring_batches = 0

        try:
            hdr_raw = os.pread(self._fd, _HEADER_STRUCT.size, 0)
            if len(hdr_raw) < _HEADER_STRUCT.size:
                raise ValueError(f"truncated experts.mate header in {self.path}")
            (
                magic,
                version,
                alignment,
                num_layers,
                num_experts_per_layer,
                num_entries,
                flags,
                index_offset,
                index_bytes,
                data_offset,
            ) = _HEADER_STRUCT.unpack(hdr_raw)
            if magic != EXPERTS_MATE_MAGIC:
                raise ValueError(f"invalid experts.mate magic: {magic!r}")
            if version != EXPERTS_MATE_VERSION:
                raise ValueError(f"unsupported experts.mate version: {version}")
            if alignment < EXPERTS_MATE_ALIGNMENT or (alignment & (alignment - 1)) != 0:
                raise ValueError(f"invalid experts.mate alignment: {alignment}")

            self.alignment = int(alignment)
            self.num_layers = int(num_layers)
            self.num_experts_per_layer = int(num_experts_per_layer)
            self.flags = int(flags)
            self.index_offset = int(index_offset)
            self.index_bytes = int(index_bytes)
            self.data_offset = int(data_offset)

            idx_raw = os.pread(self._fd, self.index_bytes, self.index_offset) if self.index_bytes else b""
            if len(idx_raw) != self.index_bytes:
                raise ValueError("truncated experts.mate index table")

            self._index: dict[tuple[int, int], ExpertBlobDescriptor] = {}
            for i in range(int(num_entries)):
                off = i * _INDEX_ENTRY_STRUCT.size
                lid, eid, f_off, p_bytes, a_bytes, bits, crc = _INDEX_ENTRY_STRUCT.unpack_from(
                    idx_raw, off
                )
                if f_off % self.alignment != 0 or a_bytes % self.alignment != 0:
                    raise ValueError(
                        f"misaligned expert blob ({lid}, {eid}): offset={f_off}, aligned={a_bytes}"
                    )
                self._index[(int(lid), int(eid))] = ExpertBlobDescriptor(
                    layer_id=int(lid),
                    expert_id=int(eid),
                    file_offset=int(f_off),
                    payload_bytes=int(p_bytes),
                    aligned_bytes=int(a_bytes),
                    bits=int(bits),
                    checksum_crc32=int(crc),
                )
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

        if use_direct_io and hasattr(os, "O_DIRECT"):
            try:
                self._fd_direct = os.open(str(self.path), os.O_RDONLY | os.O_DIRECT)
                self.direct_io_active = True
            except OSError:
                self._fd_direct = -1
                self.direct_io_active = False

        if use_io_uring:
            try:
                self._io_uring_reader = _IoUringBatchReader(entries=64)
                self.io_uring_active = True
            except Exception:
                self._io_uring_reader = None
                self.io_uring_active = False

    def __enter__(self) -> ExpertsMateReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._io_uring_reader is not None:
            self._io_uring_reader.close()
            self._io_uring_reader = None
            self.io_uring_active = False
        if self._fd_direct >= 0:
            os.close(self._fd_direct)
            self._fd_direct = -1
            self.direct_io_active = False
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def descriptor(self, layer_id: int, expert_id: int) -> ExpertBlobDescriptor:
        key = (int(layer_id), int(expert_id))
        if key not in self._index:
            raise KeyError(f"expert {key} not found in {self.path}")
        return self._index[key]

    def descriptors(self) -> dict[tuple[int, int], ExpertBlobDescriptor]:
        return dict(self._index)

    def read_expert_raw(
        self,
        layer_id: int,
        expert_id: int,
        *,
        verify_checksum: bool = False,
    ) -> bytes:
        """Read one 4 KiB-aligned expert blob in a single positional pread (or O_DIRECT) syscall."""
        if self._fd < 0:
            raise RuntimeError("ExpertsMateReader is closed")
        desc = self.descriptor(layer_id, expert_id)
        used_direct = False
        raw: bytes | None = None
        if self.direct_io_active and self._fd_direct >= 0:
            raw = _pread_direct_aligned(self._fd_direct, desc.aligned_bytes, desc.file_offset)
            if raw is not None and len(raw) >= desc.payload_bytes:
                used_direct = True
            else:
                raw = None
        if raw is None:
            # Exactly one single positional pread syscall for the entire [gate | up | down] blob.
            raw = os.pread(self._fd, desc.aligned_bytes, desc.file_offset)
        if len(raw) < desc.payload_bytes:
            raise IOError(
                f"short pread for expert ({layer_id}, {expert_id}): got {len(raw)}, expected >= {desc.payload_bytes}"
            )
        payload = raw[: desc.payload_bytes]
        if verify_checksum:
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != desc.checksum_crc32:
                raise IOError(
                    f"CRC32 mismatch for expert ({layer_id}, {expert_id}): "
                    f"got 0x{actual_crc:08x}, expected 0x{desc.checksum_crc32:08x}"
                )
        with self._lock:
            self.pread_count += 1
            self.bytes_read += len(raw)
            if used_direct:
                self.direct_io_reads += 1
        return payload

    def read_expert(
        self,
        layer_id: int,
        expert_id: int,
        *,
        device: str | torch.device = "cpu",
        verify_checksum: bool = False,
    ) -> QuantizedExpertFFN:
        """Read and deserialize one expert via a single 4 KiB-aligned pread."""
        payload = self.read_expert_raw(layer_id, expert_id, verify_checksum=verify_checksum)
        return deserialize_expert_blob(payload, device=device)

    def read_experts_batch(
        self,
        keys: Sequence[tuple[int, int]],
        *,
        verify_checksum: bool = False,
    ) -> dict[tuple[int, int], bytes]:
        """Read a batch of experts via batched io_uring (when active) or aligned pread fallback."""
        unique_keys = sorted({(int(l), int(e)) for l, e in keys})
        if not unique_keys:
            return {}

        if (
            self.io_uring_active
            and self._io_uring_reader is not None
            and len(unique_keys) >= 2
            and self._fd >= 0
        ):
            descs = [self.descriptor(lid, eid) for lid, eid in unique_keys]
            specs = [(d.file_offset, d.aligned_bytes, d.payload_bytes) for d in descs]
            use_direct = self.direct_io_active and self._fd_direct >= 0
            fd_use = self._fd_direct if use_direct else self._fd
            payloads = self._io_uring_reader.read_batch(fd_use, specs)
            if payloads is None and use_direct:
                # Retry io_uring on buffered fd if O_DIRECT rejected on filesystem.
                use_direct = False
                payloads = self._io_uring_reader.read_batch(self._fd, specs)
            if payloads is not None and len(payloads) == len(unique_keys):
                out: dict[tuple[int, int], bytes] = {}
                total_aligned = 0
                for (lid, eid), desc, payload in zip(unique_keys, descs, payloads):
                    if verify_checksum:
                        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
                        if actual_crc != desc.checksum_crc32:
                            raise IOError(
                                f"CRC32 mismatch for expert ({lid}, {eid}): "
                                f"got 0x{actual_crc:08x}, expected 0x{desc.checksum_crc32:08x}"
                            )
                    out[(lid, eid)] = payload
                    total_aligned += desc.aligned_bytes
                with self._lock:
                    self.io_uring_batches += 1
                    self.pread_count += len(unique_keys)
                    self.bytes_read += total_aligned
                    if use_direct:
                        self.direct_io_reads += len(unique_keys)
                return out

        out_fallback: dict[tuple[int, int], bytes] = {}
        for lid, eid in unique_keys:
            out_fallback[(lid, eid)] = self.read_expert_raw(
                lid, eid, verify_checksum=verify_checksum
            )
        return out_fallback


# Arrival-Slack + loop_count Non-Uniform VRAM Slot Allocation


def allocate_nonuniform_vram_slots(
    num_layers: int,
    total_vram_slots: int,
    num_experts_per_layer: int,
    *,
    early_layers: int = 5,
    early_slack_weight: float = 3.0,
    loop_counts: Sequence[int] | None = None,
    min_slots_per_layer: int = 0,
) -> list[int]:
    """Allocate VRAM hot-expert slots non-uniformly across layers by arrival slack and loop_count.

    Early layers ``0 .. early_layers - 1`` have zero or near-zero prefetch slack ahead of
    arrival and therefore receive higher allocation priority than tail layers. Looped core
    layers (e.g. Inkling ``loop_count=3``) scale priority proportionally to ``loop_counts[l]``.
    """
    n_layers = int(num_layers)
    cap_per_layer = int(num_experts_per_layer)
    if n_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if cap_per_layer <= 0:
        raise ValueError(f"num_experts_per_layer must be positive, got {num_experts_per_layer}")
    if int(total_vram_slots) < 0:
        raise ValueError(f"total_vram_slots must be non-negative, got {total_vram_slots}")
    if int(min_slots_per_layer) < 0 or int(min_slots_per_layer) > cap_per_layer:
        raise ValueError(
            f"min_slots_per_layer ({min_slots_per_layer}) must be in [0, {cap_per_layer}]"
        )
    if float(early_slack_weight) < 1.0:
        raise ValueError(f"early_slack_weight must be >= 1.0, got {early_slack_weight}")

    if loop_counts is None:
        loops = [1] * n_layers
    else:
        if len(loop_counts) != n_layers:
            raise ValueError(f"loop_counts length ({len(loop_counts)}) != num_layers ({n_layers})")
        loops = [max(1, int(c)) for c in loop_counts]

    budget = min(int(total_vram_slots), n_layers * cap_per_layer)
    base_min = int(min_slots_per_layer)
    if base_min * n_layers > budget:
        raise ValueError(
            f"min_slots_per_layer ({base_min}) * num_layers ({n_layers}) exceeds budget ({budget})"
        )

    early_n = max(0, min(n_layers, int(early_layers)))
    weights: list[float] = []
    for l_idx in range(n_layers):
        if early_n > 0 and l_idx < early_n:
            # Linearly taper arrival-slack boost from early_slack_weight at layer 0 to 1.0 at early_n.
            slack_w = 1.0 + (float(early_slack_weight) - 1.0) * (
                float(early_n - l_idx) / float(early_n)
            )
        else:
            slack_w = 1.0
        weights.append(slack_w * float(loops[l_idx]))

    slots = [base_min] * n_layers
    rem = budget - base_min * n_layers

    # Iterative capped largest-remainder apportionment so no layer exceeds cap_per_layer.
    while rem > 0:
        active = [i for i in range(n_layers) if slots[i] < cap_per_layer]
        if not active:
            break
        w_sum = sum(weights[i] for i in active)
        exact = {i: (float(rem) * weights[i] / w_sum) for i in active}
        added_any = 0
        for i in active:
            add = min(cap_per_layer - slots[i], int(math.floor(exact[i])))
            if add > 0:
                slots[i] += add
                rem -= add
                added_any += add
        if rem == 0:
            break
        # Distribute remaining integer slots by largest fractional remainder (tie-break: earlier layer).
        active_rem = [i for i in range(n_layers) if slots[i] < cap_per_layer]
        if not active_rem:
            break
        active_rem.sort(key=lambda i: (-(exact[i] - math.floor(exact[i])), -weights[i], i))
        progressed = False
        for i in active_rem:
            if rem <= 0:
                break
            if slots[i] < cap_per_layer:
                slots[i] += 1
                rem -= 1
                progressed = True
        if not progressed and added_any == 0:
            break

    return slots


# Strictly-Exclusive Pinned Host-RAM Victim Cache (MOE_DROP_MMAP)


@dataclass(slots=True)
class _VictimEntry:
    pinned_buf: torch.Tensor
    payload_bytes: int
    expert_mod: QuantizedExpertFFN | None = None


class ExclusivePinnedVictimCache:
    """Strictly-exclusive Tier 2 pinned host-RAM victim cache.

    Never duplicates an expert resident in Tier 1 VRAM: promoting an expert to VRAM
    atomically pops it from this cache (MOE_DROP_MMAP semantics), and evicting an
    expert from VRAM demotes it into this cache.
    """

    def __init__(
        self,
        max_slots: int,
        *,
        max_bytes: int | None = None,
        pin_memory: bool = True,
    ) -> None:
        if int(max_slots) < 0:
            raise ValueError(f"max_slots must be non-negative, got {max_slots}")
        self.max_slots = int(max_slots)
        self.max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self.pin_memory = bool(pin_memory)
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[int, int], _VictimEntry] = OrderedDict()
        self._used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.insertions = 0
        self.drops_on_promote = 0
        self.evictions_to_nvme = 0

    def _alloc_pinned_blob(self, payload: bytes) -> torch.Tensor:
        n = len(payload)
        use_pin = self.pin_memory and torch.cuda.is_available()
        buf = torch.empty((n,), dtype=torch.uint8, pin_memory=use_pin)
        if n > 0:
            src = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
            buf.copy_(src)
        return buf

    def contains(self, key: tuple[int, int]) -> bool:
        with self._lock:
            return key in self._entries

    def keys(self) -> set[tuple[int, int]]:
        with self._lock:
            return set(self._entries.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _evict_lru_if_needed(self, incoming_bytes: int) -> None:
        while self._entries and (
            len(self._entries) >= self.max_slots
            or (
                self.max_bytes is not None
                and self._used_bytes + incoming_bytes > self.max_bytes
            )
        ):
            _, old = self._entries.popitem(last=False)
            self._used_bytes -= old.payload_bytes
            self.evictions_to_nvme += 1

    def put(
        self,
        key: tuple[int, int],
        payload: bytes,
        *,
        expert_mod: QuantizedExpertFFN | None = None,
    ) -> bool:
        """Insert or refresh an evicted/cold expert into the pinned RAM victim cache."""
        with self._lock:
            if self.max_slots == 0:
                return False
            n_bytes = len(payload)
            if self.max_bytes is not None and n_bytes > self.max_bytes:
                return False
            if key in self._entries:
                old = self._entries.pop(key)
                self._used_bytes -= old.payload_bytes
            self._evict_lru_if_needed(n_bytes)
            entry = _VictimEntry(
                pinned_buf=self._alloc_pinned_blob(payload),
                payload_bytes=n_bytes,
                expert_mod=expert_mod,
            )
            self._entries[key] = entry
            self._used_bytes += n_bytes
            self.insertions += 1
            return True

    def get_expert(
        self,
        key: tuple[int, int],
        *,
        device: str | torch.device = "cpu",
    ) -> QuantizedExpertFFN | None:
        """Fetch an expert from the victim cache without removing it (refreshes LRU)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            self._entries.move_to_end(key)
            if entry.expert_mod is None:
                raw = bytes(entry.pinned_buf.numpy().tobytes())
                entry.expert_mod = deserialize_expert_blob(raw, device="cpu")
            dev = torch.device(device)
            if dev.type == "cpu":
                return entry.expert_mod
            raw = bytes(entry.pinned_buf.numpy().tobytes())
            return deserialize_expert_blob(raw, device=dev)

    def pop_for_vram_promote(
        self,
        key: tuple[int, int],
        *,
        device: str | torch.device = "cpu",
    ) -> QuantizedExpertFFN | None:
        """Atomically remove and return an expert being promoted to VRAM (MOE_DROP_MMAP)."""
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                self.misses += 1
                return None
            self.hits += 1
            self.drops_on_promote += 1
            self._used_bytes -= entry.payload_bytes
            dev = torch.device(device)
            if entry.expert_mod is not None and dev.type == "cpu":
                return entry.expert_mod
            raw = bytes(entry.pinned_buf.numpy().tobytes())
            return deserialize_expert_blob(raw, device=dev)

    def remove(self, key: tuple[int, int]) -> bool:
        """Remove key from victim cache if present (enforces strict exclusivity)."""
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self._used_bytes -= entry.payload_bytes
            self.drops_on_promote += 1
            return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "slots_used": len(self._entries),
                "max_slots": self.max_slots,
                "bytes_used": self._used_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "insertions": self.insertions,
                "drops_on_promote": self.drops_on_promote,
                "evictions_to_nvme": self.evictions_to_nvme,
            }


# 3-Tier Strictly-Lossless Hierarchy Store + Rimuru Prompt-Buffer Lending


class ThreeTierExpertStore:
    """Strictly-lossless 3-tier MoE expert store: VRAM Hot -> RAM Victim -> NVMe experts.mate.

    Enforces:
      - Strict exclusivity between Tier 1 (VRAM Hot) and Tier 2 (Pinned RAM Victim):
        no (layer_id, expert_id) ever resides in both tiers simultaneously.
      - Arrival-slack + loop_count non-uniform per-layer VRAM slot capacities.
      - Rimuru prompt-buffer lending (converts prefill scratch bytes into extra decode
        VRAM slots and cleanly reclaims them before next prefill without dropping experts).
      - Single 4 KiB-aligned pread per NVMe miss from ``experts.mate``.
    """

    def __init__(
        self,
        reader: ExpertsMateReader,
        *,
        total_vram_slots: int,
        ram_victim_slots: int = 64,
        ram_victim_bytes: int | None = None,
        early_layers: int = 5,
        early_slack_weight: float = 3.0,
        loop_counts: Sequence[int] | None = None,
        min_slots_per_layer: int = 0,
        device: str | torch.device = "cpu",
        mixed_bit_slot_table: bool = False,
        preload_initial_hot: bool = True,
        reserve_zero_slot: bool = False,
    ) -> None:
        self.reader = reader
        self.num_layers = reader.num_layers
        self.num_experts_per_layer = reader.num_experts_per_layer
        self.device = torch.device(device)
        self.early_layers = int(early_layers)
        self.early_slack_weight = float(early_slack_weight)
        self.loop_counts = (
            [1] * self.num_layers if loop_counts is None else [max(1, int(c)) for c in loop_counts]
        )
        self.mixed_bit_slot_table = bool(mixed_bit_slot_table)
        self.reserve_zero_slot = bool(reserve_zero_slot)
        self._lock = threading.RLock()

        self.base_vram_slots = allocate_nonuniform_vram_slots(
            num_layers=self.num_layers,
            total_vram_slots=int(total_vram_slots),
            num_experts_per_layer=self.num_experts_per_layer,
            early_layers=self.early_layers,
            early_slack_weight=self.early_slack_weight,
            loop_counts=self.loop_counts,
            min_slots_per_layer=int(min_slots_per_layer),
        )
        self.vram_slot_capacities: list[int] = list(self.base_vram_slots)
        self._lent_slots_per_layer: list[int] = [0] * self.num_layers
        self._lent_bytes: int = 0

        # Tier 1: per-layer VRAM hot pools + lock-free snapshot + device slot_table[num_experts].
        self._vram_hot: list[OrderedDict[int, QuantizedExpertFFN]] = [
            OrderedDict() for _ in range(self.num_layers)
        ]
        self._vram_hot_sets: list[frozenset[int]] = [
            frozenset() for _ in range(self.num_layers)
        ]
        self.slot_tables: list[torch.Tensor] = [
            torch.full((self.num_experts_per_layer,), -1, dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]

        # MoE-SpAc K=4 discrete inertial utility table (0..4) per (layer, expert).
        self._utility_scores: list[list[int]] = [
            [0] * self.num_experts_per_layer for _ in range(self.num_layers)
        ]
        self._utility_step_counters: list[int] = [0] * self.num_layers
        self._utility_decay_interval: int = 4

        # Tier 2: strictly-exclusive pinned host-RAM victim cache.
        self.victim_cache = ExclusivePinnedVictimCache(
            max_slots=int(ram_victim_slots),
            max_bytes=ram_victim_bytes,
            pin_memory=(self.device.type == "cuda"),
        )

        self.vram_hits = 0
        self.ram_victim_hits = 0
        self.nvme_misses = 0
        self.vram_promotions = 0
        self.vram_evictions = 0
        self.prefetch_hits = 0
        self.prefetch_issued = 0

        if preload_initial_hot:
            for lid in range(self.num_layers):
                cap = self.vram_slot_capacities[lid]
                for eid in range(min(cap, self.num_experts_per_layer)):
                    if (lid, eid) in self.reader.descriptors():
                        self.promote_to_vram(lid, eid)

    def _rebuild_slot_table(self, layer_id: int) -> None:
        hot_map = self._vram_hot[layer_id]
        table = torch.full(
            (self.num_experts_per_layer,), -1, dtype=torch.int32, device=self.device
        )
        for phys_slot, (eid, exp) in enumerate(hot_map.items()):
            if self.mixed_bit_slot_table:
                bits = int(getattr(exp.gate_proj, "bits", 2))
                table[eid] = encode_mixed_slot_entry(phys_slot, bits)
            else:
                table[eid] = phys_slot
        self.slot_tables[layer_id].copy_(table)
        self._vram_hot_sets[layer_id] = frozenset(hot_map.keys())

    def zero_slot_id_for_layer(self, layer_id: int) -> int:
        """Return reserved all-zero dummy VRAM slot index for layer_id, or -1 if disabled."""
        lid = int(layer_id)
        if not self.reserve_zero_slot or not (0 <= lid < self.num_layers):
            return -1
        return int(self.vram_slot_capacities[lid])

    def build_graph_slot_table(self, layer_id: int) -> torch.Tensor:
        """Return int32 slot table mapping hot experts to physical slots and cold to zero_slot_id."""
        lid = int(layer_id)
        with self._lock:
            base = self.slot_tables[lid].clone()
            z_id = self.zero_slot_id_for_layer(lid)
            if z_id >= 0:
                base = torch.where(base < 0, torch.full_like(base, z_id), base)
            return base

    def update_expert_utilities(
        self,
        layer_id: int,
        hit_counts: Mapping[int, int],
    ) -> None:
        """Update K=4 discrete inertial utility scores (0..4) for a layer."""
        lid = int(layer_id)
        if not (0 <= lid < self.num_layers):
            return
        scores = self._utility_scores[lid]
        self._utility_step_counters[lid] += 1
        active_set = {int(e) for e, c in hit_counts.items() if int(c) > 0}
        if (self._utility_step_counters[lid] % self._utility_decay_interval) == 0:
            for eid in range(self.num_experts_per_layer):
                if eid not in active_set and scores[eid] > 0:
                    scores[eid] -= 1
        for eid, cnt in hit_counts.items():
            ei = int(eid)
            ci = int(cnt)
            if 0 <= ei < self.num_experts_per_layer and ci > 0:
                boost = 2 if ci >= 2 else 1
                scores[ei] = min(4, scores[ei] + boost)

    def expert_utility(self, layer_id: int, expert_id: int) -> int:
        """Read current K=4 inertial utility score in {0..4} without locking."""
        lid, eid = int(layer_id), int(expert_id)
        if 0 <= lid < self.num_layers and 0 <= eid < self.num_experts_per_layer:
            return int(self._utility_scores[lid][eid])
        return 0

    def vram_hot_coverage(self) -> float:
        """Return fraction of total experts currently resident in Tier 1 VRAM."""
        total = max(1, self.num_layers * self.num_experts_per_layer)
        resident = sum(len(s) for s in self._vram_hot_sets)
        return float(resident) / float(total)

    def is_vram_hot_fast(self, layer_id: int, expert_id: int) -> bool:
        """Lock-free check against the latest atomic Tier 1 VRAM resident snapshot."""
        lid, eid = int(layer_id), int(expert_id)
        if not (0 <= lid < self.num_layers):
            return False
        return eid in self._vram_hot_sets[lid]

    def _evict_one_from_vram(self, layer_id: int) -> int | None:
        hot_map = self._vram_hot[layer_id]
        if not hot_map:
            return None
        scores = self._utility_scores[layer_id]
        # Utility-ordered eviction: pick lowest K=4 inertial utility, tie-breaking by oldest LRU.
        ev_eid = min(hot_map.keys(), key=lambda e: scores[e])
        ev_mod = hot_map.pop(ev_eid)
        self.vram_evictions += 1
        # Demote evicted VRAM expert into strictly-exclusive Tier 2 pinned RAM victim cache.
        payload, _ = serialize_expert_blob(ev_mod)
        cpu_mod = ev_mod if self.device.type == "cpu" else deserialize_expert_blob(payload, device="cpu")
        self.victim_cache.put((layer_id, ev_eid), payload, expert_mod=cpu_mod)
        return ev_eid

    def is_vram_hot(self, layer_id: int, expert_id: int) -> bool:
        with self._lock:
            return int(expert_id) in self._vram_hot[int(layer_id)]

    def tier_of(self, layer_id: int, expert_id: int) -> str:
        """Return the exact tier holding (layer_id, expert_id): 'vram', 'ram_victim', or 'nvme'."""
        lid, eid = int(layer_id), int(expert_id)
        with self._lock:
            in_vram = eid in self._vram_hot[lid]
            in_ram = self.victim_cache.contains((lid, eid))
            if in_vram and in_ram:
                raise AssertionError(
                    f"strict-exclusivity violation: ({lid}, {eid}) present in both VRAM and RAM victim cache"
                )
            if in_vram:
                return "vram"
            if in_ram:
                return "ram_victim"
            return "nvme"

    def assert_strict_exclusivity(self) -> None:
        """Verify no (layer_id, expert_id) exists in both Tier 1 VRAM and Tier 2 RAM victim cache."""
        with self._lock:
            vram_keys: set[tuple[int, int]] = set()
            for lid, hot_map in enumerate(self._vram_hot):
                for eid in hot_map.keys():
                    vram_keys.add((lid, eid))
            ram_keys = self.victim_cache.keys()
            overlap = vram_keys & ram_keys
            if overlap:
                raise AssertionError(
                    f"strict-exclusivity invariant violated for {len(overlap)} experts: {sorted(overlap)[:8]}"
                )

    def get_vram_expert(self, layer_id: int, expert_id: int) -> QuantizedExpertFFN | None:
        with self._lock:
            hot_map = self._vram_hot[int(layer_id)]
            exp = hot_map.get(int(expert_id))
            if exp is not None:
                hot_map.move_to_end(int(expert_id))
                self.vram_hits += 1
            return exp

    def promote_to_vram(self, layer_id: int, expert_id: int) -> str:
        """Promote (layer_id, expert_id) into Tier 1 VRAM while preserving strict exclusivity.

        Returns the tier from which the expert was sourced ('vram', 'ram_victim', or 'nvme').
        """
        lid, eid = int(layer_id), int(expert_id)
        with self._lock:
            hot_map = self._vram_hot[lid]
            if eid in hot_map:
                hot_map.move_to_end(eid)
                # Defensive MOE_DROP_MMAP guarantee.
                self.victim_cache.remove((lid, eid))
                self.vram_hits += 1
                return "vram"

            cap = self.vram_slot_capacities[lid]
            if cap <= 0:
                return self.tier_of(lid, eid)

            # First check Tier 2 pinned RAM victim cache and atomically pop (MOE_DROP_MMAP).
            exp = self.victim_cache.pop_for_vram_promote((lid, eid), device=self.device)
            if exp is not None:
                source_tier = "ram_victim"
                self.ram_victim_hits += 1
            else:
                # Tier 3 NVMe single 4 KiB-aligned pread.
                exp = self.reader.read_expert(lid, eid, device=self.device)
                source_tier = "nvme"
                self.nvme_misses += 1

            while len(hot_map) >= cap:
                self._evict_one_from_vram(lid)

            hot_map[eid] = exp
            self.vram_promotions += 1
            self._rebuild_slot_table(lid)
            return source_tier

    def fetch_cold_expert(
        self,
        layer_id: int,
        expert_id: int,
        *,
        device: str | torch.device = "cpu",
        cache_in_victim: bool = True,
    ) -> tuple[QuantizedExpertFFN, str]:
        """Resolve an expert for lossless cold execution without breaking VRAM/RAM exclusivity."""
        lid, eid = int(layer_id), int(expert_id)
        with self._lock:
            hot_exp = self._vram_hot[lid].get(eid)
            if hot_exp is not None:
                self._vram_hot[lid].move_to_end(eid)
                self.vram_hits += 1
                return hot_exp, "vram"

            ram_exp = self.victim_cache.get_expert((lid, eid), device=device)
            if ram_exp is not None:
                self.ram_victim_hits += 1
                return ram_exp, "ram_victim"

            raw = self.reader.read_expert_raw(lid, eid)
            self.nvme_misses += 1
            cpu_exp = deserialize_expert_blob(raw, device="cpu")
            if cache_in_victim:
                # Safe: (lid, eid) is guaranteed NOT in Tier 1 VRAM here.
                self.victim_cache.put((lid, eid), raw, expert_mod=cpu_exp)
            dev = torch.device(device)
            if dev.type == "cpu":
                return cpu_exp, "nvme"
            return deserialize_expert_blob(raw, device=dev), "nvme"

    def prefetch_expert(
        self,
        layer_id: int,
        expert_id: int,
        *,
        promote_to_vram: bool = False,
        cuda_stream: Any = None,
    ) -> str:
        """Lossless oracle prefetch into Tier 2 RAM victim cache (or Tier 1 VRAM if requested).

        Performs NVMe pread and deserialization outside self._lock so background prefetch
        never stalls hot expert lookups while strictly preserving Tier 1 / Tier 2 exclusivity.
        """
        lid, eid = int(layer_id), int(expert_id)
        if not (0 <= lid < self.num_layers and 0 <= eid < self.num_experts_per_layer):
            return "invalid"

        with self._lock:
            self.prefetch_issued += 1
            if eid in self._vram_hot[lid]:
                self.prefetch_hits += 1
                return "vram"
            want_vram = bool(promote_to_vram and self.vram_slot_capacities[lid] > 0)
            if not want_vram and self.victim_cache.contains((lid, eid)):
                self.prefetch_hits += 1
                return "ram_victim"
            if want_vram and self.victim_cache.contains((lid, eid)):
                return self.promote_to_vram(lid, eid)

        # Perform blocking NVMe pread and tensor deserialization outside self._lock.
        raw = self.reader.read_expert_raw(lid, eid)
        exp_promoted: QuantizedExpertFFN | None = None
        if want_vram:
            if cuda_stream is not None and self.device.type == "cuda":
                with torch.cuda.stream(cuda_stream):
                    exp_promoted = deserialize_expert_blob(raw, device=self.device)
                cuda_stream.synchronize()
            else:
                exp_promoted = deserialize_expert_blob(raw, device=self.device)

        with self._lock:
            hot_map = self._vram_hot[lid]
            if eid in hot_map:
                self.victim_cache.remove((lid, eid))
                self.prefetch_hits += 1
                return "vram"
            if want_vram and self.vram_slot_capacities[lid] > 0 and exp_promoted is not None:
                self.victim_cache.remove((lid, eid))
                cap = self.vram_slot_capacities[lid]
                while len(hot_map) >= cap:
                    self._evict_one_from_vram(lid)
                hot_map[eid] = exp_promoted
                self.vram_promotions += 1
                self._rebuild_slot_table(lid)
                return "nvme"
            self.victim_cache.put((lid, eid), raw)
            return "nvme_prefetched"

    def estimate_expert_slot_bytes(self) -> int:
        """Return median aligned byte size of an expert blob in ``experts.mate``."""
        descs = list(self.reader.descriptors().values())
        if not descs:
            return EXPERTS_MATE_ALIGNMENT
        sizes = sorted(d.aligned_bytes for d in descs)
        return int(sizes[len(sizes) // 2])

    def lend_prefill_scratch_bytes(
        self,
        nbytes: int,
        *,
        expert_slot_bytes: int | None = None,
        rimuru_pool: RimuruPagePool | None = None,
    ) -> list[int]:
        """Rimuru prompt-buffer lending: convert idle prefill scratch bytes into extra decode VRAM slots."""
        n = int(nbytes)
        if n < 0:
            raise ValueError(f"nbytes must be non-negative, got {nbytes}")
        slot_bytes = (
            self.estimate_expert_slot_bytes()
            if expert_slot_bytes is None
            else max(1, int(expert_slot_bytes))
        )
        with self._lock:
            extra_total = n // slot_bytes
            if extra_total <= 0:
                return list(self.vram_slot_capacities)

            if rimuru_pool is not None and hasattr(rimuru_pool, "lend_prefill_scratch_bytes"):
                rimuru_pool.lend_prefill_scratch_bytes(n)

            # Compute headroom per layer and distribute extra slots using arrival-slack + loop_count weights.
            cur_total = sum(self.vram_slot_capacities)
            target_caps = allocate_nonuniform_vram_slots(
                num_layers=self.num_layers,
                total_vram_slots=cur_total + extra_total,
                num_experts_per_layer=self.num_experts_per_layer,
                early_layers=self.early_layers,
                early_slack_weight=self.early_slack_weight,
                loop_counts=self.loop_counts,
                min_slots_per_layer=0,
            )
            # Ensure lending is monotonically non-decreasing per layer.
            for lid in range(self.num_layers):
                new_cap = max(self.vram_slot_capacities[lid], target_caps[lid])
                delta = new_cap - self.vram_slot_capacities[lid]
                self._lent_slots_per_layer[lid] += delta
                self.vram_slot_capacities[lid] = new_cap
            self._lent_bytes += n
            return list(self.vram_slot_capacities)

    def reclaim_prefill_scratch_bytes(
        self,
        *,
        rimuru_pool: RimuruPagePool | None = None,
    ) -> int:
        """Reclaim previously lent prefill scratch slots before the next prefill.

        Excess hot experts are cleanly demoted to Tier 2 pinned RAM victim cache
        (strictly lossless, zero dropped experts, exclusivity preserved).
        """
        with self._lock:
            reclaimed = 0
            for lid in range(self.num_layers):
                lent = self._lent_slots_per_layer[lid]
                if lent <= 0:
                    continue
                new_cap = max(0, self.vram_slot_capacities[lid] - lent)
                self.vram_slot_capacities[lid] = new_cap
                self._lent_slots_per_layer[lid] = 0
                reclaimed += lent
                evicted_any = False
                while len(self._vram_hot[lid]) > new_cap:
                    self._evict_one_from_vram(lid)
                    evicted_any = True
                if evicted_any:
                    self._rebuild_slot_table(lid)
            self._lent_bytes = 0
            if rimuru_pool is not None and hasattr(rimuru_pool, "reclaim_prefill_scratch_bytes"):
                rimuru_pool.reclaim_prefill_scratch_bytes()
            return reclaimed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "base_vram_slots": list(self.base_vram_slots),
                "vram_slot_capacities": list(self.vram_slot_capacities),
                "vram_resident_counts": [len(m) for m in self._vram_hot],
                "lent_slots_total": sum(self._lent_slots_per_layer),
                "lent_bytes": self._lent_bytes,
                "vram_hits": self.vram_hits,
                "ram_victim_hits": self.ram_victim_hits,
                "nvme_misses": self.nvme_misses,
                "vram_promotions": self.vram_promotions,
                "vram_evictions": self.vram_evictions,
                "prefetch_issued": self.prefetch_issued,
                "prefetch_hits": self.prefetch_hits,
                "nvme_pread_count": self.reader.pread_count,
                "nvme_bytes_read": self.reader.bytes_read,
                "zero_slot_reserved": self.reserve_zero_slot,
                "victim_cache": self.victim_cache.stats(),
            }


# Dual-Horizon Lossless Oracle Prefetch (Specter + Online Residual Predictor)


class SpecterSpeculativePrefetcher:
    """Horizon 1 (Specter): extract predicted experts for speculative draft tokens ahead of verification."""

    def __init__(self) -> None:
        self.draft_windows_processed = 0
        self.experts_predicted = 0

    def extract_draft_experts(
        self,
        draft_hidden_states: torch.Tensor | Mapping[int, torch.Tensor],
        router_weights_by_layer: Mapping[int, torch.Tensor],
        top_k: int,
    ) -> dict[int, list[int]]:
        """Project draft hidden states against upcoming layer routers to obtain unique expert IDs."""
        if int(top_k) <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        predicted: dict[int, list[int]] = {}
        with torch.no_grad():
            for lid, w_router in sorted(router_weights_by_layer.items()):
                h = (
                    draft_hidden_states[lid]
                    if isinstance(draft_hidden_states, Mapping)
                    else draft_hidden_states
                )
                h2d = h.detach().reshape(-1, h.shape[-1]).to(dtype=torch.float32)
                w = w_router.detach().to(device=h2d.device, dtype=torch.float32)
                logits = F.linear(h2d, w)
                k_eff = min(int(top_k), int(logits.shape[-1]))
                top_ids = torch.topk(logits, k=k_eff, dim=-1).indices
                uniq = sorted({int(v) for v in top_ids.detach().cpu().reshape(-1).tolist()})
                predicted[int(lid)] = uniq
                self.experts_predicted += len(uniq)
        self.draft_windows_processed += 1
        return predicted


class LearnedResidualLookaheadPredictor:
    """Horizon 2: Compact online rank-r SGD residual lookahead predictor (~5.1 MB at 48L H=2560 E=512 r=16).

    Predicts layer ``L + h`` (e.g. ``h in {1, 2}``) top-K experts directly from layer ``L``'s
    residual stream ``x_L`` and updates online via multi-positive softmax CE SGD from observed routes.
    Strictly prefetch-only: never modifies routing decisions.
    """

    def __init__(
        self,
        num_layers: int,
        hidden_dim: int,
        num_experts: int,
        *,
        rank: int = 16,
        horizons: Sequence[int] = (1, 2),
        lr: float = 0.05,
        weight_decay: float = 1e-4,
        storage_dtype: torch.dtype = torch.float16,
        seed: int = 0,
    ) -> None:
        if int(num_layers) <= 0 or int(hidden_dim) <= 0 or int(num_experts) <= 0:
            raise ValueError("num_layers, hidden_dim, and num_experts must be positive")
        if int(rank) <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.num_layers = int(num_layers)
        self.hidden_dim = int(hidden_dim)
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.horizons = tuple(sorted({int(h) for h in horizons if int(h) > 0}))
        if not self.horizons:
            raise ValueError("horizons must contain at least one positive layer offset")
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.storage_dtype = storage_dtype

        gen = torch.Generator().manual_seed(int(seed))
        self._w_down: dict[tuple[int, int], torch.Tensor] = {}
        self._w_up: dict[tuple[int, int], torch.Tensor] = {}
        self._bias: dict[tuple[int, int], torch.Tensor] = {}

        scale_down = 1.0 / math.sqrt(float(self.hidden_dim))
        scale_up = 1.0 / math.sqrt(float(self.rank))
        for lid in range(self.num_layers):
            for h in self.horizons:
                if lid + h >= self.num_layers:
                    continue
                wd = (
                    torch.randn((self.rank, self.hidden_dim), generator=gen, dtype=torch.float32)
                    * scale_down
                )
                wu = (
                    torch.randn((self.num_experts, self.rank), generator=gen, dtype=torch.float32)
                    * scale_up
                )
                b = torch.zeros((self.num_experts,), dtype=torch.float32)
                self._w_down[(lid, h)] = wd.to(dtype=storage_dtype)
                self._w_up[(lid, h)] = wu.to(dtype=storage_dtype)
                self._bias[(lid, h)] = b.to(dtype=storage_dtype)

        self.update_steps = 0
        self.predictions_made = 0

    @staticmethod
    def estimate_footprint_bytes(
        num_layers: int,
        hidden_dim: int,
        num_experts: int,
        *,
        rank: int = 16,
        horizons: Sequence[int] = (1,),
        dtype_bytes: int = 2,
    ) -> int:
        """Analytically compute total predictor parameter footprint in bytes."""
        total_heads = sum(max(0, int(num_layers) - int(h)) for h in horizons)
        params_per_head = int(rank) * int(hidden_dim) + int(num_experts) * int(rank) + int(num_experts)
        return total_heads * params_per_head * int(dtype_bytes)

    def parameter_bytes(self) -> int:
        """Return exact in-memory byte footprint of all predictor tensors."""
        total = 0
        for d in (self._w_down, self._w_up, self._bias):
            for t in d.values():
                total += t.numel() * t.element_size()
        return total

    def has_head(self, layer_id: int, horizon: int = 1) -> bool:
        return (int(layer_id), int(horizon)) in self._w_down

    def predict_logits(
        self,
        layer_id: int,
        x_residual: torch.Tensor,
        *,
        horizon: int = 1,
    ) -> torch.Tensor:
        key = (int(layer_id), int(horizon))
        if key not in self._w_down:
            raise KeyError(f"no lookahead head for layer_id={layer_id}, horizon={horizon}")
        x2d = x_residual.detach().to(device="cpu", dtype=torch.float32).reshape(-1, self.hidden_dim)
        # Unit-normalize residual rows to stabilize online SGD magnitudes across layers.
        x_norm = F.normalize(x2d, p=2, dim=-1, eps=1e-6)
        wd = self._w_down[key].to(dtype=torch.float32)
        wu = self._w_up[key].to(dtype=torch.float32)
        b = self._bias[key].to(dtype=torch.float32)
        z = F.linear(x_norm, wd)
        return F.linear(z, wu, b)

    def predict_topk(
        self,
        layer_id: int,
        x_residual: torch.Tensor,
        top_k: int,
        *,
        horizon: int = 1,
    ) -> torch.Tensor:
        logits = self.predict_logits(layer_id, x_residual, horizon=horizon)
        k_eff = min(int(top_k), self.num_experts)
        self.predictions_made += 1
        return torch.topk(logits, k=k_eff, dim=-1).indices

    def online_update(
        self,
        layer_id: int,
        x_residual: torch.Tensor,
        actual_expert_ids: torch.Tensor | Sequence[Sequence[int]] | Sequence[int],
        *,
        horizon: int = 1,
        lr: float | None = None,
    ) -> float:
        """Run one online SGD step updating (W_down, W_up, bias) via multi-positive softmax CE."""
        key = (int(layer_id), int(horizon))
        if key not in self._w_down:
            raise KeyError(f"no lookahead head for layer_id={layer_id}, horizon={horizon}")
        step_lr = self.lr if lr is None else float(lr)

        x2d = x_residual.detach().to(device="cpu", dtype=torch.float32).reshape(-1, self.hidden_dim)
        batch_m = int(x2d.shape[0])
        x_norm = F.normalize(x2d, p=2, dim=-1, eps=1e-6)

        targets = torch.zeros((batch_m, self.num_experts), dtype=torch.float32)
        if isinstance(actual_expert_ids, torch.Tensor):
            ids_t = actual_expert_ids.detach().cpu()
            if ids_t.ndim == 1:
                ids_t = ids_t.unsqueeze(0)
            for m in range(min(batch_m, int(ids_t.shape[0]))):
                for eid in ids_t[m].tolist():
                    if 0 <= int(eid) < self.num_experts:
                        targets[m, int(eid)] = 1.0
        else:
            if batch_m == 1 and actual_expert_ids and isinstance(actual_expert_ids[0], int):
                rows = [actual_expert_ids]
            else:
                rows = actual_expert_ids  # type: ignore[assignment]
            for m, row in enumerate(rows):
                if m >= batch_m:
                    break
                for eid in row:  # type: ignore[union-attr]
                    if 0 <= int(eid) < self.num_experts:
                        targets[m, int(eid)] = 1.0

        row_sums = targets.sum(dim=-1, keepdim=True)
        target_dist = targets / row_sums.clamp_min(1.0)
        valid_rows = (row_sums.squeeze(-1) > 0).to(dtype=torch.float32)

        wd = self._w_down[key].to(dtype=torch.float32)
        wu = self._w_up[key].to(dtype=torch.float32)
        b = self._bias[key].to(dtype=torch.float32)

        with torch.no_grad():
            z = F.linear(x_norm, wd)               # [M, r]
            logits = F.linear(z, wu, b)            # [M, E]
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            per_row_loss = -(target_dist * log_probs).sum(dim=-1) * valid_rows
            denom = float(valid_rows.sum().item())
            loss = float((per_row_loss.sum() / max(1.0, denom)).item())

            inv_m = 1.0 / max(1.0, denom)
            dlogits = (probs - target_dist) * valid_rows.unsqueeze(-1) * inv_m

            grad_wu = dlogits.T @ z                # [E, r]
            grad_b = dlogits.sum(dim=0)            # [E]
            dz = dlogits @ wu                      # [M, r]
            grad_wd = dz.T @ x_norm                # [r, H]

            grad_wu.clamp_(-2.0, 2.0)
            grad_wd.clamp_(-2.0, 2.0)
            grad_b.clamp_(-2.0, 2.0)

            wd = wd * (1.0 - step_lr * self.weight_decay) - step_lr * grad_wd
            wu = wu * (1.0 - step_lr * self.weight_decay) - step_lr * grad_wu
            b = b - step_lr * grad_b

            self._w_down[key] = wd.to(dtype=self.storage_dtype)
            self._w_up[key] = wu.to(dtype=self.storage_dtype)
            self._bias[key] = b.to(dtype=self.storage_dtype)
            self.update_steps += 1
        return loss


class _AsyncPrefetchWorker:
    """Non-blocking background prefetch worker with a bounded priority queue.

    ``submit()`` only touches a dedicated tiny queue lock and NEVER acquires
    ``ThreeTierExpertStore._lock``, preventing hot-path stalls or lock inversions.
    """

    def __init__(
        self,
        store: ThreeTierExpertStore,
        *,
        max_queue_size: int = 256,
    ) -> None:
        self.store = store
        self.max_queue_size = max(1, int(max_queue_size))
        self._pq_lock = threading.Lock()
        self._pq_cond = threading.Condition(self._pq_lock)
        self._heap: list[tuple[float, int, int, int, bool]] = []
        self._queued_keys: set[tuple[int, int]] = set()
        self._seq = 0
        self._in_flight = False
        self._stop = False
        self._cuda_stream: Any = None
        if store.device.type == "cuda" and torch.cuda.is_available():
            self._cuda_stream = torch.cuda.Stream(device=store.device)

        self.submitted = 0
        self.completed = 0
        self.dropped_full = 0
        self.errors = 0

        self._thread: threading.Thread | None = threading.Thread(
            target=self._worker_loop,
            name="mate_async_prefetch",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        layer_id: int,
        expert_id: int,
        *,
        priority: float = 0.0,
        promote_to_vram: bool = False,
    ) -> bool:
        """Enqueue a prefetch request without blocking on store._lock."""
        lid, eid = int(layer_id), int(expert_id)
        key = (lid, eid)
        with self._pq_cond:
            if self._stop:
                return False
            if key in self._queued_keys:
                return False
            if len(self._heap) >= self.max_queue_size:
                self.dropped_full += 1
                return False
            self._seq += 1
            heapq.heappush(self._heap, (float(priority), self._seq, lid, eid, bool(promote_to_vram)))
            self._queued_keys.add(key)
            self.submitted += 1
            self._pq_cond.notify()
            return True

    def _worker_loop(self) -> None:
        while True:
            with self._pq_cond:
                while not self._heap and not self._stop:
                    self._pq_cond.wait(timeout=0.05)
                if self._stop:
                    return
                _prio, _seq, lid, eid, promote = heapq.heappop(self._heap)
                self._queued_keys.discard((lid, eid))
                self._in_flight = True

            try:
                self.store.prefetch_expert(
                    lid,
                    eid,
                    promote_to_vram=promote,
                    cuda_stream=self._cuda_stream,
                )
            except (RuntimeError, OSError, KeyError):
                with self._pq_cond:
                    self.errors += 1
            finally:
                with self._pq_cond:
                    self.completed += 1
                    self._in_flight = False
                    if not self._heap:
                        self._pq_cond.notify_all()

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait until all queued prefetches finish (returns False on timeout)."""
        deadline = time.perf_counter() + max(0.0, float(timeout))
        with self._pq_cond:
            while (self._heap or self._in_flight) and not self._stop:
                rem = deadline - time.perf_counter()
                if rem <= 0.0:
                    return False
                self._pq_cond.wait(timeout=min(0.02, rem))
            return True

    def pending_count(self) -> int:
        with self._pq_lock:
            return len(self._heap) + (1 if self._in_flight else 0)

    def close(self, timeout: float = 2.0) -> None:
        thread: threading.Thread | None
        with self._pq_cond:
            self._stop = True
            self._heap.clear()
            self._queued_keys.clear()
            self._pq_cond.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)


class DualHorizonOraclePrefetcher:
    """Combines Horizon 1 (Specter draft lookahead) + Horizon 2 (online residual lookahead).

    Supports SP-MoE cutoff-layer slack gating and an optional non-blocking background
    prefetch worker thread that never stalls ``ThreeTierExpertStore._lock``.
    """

    def __init__(
        self,
        store: ThreeTierExpertStore,
        *,
        specter: SpecterSpeculativePrefetcher | None = None,
        residual_predictor: LearnedResidualLookaheadPredictor | None = None,
        async_worker: bool = False,
        max_queue_size: int = 256,
    ) -> None:
        self.store = store
        self.specter = specter or SpecterSpeculativePrefetcher()
        self.residual_predictor = residual_predictor
        self._max_queue_size = max(1, int(max_queue_size))
        self._async_worker: _AsyncPrefetchWorker | None = (
            _AsyncPrefetchWorker(store, max_queue_size=self._max_queue_size)
            if async_worker
            else None
        )
        self.slack_skipped_layers = 0
        self.slack_scheduled_experts = 0

    def _ensure_async_worker(self) -> _AsyncPrefetchWorker:
        if self._async_worker is None:
            self._async_worker = _AsyncPrefetchWorker(
                self.store, max_queue_size=self._max_queue_size
            )
        return self._async_worker

    def evaluate_cutoff_slack_gate(
        self,
        predicted_by_layer: Mapping[int, Sequence[int]],
        *,
        current_layer: int = -1,
        draft_remaining_ms: float = 0.0,
        layer_compute_ms: float = 0.5,
        pcie_ms_per_expert: float = 0.25,
        cutoff_layer: int | None = None,
    ) -> tuple[dict[int, list[int]], int]:
        """SP-MoE cutoff-layer slack gate: keep only layers with positive PCIe transfer slack.

        For each layer ``lid`` in ascending order, computes available compute slack
        ``window_ms = draft_remaining_ms + max(0, lid - current_layer) * layer_compute_ms``.
        Layers where remaining slack after earlier queued layers is less than
        ``pcie_ms_per_expert`` (or beyond ``cutoff_layer``) are skipped so prefetching
        never contends with active PCIe transfers.
        """
        eff_pcie_ms = max(1e-6, float(pcie_ms_per_expert))
        eff_layer_ms = max(0.0, float(layer_compute_ms))
        cur_l = int(current_layer)
        cum_transfer_ms = 0.0
        allowed: dict[int, list[int]] = {}
        skipped_layers = 0

        for lid in sorted(int(k) for k in predicted_by_layer.keys()):
            if not (0 <= lid < self.store.num_layers):
                continue
            cold_eids = [
                int(eid)
                for eid in predicted_by_layer[lid]
                if 0 <= int(eid) < self.store.num_experts_per_layer
                and not self.store.is_vram_hot_fast(lid, int(eid))
            ]
            if not cold_eids:
                continue
            if cutoff_layer is not None and lid > int(cutoff_layer):
                skipped_layers += 1
                continue
            layers_ahead = max(0, lid - cur_l)
            window_ms = float(draft_remaining_ms) + float(layers_ahead) * eff_layer_ms
            avail_slack_ms = window_ms - cum_transfer_ms
            if avail_slack_ms < eff_pcie_ms:
                skipped_layers += 1
                continue
            max_fetch = int(avail_slack_ms // eff_pcie_ms)
            if max_fetch <= 0:
                skipped_layers += 1
                continue
            # Prioritize higher K=4 inertial utility experts within each layer's slack budget.
            ranked = sorted(
                set(cold_eids),
                key=lambda e: (-self.store.expert_utility(lid, e), e),
            )
            chosen = ranked[:max_fetch]
            allowed[lid] = chosen
            cum_transfer_ms += float(len(chosen)) * eff_pcie_ms

        return allowed, skipped_layers

    def prefetch_from_speculative_draft(
        self,
        draft_hidden_states: torch.Tensor | Mapping[int, torch.Tensor],
        router_weights_by_layer: Mapping[int, torch.Tensor],
        top_k: int,
        *,
        promote_to_vram: bool = False,
        async_prefetch: bool | None = None,
        apply_slack_gate: bool = False,
        current_layer: int = -1,
        draft_remaining_ms: float = 0.0,
        layer_compute_ms: float = 0.5,
        pcie_ms_per_expert: float = 0.25,
        cutoff_layer: int | None = None,
    ) -> dict[int, list[int]]:
        """Horizon 1: prefetch predicted cold experts for draft tokens ahead of verification."""
        predicted = self.specter.extract_draft_experts(
            draft_hidden_states, router_weights_by_layer, top_k=top_k
        )
        if apply_slack_gate:
            to_fetch, skipped = self.evaluate_cutoff_slack_gate(
                predicted,
                current_layer=current_layer,
                draft_remaining_ms=draft_remaining_ms,
                layer_compute_ms=layer_compute_ms,
                pcie_ms_per_expert=pcie_ms_per_expert,
                cutoff_layer=cutoff_layer,
            )
            self.slack_skipped_layers += skipped
        else:
            to_fetch = predicted

        use_async = (
            bool(async_prefetch)
            if async_prefetch is not None
            else (self._async_worker is not None)
        )
        if use_async:
            worker = self._ensure_async_worker()
            for lid, eids in sorted(to_fetch.items()):
                for eid in eids:
                    if not self.store.is_vram_hot_fast(lid, eid):
                        prio = float(lid) - 0.1 * float(self.store.expert_utility(lid, eid))
                        if worker.submit(
                            lid, eid, priority=prio, promote_to_vram=promote_to_vram
                        ):
                            self.slack_scheduled_experts += 1
        else:
            for lid, eids in to_fetch.items():
                for eid in eids:
                    if not self.store.is_vram_hot_fast(lid, eid):
                        self.store.prefetch_expert(lid, eid, promote_to_vram=promote_to_vram)
                        self.slack_scheduled_experts += 1
        return to_fetch if apply_slack_gate else predicted

    def prefetch_from_residual(
        self,
        layer_id: int,
        x_residual: torch.Tensor,
        top_k: int,
        *,
        promote_to_vram: bool = False,
        async_prefetch: bool | None = None,
    ) -> dict[int, list[int]]:
        """Horizon 2: forecast L+h experts from layer L's residual stream and prefetch cold targets."""
        if self.residual_predictor is None:
            return {}
        scheduled: dict[int, list[int]] = {}
        use_async = (
            bool(async_prefetch)
            if async_prefetch is not None
            else (self._async_worker is not None)
        )
        worker = self._ensure_async_worker() if use_async else None
        for h in self.residual_predictor.horizons:
            target_layer = int(layer_id) + h
            if not self.residual_predictor.has_head(layer_id, horizon=h):
                continue
            pred_ids = self.residual_predictor.predict_topk(
                layer_id, x_residual, top_k=top_k, horizon=h
            )
            uniq = sorted({int(v) for v in pred_ids.detach().cpu().reshape(-1).tolist()})
            scheduled[target_layer] = uniq
            for eid in uniq:
                if not self.store.is_vram_hot_fast(target_layer, eid):
                    if worker is not None:
                        prio = float(target_layer) - 0.1 * float(
                            self.store.expert_utility(target_layer, eid)
                        )
                        worker.submit(
                            target_layer, eid, priority=prio, promote_to_vram=promote_to_vram
                        )
                    else:
                        self.store.prefetch_expert(
                            target_layer, eid, promote_to_vram=promote_to_vram
                        )
        return scheduled

    def flush(self, timeout: float = 2.0) -> bool:
        if self._async_worker is None:
            return True
        return self._async_worker.flush(timeout=timeout)

    def close(self) -> None:
        if self._async_worker is not None:
            self._async_worker.close()
            self._async_worker = None


# Single-CUDA-Graph Doorbell + 3-Way Strictly-Lossless Co-Execution Engine


class DoorbellOffloadEngine:
    """Strictly-lossless 3-tier MoE offload engine with GPU Doorbell KICK/WAIT and PSR merge.

    Execution sequence per MoE layer:
      1. KICK: write unique cold misses into the host-mapped pinned mailbox BEFORE
         VRAM-resident Shared + Hot Expert compute.
      2. OVERLAP:
           - Main stream: Shared Expert + VRAM-hot routed experts.
           - Background/overlapped cold servicer: resolves cold misses via Tier 2
             (RAM Victim) -> Tier 3 (single 4 KiB-aligned pread from ``experts.mate``),
             partitions cold misses using MoE-SpAc verify-batch multiplicity ``f_{l,e}``
             plus K=4 inertial utility / FreeToken ``q*`` across PCIe DMA->GPU and
             CPU Mojo HRQ (zero expert dropping, zero stand-in substitution!), and
             publishes ``done_seq = kick_seq``.
      3. WAIT: poll ``mailbox[done_seq]`` until ``done_seq >= kick_seq``.
      4. PSR MERGE: merge hot + PCIe + CPU partials + shared output in strictly ascending
         logical ``expert_id`` order -> ``0.000e+00`` max abs diff vs 100% resident MoE.
    """

    def __init__(
        self,
        store: ThreeTierExpertStore,
        *,
        co_executor: FreeTokenCoExecutor | None = None,
        max_misses_per_layer: int = 64,
        async_doorbell_worker: bool = True,
        async_prefetch_worker: bool = True,
        adaptive_q_star: bool = True,
        promote_cold_on_miss: bool = False,
        promote_multi_hit_to_vram: bool = True,
        multiplicity_routing: bool = True,
        multi_hit_threshold: int = 2,
        layer_compute_ms_default: float = 0.5,
        cascade_breakeven_accept_rate: float = 0.25,
        cascade_min_observations: int = 4,
        cascade_min_hot_coverage: float = 0.05,
        prefetcher: DualHorizonOraclePrefetcher | None = None,
        ostinato_zero_pcie_copy: bool = False,
    ) -> None:
        self.store = store
        self.co_executor = co_executor or FreeTokenCoExecutor()
        self.max_misses_per_layer = max(1, int(max_misses_per_layer))
        self.async_doorbell_worker = bool(async_doorbell_worker)
        self.async_prefetch_worker = bool(async_prefetch_worker)
        self.adaptive_q_star = bool(adaptive_q_star)
        self.promote_cold_on_miss = bool(promote_cold_on_miss)
        self.promote_multi_hit_to_vram = bool(promote_multi_hit_to_vram)
        self.multiplicity_routing = bool(multiplicity_routing)
        self.multi_hit_threshold = max(2, int(multi_hit_threshold))
        self.layer_compute_ms_default = max(0.0, float(layer_compute_ms_default))
        self.cascade_breakeven_accept_rate = float(cascade_breakeven_accept_rate)
        self.cascade_min_observations = max(1, int(cascade_min_observations))
        self.cascade_min_hot_coverage = float(cascade_min_hot_coverage)
        self.prefetcher = prefetcher
        self.ostinato_zero_pcie_copy = bool(ostinato_zero_pcie_copy)
        self._specter = (
            prefetcher.specter if prefetcher is not None else SpecterSpeculativePrefetcher()
        )

        self.mailboxes: list[torch.Tensor] = [
            alloc_doorbell_mailbox(
                max_misses=self.max_misses_per_layer,
                device="cpu",
                pinned=(store.device.type == "cuda"),
            )
            for _ in range(store.num_layers)
        ]

        # Live EWMA per-expert timings (microseconds) for adaptive q* and tier_cost_summary().
        self._q_star_current = self.co_executor.q_star
        self._hot_us_per_exp = 0.0
        self._pcie_us_per_exp = 0.0
        self._cpu_us_per_exp = 0.0
        self._nvme_us_per_exp = 0.0
        self._layer_compute_ms_ewma = 0.0
        self._nvme_miss_rate_ewma = 0.25

        self.total_steps = 0
        self.total_kicks = 0
        self.total_zero_miss_fast_paths = 0
        self.total_hot_routes = 0
        self.total_pcie_cold_routes = 0
        self.total_cpu_cold_routes = 0
        self.total_multi_hit_promotions = 0
        self.total_single_hit_cpu_routes = 0
        self.total_prefetch_scheduled = 0
        self.total_prefetch_slack_skipped = 0
        self.total_draft_resident_only_steps = 0
        self.total_ostinato_zero_pcie_steps = 0
        self.last_unique_experts = 0
        self._last_draft_predicted_experts: dict[int, list[int]] = {}
        self._last_cold_partition: dict[str, list[int]] = {"pcie": [], "cpu": []}

        # Cascade break-even auto-gate state for Mode 3A VRAM-hot-only self-drafting.
        self._cascade_ema_accept = 0.5
        self._cascade_observations = 0
        self._cascade_auto_disabled = False
        self._draft_mode_local = threading.local()

        # Non-blocking async prefetch worker thread + queue (never stalls store._lock).
        self._prefetch_worker: _AsyncPrefetchWorker | None = (
            _AsyncPrefetchWorker(store, max_queue_size=256)
            if self.async_prefetch_worker
            else None
        )

        # Optional background doorbell servicer thread overlapping cold miss servicing with hot compute.
        self._worker_lock = threading.Lock()
        self._worker_cond = threading.Condition(self._worker_lock)
        self._pending_task: dict[str, Any] | None = None
        self._pending_result: dict[str, Any] | None = None
        self._worker_stop = False
        self._worker_thread: threading.Thread | None = None
        if self.async_doorbell_worker:
            self._worker_thread = threading.Thread(
                target=self._doorbell_worker_loop,
                name="mate_doorbell_servicer",
                daemon=True,
            )
            self._worker_thread.start()

    @property
    def q_star(self) -> float:
        return float(self._q_star_current)

    @property
    def in_draft_resident_mode(self) -> bool:
        return bool(getattr(self._draft_mode_local, "depth", 0) > 0)

    @contextmanager
    def draft_resident_context(self) -> Iterator[None]:
        """Thread-local guard marking Mode 3A VRAM-hot-only drafting scope."""
        depth = int(getattr(self._draft_mode_local, "depth", 0))
        self._draft_mode_local.depth = depth + 1
        try:
            yield
        finally:
            self._draft_mode_local.depth = depth

    def observe_draft_acceptance(self, k_drafted: int, n_accepted: int) -> None:
        """Update Cascade break-even auto-gate from observed Mode 3A draft acceptance."""
        k = max(0, int(k_drafted))
        if k <= 0:
            return
        acc = max(0, min(k, int(n_accepted)))
        reached = min(k, acc + 1)
        rate = float(acc) / float(max(1, reached))
        alpha = 0.25
        self._cascade_ema_accept = (
            rate
            if self._cascade_observations == 0
            else (1.0 - alpha) * self._cascade_ema_accept + alpha * rate
        )
        self._cascade_observations += 1
        if (
            self._cascade_observations >= self.cascade_min_observations
            and self._cascade_ema_accept < self.cascade_breakeven_accept_rate
        ):
            self._cascade_auto_disabled = True

    def cascade_draft_gate_open(self) -> bool:
        """Return True when Mode 3A VRAM-hot-only self-drafting clears Cascade break-even."""
        if self._cascade_auto_disabled:
            return False
        if self.store.vram_hot_coverage() < self.cascade_min_hot_coverage:
            return False
        if self._cascade_observations >= self.cascade_min_observations:
            return self._cascade_ema_accept >= self.cascade_breakeven_accept_rate
        return True

    def reset_cascade_gate(self) -> None:
        self._cascade_ema_accept = 0.5
        self._cascade_observations = 0
        self._cascade_auto_disabled = False

    def tier_cost_summary(self) -> dict[str, float]:
        """Export live per-expert tier latencies (ms) for AdaptiveMBudgetController / router."""
        slot_bytes = float(max(EXPERTS_MATE_ALIGNMENT, self.store.estimate_expert_slot_bytes()))
        gpu_gbps = max(1.0, float(self.co_executor.gpu_gbps))
        pcie_gbps = max(1.0, float(self.co_executor.pcie_gbps))
        cpu_gbps = max(1.0, float(self.co_executor.cpu_hrq_gbps))

        fallback_hot_ms = max(1e-4, slot_bytes / (gpu_gbps * 1e6))
        fallback_pcie_ms = max(1e-4, slot_bytes / (pcie_gbps * 1e6))
        fallback_cpu_ms = max(1e-4, slot_bytes / (cpu_gbps * 1e6))
        # Analytical NVMe Gen4 fallback (~5 GB/s effective random 4K-aligned pread).
        fallback_nvme_ms = max(1e-4, slot_bytes / (5.0 * 1e6))

        hot_ms = (self._hot_us_per_exp / 1000.0) if self._hot_us_per_exp > 0.0 else fallback_hot_ms
        pcie_ms = (self._pcie_us_per_exp / 1000.0) if self._pcie_us_per_exp > 0.0 else fallback_pcie_ms
        cpu_ms = (self._cpu_us_per_exp / 1000.0) if self._cpu_us_per_exp > 0.0 else fallback_cpu_ms
        nvme_ms = (self._nvme_us_per_exp / 1000.0) if self._nvme_us_per_exp > 0.0 else fallback_nvme_ms

        q = float(self._q_star_current)
        co_exec_ms = q * pcie_ms + (1.0 - q) * cpu_ms
        cold_miss_ms = max(co_exec_ms, min(pcie_ms, cpu_ms)) + self._nvme_miss_rate_ewma * nvme_ms
        return {
            "hot_ms": float(hot_ms),
            "pcie_ms": float(pcie_ms),
            "cpu_hrq_ms": float(cpu_ms),
            "cold_miss_ms": float(cold_miss_ms),
        }

    def schedule_speculative_prefetch(
        self,
        draft_hidden_states: torch.Tensor | Mapping[int, torch.Tensor] | None = None,
        router_weights_by_layer: Mapping[int, torch.Tensor] | None = None,
        *,
        top_k: int = 2,
        predicted_experts_by_layer: Mapping[int, Sequence[int]] | None = None,
        current_layer: int = -1,
        draft_remaining_ms: float = 0.0,
        layer_compute_ms: float | None = None,
        pcie_ms_per_expert: float | None = None,
        promote_to_vram: bool = False,
        cutoff_layer: int | None = None,
    ) -> dict[int, list[int]]:
        """Non-blocking SP-MoE slack-gated speculative prefetch ahead of verify_tokens.

        Never acquires ``self.store._lock`` on the calling thread.
        """
        if predicted_experts_by_layer is not None:
            predicted: dict[int, list[int]] = {
                int(lid): sorted({int(e) for e in eids})
                for lid, eids in predicted_experts_by_layer.items()
            }
        elif draft_hidden_states is not None and router_weights_by_layer is not None:
            predicted = self._specter.extract_draft_experts(
                draft_hidden_states, router_weights_by_layer, top_k=max(1, int(top_k))
            )
        elif self._last_draft_predicted_experts:
            predicted = {
                lid: list(eids) for lid, eids in self._last_draft_predicted_experts.items()
            }
        else:
            return {}

        costs = self.tier_cost_summary()
        eff_layer_ms = (
            float(layer_compute_ms)
            if layer_compute_ms is not None
            else (
                self._layer_compute_ms_ewma
                if self._layer_compute_ms_ewma > 0.0
                else self.layer_compute_ms_default
            )
        )
        eff_pcie_ms = (
            float(pcie_ms_per_expert)
            if pcie_ms_per_expert is not None
            else max(1e-4, costs["pcie_ms"])
        )

        gate_owner = self.prefetcher or DualHorizonOraclePrefetcher(
            self.store, specter=self._specter, async_worker=False
        )
        allowed, skipped_layers = gate_owner.evaluate_cutoff_slack_gate(
            predicted,
            current_layer=current_layer,
            draft_remaining_ms=draft_remaining_ms,
            layer_compute_ms=eff_layer_ms,
            pcie_ms_per_expert=eff_pcie_ms,
            cutoff_layer=cutoff_layer,
        )
        self.total_prefetch_slack_skipped += skipped_layers

        if self._prefetch_worker is None:
            self._prefetch_worker = _AsyncPrefetchWorker(self.store, max_queue_size=256)

        scheduled: dict[int, list[int]] = {}
        for lid, eids in sorted(allowed.items()):
            enq: list[int] = []
            for eid in eids:
                prio = float(lid) - 0.1 * float(self.store.expert_utility(lid, eid))
                if self._prefetch_worker.submit(
                    lid, eid, priority=prio, promote_to_vram=promote_to_vram
                ):
                    enq.append(eid)
                    self.total_prefetch_scheduled += 1
            if enq:
                scheduled[lid] = enq
        return scheduled

    def flush_prefetch_queue(self, timeout: float = 2.0) -> bool:
        ok = True
        if self._prefetch_worker is not None:
            ok = self._prefetch_worker.flush(timeout=timeout) and ok
        if self.prefetcher is not None:
            ok = self.prefetcher.flush(timeout=timeout) and ok
        return ok

    def _update_adaptive_q_star(
        self,
        n_pcie: int,
        pcie_sec: float,
        n_cpu: int,
        cpu_sec: float,
    ) -> None:
        alpha = 0.2
        if n_pcie > 0 and pcie_sec > 0.0:
            pcie_us = (pcie_sec * 1e6) / float(n_pcie)
            self._pcie_us_per_exp = (
                pcie_us
                if self._pcie_us_per_exp == 0.0
                else (1.0 - alpha) * self._pcie_us_per_exp + alpha * pcie_us
            )
        if n_cpu > 0 and cpu_sec > 0.0:
            cpu_us = (cpu_sec * 1e6) / float(n_cpu)
            self._cpu_us_per_exp = (
                cpu_us
                if self._cpu_us_per_exp == 0.0
                else (1.0 - alpha) * self._cpu_us_per_exp + alpha * cpu_us
            )
        if not self.adaptive_q_star or n_pcie <= 0 or n_cpu <= 0:
            return
        # Equalize wall times: q * t_pcie = (1 - q) * t_cpu => q* = t_cpu / (t_pcie + t_cpu).
        denom = self._pcie_us_per_exp + self._cpu_us_per_exp
        if denom > 0.0:
            q_new = self._cpu_us_per_exp / denom
            self._q_star_current = max(0.0, min(1.0, q_new))

    def _partition_cold_misses(
        self,
        layer_id: int,
        miss_eids: Sequence[int],
        ids_cpu: list[list[int]],
    ) -> tuple[list[int], list[int], list[int], int]:
        """MoE-SpAc verify-batch multiplicity + K=4 inertial utility cold partitioning.

        For a multi-token verify batch (M >= 2), cold experts hit >= multi_hit_threshold
        times amortize a single PCIe DMA->GPU transfer and are DMA-promoted, while 1-hit
        cold experts run on CPU Mojo HRQ with zero PCIe weight transfer. For M == 1,
        ranks cold misses by K=4 inertial utility and splits via adaptive FreeToken q*.
        """
        batch_m = len(ids_cpu)
        miss_set = set(int(e) for e in miss_eids)
        if self.ostinato_zero_pcie_copy:
            self.total_ostinato_zero_pcie_steps += 1
            cpu_eids_list = sorted(miss_set)
            return [], cpu_eids_list, [], len(cpu_eids_list)

        mult: dict[int, int] = {eid: 0 for eid in miss_set}
        for row in ids_cpu:
            for eid_raw in row:
                ei = int(eid_raw)
                if ei in mult:
                    mult[ei] += 1

        if self.multiplicity_routing and batch_m >= 2:
            multi_hit = [
                eid for eid in miss_set if mult[eid] >= self.multi_hit_threshold
            ]
            single_hit = [
                eid for eid in miss_set if mult[eid] < self.multi_hit_threshold
            ]
            pcie_eids_list = sorted(
                multi_hit,
                key=lambda e: (-mult[e], -self.store.expert_utility(layer_id, e), e),
            )
            cpu_eids_list = sorted(
                single_hit,
                key=lambda e: (-self.store.expert_utility(layer_id, e), e),
            )
            return pcie_eids_list, cpu_eids_list, list(pcie_eids_list), len(cpu_eids_list)

        ranked_misses = sorted(
            miss_set,
            key=lambda e: (-self.store.expert_utility(layer_id, e), e),
        )
        pcie_eids_list, cpu_eids_list = self.co_executor.split_cold_experts(
            ranked_misses, q_star=self._q_star_current
        )
        return pcie_eids_list, cpu_eids_list, [], 0

    def _service_cold_misses(
        self,
        layer_id: int,
        mailbox: torch.Tensor,
        kick_seq: int,
        x_f32_cpu: torch.Tensor,
        ids_cpu: list[list[int]],
        weights_cpu: list[list[float]],
        target_device: torch.device,
    ) -> dict[str, Any]:
        """Resolve all cold misses in mailbox via Tier 2/3 + MoE-SpAc / FreeToken split (100% lossless)."""
        _mb_seq, _mb_layer, miss_eids = read_mailbox_misses(mailbox)
        batch_m = int(x_f32_cpu.shape[0])
        hidden_dim = int(x_f32_cpu.shape[1])
        top_k = len(ids_cpu[0]) if batch_m > 0 else 0

        if not miss_eids:
            complete_mailbox_seq(mailbox, kick_seq)
            return {
                "pcie_partials": None,
                "pcie_eids": None,
                "pcie_weights": None,
                "cpu_partials": None,
                "cpu_eids": None,
                "cpu_weights": None,
                "pcie_eids_list": [],
                "cpu_eids_list": [],
                "multi_hit_eids": [],
                "n_single_hit_cpu": 0,
            }

        # Partition ALL unique cold misses strictly between PCIe DMA->GPU and CPU Mojo HRQ.
        pcie_eids_list, cpu_eids_list, multi_hit_eids, n_single_hit_cpu = (
            self._partition_cold_misses(layer_id, miss_eids, ids_cpu)
        )
        pcie_set = set(pcie_eids_list)
        cpu_set = set(cpu_eids_list)

        pcie_partials = torch.zeros((batch_m, top_k, hidden_dim), dtype=torch.float32, device=target_device)
        pcie_eids_t = torch.full((batch_m, top_k), -1, dtype=torch.int32, device=target_device)
        pcie_w_t = torch.zeros((batch_m, top_k), dtype=torch.float32, device=target_device)

        cpu_partials = torch.zeros((batch_m, top_k, hidden_dim), dtype=torch.float32, device="cpu")
        cpu_eids_t = torch.full((batch_m, top_k), -1, dtype=torch.int32, device="cpu")
        cpu_w_t = torch.zeros((batch_m, top_k), dtype=torch.float32, device="cpu")

        # Resolve cold experts from Tier 2 (RAM victim) -> Tier 3 (single 4 KiB-aligned pread).
        resolved_experts: dict[int, QuantizedExpertFFN] = {}
        n_nvme_resolved = 0
        nvme_sec_total = 0.0
        for eid in miss_eids:
            exp_dev = target_device if eid in pcie_set else torch.device("cpu")
            t_res0 = time.perf_counter()
            exp_mod, src_tier = self.store.fetch_cold_expert(
                layer_id, eid, device=exp_dev, cache_in_victim=True
            )
            t_res = time.perf_counter() - t_res0
            if src_tier == "nvme":
                n_nvme_resolved += 1
                nvme_sec_total += t_res
            resolved_experts[eid] = exp_mod

        if miss_eids:
            miss_frac = float(n_nvme_resolved) / float(len(miss_eids))
            self._nvme_miss_rate_ewma = 0.8 * self._nvme_miss_rate_ewma + 0.2 * miss_frac
        if n_nvme_resolved > 0 and nvme_sec_total > 0.0:
            nvme_us = (nvme_sec_total * 1e6) / float(n_nvme_resolved)
            self._nvme_us_per_exp = (
                nvme_us
                if self._nvme_us_per_exp == 0.0
                else 0.8 * self._nvme_us_per_exp + 0.2 * nvme_us
            )

        # Sub-path B1: PCIe DMA -> GPU cold experts.
        t0 = time.perf_counter()
        n_pcie_routes = 0
        if pcie_set:
            with torch.no_grad():
                for m in range(batch_m):
                    x_row_dev = x_f32_cpu[m : m + 1].to(device=target_device, dtype=torch.float32)
                    for k_idx in range(top_k):
                        eid = int(ids_cpu[m][k_idx])
                        if eid in pcie_set:
                            y_row = resolved_experts[eid](x_row_dev).to(
                                device=target_device, dtype=torch.float32
                            )[0]
                            pcie_partials[m, k_idx] = y_row
                            pcie_eids_t[m, k_idx] = eid
                            pcie_w_t[m, k_idx] = float(weights_cpu[m][k_idx])
                            n_pcie_routes += 1
        t_pcie = time.perf_counter() - t0

        # Sub-path B2: CPU Mojo HRQ (or deterministic FP32 fallback) cold experts.
        t1 = time.perf_counter()
        n_cpu_routes = 0
        if cpu_set:
            with torch.no_grad():
                for m in range(batch_m):
                    x_row_cpu = x_f32_cpu[m : m + 1]
                    for k_idx in range(top_k):
                        eid = int(ids_cpu[m][k_idx])
                        if eid in cpu_set:
                            # Evaluate unweighted expert vector in FP32 so psr_merge_partials
                            # applies weight * vec and accumulates in ascending logical eid order.
                            y_row = resolved_experts[eid](x_row_cpu).to(
                                device="cpu", dtype=torch.float32
                            )[0]
                            cpu_partials[m, k_idx] = y_row
                            cpu_eids_t[m, k_idx] = eid
                            cpu_w_t[m, k_idx] = float(weights_cpu[m][k_idx])
                            n_cpu_routes += 1
        t_cpu = time.perf_counter() - t1

        self._update_adaptive_q_star(len(pcie_eids_list), t_pcie, len(cpu_eids_list), t_cpu)

        # Signal GPU / main WAIT via done_seq = kick_seq.
        complete_mailbox_seq(mailbox, kick_seq)

        return {
            "pcie_partials": pcie_partials if n_pcie_routes > 0 else None,
            "pcie_eids": pcie_eids_t if n_pcie_routes > 0 else None,
            "pcie_weights": pcie_w_t if n_pcie_routes > 0 else None,
            "cpu_partials": cpu_partials if n_cpu_routes > 0 else None,
            "cpu_eids": cpu_eids_t if n_cpu_routes > 0 else None,
            "cpu_weights": cpu_w_t if n_cpu_routes > 0 else None,
            "pcie_eids_list": pcie_eids_list,
            "cpu_eids_list": cpu_eids_list,
            "multi_hit_eids": multi_hit_eids,
            "n_single_hit_cpu": n_single_hit_cpu,
            "n_pcie_routes": n_pcie_routes,
            "n_cpu_routes": n_cpu_routes,
        }

    def _doorbell_worker_loop(self) -> None:
        while True:
            with self._worker_cond:
                while self._pending_task is None and not self._worker_stop:
                    self._worker_cond.wait(timeout=0.01)
                if self._worker_stop:
                    return
                task = self._pending_task
                self._pending_task = None

            assert task is not None
            res = self._service_cold_misses(
                layer_id=task["layer_id"],
                mailbox=task["mailbox"],
                kick_seq=task["kick_seq"],
                x_f32_cpu=task["x_f32_cpu"],
                ids_cpu=task["ids_cpu"],
                weights_cpu=task["weights_cpu"],
                target_device=task["target_device"],
            )
            with self._worker_cond:
                self._pending_result = res
                self._worker_cond.notify_all()

    def _forward_draft_resident_only(
        self,
        layer_id: int,
        x2d: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        shared_expert: nn.Module | None = None,
        out_dtype: torch.dtype = torch.float32,
        record_draft_predictions: bool = True,
    ) -> torch.Tensor:
        """Mode 3A zero-weight self-drafting: VRAM-hot + shared experts only (zero Tier 2/3 traffic).

        Used STRICTLY during drafting, NEVER during target verification. Records unmasked
        cold router predictions so Rank 1 async prefetch can warm them ahead of verification.
        """
        lid = int(layer_id)
        batch_m, hidden_dim = int(x2d.shape[0]), int(x2d.shape[1])
        top_k = int(topk_ids.shape[1])
        target_device = x2d.device

        ids_cpu = topk_ids.detach().cpu().tolist()
        weights_cpu = topk_weights.detach().cpu().to(torch.float32).tolist()
        x_f32_dev = x2d.detach().to(device=target_device, dtype=torch.float32)

        cold_predicted: set[int] = set()
        self.total_draft_resident_only_steps += 1

        with torch.no_grad():
            out_acc = (
                shared_expert(x2d).to(device=target_device, dtype=torch.float32)
                if shared_expert is not None
                else torch.zeros((batch_m, hidden_dim), dtype=torch.float32, device=target_device)
            )
            for m in range(batch_m):
                x_row = x_f32_dev[m : m + 1]
                hit_terms: list[tuple[int, float, torch.Tensor]] = []
                w_sum = 0.0
                for k_idx in range(top_k):
                    eid = int(ids_cpu[m][k_idx])
                    if not (0 <= eid < self.store.num_experts_per_layer):
                        continue
                    hot_exp = self.store.get_vram_expert(lid, eid)
                    if hot_exp is not None:
                        w_val = float(weights_cpu[m][k_idx])
                        y_row = hot_exp(x_row).to(device=target_device, dtype=torch.float32)[0]
                        hit_terms.append((eid, w_val, y_row))
                        w_sum += w_val
                    else:
                        cold_predicted.add(eid)
                if hit_terms:
                    inv_w = (1.0 / w_sum) if w_sum > 1e-8 else 1.0
                    hit_terms.sort(key=lambda item: item[0])
                    for _eid, w_val, y_row in hit_terms:
                        out_acc[m] = out_acc[m] + (w_val * inv_w) * y_row

        if record_draft_predictions and cold_predicted:
            self._last_draft_predicted_experts[lid] = sorted(cold_predicted)
            if self._prefetch_worker is not None:
                for eid in sorted(cold_predicted):
                    prio = float(lid) - 0.1 * float(self.store.expert_utility(lid, eid))
                    if self._prefetch_worker.submit(lid, eid, priority=prio, promote_to_vram=False):
                        self.total_prefetch_scheduled += 1

        return out_acc.to(dtype=out_dtype)

    def forward_layer(
        self,
        layer_id: int,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        shared_expert: nn.Module | None = None,
        update_prefetch_predictor: bool = False,
        prev_layer_residual: torch.Tensor | None = None,
        draft_resident_only: bool = False,
        record_draft_predictions: bool = True,
    ) -> torch.Tensor:
        """Execute one MoE layer via KICK -> Overlapped (VRAM Hot + PCIe + CPU HRQ) -> WAIT -> PSR Merge.

        When ``draft_resident_only=True`` (strictly for Mode 3A self-drafting, NEVER target
        verification), skips Tier 2/3 fetches and evaluates only VRAM-resident hot + shared experts.
        """
        lid = int(layer_id)
        if not (0 <= lid < self.store.num_layers):
            raise ValueError(f"layer_id {lid} out of range [0, {self.store.num_layers})")

        orig_shape = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        batch_m, hidden_dim = int(x2d.shape[0]), int(x2d.shape[1])
        top_k = int(topk_ids.shape[1])
        target_device = x2d.device
        out_dtype = x.dtype

        if draft_resident_only:
            out_draft = self._forward_draft_resident_only(
                lid,
                x2d,
                topk_ids,
                topk_weights,
                shared_expert=shared_expert,
                out_dtype=out_dtype,
                record_draft_predictions=record_draft_predictions,
            )
            return out_draft.reshape(orig_shape)

        mailbox = self.mailboxes[lid]
        slot_table = self.store.slot_tables[lid]

        # 1. GPU Doorbell KICK BEFORE VRAM-resident Shared + Hot Expert compute.
        kick_seq = doorbell_kick(
            mailbox,
            topk_ids.to(dtype=torch.int32),
            slot_table,
            layer_id=lid,
            skip_if_no_miss=True,
        )
        self.total_steps += 1
        self.total_kicks += 1

        _mb_seq, _mb_lid, miss_eids = read_mailbox_misses(mailbox)
        has_misses = len(miss_eids) > 0

        ids_cpu = topk_ids.detach().cpu().tolist()
        weights_cpu = topk_weights.detach().cpu().to(torch.float32).tolist()
        x_f32_dev = x2d.detach().to(device=target_device, dtype=torch.float32)
        x_f32_cpu = x_f32_dev.to(device="cpu")

        # Track live unique experts and per-expert hit multiplicity across the verify batch.
        all_hit_counts: dict[int, int] = {}
        for row in ids_cpu:
            for eid_raw in row:
                ei = int(eid_raw)
                if 0 <= ei < self.store.num_experts_per_layer:
                    all_hit_counts[ei] = all_hit_counts.get(ei, 0) + 1
        self.last_unique_experts = len(all_hit_counts)

        # 2a. Dispatch overlapped cold-miss servicing BEFORE/CONCURRENTLY WITH VRAM hot + shared compute.
        cold_res: dict[str, Any] | None = None
        if has_misses:
            if self.async_doorbell_worker and self._worker_thread is not None:
                with self._worker_cond:
                    self._pending_result = None
                    self._pending_task = {
                        "layer_id": lid,
                        "mailbox": mailbox,
                        "kick_seq": kick_seq,
                        "x_f32_cpu": x_f32_cpu,
                        "ids_cpu": ids_cpu,
                        "weights_cpu": weights_cpu,
                        "target_device": target_device,
                    }
                    self._worker_cond.notify()
            else:
                cold_res = self._service_cold_misses(
                    layer_id=lid,
                    mailbox=mailbox,
                    kick_seq=kick_seq,
                    x_f32_cpu=x_f32_cpu,
                    ids_cpu=ids_cpu,
                    weights_cpu=weights_cpu,
                    target_device=target_device,
                )
        else:
            self.total_zero_miss_fast_paths += 1
            self._last_cold_partition = {"pcie": [], "cpu": []}

        # 2b. VRAM-resident Shared Expert + Hot Routed Experts compute (overlapped with cold misses).
        t_layer0 = time.perf_counter()
        shared_out: torch.Tensor | None = None
        with torch.no_grad():
            if shared_expert is not None:
                shared_out = shared_expert(x2d).to(device=target_device, dtype=torch.float32)

            hot_partials = torch.zeros(
                (batch_m, top_k, hidden_dim), dtype=torch.float32, device=target_device
            )
            hot_eids_t = torch.full((batch_m, top_k), -1, dtype=torch.int32, device=target_device)
            hot_w_t = torch.zeros((batch_m, top_k), dtype=torch.float32, device=target_device)
            n_hot_routes = 0

            t_hot0 = time.perf_counter()
            for m in range(batch_m):
                x_row = x_f32_dev[m : m + 1]
                for k_idx in range(top_k):
                    eid = int(ids_cpu[m][k_idx])
                    if not (0 <= eid < self.store.num_experts_per_layer):
                        continue
                    hot_exp = self.store.get_vram_expert(lid, eid)
                    if hot_exp is not None:
                        y_row = hot_exp(x_row).to(device=target_device, dtype=torch.float32)[0]
                        hot_partials[m, k_idx] = y_row
                        hot_eids_t[m, k_idx] = eid
                        hot_w_t[m, k_idx] = float(weights_cpu[m][k_idx])
                        n_hot_routes += 1
            t_hot = time.perf_counter() - t_hot0
        t_layer_ms = (time.perf_counter() - t_layer0) * 1000.0
        if t_layer_ms > 0.0:
            self._layer_compute_ms_ewma = (
                t_layer_ms
                if self._layer_compute_ms_ewma == 0.0
                else 0.8 * self._layer_compute_ms_ewma + 0.2 * t_layer_ms
            )
        if n_hot_routes > 0 and t_hot > 0.0:
            hot_us = (t_hot * 1e6) / float(n_hot_routes)
            self._hot_us_per_exp = (
                hot_us
                if self._hot_us_per_exp == 0.0
                else 0.8 * self._hot_us_per_exp + 0.2 * hot_us
            )

        # 3. GPU Doorbell WAIT AFTER VRAM-resident Shared + Hot Expert compute.
        doorbell_wait(mailbox, expected_seq=kick_seq, sleep_ns=64, max_spins=0)

        if has_misses and cold_res is None:
            with self._worker_cond:
                while self._pending_result is None:
                    self._worker_cond.wait(timeout=0.01)
                cold_res = self._pending_result
                self._pending_result = None

        self.total_hot_routes += n_hot_routes
        multi_hit_eids: list[int] = []
        if cold_res is not None:
            self.total_pcie_cold_routes += int(cold_res.get("n_pcie_routes", 0))
            self.total_cpu_cold_routes += int(cold_res.get("n_cpu_routes", 0))
            multi_hit_eids = list(cold_res.get("multi_hit_eids", []))
            self.total_multi_hit_promotions += len(multi_hit_eids)
            self.total_single_hit_cpu_routes += int(cold_res.get("n_single_hit_cpu", 0))
            self._last_cold_partition = {
                "pcie": list(cold_res.get("pcie_eids_list", [])),
                "cpu": list(cold_res.get("cpu_eids_list", [])),
            }

        # 4. Deterministic PSR merge in strictly ascending logical expert_id order (0.000e+00 diff!).
        out = psr_merge_partials(
            hot_partials if n_hot_routes > 0 else None,
            hot_eids_t if n_hot_routes > 0 else None,
            cold_res["pcie_partials"] if cold_res is not None else None,
            cold_res["pcie_eids"] if cold_res is not None else None,
            cold_res["cpu_partials"] if cold_res is not None else None,
            cold_res["cpu_eids"] if cold_res is not None else None,
            hot_weights=hot_w_t if n_hot_routes > 0 else None,
            pcie_weights=cold_res["pcie_weights"] if cold_res is not None else None,
            cpu_weights=cold_res["cpu_weights"] if cold_res is not None else None,
            shared_out=shared_out,
            out_dtype=out_dtype,
        )

        # Update MoE-SpAc K=4 inertial utility scores before post-step VRAM promotions.
        self.store.update_expert_utilities(lid, all_hit_counts)

        # Post-step strictly-lossless VRAM promotion (multi-hit cold experts + optional full miss promote).
        if has_misses:
            promote_list = (
                list(miss_eids)
                if self.promote_cold_on_miss
                else (multi_hit_eids if self.promote_multi_hit_to_vram else [])
            )
            for eid in promote_list:
                self.store.promote_to_vram(lid, eid)

        if self.prefetcher is not None:
            if (
                update_prefetch_predictor
                and prev_layer_residual is not None
                and self.prefetcher.residual_predictor is not None
                and lid > 0
                and self.prefetcher.residual_predictor.has_head(lid - 1, horizon=1)
            ):
                self.prefetcher.residual_predictor.online_update(
                    lid - 1, prev_layer_residual, topk_ids, horizon=1
                )
            if self._prefetch_worker is not None and self.prefetcher.residual_predictor is not None:
                pred = self.prefetcher.residual_predictor
                for h in pred.horizons:
                    t_lid = lid + h
                    if not pred.has_head(lid, horizon=h):
                        continue
                    pred_ids = pred.predict_topk(lid, x2d, top_k=top_k, horizon=h)
                    for eid in sorted({int(v) for v in pred_ids.detach().cpu().reshape(-1).tolist()}):
                        if not self.store.is_vram_hot_fast(t_lid, eid):
                            prio = float(t_lid) - 0.1 * float(self.store.expert_utility(t_lid, eid))
                            if self._prefetch_worker.submit(
                                t_lid, eid, priority=prio, promote_to_vram=False
                            ):
                                self.total_prefetch_scheduled += 1
            else:
                self.prefetcher.prefetch_from_residual(lid, x2d, top_k=top_k, promote_to_vram=False)

        return out.reshape(orig_shape)

    def build_ostinato_graph_dispatch(
        self,
        layer_id: int,
        topk_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build fixed-shape CUDA Graph slot IDs and cold mask using the layer's all-zero slot."""
        lid = int(layer_id)
        z_id = self.store.zero_slot_id_for_layer(lid)
        if z_id < 0:
            raise RuntimeError(
                "ThreeTierExpertStore must be constructed with reserve_zero_slot=True "
                "for Ostinato graph dispatch"
            )
        graph_slot_ids = build_graph_slot_ids(topk_ids, self.store.slot_tables[lid], z_id)
        cold_mask = graph_slot_ids == z_id
        return graph_slot_ids, cold_mask

    def stats(self) -> dict[str, Any]:
        store_st = self.store.stats()
        pf_completed = (
            self._prefetch_worker.completed if self._prefetch_worker is not None else 0
        )
        return {
            "total_steps": self.total_steps,
            "total_kicks": self.total_kicks,
            "total_zero_miss_fast_paths": self.total_zero_miss_fast_paths,
            "total_hot_routes": self.total_hot_routes,
            "total_pcie_cold_routes": self.total_pcie_cold_routes,
            "total_cpu_cold_routes": self.total_cpu_cold_routes,
            "multi_hit_promotions": self.total_multi_hit_promotions,
            "single_hit_cpu_routes": self.total_single_hit_cpu_routes,
            "prefetch_scheduled": self.total_prefetch_scheduled,
            "prefetch_completed": pf_completed,
            "prefetch_hits": int(store_st.get("prefetch_hits", 0)),
            "prefetch_slack_skipped": self.total_prefetch_slack_skipped,
            "draft_resident_only_steps": self.total_draft_resident_only_steps,
            "ostinato_zero_pcie_copy": self.ostinato_zero_pcie_copy,
            "ostinato_zero_pcie_steps": self.total_ostinato_zero_pcie_steps,
            "last_unique_experts": self.last_unique_experts,
            "cascade_gate_open": self.cascade_draft_gate_open(),
            "cascade_ema_accept": self._cascade_ema_accept,
            "q_star": self._q_star_current,
            "tier_cost_summary": self.tier_cost_summary(),
            "store": store_st,
        }

    def close(self) -> None:
        if self._prefetch_worker is not None:
            self._prefetch_worker.close()
            self._prefetch_worker = None
        if self.prefetcher is not None:
            self.prefetcher.close()
        if self._worker_thread is not None:
            with self._worker_cond:
                self._worker_stop = True
                self._worker_cond.notify_all()
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None


# Rank 3A: Zero-Weight VRAM-Hot-Only MoE Self-Drafter (duck-typed for Tier 2.5 router hook)


@dataclass(slots=True)
class _SelfDraftDistribution:
    """Duck-typed draft token distribution compatible with lossless_verify_chain."""

    token_id: int
    prob_of_token: float
    full_probs: torch.Tensor | None = None
    sub_probs: torch.Tensor | None = None
    top_token_ids: torch.Tensor | None = None
    fr_spec_head: Any = None
    is_point_mass: bool = False

    def prob_of(self, token_id: int) -> float:
        tid = int(token_id)
        if tid == self.token_id:
            return float(self.prob_of_token)
        if self.is_point_mass:
            return 0.0
        if self.full_probs is not None:
            if 0 <= tid < int(self.full_probs.shape[-1]):
                return float(self.full_probs[tid].item())
            return 0.0
        return 0.0

    def to_full_probs(self, full_vocab_size: int, device: torch.device) -> torch.Tensor:
        if self.full_probs is not None:
            return self.full_probs.to(device=device, dtype=torch.float32)
        out = torch.zeros(full_vocab_size, dtype=torch.float32, device=device)
        if 0 <= self.token_id < full_vocab_size:
            out[self.token_id] = 1.0 if self.is_point_mass else float(self.prob_of_token)
        return out


class ResidentExpertSelfDrafter:
    """Zero-extra-weight Mode 3A MoE self-drafter using only VRAM-hot + shared experts.

    Duck-typed for ``UnifiedSpeculatorRouter`` Tier 2.5 ``self_spec_drafter`` without
    importing ``mate.speculative``. Enforces Cascade break-even auto-gating so low-coverage
    cold offload regimes automatically disable self-drafting rather than turning net-negative.
    """

    name: str = "resident_moe_self_spec"

    def __init__(
        self,
        offload_engine: DoorbellOffloadEngine,
        draft_step_fn: Callable[[int, int], torch.Tensor],
        *,
        max_draft_tokens: int = 4,
        breakeven_accept_rate: float = 0.25,
        min_observations: int = 4,
        min_hot_coverage: float = 0.05,
        schedule_prefetch_after_draft: bool = True,
    ) -> None:
        self.offload_engine = offload_engine
        self.draft_step_fn = draft_step_fn
        self.max_draft_tokens = max(1, int(max_draft_tokens))
        self.breakeven_accept_rate = float(breakeven_accept_rate)
        self.min_observations = max(1, int(min_observations))
        self.min_hot_coverage = float(min_hot_coverage)
        self.schedule_prefetch_after_draft = bool(schedule_prefetch_after_draft)

        self.ema_accept_rate: float = 0.5
        self.observations: int = 0
        self.cascade_auto_disabled: bool = False
        self.total_proposals: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0
        self._last_k: int = 0
        self._history_len: int = 0

    def reset(self) -> None:
        self.ema_accept_rate = 0.5
        self.observations = 0
        self.cascade_auto_disabled = False
        self._last_k = 0
        self._history_len = 0
        self.offload_engine.reset_cascade_gate()

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        hidden: torch.Tensor | None = None,
    ) -> None:
        del hidden
        self._history_len += len(token_ids)

    def is_enabled(self) -> bool:
        """Return True when Cascade break-even and VRAM coverage gates allow Mode 3A drafting."""
        if self.cascade_auto_disabled:
            return False
        if not self.offload_engine.cascade_draft_gate_open():
            return False
        if self.offload_engine.store.vram_hot_coverage() < self.min_hot_coverage:
            return False
        if self.observations >= self.min_observations:
            return self.ema_accept_rate >= self.breakeven_accept_rate
        return True

    def propose_with_dists(
        self,
        last_token_id: int,
        k: int | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        conf_threshold: float = 0.0,
        min_drafts: int = 1,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_SelfDraftDistribution], list[float]]:
        """Draft up to ``k`` tokens strictly with VRAM-hot experts (zero cold fetches)."""
        del top_p
        k_req = self.max_draft_tokens if k is None else min(self.max_draft_tokens, max(0, int(k)))
        if k_req <= 0 or not self.is_enabled():
            self._last_k = 0
            return [], [], []

        draft_ids: list[int] = []
        draft_dists: list[_SelfDraftDistribution] = []
        draft_confs: list[float] = []
        cur_tok = int(last_token_id)

        with torch.no_grad(), self.offload_engine.draft_resident_context():
            for step_i in range(k_req):
                logits_raw = self.draft_step_fn(cur_tok, step_i)
                logits_1d = logits_raw.detach().reshape(-1).to(dtype=torch.float32)
                if float(temperature) <= 0.0:
                    probs = torch.softmax(logits_1d, dim=-1)
                    top_p_val, top_i_val = torch.max(probs, dim=-1)
                    tok = int(top_i_val.item())
                    conf = float(top_p_val.item())
                    dist = _SelfDraftDistribution(
                        token_id=tok,
                        prob_of_token=1.0,
                        is_point_mass=True,
                    )
                else:
                    scaled = logits_1d / max(1e-5, float(temperature))
                    probs = torch.softmax(scaled, dim=-1)
                    if rng is not None:
                        tok = int(torch.multinomial(probs.cpu(), 1, generator=rng).item())
                    else:
                        tok = int(torch.multinomial(probs, 1).item())
                    conf = float(probs[tok].item())
                    dist = _SelfDraftDistribution(
                        token_id=tok,
                        prob_of_token=conf,
                        full_probs=probs.detach().cpu(),
                        is_point_mass=False,
                    )

                if (
                    float(conf_threshold) > 0.0
                    and len(draft_ids) >= int(min_drafts)
                    and conf < float(conf_threshold)
                ):
                    break
                draft_ids.append(tok)
                draft_dists.append(dist)
                draft_confs.append(conf)
                cur_tok = tok

        self._last_k = len(draft_ids)
        self.total_proposals += 1
        self.total_drafted += self._last_k

        if self.schedule_prefetch_after_draft and self.offload_engine._last_draft_predicted_experts:
            self.offload_engine.schedule_speculative_prefetch(
                predicted_experts_by_layer=self.offload_engine._last_draft_predicted_experts,
                current_layer=-1,
                draft_remaining_ms=0.5,
            )

        return draft_ids, draft_dists, draft_confs

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """SpeculatorProtocol-compatible propose() hook."""
        del hidden, dice_seed
        ids, dists, confs = self.propose_with_dists(last_token, k=max_k, temperature=0.0)
        return ids, {"dists": dists, "confidences": confs, "source": self.name}

    def on_verify(self, accepted_count: int, new_seq_len: int = 0) -> None:
        del new_seq_len
        if self._last_k <= 0:
            return
        acc = max(0, min(self._last_k, int(accepted_count)))
        self.total_accepted += acc
        reached = min(self._last_k, acc + 1)
        rate = float(acc) / float(max(1, reached))
        alpha = 0.25
        self.ema_accept_rate = (
            rate
            if self.observations == 0
            else (1.0 - alpha) * self.ema_accept_rate + alpha * rate
        )
        self.observations += 1
        if (
            self.observations >= self.min_observations
            and self.ema_accept_rate < self.breakeven_accept_rate
        ):
            self.cascade_auto_disabled = True
        self.offload_engine.observe_draft_acceptance(self._last_k, acc)

    def on_accept(self, accepted_count: int) -> None:
        self.on_verify(accepted_count, 0)

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.is_enabled(),
            "cascade_auto_disabled": self.cascade_auto_disabled,
            "ema_accept_rate": self.ema_accept_rate,
            "observations": self.observations,
            "total_proposals": self.total_proposals,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
        }


# S2-MoE Strictly-Lossless Adaptive Speculative Expansion & Shared-KV Candidate Aggregation


@dataclass(slots=True, frozen=True)
class S2MoEExpansionPlan:
    draft_width: int
    expected_unique_cold: float
    estimated_verify_ms: float
    estimated_tps_gain: float
    reason: str


@dataclass(slots=True, frozen=True)
class S2MoECandidateAggregate:
    unique_experts_by_layer: dict[int, list[int]]
    cold_experts_by_layer: dict[int, list[int]]
    multiplicity_by_layer: dict[int, dict[int, int]]
    shared_prefix_groups: dict[int, list[int]]
    dedup_savings_ratio: float


class S2MoELosslessSpecHelper:
    """Strictly-lossless routing-aware speculative expansion and shared-KV candidate aggregator.

    Never drops any routed expert during target verification. Instead, it:
      1. Selects the verify draft width ``k`` maximizing expected accepted tokens per
         millisecond given draft confidences, Tier 1 VRAM hot coverage, and cold-expert
         loading budget per layer.
      2. Deduplicates and aggregates routed cold experts across speculative candidates
         sharing a KV prefix so each cold expert is loaded once per verify step.
    """

    def __init__(
        self,
        offload_engine: DoorbellOffloadEngine | None = None,
        *,
        min_draft_width: int = 1,
        max_draft_width: int = 8,
        cold_budget_per_layer: int = 16,
        ema_alpha: float = 0.25,
    ) -> None:
        if int(min_draft_width) < 1:
            raise ValueError(f"min_draft_width must be >= 1, got {min_draft_width}")
        if int(max_draft_width) < int(min_draft_width):
            raise ValueError("max_draft_width must be >= min_draft_width")
        if int(cold_budget_per_layer) < 1:
            raise ValueError("cold_budget_per_layer must be >= 1")
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError("ema_alpha must be in (0, 1]")

        self.offload_engine = offload_engine
        self.min_draft_width = int(min_draft_width)
        self.max_draft_width = int(max_draft_width)
        self.cold_budget_per_layer = int(cold_budget_per_layer)
        self.ema_alpha = float(ema_alpha)

        self._ema_accept_rate: float = 0.65
        self._ema_cold_per_draft: float = 2.0
        self.total_plans: int = 0
        self.total_observations: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0

    def _is_vram_hot(self, layer_id: int, expert_id: int) -> bool:
        if self.offload_engine is None:
            return False
        return self.offload_engine.store.is_vram_hot_fast(layer_id, expert_id)

    def _estimate_layer_costs_ms(self) -> tuple[float, float]:
        base_ms = 1.0
        cold_ms_per_exp = 0.35
        if self.offload_engine is not None:
            summary = self.offload_engine.tier_cost_summary()
            hot_ms = float(summary.get("hot_ms", 0.0))
            cold_ms = float(summary.get("cold_miss_ms", 0.0))
            if hot_ms > 0.0:
                base_ms = max(0.1, hot_ms)
            if cold_ms > 0.0:
                cold_ms_per_exp = max(0.05, cold_ms)
        return base_ms, cold_ms_per_exp

    def plan_adaptive_expansion(
        self,
        draft_confidences: Sequence[float],
        *,
        predicted_experts_by_layer: Mapping[int, Sequence[Sequence[int]]] | None = None,
        base_verify_width: int | None = None,
        active_slots: int = 1,
    ) -> S2MoEExpansionPlan:
        """Choose strictly-lossless draft width maximizing expected accepted tokens/ms."""
        self.total_plans += 1
        confs = [max(0.0, min(1.0, float(c))) for c in draft_confidences]
        upper = min(self.max_draft_width, len(confs)) if confs else self.min_draft_width
        if base_verify_width is not None:
            upper = min(upper, max(1, int(base_verify_width)))
        upper = max(self.min_draft_width, upper)

        base_ms, cold_ms_per_exp = self._estimate_layer_costs_ms()
        hot_cov = (
            self.offload_engine.store.vram_hot_coverage()
            if self.offload_engine is not None
            else 0.0
        )
        slot_scale = max(1, int(active_slots))
        baseline_tps = 1.0 / max(1e-6, base_ms + cold_ms_per_exp * (1.0 - hot_cov))

        best_k = self.min_draft_width
        best_cold = 0.0
        best_ms = base_ms
        best_gain = 1.0
        best_reason = "min_draft_width"

        cum_accept_prob = 1.0
        expected_tokens = 1.0  # Bonus token from target verify is always produced.

        for k in range(1, upper + 1):
            p_k = confs[k - 1] if k <= len(confs) else self._ema_accept_rate
            cum_accept_prob *= p_k
            expected_tokens += cum_accept_prob

            if predicted_experts_by_layer:
                layer_cold_counts: list[int] = []
                for lid, cand_lists in predicted_experts_by_layer.items():
                    cold_union: set[int] = set()
                    for cand_idx in range(min(k, len(cand_lists))):
                        for eid in cand_lists[cand_idx]:
                            ei = int(eid)
                            if not self._is_vram_hot(int(lid), ei):
                                cold_union.add(ei)
                    layer_cold_counts.append(len(cold_union))
                exp_cold = (
                    float(sum(layer_cold_counts)) / float(len(layer_cold_counts))
                    if layer_cold_counts
                    else 0.0
                )
                max_layer_cold = max(layer_cold_counts) if layer_cold_counts else 0
            else:
                # Sublinear union growth across k speculative tokens sharing context.
                exp_cold = self._ema_cold_per_draft * (1.0 - hot_cov) * math.sqrt(float(k))
                max_layer_cold = int(math.ceil(exp_cold))

            if k > self.min_draft_width and max_layer_cold > self.cold_budget_per_layer:
                if best_reason == "min_draft_width":
                    best_reason = "cold_budget_cap"
                break

            est_ms = base_ms * (1.0 + 0.08 * float(k - 1) * math.sqrt(float(slot_scale))) + (
                cold_ms_per_exp * exp_cold
            )
            tps = expected_tokens / max(1e-6, est_ms)
            gain = tps / max(1e-6, baseline_tps)

            if k == self.min_draft_width or gain > best_gain:
                best_k = k
                best_cold = exp_cold
                best_ms = est_ms
                best_gain = gain
                best_reason = "optimal_lossless_tps"

        return S2MoEExpansionPlan(
            draft_width=int(best_k),
            expected_unique_cold=float(best_cold),
            estimated_verify_ms=float(best_ms),
            estimated_tps_gain=float(best_gain),
            reason=best_reason,
        )

    def aggregate_shared_kv_candidates(
        self,
        candidate_experts_by_layer: Mapping[int, Sequence[Sequence[int]]],
        *,
        prefix_keys: Sequence[int] | None = None,
    ) -> S2MoECandidateAggregate:
        """Deduplicate and count routed experts across shared-KV speculative candidates."""
        unique_by_layer: dict[int, list[int]] = {}
        cold_by_layer: dict[int, list[int]] = {}
        mult_by_layer: dict[int, dict[int, int]] = {}
        total_raw_routes = 0
        total_unique_routes = 0
        num_cands = 0

        for lid_raw, cand_lists in sorted(candidate_experts_by_layer.items()):
            lid = int(lid_raw)
            num_cands = max(num_cands, len(cand_lists))
            counts: dict[int, int] = {}
            for cand_eids in cand_lists:
                for eid_raw in cand_eids:
                    ei = int(eid_raw)
                    counts[ei] = counts.get(ei, 0) + 1
                    total_raw_routes += 1
            uniq = sorted(counts.keys())
            cold = [ei for ei in uniq if not self._is_vram_hot(lid, ei)]
            unique_by_layer[lid] = uniq
            cold_by_layer[lid] = cold
            mult_by_layer[lid] = {ei: counts[ei] for ei in uniq}
            total_unique_routes += len(uniq)

        prefix_groups: dict[int, list[int]] = {}
        if prefix_keys is not None:
            for idx, pkey in enumerate(prefix_keys):
                pk = int(pkey)
                prefix_groups.setdefault(pk, []).append(idx)
        elif num_cands > 0:
            prefix_groups[0] = list(range(num_cands))

        dedup_savings = (
            float(total_raw_routes - total_unique_routes) / float(total_raw_routes)
            if total_raw_routes > 0
            else 0.0
        )
        return S2MoECandidateAggregate(
            unique_experts_by_layer=unique_by_layer,
            cold_experts_by_layer=cold_by_layer,
            multiplicity_by_layer=mult_by_layer,
            shared_prefix_groups=prefix_groups,
            dedup_savings_ratio=dedup_savings,
        )

    def observe_verify_outcome(
        self,
        k_drafted: int,
        n_accepted: int,
        unique_cold_experts: int = 0,
    ) -> None:
        """Update online acceptance and cold-expert EWMA statistics after verify."""
        k = max(1, int(k_drafted))
        acc = max(0, min(k, int(n_accepted)))
        rate = float(acc) / float(k)
        cold_per_tok = float(max(0, int(unique_cold_experts))) / math.sqrt(float(k))
        a = self.ema_alpha
        if self.total_observations == 0:
            self._ema_accept_rate = rate
            if unique_cold_experts > 0:
                self._ema_cold_per_draft = cold_per_tok
        else:
            self._ema_accept_rate = (1.0 - a) * self._ema_accept_rate + a * rate
            if unique_cold_experts > 0:
                self._ema_cold_per_draft = (1.0 - a) * self._ema_cold_per_draft + a * cold_per_tok
        self.total_observations += 1
        self.total_drafted += k
        self.total_accepted += acc

    def stats(self) -> dict[str, Any]:
        return {
            "min_draft_width": self.min_draft_width,
            "max_draft_width": self.max_draft_width,
            "cold_budget_per_layer": self.cold_budget_per_layer,
            "ema_accept_rate": self._ema_accept_rate,
            "ema_cold_per_draft": self._ema_cold_per_draft,
            "total_plans": self.total_plans,
            "total_observations": self.total_observations,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
        }


# TrellisSweep: Layer-Major Weight-Once experts.mate Prefill with Pareto GPU/CPU Split


@dataclass(slots=True, frozen=True)
class TrellisSweepLayerPlan:
    """Pareto split plan for one MoE layer during layer-major prefill."""

    layer_id: int
    heavy_gpu_experts: tuple[int, ...]
    tail_cpu_experts: tuple[int, ...]
    vram_hot_experts: tuple[int, ...]
    cold_reads_needed: tuple[int, ...]
    token_counts: dict[int, int]
    heavy_token_fraction_actual: float


@dataclass(slots=True, frozen=True)
class TrellisSweepStats:
    """Aggregate execution statistics for TrellisSweepPrefillExecutor."""

    layers_swept: int
    total_tokens: int
    total_routes: int
    unique_experts_evaluated: int
    cold_blob_reads: int
    gpu_heavy_routes: int
    cpu_tail_routes: int
    weight_once_violations: int


class TrellisSweepPrefillExecutor:
    """Layer-major weight-once MoE prefill executor with Pareto GPU heavy / CPU tail split.

    For each layer:
      1. Computes exact per-expert token multiplicity across [T, K].
      2. Assigns VRAM-hot experts plus top-multiplicity cold experts (up to
         ``heavy_token_fraction`` with count >= ``min_heavy_tokens``) to the GPU
         heavy tier, and all remaining low-multiplicity cold experts to the CPU
         tail tier (zero PCIe weight transfer).
      3. Batch-reads each unique NVMe-cold expert at most once per layer via
         ``ExpertsMateReader.read_experts_batch``.
      4. Accumulates weighted expert outputs in FP32 in deterministic ascending
         ``expert_id`` order so numerical output matches resident MoE evaluation.
    """

    def __init__(
        self,
        store: ThreeTierExpertStore,
        *,
        heavy_token_fraction: float = 0.80,
        min_heavy_tokens: int = 4,
        device: str | torch.device | None = None,
        cache_cold_in_victim: bool = False,
    ) -> None:
        frac = float(heavy_token_fraction)
        if not math.isfinite(frac) or not (0.0 <= frac <= 1.0):
            raise ValueError(
                f"heavy_token_fraction must be finite in [0.0, 1.0], got {heavy_token_fraction}"
            )
        min_tok = int(min_heavy_tokens)
        if min_tok < 1:
            raise ValueError(f"min_heavy_tokens must be >= 1, got {min_heavy_tokens}")

        self.store = store
        self.device = torch.device(device) if device is not None else store.device
        self.heavy_token_fraction = frac
        self.min_heavy_tokens = min_tok
        self.cache_cold_in_victim = bool(cache_cold_in_victim)

        self._layers_swept = 0
        self._total_tokens = 0
        self._total_routes = 0
        self._unique_experts_evaluated = 0
        self._cold_blob_reads = 0
        self._gpu_heavy_routes = 0
        self._cpu_tail_routes = 0
        self._weight_once_violations = 0

    def reset_stats(self) -> None:
        self._layers_swept = 0
        self._total_tokens = 0
        self._total_routes = 0
        self._unique_experts_evaluated = 0
        self._cold_blob_reads = 0
        self._gpu_heavy_routes = 0
        self._cpu_tail_routes = 0
        self._weight_once_violations = 0

    def stats(self) -> TrellisSweepStats:
        return TrellisSweepStats(
            layers_swept=self._layers_swept,
            total_tokens=self._total_tokens,
            total_routes=self._total_routes,
            unique_experts_evaluated=self._unique_experts_evaluated,
            cold_blob_reads=self._cold_blob_reads,
            gpu_heavy_routes=self._gpu_heavy_routes,
            cpu_tail_routes=self._cpu_tail_routes,
            weight_once_violations=self._weight_once_violations,
        )

    def plan_layer(self, layer_id: int, topk_ids: torch.Tensor) -> TrellisSweepLayerPlan:
        """Build a Pareto GPU-heavy / CPU-tail execution plan for one layer."""
        lid = int(layer_id)
        if not (0 <= lid < self.store.num_layers):
            raise ValueError(f"layer_id {lid} out of range [0, {self.store.num_layers})")

        ids_2d = topk_ids.detach().cpu().reshape(-1, topk_ids.shape[-1])
        ids_list = ids_2d.tolist()
        num_exp = self.store.num_experts_per_layer

        token_counts: dict[int, int] = {}
        total_routes = 0
        for row in ids_list:
            for raw_eid in row:
                eid = int(raw_eid)
                if 0 <= eid < num_exp:
                    token_counts[eid] = token_counts.get(eid, 0) + 1
                    total_routes += 1

        if not token_counts:
            return TrellisSweepLayerPlan(
                layer_id=lid,
                heavy_gpu_experts=(),
                tail_cpu_experts=(),
                vram_hot_experts=(),
                cold_reads_needed=(),
                token_counts={},
                heavy_token_fraction_actual=0.0,
            )

        vram_hot: list[int] = []
        cold_active: list[int] = []
        for eid in sorted(token_counts.keys()):
            if self.store.is_vram_hot(lid, eid):
                vram_hot.append(eid)
            else:
                cold_active.append(eid)

        heavy_set: set[int] = set(vram_hot)
        heavy_routes = sum(token_counts[eid] for eid in vram_hot)
        target_heavy_routes = self.heavy_token_fraction * float(total_routes)

        # Sort cold experts by descending token multiplicity, tie-break ascending expert_id.
        cold_sorted = sorted(cold_active, key=lambda e: (-token_counts[e], e))
        tail_cpu: list[int] = []
        for eid in cold_sorted:
            cnt = token_counts[eid]
            if float(heavy_routes) < target_heavy_routes and cnt >= self.min_heavy_tokens:
                heavy_set.add(eid)
                heavy_routes += cnt
            else:
                tail_cpu.append(eid)

        heavy_gpu_sorted = tuple(sorted(heavy_set))
        tail_cpu_sorted = tuple(sorted(tail_cpu))
        vram_hot_sorted = tuple(sorted(vram_hot))
        cold_reads_sorted = tuple(sorted(cold_active))
        actual_frac = float(heavy_routes) / float(total_routes) if total_routes > 0 else 0.0

        return TrellisSweepLayerPlan(
            layer_id=lid,
            heavy_gpu_experts=heavy_gpu_sorted,
            tail_cpu_experts=tail_cpu_sorted,
            vram_hot_experts=vram_hot_sorted,
            cold_reads_needed=cold_reads_sorted,
            token_counts=token_counts,
            heavy_token_fraction_actual=actual_frac,
        )

    def sweep_layer(
        self,
        layer_id: int,
        x_tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        shared_expert: nn.Module | None = None,
    ) -> tuple[torch.Tensor, TrellisSweepLayerPlan]:
        """Execute one MoE layer weight-once across all tokens with Pareto GPU/CPU split."""
        lid = int(layer_id)
        plan = self.plan_layer(lid, topk_ids)

        orig_shape = x_tokens.shape
        orig_dtype = x_tokens.dtype
        out_device = x_tokens.device
        x2d = x_tokens.reshape(-1, x_tokens.shape[-1])
        num_tokens, hidden_dim = int(x2d.shape[0]), int(x2d.shape[1])

        if num_tokens == 0:
            self._layers_swept += 1
            return torch.empty(orig_shape, dtype=orig_dtype, device=out_device), plan

        ids_2d = topk_ids.detach().cpu().reshape(num_tokens, -1)
        w_2d = topk_weights.detach().cpu().to(torch.float32).reshape(num_tokens, -1)
        ids_list = ids_2d.tolist()
        w_list = w_2d.tolist()
        num_exp = self.store.num_experts_per_layer

        # Group token indices and routing weights per unique expert_id.
        expert_tok_indices: dict[int, list[int]] = {}
        expert_tok_weights: dict[int, list[float]] = {}
        total_routes = 0
        for tok_idx in range(num_tokens):
            row_ids = ids_list[tok_idx]
            row_ws = w_list[tok_idx]
            for eid_raw, w_raw in zip(row_ids, row_ws):
                eid = int(eid_raw)
                if 0 <= eid < num_exp:
                    expert_tok_indices.setdefault(eid, []).append(tok_idx)
                    expert_tok_weights.setdefault(eid, []).append(float(w_raw))
                    total_routes += 1

        heavy_set = set(plan.heavy_gpu_experts)
        tail_set = set(plan.tail_cpu_experts)

        # Resolve all active experts for this layer: VRAM hot -> RAM victim -> single batch NVMe read.
        resolved: dict[int, QuantizedExpertFFN] = {}
        nvme_needed: list[int] = []
        cold_read_counts: dict[int, int] = {}

        for eid in plan.vram_hot_experts:
            exp_mod = self.store.get_vram_expert(lid, eid)
            if exp_mod is not None:
                resolved[eid] = exp_mod
            else:
                nvme_needed.append(eid)

        for eid in plan.cold_reads_needed:
            if eid in resolved:
                continue
            target_dev = self.device if eid in heavy_set else torch.device("cpu")
            ram_exp = self.store.victim_cache.get_expert((lid, eid), device=target_dev)
            if ram_exp is not None:
                self.store.ram_victim_hits += 1
                resolved[eid] = ram_exp
            else:
                nvme_needed.append(eid)

        nvme_unique = sorted(set(nvme_needed))
        cold_reads_this_layer = 0
        if nvme_unique:
            batch_keys = [(lid, eid) for eid in nvme_unique]
            raw_map = self.store.reader.read_experts_batch(batch_keys)
            self.store.nvme_misses += len(nvme_unique)
            for eid in nvme_unique:
                cold_read_counts[eid] = cold_read_counts.get(eid, 0) + 1
                cold_reads_this_layer += 1
                raw = raw_map[(lid, eid)]
                target_dev = self.device if eid in heavy_set else torch.device("cpu")
                exp_mod = deserialize_expert_blob(raw, device=target_dev)
                if self.cache_cold_in_victim and not self.store.is_vram_hot(lid, eid):
                    cpu_mod = (
                        exp_mod
                        if target_dev.type == "cpu"
                        else deserialize_expert_blob(raw, device="cpu")
                    )
                    self.store.victim_cache.put((lid, eid), raw, expert_mod=cpu_mod)
                resolved[eid] = exp_mod

        violations = sum(1 for c in cold_read_counts.values() if c > 1)

        x_f32_gpu = x2d.detach().to(device=self.device, dtype=torch.float32)
        x_f32_cpu = x2d.detach().to(device="cpu", dtype=torch.float32)

        with torch.no_grad():
            if shared_expert is not None:
                out_acc = shared_expert(x2d).to(device=out_device, dtype=torch.float32)
            else:
                out_acc = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=out_device)

            gpu_routes = 0
            cpu_routes = 0

            # Deterministic ascending expert_id accumulation matching resident evaluation.
            for eid in sorted(expert_tok_indices.keys()):
                tok_idxs = expert_tok_indices[eid]
                tok_ws = expert_tok_weights[eid]
                exp_mod = resolved[eid]
                idx_t_cpu = torch.tensor(tok_idxs, dtype=torch.long, device="cpu")
                w_col = torch.tensor(tok_ws, dtype=torch.float32, device=out_device).unsqueeze(1)

                if eid in heavy_set:
                    idx_t_dev = idx_t_cpu.to(device=self.device)
                    x_sub = x_f32_gpu.index_select(0, idx_t_dev)
                    y_sub = exp_mod(x_sub).to(device=out_device, dtype=torch.float32)
                    gpu_routes += len(tok_idxs)
                else:
                    # Tail expert evaluated on CPU without transferring weights to GPU.
                    x_sub = x_f32_cpu.index_select(0, idx_t_cpu)
                    y_sub = exp_mod(x_sub).to(device=out_device, dtype=torch.float32)
                    if eid in tail_set:
                        cpu_routes += len(tok_idxs)

                idx_t_out = idx_t_cpu.to(device=out_device)
                out_acc.index_add_(0, idx_t_out, y_sub * w_col)

        self._layers_swept += 1
        self._total_tokens += num_tokens
        self._total_routes += total_routes
        self._unique_experts_evaluated += len(expert_tok_indices)
        self._cold_blob_reads += cold_reads_this_layer
        self._gpu_heavy_routes += gpu_routes
        self._cpu_tail_routes += cpu_routes
        self._weight_once_violations += violations

        return out_acc.to(dtype=orig_dtype).reshape(orig_shape), plan

    def sweep_layers(
        self,
        layer_inputs: torch.Tensor | Sequence[torch.Tensor],
        layer_topk_ids: Sequence[torch.Tensor],
        layer_topk_weights: Sequence[torch.Tensor],
        *,
        layer_ids: Sequence[int] | None = None,
        shared_experts: Sequence[nn.Module | None] | None = None,
        residual: bool = False,
    ) -> tuple[list[torch.Tensor], list[TrellisSweepLayerPlan], TrellisSweepStats]:
        """Run layer-major weight-once prefill across multiple MoE layers."""
        n_layers = len(layer_topk_ids)
        if len(layer_topk_weights) != n_layers:
            raise ValueError("layer_topk_ids and layer_topk_weights must have equal length")
        if layer_ids is None:
            lids = list(range(n_layers))
        else:
            if len(layer_ids) != n_layers:
                raise ValueError("layer_ids length mismatch")
            lids = [int(lid) for lid in layer_ids]
        if shared_experts is not None and len(shared_experts) != n_layers:
            raise ValueError("shared_experts length mismatch")

        outputs: list[torch.Tensor] = []
        plans: list[TrellisSweepLayerPlan] = []
        cur_x: torch.Tensor | None = (
            layer_inputs if isinstance(layer_inputs, torch.Tensor) else None
        )
        if cur_x is None and len(layer_inputs) != n_layers:
            raise ValueError("layer_inputs sequence length must match layer_topk_ids")

        for i in range(n_layers):
            x_in = cur_x if cur_x is not None else layer_inputs[i]
            assert isinstance(x_in, torch.Tensor)
            sh = shared_experts[i] if shared_experts is not None else None
            y_out, plan = self.sweep_layer(
                lids[i],
                x_in,
                layer_topk_ids[i],
                layer_topk_weights[i],
                shared_expert=sh,
            )
            outputs.append(y_out)
            plans.append(plan)
            if cur_x is not None and residual:
                cur_x = cur_x + y_out

        return outputs, plans, self.stats()


__all__ = [
    "EXPERTS_MATE_ALIGNMENT",
    "EXPERTS_MATE_MAGIC",
    "EXPERTS_MATE_VERSION",
    "OFFLOAD_TIER_NONE",
    "OFFLOAD_TIER_NVME",
    "OFFLOAD_TIER_RAM",
    "OFFLOAD_TIER_VRAM",
    "DoorbellOffloadEngine",
    "DualHorizonOraclePrefetcher",
    "ExclusivePinnedVictimCache",
    "ExpertBlobDescriptor",
    "ExpertsMateReader",
    "ExpertsMateWriter",
    "LearnedResidualLookaheadPredictor",
    "MateAsyncOffloadManager",
    "ResidentExpertSelfDrafter",
    "S2MoECandidateAggregate",
    "S2MoEExpansionPlan",
    "S2MoELosslessSpecHelper",
    "SpecterSpeculativePrefetcher",
    "ThreeTierExpertStore",
    "TrellisSweepLayerPlan",
    "TrellisSweepPrefillExecutor",
    "TrellisSweepStats",
    "align_up_4k",
    "allocate_nonuniform_vram_slots",
    "create_async_offload_manager",
    "decode_mixed_slot_entry",
    "deserialize_expert_blob",
    "encode_mixed_slot_entry",
    "has_offload_async_ops",
    "serialize_expert_blob",
]
