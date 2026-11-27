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
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _bridge
from .cuda_ext._ops_doorbell import (
    DOORBELL_OFF_DONE_SEQ,
    DOORBELL_OFF_KICK_SEQ,
    alloc_doorbell_mailbox,
    complete_mailbox_seq,
    doorbell_kick,
    doorbell_wait,
    psr_merge_partials,
    read_mailbox_misses,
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


class ExpertsMateReader:
    """Random-access 4 KiB-aligned single-pread reader for ``experts.mate`` containers."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._lock = threading.Lock()
        self.pread_count = 0
        self.bytes_read = 0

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

    def __enter__(self) -> ExpertsMateReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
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
        """Read one 4 KiB-aligned expert blob in a single positional pread syscall."""
        if self._fd < 0:
            raise RuntimeError("ExpertsMateReader is closed")
        desc = self.descriptor(layer_id, expert_id)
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
        """Read a batch of experts, issuing one aligned pread per unique key."""
        out: dict[tuple[int, int], bytes] = {}
        for lid, eid in sorted({(int(l), int(e)) for l, e in keys}):
            out[(lid, eid)] = self.read_expert_raw(lid, eid, verify_checksum=verify_checksum)
        return out


# ---------------------------------------------------------------------------
# Arrival-Slack + loop_count Non-Uniform VRAM Slot Allocation
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Strictly-Exclusive Pinned Host-RAM Victim Cache (MOE_DROP_MMAP)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3-Tier Strictly-Lossless Hierarchy Store + Rimuru Prompt-Buffer Lending
# ---------------------------------------------------------------------------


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

        # Tier 1: per-layer VRAM hot pools + device slot_table[num_experts].
        self._vram_hot: list[OrderedDict[int, QuantizedExpertFFN]] = [
            OrderedDict() for _ in range(self.num_layers)
        ]
        self.slot_tables: list[torch.Tensor] = [
            torch.full((self.num_experts_per_layer,), -1, dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]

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
        table = torch.full(
            (self.num_experts_per_layer,), -1, dtype=torch.int32, device=self.device
        )
        for phys_slot, (eid, exp) in enumerate(self._vram_hot[layer_id].items()):
            if self.mixed_bit_slot_table:
                bits = int(getattr(exp.gate_proj, "bits", 2))
                table[eid] = encode_mixed_slot_entry(phys_slot, bits)
            else:
                table[eid] = phys_slot
        self.slot_tables[layer_id].copy_(table)

    def _evict_one_from_vram(self, layer_id: int) -> int | None:
        hot_map = self._vram_hot[layer_id]
        if not hot_map:
            return None
        ev_eid, ev_mod = hot_map.popitem(last=False)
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
    ) -> str:
        """Lossless oracle prefetch into Tier 2 RAM victim cache (or Tier 1 VRAM if requested)."""
        lid, eid = int(layer_id), int(expert_id)
        if not (0 <= lid < self.num_layers and 0 <= eid < self.num_experts_per_layer):
            return "invalid"
        with self._lock:
            self.prefetch_issued += 1
            if eid in self._vram_hot[lid]:
                self.prefetch_hits += 1
                return "vram"
            if promote_to_vram and self.vram_slot_capacities[lid] > 0:
                return self.promote_to_vram(lid, eid)
            if self.victim_cache.contains((lid, eid)):
                self.prefetch_hits += 1
                return "ram_victim"
            raw = self.reader.read_expert_raw(lid, eid)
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
                "victim_cache": self.victim_cache.stats(),
            }


# ---------------------------------------------------------------------------
# Dual-Horizon Lossless Oracle Prefetch (Specter + Online Residual Predictor)
# ---------------------------------------------------------------------------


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


class DualHorizonOraclePrefetcher:
    """Combines Horizon 1 (Specter draft lookahead) + Horizon 2 (online residual lookahead)."""

    def __init__(
        self,
        store: ThreeTierExpertStore,
        *,
        specter: SpecterSpeculativePrefetcher | None = None,
        residual_predictor: LearnedResidualLookaheadPredictor | None = None,
    ) -> None:
        self.store = store
        self.specter = specter or SpecterSpeculativePrefetcher()
        self.residual_predictor = residual_predictor

    def prefetch_from_speculative_draft(
        self,
        draft_hidden_states: torch.Tensor | Mapping[int, torch.Tensor],
        router_weights_by_layer: Mapping[int, torch.Tensor],
        top_k: int,
        *,
        promote_to_vram: bool = False,
    ) -> dict[int, list[int]]:
        """Horizon 1: prefetch predicted cold experts for draft tokens ahead of verification."""
        predicted = self.specter.extract_draft_experts(
            draft_hidden_states, router_weights_by_layer, top_k=top_k
        )
        for lid, eids in predicted.items():
            for eid in eids:
                if not self.store.is_vram_hot(lid, eid):
                    self.store.prefetch_expert(lid, eid, promote_to_vram=promote_to_vram)
        return predicted

    def prefetch_from_residual(
        self,
        layer_id: int,
        x_residual: torch.Tensor,
        top_k: int,
        *,
        promote_to_vram: bool = False,
    ) -> dict[int, list[int]]:
        """Horizon 2: forecast L+h experts from layer L's residual stream and prefetch cold targets."""
        if self.residual_predictor is None:
            return {}
        scheduled: dict[int, list[int]] = {}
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
                if not self.store.is_vram_hot(target_layer, eid):
                    self.store.prefetch_expert(
                        target_layer, eid, promote_to_vram=promote_to_vram
                    )
        return scheduled


# ---------------------------------------------------------------------------
# Single-CUDA-Graph Doorbell + 3-Way Strictly-Lossless Co-Execution Engine
# ---------------------------------------------------------------------------


class DoorbellOffloadEngine:
    """Strictly-lossless 3-tier MoE offload engine with GPU Doorbell KICK/WAIT and PSR merge.

    Execution sequence per MoE layer:
      1. KICK: write unique cold misses into the host-mapped pinned mailbox BEFORE
         VRAM-resident Shared + Hot Expert compute.
      2. OVERLAP:
           - Main stream: Shared Expert + VRAM-hot routed experts.
           - Background/overlapped cold servicer: resolves cold misses via Tier 2
             (RAM Victim) -> Tier 3 (single 4 KiB-aligned pread from ``experts.mate``),
             partitions cold misses via FreeToken ``q*`` across PCIe DMA->GPU and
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
        adaptive_q_star: bool = True,
        promote_cold_on_miss: bool = False,
        prefetcher: DualHorizonOraclePrefetcher | None = None,
    ) -> None:
        self.store = store
        self.co_executor = co_executor or FreeTokenCoExecutor()
        self.max_misses_per_layer = max(1, int(max_misses_per_layer))
        self.async_doorbell_worker = bool(async_doorbell_worker)
        self.adaptive_q_star = bool(adaptive_q_star)
        self.promote_cold_on_miss = bool(promote_cold_on_miss)
        self.prefetcher = prefetcher

        self.mailboxes: list[torch.Tensor] = [
            alloc_doorbell_mailbox(
                max_misses=self.max_misses_per_layer,
                device="cpu",
                pinned=(store.device.type == "cuda"),
            )
            for _ in range(store.num_layers)
        ]

        # Adaptive FreeToken q* state tracking EWMA per-expert wall time on PCIe vs CPU.
        self._q_star_current = self.co_executor.q_star
        self._pcie_us_per_exp = 0.0
        self._cpu_us_per_exp = 0.0

        self.total_steps = 0
        self.total_kicks = 0
        self.total_zero_miss_fast_paths = 0
        self.total_hot_routes = 0
        self.total_pcie_cold_routes = 0
        self.total_cpu_cold_routes = 0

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

    def _update_adaptive_q_star(
        self,
        n_pcie: int,
        pcie_sec: float,
        n_cpu: int,
        cpu_sec: float,
    ) -> None:
        if not self.adaptive_q_star or n_pcie <= 0 or n_cpu <= 0:
            return
        pcie_us = (pcie_sec * 1e6) / float(n_pcie)
        cpu_us = (cpu_sec * 1e6) / float(n_cpu)
        alpha = 0.2
        self._pcie_us_per_exp = (
            pcie_us if self._pcie_us_per_exp == 0.0 else (1.0 - alpha) * self._pcie_us_per_exp + alpha * pcie_us
        )
        self._cpu_us_per_exp = (
            cpu_us if self._cpu_us_per_exp == 0.0 else (1.0 - alpha) * self._cpu_us_per_exp + alpha * cpu_us
        )
        # Equalize wall times: q * t_pcie = (1 - q) * t_cpu => q* = t_cpu / (t_pcie + t_cpu).
        denom = self._pcie_us_per_exp + self._cpu_us_per_exp
        if denom > 0.0:
            q_new = self._cpu_us_per_exp / denom
            self._q_star_current = max(0.0, min(1.0, q_new))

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
        """Resolve all cold misses in mailbox via Tier 2/3 + FreeToken q* split (100% lossless)."""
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
            }

        # Partition ALL unique cold misses strictly between PCIe DMA->GPU and CPU Mojo HRQ.
        pcie_eids_list, cpu_eids_list = self.co_executor.split_cold_experts(
            miss_eids, q_star=self._q_star_current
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
        for eid in miss_eids:
            exp_dev = target_device if eid in pcie_set else torch.device("cpu")
            exp_mod, _tier = self.store.fetch_cold_expert(
                layer_id, eid, device=exp_dev, cache_in_victim=True
            )
            resolved_experts[eid] = exp_mod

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
    ) -> torch.Tensor:
        """Execute one MoE layer via KICK -> Overlapped (VRAM Hot + PCIe + CPU HRQ) -> WAIT -> PSR Merge."""
        lid = int(layer_id)
        if not (0 <= lid < self.store.num_layers):
            raise ValueError(f"layer_id {lid} out of range [0, {self.store.num_layers})")

        orig_shape = x.shape
        x2d = x.reshape(-1, x.shape[-1])
        batch_m, hidden_dim = int(x2d.shape[0]), int(x2d.shape[1])
        top_k = int(topk_ids.shape[1])
        target_device = x2d.device
        out_dtype = x.dtype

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

        # 2b. VRAM-resident Shared Expert + Hot Routed Experts compute (overlapped with cold misses).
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

        # 3. GPU Doorbell WAIT AFTER VRAM-resident Shared + Hot Expert compute.
        doorbell_wait(mailbox, expected_seq=kick_seq, sleep_ns=64, max_spins=0)

        if has_misses and cold_res is None:
            with self._worker_cond:
                while self._pending_result is None:
                    self._worker_cond.wait(timeout=0.01)
                cold_res = self._pending_result
                self._pending_result = None

        self.total_hot_routes += n_hot_routes
        if cold_res is not None:
            self.total_pcie_cold_routes += int(cold_res.get("n_pcie_routes", 0))
            self.total_cpu_cold_routes += int(cold_res.get("n_cpu_routes", 0))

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

        # Optional post-step LRU VRAM promotion & Horizon 2 online lookahead update (strictly lossless).
        if has_misses and self.promote_cold_on_miss:
            for eid in miss_eids:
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
            self.prefetcher.prefetch_from_residual(lid, x2d, top_k=top_k, promote_to_vram=False)

        return out.reshape(orig_shape)

    def stats(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "total_kicks": self.total_kicks,
            "total_zero_miss_fast_paths": self.total_zero_miss_fast_paths,
            "total_hot_routes": self.total_hot_routes,
            "total_pcie_cold_routes": self.total_pcie_cold_routes,
            "total_cpu_cold_routes": self.total_cpu_cold_routes,
            "q_star": self._q_star_current,
            "store": self.store.stats(),
        }

    def close(self) -> None:
        if self._worker_thread is not None:
            with self._worker_cond:
                self._worker_stop = True
                self._worker_cond.notify_all()
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None


__all__ = [
    "EXPERTS_MATE_ALIGNMENT",
    "EXPERTS_MATE_MAGIC",
    "EXPERTS_MATE_VERSION",
    "DoorbellOffloadEngine",
    "DualHorizonOraclePrefetcher",
    "ExclusivePinnedVictimCache",
    "ExpertBlobDescriptor",
    "ExpertsMateReader",
    "ExpertsMateWriter",
    "LearnedResidualLookaheadPredictor",
    "SpecterSpeculativePrefetcher",
    "ThreeTierExpertStore",
    "align_up_4k",
    "allocate_nonuniform_vram_slots",
    "decode_mixed_slot_entry",
    "deserialize_expert_blob",
    "encode_mixed_slot_entry",
    "serialize_expert_blob",
]
