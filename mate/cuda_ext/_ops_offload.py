"""Zero-GIL C++/CUDA 3-tier async expert offload wrapper with CPU PyTorch fallback."""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import threading
from typing import Any

import torch

from ._build import _use_direct_ext, get_cuda_ext, is_available

OFFLOAD_TIER_NONE: int = 0
OFFLOAD_TIER_VRAM: int = 1
OFFLOAD_TIER_RAM: int = 2
OFFLOAD_TIER_NVME: int = 3

_EXPERTS_MATE_MAGIC: bytes = b"MATEEXP1"
_EXPERTS_MATE_HEADER_STRUCT = struct.Struct("<8sIIIIIIQQQ")
_EXPERTS_MATE_INDEX_STRUCT = struct.Struct("<IIQQQII")

_STATE_EMPTY: int = 0
_STATE_LOADING_NVME: int = 1
_STATE_IN_FLIGHT_H2D: int = 2
_STATE_READY: int = 3


def has_offload_async_ops() -> bool:
    """Return True if the compiled CUDA extension exports MateAsyncOffloadManager."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except Exception:
        return False
    return hasattr(ext, "MateAsyncOffloadManager")


def _validate_key(layer_id: int, expert_id: int) -> tuple[int, int]:
    lid = int(layer_id)
    eid = int(expert_id)
    if lid < 0 or lid > 0xFFFFFFFF or eid < 0 or eid > 0xFFFFFFFF:
        raise ValueError("layer_id and expert_id must be in [0, 2^32 - 1]")
    return (lid, eid)


def _pread_all(fd: int, nbytes: int, offset: int) -> bytes:
    chunks: list[bytes] = []
    remaining = int(nbytes)
    pos = int(offset)
    while remaining > 0:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            raise OSError(f"short pread at offset={pos}: expected {remaining} more bytes")
        chunks.append(chunk)
        got = len(chunk)
        remaining -= got
        pos += got
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


@dataclass(slots=True)
class _NvmeEntry:
    file_offset: int
    payload_bytes: int


@dataclass(slots=True)
class _VramSlotMeta:
    key: tuple[int, int] | None = None
    state: int = _STATE_EMPTY
    ram_slot: int = -1
    payload_bytes: int = 0
    generation: int = 0
    active_waiters: int = 0
    pinned: bool = False
    io_error: str | None = None


@dataclass(slots=True)
class _RamSlotMeta:
    key: tuple[int, int] | None = None
    state: int = _STATE_EMPTY
    payload_bytes: int = 0
    generation: int = 0
    pin_refcount: int = 0
    io_error: str | None = None


@dataclass(slots=True)
class _NvmeJob:
    key: tuple[int, int]
    vram_slot: int
    ram_slot: int
    vram_gen: int
    ram_gen: int
    file_offset: int
    payload_bytes: int


class _CpuAsyncOffloadManager:
    """API-compatible pure-Python/PyTorch CPU fallback for MateAsyncOffloadManager."""

    def __init__(
        self,
        vram_slots: int,
        ram_slots: int,
        expert_bytes: int,
        device_index: int = 0,
        nvme_path: str = "",
        io_threads: int = 2,
        reserve_zero_slot: bool = False,
    ) -> None:
        if int(vram_slots) <= 0:
            raise ValueError("vram_slots must be >= 1")
        if int(ram_slots) < 0:
            raise ValueError("ram_slots must be >= 0")
        if int(expert_bytes) <= 0:
            raise ValueError("expert_bytes must be >= 1")
        if int(io_threads) <= 0:
            raise ValueError("io_threads must be >= 1")

        self._vram_slots = int(vram_slots)
        self._ram_slots = int(ram_slots)
        self._expert_bytes = int(expert_bytes)
        self._device_index = int(device_index)
        self._io_threads = int(io_threads)
        self._reserve_zero_slot = bool(reserve_zero_slot)
        self._zero_slot_idx = self._vram_slots if self._reserve_zero_slot else -1

        alloc_vram_slots = self._vram_slots + (1 if self._reserve_zero_slot else 0)
        self._vram_slab = torch.zeros(
            (alloc_vram_slots, self._expert_bytes), dtype=torch.uint8, device="cpu"
        )
        self._ram_slab = torch.zeros(
            (self._ram_slots, self._expert_bytes), dtype=torch.uint8, device="cpu"
        )

        self._nvme_fd: int = -1
        self._direct_io_active: bool = False
        self._closed: bool = False

        self._mu = threading.Lock()
        self._state_cv = threading.Condition(self._mu)

        self._vram_meta: list[_VramSlotMeta] = [_VramSlotMeta() for _ in range(alloc_vram_slots)]
        if self._reserve_zero_slot:
            self._vram_meta[self._zero_slot_idx].pinned = True
            self._vram_meta[self._zero_slot_idx].state = _STATE_READY
        self._vram_free: list[int] = list(range(self._vram_slots - 1, -1, -1))
        # OrderedDict preserves O(1) LRU: oldest (LRU) at start, newest (MRU) at end.
        self._vram_lru: OrderedDict[int, None] = OrderedDict()
        self._vram_map: dict[tuple[int, int], int] = {}

        self._ram_meta: list[_RamSlotMeta] = [_RamSlotMeta() for _ in range(self._ram_slots)]
        self._ram_free: list[int] = list(range(self._ram_slots - 1, -1, -1))
        self._ram_lru: OrderedDict[int, None] = OrderedDict()
        self._ram_map: dict[tuple[int, int], int] = {}

        self._nvme_map: dict[tuple[int, int], _NvmeEntry] = {}
        self._pinned_keys: set[tuple[int, int]] = set()

        self._vram_hits: int = 0
        self._ram_hits: int = 0
        self._nvme_hits: int = 0
        self._bytes_h2d: int = 0
        self._bytes_nvme: int = 0
        self._vram_evictions: int = 0
        self._ram_evictions: int = 0
        self._prefetch_issued: int = 0
        self._pending_nvme_jobs: int = 0

        self._io_mu = threading.Lock()
        self._io_cv = threading.Condition(self._io_mu)
        self._io_queue: deque[_NvmeJob] = deque()
        self._stop_workers: bool = False
        self._workers: list[threading.Thread] = []
        for idx in range(self._io_threads):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"mate_offload_io_{idx}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

        if nvme_path:
            self.open_nvme_file(nvme_path, parse_experts_mate=True, use_direct_io=False)

    @property
    def vram_capacity(self) -> int:
        return self._vram_slots

    @property
    def ram_capacity(self) -> int:
        return self._ram_slots

    @property
    def expert_bytes(self) -> int:
        return self._expert_bytes

    @property
    def device_index(self) -> int:
        return self._device_index

    @property
    def has_zero_slot(self) -> bool:
        return self._reserve_zero_slot

    @property
    def zero_slot_index(self) -> int:
        return self._zero_slot_idx

    @property
    def direct_io_active(self) -> bool:
        with self._mu:
            return self._direct_io_active

    def _enqueue_job(self, job: _NvmeJob) -> None:
        with self._io_cv:
            self._io_queue.append(job)
            self._io_cv.notify()

    def _lru_remove(self, lru: OrderedDict[int, None], slot: int) -> None:
        lru.pop(slot, None)

    def _lru_push_mru(self, lru: OrderedDict[int, None], slot: int) -> None:
        lru.pop(slot, None)
        lru[slot] = None

    def _lru_touch(self, lru: OrderedDict[int, None], slot: int) -> None:
        if slot in lru:
            lru.move_to_end(slot, last=True)

    def _lru_pop_victim(self, lru: OrderedDict[int, None]) -> int:
        slot, _ = lru.popitem(last=False)
        return slot

    def _acquire_ram_slot_locked(self) -> int:
        if self._ram_slots <= 0:
            raise RuntimeError(
                "MateAsyncOffloadManager: ram_slots must be >= 1 for RAM/NVMe operations"
            )
        while True:
            if self._ram_free:
                return self._ram_free.pop()
            if self._ram_lru:
                r = self._lru_pop_victim(self._ram_lru)
                rmeta = self._ram_meta[r]
                if rmeta.key is not None:
                    self._ram_map.pop(rmeta.key, None)
                self._ram_evictions += 1
                rmeta.state = _STATE_EMPTY
                rmeta.io_error = None
                return r
            if any(m.pin_refcount > 0 for m in self._ram_meta):
                self._state_cv.wait()
                continue
            raise RuntimeError("MateAsyncOffloadManager: no evictable RAM slots available")

    def _acquire_vram_slot_locked(self) -> int:
        while True:
            if self._vram_free:
                return self._vram_free.pop()
            if self._vram_lru:
                v = self._lru_pop_victim(self._vram_lru)
                vmeta = self._vram_meta[v]
                old_key = vmeta.key
                old_bytes = vmeta.payload_bytes
                # Demote VRAM-only experts (no RAM copy and no NVMe backing) to RAM.
                if (
                    old_key is not None
                    and vmeta.state != _STATE_EMPTY
                    and self._ram_slots > 0
                    and old_key not in self._ram_map
                    and old_key not in self._nvme_map
                    and (self._ram_free or self._ram_lru)
                ):
                    if self._ram_free:
                        r = self._ram_free.pop()
                    else:
                        r = self._lru_pop_victim(self._ram_lru)
                        old_rk = self._ram_meta[r].key
                        if old_rk is not None:
                            self._ram_map.pop(old_rk, None)
                        self._ram_evictions += 1
                    rmeta = self._ram_meta[r]
                    rmeta.key = old_key
                    rmeta.state = _STATE_READY
                    rmeta.payload_bytes = old_bytes
                    rmeta.generation += 1
                    rmeta.pin_refcount = 0
                    rmeta.io_error = None
                    if old_bytes > 0:
                        self._ram_slab[r, :old_bytes].copy_(self._vram_slab[v, :old_bytes])
                    self._ram_map[old_key] = r
                    self._lru_push_mru(self._ram_lru, r)

                if old_key is not None:
                    self._vram_map.pop(old_key, None)
                self._vram_evictions += 1
                vmeta.key = None
                vmeta.state = _STATE_EMPTY
                vmeta.ram_slot = -1
                vmeta.payload_bytes = 0
                vmeta.pinned = False
                vmeta.io_error = None
                return v
            if any(m.state == _STATE_LOADING_NVME for m in self._vram_meta):
                self._state_cv.wait()
                continue
            raise RuntimeError(
                "MateAsyncOffloadManager: no evictable VRAM slots (all slots pinned or active)"
            )

    def _copy_ram_to_vram_locked(self, vram_slot: int, ram_slot: int, nbytes: int) -> None:
        if nbytes > 0:
            self._vram_slab[vram_slot, :nbytes].copy_(self._ram_slab[ram_slot, :nbytes])
        self._vram_meta[vram_slot].state = _STATE_READY

    def _worker_loop(self) -> None:
        while True:
            with self._io_cv:
                while not self._io_queue and not self._stop_workers:
                    self._io_cv.wait()
                if self._stop_workers and not self._io_queue:
                    return
                job = self._io_queue.popleft()

            err_msg: str | None = None
            raw_bytes = b""
            with self._mu:
                fd_local = self._nvme_fd
            if fd_local < 0:
                err_msg = "NVMe file descriptor is not open"
            else:
                try:
                    raw_bytes = _pread_all(fd_local, job.payload_bytes, job.file_offset)
                except OSError as exc:
                    err_msg = str(exc)

            with self._state_cv:
                rmeta = self._ram_meta[job.ram_slot]
                vmeta = self._vram_meta[job.vram_slot]
                if err_msg is not None:
                    if rmeta.generation == job.ram_gen:
                        rmeta.io_error = err_msg
                        rmeta.state = _STATE_EMPTY
                        if rmeta.pin_refcount > 0:
                            rmeta.pin_refcount -= 1
                        if self._ram_map.get(job.key) == job.ram_slot:
                            self._ram_map.pop(job.key, None)
                        self._ram_free.append(job.ram_slot)
                    if vmeta.generation == job.vram_gen:
                        vmeta.io_error = err_msg
                        vmeta.state = _STATE_EMPTY
                else:
                    if rmeta.generation == job.ram_gen:
                        src = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
                        self._ram_slab[job.ram_slot, : job.payload_bytes].copy_(src)
                        rmeta.state = _STATE_READY
                        rmeta.io_error = None
                    if vmeta.generation == job.vram_gen and rmeta.generation == job.ram_gen:
                        self._copy_ram_to_vram_locked(
                            job.vram_slot, job.ram_slot, job.payload_bytes
                        )
                    if rmeta.generation == job.ram_gen:
                        if rmeta.pin_refcount > 0:
                            rmeta.pin_refcount -= 1
                        if rmeta.pin_refcount == 0 and rmeta.state == _STATE_READY:
                            self._lru_push_mru(self._ram_lru, job.ram_slot)
                    if (
                        vmeta.generation == job.vram_gen
                        and vmeta.state in (_STATE_IN_FLIGHT_H2D, _STATE_READY)
                        and vmeta.active_waiters == 0
                        and not vmeta.pinned
                    ):
                        self._lru_push_mru(self._vram_lru, job.vram_slot)

                if self._pending_nvme_jobs > 0:
                    self._pending_nvme_jobs -= 1
                self._state_cv.notify_all()

    def open_nvme_file(
        self,
        path: str | Path,
        parse_experts_mate: bool = True,
        use_direct_io: bool = False,
    ) -> int:
        path_str = str(path)
        if not path_str:
            raise ValueError("nvme path must be non-empty")
        self.flush()

        new_fd = os.open(path_str, os.O_RDONLY)
        parsed_entries: list[tuple[tuple[int, int], _NvmeEntry]] = []
        try:
            if parse_experts_mate:
                st = os.fstat(new_fd)
                if st.st_size >= _EXPERTS_MATE_HEADER_STRUCT.size:
                    hdr = _pread_all(new_fd, _EXPERTS_MATE_HEADER_STRUCT.size, 0)
                    (
                        magic,
                        version,
                        _alignment,
                        _num_layers,
                        _num_experts,
                        num_entries,
                        _flags,
                        index_offset,
                        index_bytes,
                        _data_offset,
                    ) = _EXPERTS_MATE_HEADER_STRUCT.unpack(hdr)
                    if magic == _EXPERTS_MATE_MAGIC:
                        if version != 1:
                            raise RuntimeError(f"unsupported experts.mate version: {version}")
                        if index_bytes < num_entries * _EXPERTS_MATE_INDEX_STRUCT.size:
                            raise RuntimeError("truncated experts.mate index table")
                        if index_bytes > 0:
                            idx_raw = _pread_all(new_fd, index_bytes, index_offset)
                            for i in range(num_entries):
                                off = i * _EXPERTS_MATE_INDEX_STRUCT.size
                                lid, eid, f_off, p_bytes, _a_bytes, _bits, _crc = (
                                    _EXPERTS_MATE_INDEX_STRUCT.unpack_from(idx_raw, off)
                                )
                                if p_bytes > self._expert_bytes:
                                    raise RuntimeError(
                                        "experts.mate entry payload_bytes exceeds manager expert_bytes"
                                    )
                                parsed_entries.append(
                                    (
                                        (int(lid), int(eid)),
                                        _NvmeEntry(
                                            file_offset=int(f_off), payload_bytes=int(p_bytes)
                                        ),
                                    )
                                )
        except Exception:
            os.close(new_fd)
            raise

        # CPU fallback uses Python os.pread (unaligned bytes buffer), so keep buffered fd
        # and report direct_io_active=False cleanly.
        _ = use_direct_io
        old_fd = -1
        with self._mu:
            if self._closed:
                os.close(new_fd)
                raise RuntimeError("MateAsyncOffloadManager is closed")
            old_fd = self._nvme_fd
            self._nvme_fd = new_fd
            for key, entry in parsed_entries:
                self._nvme_map[key] = entry
        if old_fd >= 0:
            os.close(old_fd)
        return len(parsed_entries)

    def register_nvme_expert(
        self, layer_id: int, expert_id: int, file_offset: int, payload_bytes: int
    ) -> None:
        key = _validate_key(layer_id, expert_id)
        f_off = int(file_offset)
        p_bytes = int(payload_bytes)
        if f_off < 0:
            raise ValueError("file_offset must be non-negative")
        if p_bytes <= 0 or p_bytes > self._expert_bytes:
            raise ValueError("payload_bytes must be in [1, expert_bytes]")
        with self._mu:
            self._nvme_map[key] = _NvmeEntry(file_offset=f_off, payload_bytes=p_bytes)

    def stage_ram_expert(self, layer_id: int, expert_id: int, data: torch.Tensor) -> int:
        if data.is_cuda or data.dtype != torch.uint8:
            raise ValueError("stage_ram_expert expects a CPU uint8 tensor")
        flat = data.detach().contiguous().reshape(-1)
        nbytes = int(flat.numel())
        if nbytes <= 0 or nbytes > self._expert_bytes:
            raise ValueError("data numel must be in [1, expert_bytes]")
        key = _validate_key(layer_id, expert_id)
        with self._state_cv:
            if self._closed:
                raise RuntimeError("MateAsyncOffloadManager is closed")
            if key in self._ram_map:
                r = self._ram_map[key]
                self._lru_remove(self._ram_lru, r)
            else:
                r = self._acquire_ram_slot_locked()
                self._ram_map[key] = r
            rmeta = self._ram_meta[r]
            rmeta.key = key
            rmeta.state = _STATE_READY
            rmeta.payload_bytes = nbytes
            rmeta.generation += 1
            rmeta.pin_refcount = 0
            rmeta.io_error = None
            self._ram_slab[r, :nbytes].copy_(flat)
            self._lru_push_mru(self._ram_lru, r)
            self._state_cv.notify_all()
            return r

    def stage_vram_expert(
        self, layer_id: int, expert_id: int, data: torch.Tensor, pin: bool = False
    ) -> int:
        if data.dtype != torch.uint8:
            raise ValueError("stage_vram_expert expects a uint8 tensor")
        flat = data.detach().to(device="cpu").contiguous().reshape(-1)
        nbytes = int(flat.numel())
        if nbytes <= 0 or nbytes > self._expert_bytes:
            raise ValueError("data numel must be in [1, expert_bytes]")
        key = _validate_key(layer_id, expert_id)
        with self._state_cv:
            if self._closed:
                raise RuntimeError("MateAsyncOffloadManager is closed")
            if pin:
                self._pinned_keys.add(key)
            if key in self._vram_map:
                v = self._vram_map[key]
                self._lru_remove(self._vram_lru, v)
            else:
                v = self._acquire_vram_slot_locked()
                self._vram_map[key] = v
            vmeta = self._vram_meta[v]
            vmeta.key = key
            vmeta.state = _STATE_READY
            vmeta.ram_slot = -1
            vmeta.payload_bytes = nbytes
            vmeta.generation += 1
            vmeta.pinned = key in self._pinned_keys
            vmeta.io_error = None
            self._vram_slab[v, :nbytes].copy_(flat)
            if not data.is_cuda:
                self._bytes_h2d += nbytes
            if not vmeta.pinned and vmeta.active_waiters == 0:
                self._lru_push_mru(self._vram_lru, v)
            return v

    def pin_expert(self, layer_id: int, expert_id: int) -> bool:
        key = _validate_key(layer_id, expert_id)
        with self._mu:
            self._pinned_keys.add(key)
            v = self._vram_map.get(key)
            if v is not None:
                self._vram_meta[v].pinned = True
                self._lru_remove(self._vram_lru, v)
                return True
            return False

    def unpin_expert(self, layer_id: int, expert_id: int) -> bool:
        key = _validate_key(layer_id, expert_id)
        with self._mu:
            was_pinned = key in self._pinned_keys
            self._pinned_keys.discard(key)
            v = self._vram_map.get(key)
            if v is not None:
                vmeta = self._vram_meta[v]
                vmeta.pinned = False
                if vmeta.active_waiters == 0 and vmeta.state in (_STATE_IN_FLIGHT_H2D, _STATE_READY):
                    self._lru_push_mru(self._vram_lru, v)
            return was_pinned

    def pin_experts(self, layer_id: int, expert_ids: Sequence[int]) -> int:
        resident_pinned = 0
        with self._mu:
            for eid in expert_ids:
                key = _validate_key(layer_id, eid)
                self._pinned_keys.add(key)
                v = self._vram_map.get(key)
                if v is not None:
                    self._vram_meta[v].pinned = True
                    self._lru_remove(self._vram_lru, v)
                    resident_pinned += 1
        return resident_pinned

    def is_pinned(self, layer_id: int, expert_id: int) -> bool:
        key = _validate_key(layer_id, expert_id)
        with self._mu:
            return key in self._pinned_keys

    def _dedup_keys(
        self, layer_id: int, expert_ids: Sequence[int]
    ) -> tuple[list[tuple[int, int]], list[int]]:
        unique_keys: list[tuple[int, int]] = []
        key_to_uidx: dict[tuple[int, int], int] = {}
        req_to_uidx: list[int] = []
        for eid in expert_ids:
            key = _validate_key(layer_id, eid)
            uidx = key_to_uidx.get(key)
            if uidx is None:
                uidx = len(unique_keys)
                key_to_uidx[key] = uidx
                unique_keys.append(key)
            req_to_uidx.append(uidx)
        return unique_keys, req_to_uidx

    def _release_batch_slots_locked(self, slots: list[int]) -> None:
        for s in slots:
            vmeta = self._vram_meta[s]
            if vmeta.active_waiters > 0:
                vmeta.active_waiters -= 1
            if (
                vmeta.active_waiters == 0
                and not vmeta.pinned
                and vmeta.state in (_STATE_IN_FLIGHT_H2D, _STATE_READY)
            ):
                self._lru_push_mru(self._vram_lru, s)
        slots.clear()

    def prefetch_experts(self, layer_id: int, expert_ids: Sequence[int]) -> list[int]:
        if not expert_ids:
            return []
        unique_keys, req_to_uidx = self._dedup_keys(layer_id, expert_ids)
        if len(unique_keys) > self._vram_slots:
            raise ValueError(
                "prefetch_experts requested more unique experts than vram_slots capacity"
            )

        unique_slots = [-1] * len(unique_keys)
        protected: list[int] = []
        with self._state_cv:
            if self._closed:
                raise RuntimeError("MateAsyncOffloadManager is closed")
            try:
                for i, key in enumerate(unique_keys):
                    if key in self._vram_map:
                        v = self._vram_map[key]
                        self._lru_remove(self._vram_lru, v)
                        self._vram_meta[v].active_waiters += 1
                        protected.append(v)
                        unique_slots[i] = v
                        continue

                    if key in self._ram_map:
                        r = self._ram_map[key]
                        rmeta = self._ram_meta[r]
                        nbytes = rmeta.payload_bytes
                        self._lru_touch(self._ram_lru, r)

                        v = self._acquire_vram_slot_locked()
                        vmeta = self._vram_meta[v]
                        vmeta.key = key
                        vmeta.ram_slot = r
                        vmeta.payload_bytes = nbytes
                        vmeta.generation += 1
                        vmeta.pinned = key in self._pinned_keys
                        vmeta.io_error = None
                        self._vram_map[key] = v
                        vmeta.active_waiters += 1
                        protected.append(v)

                        self._copy_ram_to_vram_locked(v, r, nbytes)
                        self._ram_hits += 1
                        self._bytes_h2d += nbytes
                        self._prefetch_issued += 1
                        unique_slots[i] = v
                        continue

                    if key in self._nvme_map:
                        if self._nvme_fd < 0:
                            raise RuntimeError(
                                "MateAsyncOffloadManager: NVMe file descriptor is not open"
                            )
                        nentry = self._nvme_map[key]
                        r = self._acquire_ram_slot_locked()
                        v = self._acquire_vram_slot_locked()

                        rmeta = self._ram_meta[r]
                        rmeta.key = key
                        rmeta.state = _STATE_LOADING_NVME
                        rmeta.payload_bytes = nentry.payload_bytes
                        rmeta.generation += 1
                        rmeta.pin_refcount = 1
                        rmeta.io_error = None
                        self._ram_map[key] = r

                        vmeta = self._vram_meta[v]
                        vmeta.key = key
                        vmeta.state = _STATE_LOADING_NVME
                        vmeta.ram_slot = r
                        vmeta.payload_bytes = nentry.payload_bytes
                        vmeta.generation += 1
                        vmeta.pinned = key in self._pinned_keys
                        vmeta.io_error = None
                        self._vram_map[key] = v
                        vmeta.active_waiters += 1
                        protected.append(v)

                        self._nvme_hits += 1
                        self._bytes_nvme += nentry.payload_bytes
                        self._bytes_h2d += nentry.payload_bytes
                        self._prefetch_issued += 1
                        self._pending_nvme_jobs += 1

                        self._enqueue_job(
                            _NvmeJob(
                                key=key,
                                vram_slot=v,
                                ram_slot=r,
                                vram_gen=vmeta.generation,
                                ram_gen=rmeta.generation,
                                file_offset=nentry.file_offset,
                                payload_bytes=nentry.payload_bytes,
                            )
                        )
                        unique_slots[i] = v
                        continue

                    raise RuntimeError(
                        "MateAsyncOffloadManager: requested expert is not in VRAM, RAM, or NVMe"
                    )
            finally:
                self._release_batch_slots_locked(protected)

        return [unique_slots[u] for u in req_to_uidx]

    def wait_and_get_slots(
        self, layer_id: int, expert_ids: Sequence[int], stream_ptr: int = 0
    ) -> list[int]:
        del stream_ptr
        if not expert_ids:
            return []
        unique_keys, req_to_uidx = self._dedup_keys(layer_id, expert_ids)
        if len(unique_keys) > self._vram_slots:
            raise ValueError(
                "wait_and_get_slots requested more unique experts than vram_slots capacity"
            )

        unique_slots = [-1] * len(unique_keys)
        unique_gens = [0] * len(unique_keys)
        protected: list[int] = []

        with self._state_cv:
            if self._closed:
                raise RuntimeError("MateAsyncOffloadManager is closed")
            try:
                for i, key in enumerate(unique_keys):
                    if key in self._vram_map:
                        v = self._vram_map[key]
                        self._lru_remove(self._vram_lru, v)
                        self._vram_meta[v].active_waiters += 1
                        protected.append(v)
                        self._vram_hits += 1
                        unique_slots[i] = v
                        unique_gens[i] = self._vram_meta[v].generation
                        continue

                    if key in self._ram_map:
                        r = self._ram_map[key]
                        rmeta = self._ram_meta[r]
                        nbytes = rmeta.payload_bytes
                        self._lru_touch(self._ram_lru, r)

                        v = self._acquire_vram_slot_locked()
                        vmeta = self._vram_meta[v]
                        vmeta.key = key
                        vmeta.ram_slot = r
                        vmeta.payload_bytes = nbytes
                        vmeta.generation += 1
                        vmeta.pinned = key in self._pinned_keys
                        vmeta.io_error = None
                        self._vram_map[key] = v
                        vmeta.active_waiters += 1
                        protected.append(v)

                        self._copy_ram_to_vram_locked(v, r, nbytes)
                        self._ram_hits += 1
                        self._bytes_h2d += nbytes
                        unique_slots[i] = v
                        unique_gens[i] = vmeta.generation
                        continue

                    if key in self._nvme_map:
                        if self._nvme_fd < 0:
                            raise RuntimeError(
                                "MateAsyncOffloadManager: NVMe file descriptor is not open"
                            )
                        nentry = self._nvme_map[key]
                        r = self._acquire_ram_slot_locked()
                        v = self._acquire_vram_slot_locked()

                        rmeta = self._ram_meta[r]
                        rmeta.key = key
                        rmeta.state = _STATE_LOADING_NVME
                        rmeta.payload_bytes = nentry.payload_bytes
                        rmeta.generation += 1
                        rmeta.pin_refcount = 1
                        rmeta.io_error = None
                        self._ram_map[key] = r

                        vmeta = self._vram_meta[v]
                        vmeta.key = key
                        vmeta.state = _STATE_LOADING_NVME
                        vmeta.ram_slot = r
                        vmeta.payload_bytes = nentry.payload_bytes
                        vmeta.generation += 1
                        vmeta.pinned = key in self._pinned_keys
                        vmeta.io_error = None
                        self._vram_map[key] = v
                        vmeta.active_waiters += 1
                        protected.append(v)

                        self._nvme_hits += 1
                        self._bytes_nvme += nentry.payload_bytes
                        self._bytes_h2d += nentry.payload_bytes
                        self._pending_nvme_jobs += 1

                        self._enqueue_job(
                            _NvmeJob(
                                key=key,
                                vram_slot=v,
                                ram_slot=r,
                                vram_gen=vmeta.generation,
                                ram_gen=rmeta.generation,
                                file_offset=nentry.file_offset,
                                payload_bytes=nentry.payload_bytes,
                            )
                        )
                        unique_slots[i] = v
                        unique_gens[i] = vmeta.generation
                        continue

                    raise RuntimeError(
                        "MateAsyncOffloadManager: requested expert is not in VRAM, RAM, or NVMe"
                    )

                for i, v in enumerate(unique_slots):
                    expected_gen = unique_gens[i]
                    vmeta = self._vram_meta[v]
                    while vmeta.generation == expected_gen and vmeta.state == _STATE_LOADING_NVME:
                        self._state_cv.wait()
                    if vmeta.io_error is not None:
                        err = vmeta.io_error
                        if vmeta.key is not None and self._vram_map.get(vmeta.key) == v:
                            self._vram_map.pop(vmeta.key, None)
                        vmeta.key = None
                        vmeta.state = _STATE_EMPTY
                        vmeta.io_error = None
                        self._vram_free.append(v)
                        raise RuntimeError(
                            f"MateAsyncOffloadManager: NVMe pread failed: {err}"
                        )
            finally:
                self._release_batch_slots_locked(protected)

        return [unique_slots[u] for u in req_to_uidx]

    def record_compute_done(self, slots: Sequence[int], stream_ptr: int = 0) -> None:
        del stream_ptr
        for s in slots:
            si = int(s)
            if si < 0 or si >= self._vram_slots:
                raise ValueError("record_compute_done: slot index out of range")

    def tier_of(self, layer_id: int, expert_id: int) -> int:
        key = _validate_key(layer_id, expert_id)
        with self._mu:
            if key in self._vram_map:
                return OFFLOAD_TIER_VRAM
            if key in self._ram_map:
                return OFFLOAD_TIER_RAM
            if key in self._nvme_map:
                return OFFLOAD_TIER_NVME
            return OFFLOAD_TIER_NONE

    def get_slot(self, layer_id: int, expert_id: int) -> tuple[int, int]:
        key = _validate_key(layer_id, expert_id)
        with self._mu:
            if key in self._vram_map:
                return (OFFLOAD_TIER_VRAM, self._vram_map[key])
            if key in self._ram_map:
                return (OFFLOAD_TIER_RAM, self._ram_map[key])
            if key in self._nvme_map:
                return (OFFLOAD_TIER_NVME, -1)
            return (OFFLOAD_TIER_NONE, -1)

    def vram_slab(self) -> torch.Tensor:
        return self._vram_slab

    def ram_slab(self) -> torch.Tensor:
        return self._ram_slab

    def get_vram_slot_tensor(self, slot_idx: int) -> torch.Tensor:
        s = int(slot_idx)
        max_slots = self._vram_slots + (1 if self._reserve_zero_slot else 0)
        if s < 0 or s >= max_slots:
            raise ValueError("vram slot_idx out of range")
        return self._vram_slab[s]

    def get_ram_slot_tensor(self, slot_idx: int) -> torch.Tensor:
        s = int(slot_idx)
        if s < 0 or s >= self._ram_slots:
            raise ValueError("ram slot_idx out of range")
        return self._ram_slab[s]

    def get_zero_slot_tensor(self) -> torch.Tensor:
        if not self._reserve_zero_slot or self._zero_slot_idx < 0:
            raise RuntimeError("zero_slot is not reserved on this MateAsyncOffloadManager")
        return self._vram_slab[self._zero_slot_idx]

    def stats(self) -> dict[str, int]:
        with self._mu:
            return {
                "vram_hits": self._vram_hits,
                "ram_hits": self._ram_hits,
                "nvme_hits": self._nvme_hits,
                "bytes_h2d": self._bytes_h2d,
                "bytes_nvme": self._bytes_nvme,
                "vram_evictions": self._vram_evictions,
                "ram_evictions": self._ram_evictions,
                "prefetch_issued": self._prefetch_issued,
                "vram_used": len(self._vram_map),
                "vram_capacity": self._vram_slots,
                "ram_used": len(self._ram_map),
                "ram_capacity": self._ram_slots,
                "pinned_count": len(self._pinned_keys),
            }

    def reset_stats(self) -> None:
        with self._mu:
            self._vram_hits = 0
            self._ram_hits = 0
            self._nvme_hits = 0
            self._bytes_h2d = 0
            self._bytes_nvme = 0
            self._vram_evictions = 0
            self._ram_evictions = 0
            self._prefetch_issued = 0

    def flush(self) -> None:
        with self._state_cv:
            while self._pending_nvme_jobs > 0 and not self._closed:
                self._state_cv.wait()

    def close(self) -> None:
        with self._mu:
            if self._closed:
                return
            self._closed = True
            self._state_cv.notify_all()
        with self._io_cv:
            self._stop_workers = True
            self._io_cv.notify_all()
        for t in self._workers:
            if t.is_alive():
                t.join(timeout=2.0)
        self._workers.clear()
        if self._nvme_fd >= 0:
            os.close(self._nvme_fd)
            self._nvme_fd = -1


class MateAsyncOffloadManager:
    """Zero-GIL 3-tier VRAM/RAM/NVMe async expert prefetcher & cache manager.

    Automatically dispatches to the native C++/CUDA ``MateAsyncOffloadManager`` when
    the compiled extension and a CUDA device are available, and falls back to the
    100% API-compatible CPU PyTorch implementation otherwise.
    """

    def __init__(
        self,
        vram_slots: int,
        ram_slots: int,
        expert_bytes: int,
        *,
        device_index: int = 0,
        nvme_path: str | Path = "",
        io_threads: int = 2,
        reserve_zero_slot: bool = False,
        force_fallback: bool = False,
    ) -> None:
        nvme_str = str(nvme_path) if nvme_path else ""
        use_native = (
            (not force_fallback)
            and torch.cuda.is_available()
            and _use_direct_ext()
            and has_offload_async_ops()
        )
        if use_native:
            ext = get_cuda_ext()
            self._impl: Any = ext.MateAsyncOffloadManager(
                int(vram_slots),
                int(ram_slots),
                int(expert_bytes),
                int(device_index),
                nvme_str,
                int(io_threads),
                bool(reserve_zero_slot),
            )
            self._backend = "cuda_cpp"
        else:
            self._impl = _CpuAsyncOffloadManager(
                int(vram_slots),
                int(ram_slots),
                int(expert_bytes),
                int(device_index),
                nvme_str,
                int(io_threads),
                bool(reserve_zero_slot),
            )
            self._backend = "cpu_fallback"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def vram_capacity(self) -> int:
        return int(self._impl.vram_capacity)

    @property
    def ram_capacity(self) -> int:
        return int(self._impl.ram_capacity)

    @property
    def expert_bytes(self) -> int:
        return int(self._impl.expert_bytes)

    @property
    def device_index(self) -> int:
        return int(self._impl.device_index)

    @property
    def has_zero_slot(self) -> bool:
        return bool(self._impl.has_zero_slot)

    @property
    def zero_slot_index(self) -> int:
        return int(self._impl.zero_slot_index)

    @property
    def direct_io_active(self) -> bool:
        return bool(self._impl.direct_io_active)

    def __enter__(self) -> MateAsyncOffloadManager:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open_nvme_file(
        self,
        path: str | Path,
        *,
        parse_experts_mate: bool = True,
        use_direct_io: bool = False,
    ) -> int:
        return int(
            self._impl.open_nvme_file(str(path), bool(parse_experts_mate), bool(use_direct_io))
        )

    def register_nvme_expert(
        self, layer_id: int, expert_id: int, file_offset: int, payload_bytes: int
    ) -> None:
        self._impl.register_nvme_expert(
            int(layer_id), int(expert_id), int(file_offset), int(payload_bytes)
        )

    def stage_ram_expert(self, layer_id: int, expert_id: int, data: torch.Tensor) -> int:
        return int(self._impl.stage_ram_expert(int(layer_id), int(expert_id), data))

    def stage_vram_expert(
        self, layer_id: int, expert_id: int, data: torch.Tensor, *, pin: bool = False
    ) -> int:
        return int(self._impl.stage_vram_expert(int(layer_id), int(expert_id), data, bool(pin)))

    def pin_expert(self, layer_id: int, expert_id: int) -> bool:
        return bool(self._impl.pin_expert(int(layer_id), int(expert_id)))

    def unpin_expert(self, layer_id: int, expert_id: int) -> bool:
        return bool(self._impl.unpin_expert(int(layer_id), int(expert_id)))

    def pin_experts(self, layer_id: int, expert_ids: Sequence[int]) -> int:
        return int(self._impl.pin_experts(int(layer_id), [int(e) for e in expert_ids]))

    def is_pinned(self, layer_id: int, expert_id: int) -> bool:
        return bool(self._impl.is_pinned(int(layer_id), int(expert_id)))

    def prefetch_experts(self, layer_id: int, expert_ids: Sequence[int]) -> list[int]:
        return [int(s) for s in self._impl.prefetch_experts(int(layer_id), [int(e) for e in expert_ids])]

    def wait_and_get_slots(
        self,
        layer_id: int,
        expert_ids: Sequence[int],
        *,
        stream: Any = None,
    ) -> list[int]:
        stream_ptr = 0
        if stream is not None:
            stream_ptr = int(getattr(stream, "cuda_stream", stream))
        return [
            int(s)
            for s in self._impl.wait_and_get_slots(
                int(layer_id), [int(e) for e in expert_ids], stream_ptr
            )
        ]

    def record_compute_done(self, slots: Sequence[int], *, stream: Any = None) -> None:
        stream_ptr = 0
        if stream is not None:
            stream_ptr = int(getattr(stream, "cuda_stream", stream))
        self._impl.record_compute_done([int(s) for s in slots], stream_ptr)

    def tier_of(self, layer_id: int, expert_id: int) -> int:
        return int(self._impl.tier_of(int(layer_id), int(expert_id)))

    def get_slot(self, layer_id: int, expert_id: int) -> tuple[int, int]:
        tier, slot = self._impl.get_slot(int(layer_id), int(expert_id))
        return (int(tier), int(slot))

    def vram_slab(self) -> torch.Tensor:
        return self._impl.vram_slab()

    def ram_slab(self) -> torch.Tensor:
        return self._impl.ram_slab()

    def get_vram_slot_tensor(self, slot_idx: int) -> torch.Tensor:
        return self._impl.get_vram_slot_tensor(int(slot_idx))

    def get_ram_slot_tensor(self, slot_idx: int) -> torch.Tensor:
        return self._impl.get_ram_slot_tensor(int(slot_idx))

    def get_zero_slot_tensor(self) -> torch.Tensor:
        return self._impl.get_zero_slot_tensor()

    def stats(self) -> dict[str, int]:
        raw = self._impl.stats()
        return {str(k): int(v) for k, v in raw.items()}

    def reset_stats(self) -> None:
        self._impl.reset_stats()

    def flush(self) -> None:
        self._impl.flush()

    def close(self) -> None:
        self._impl.close()


def create_async_offload_manager(
    vram_slots: int,
    ram_slots: int,
    expert_bytes: int,
    *,
    device_index: int = 0,
    nvme_path: str | Path = "",
    io_threads: int = 2,
    reserve_zero_slot: bool = False,
    force_fallback: bool = False,
) -> MateAsyncOffloadManager:
    """Create a MateAsyncOffloadManager backed by CUDA C++ or CPU fallback."""
    return MateAsyncOffloadManager(
        vram_slots=vram_slots,
        ram_slots=ram_slots,
        expert_bytes=expert_bytes,
        device_index=device_index,
        nvme_path=nvme_path,
        io_threads=io_threads,
        reserve_zero_slot=reserve_zero_slot,
        force_fallback=force_fallback,
    )


__all__ = [
    "OFFLOAD_TIER_NONE",
    "OFFLOAD_TIER_NVME",
    "OFFLOAD_TIER_RAM",
    "OFFLOAD_TIER_VRAM",
    "MateAsyncOffloadManager",
    "create_async_offload_manager",
    "has_offload_async_ops",
]
