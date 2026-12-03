"""Tests for C++/CUDA zero-GIL async 3-tier expert offload manager and CPU fallback."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mate.cuda_ext._build import _strip_cpp_comments_and_strings
from mate.cuda_ext._ops_offload import (
    OFFLOAD_TIER_NONE,
    OFFLOAD_TIER_NVME,
    OFFLOAD_TIER_RAM,
    OFFLOAD_TIER_VRAM,
    MateAsyncOffloadManager,
    create_async_offload_manager,
    has_offload_async_ops,
)
from mate.linear import TrellisLinear
from mate.moe import QuantizedExpertFFN
from mate.offload_engine import ExpertsMateWriter, serialize_expert_blob

_CSRC_DIR = Path(__file__).resolve().parent.parent / "mate" / "csrc"
_OFFLOAD_CUH = _CSRC_DIR / "mate_offload_async.cuh"
_OFFLOAD_CU = _CSRC_DIR / "mate_offload_async.cu"


def _check_cpp_static_invariants(path: Path) -> tuple[str, str]:
    assert path.is_file(), f"missing CUDA/C++ source file: {path}"
    raw = path.read_bytes()
    non_ascii = [(idx, b) for idx, b in enumerate(raw) if b >= 128]
    assert not non_ascii, f"non-ASCII byte {non_ascii[0][1]} at offset {non_ascii[0][0]} in {path}"

    text = raw.decode("ascii")
    stripped = _strip_cpp_comments_and_strings(text)

    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = set(pairs.values())
    stack: list[tuple[str, int]] = []
    line_no = 1
    for ch in stripped:
        if ch == "\n":
            line_no += 1
        elif ch in pairs:
            stack.append((pairs[ch], line_no))
        elif ch in closing:
            assert stack and stack[-1][0] == ch, (
                f"unbalanced delimiter {ch!r} at line {line_no} in {path}"
            )
            stack.pop()
    assert not stack, f"unclosed delimiter expecting {stack[-1][0]!r} opened at line {stack[-1][1]}"
    assert "roundf(" not in stripped, f"found forbidden roundf() in {path}"
    return text, stripped


def test_cuda_cpp_static_syntax_and_required_symbols():
    cuh_text, _ = _check_cpp_static_invariants(_OFFLOAD_CUH)
    cu_text, _ = _check_cpp_static_invariants(_OFFLOAD_CU)

    required_cuh = (
        "namespace mate_offload_async",
        "class MateAsyncOffloadManager",
        "prefetch_experts",
        "wait_and_get_slots",
        "pin_expert",
        "unpin_expert",
        "register_offload_async_ops(pybind11::module_& m)",
    )
    for sym in required_cuh:
        assert sym in cuh_text, f"missing symbol {sym!r} in mate_offload_async.cuh"

    required_cu = (
        "MateAsyncOffloadManager",
        "register_offload_async_ops",
        "py::gil_scoped_release",
        "cudaHostAlloc",
        "cudaStreamCreateWithFlags",
        "cudaStreamNonBlocking",
        "cudaEvent_t",
        "cudaEventCreateWithFlags",
        "cudaEventRecord",
        "cudaMemcpyAsync",
        "cudaMemcpyHostToDevice",
        "cudaStreamWaitEvent",
        "O_RDONLY",
        "pread(",
        "std::thread",
        "prefetch_experts",
        "wait_and_get_slots",
        "vram_hits",
        "ram_hits",
        "nvme_hits",
        "bytes_h2d",
        "bytes_nvme",
    )
    for sym in required_cu:
        assert sym in cu_text, f"missing symbol {sym!r} in mate_offload_async.cu"


def test_lru_hit_miss_eviction_and_demotion_cpu_fallback():
    expert_bytes = 256
    with create_async_offload_manager(
        vram_slots=2,
        ram_slots=4,
        expert_bytes=expert_bytes,
        io_threads=2,
        force_fallback=True,
    ) as mgr:
        assert mgr.backend == "cpu_fallback"
        assert mgr.vram_capacity == 2
        assert mgr.ram_capacity == 4
        assert mgr.expert_bytes == expert_bytes

        # Stage 3 experts in pinned RAM slab.
        payloads = {
            eid: torch.full((expert_bytes,), 10 + eid, dtype=torch.uint8)
            for eid in range(3)
        }
        for eid, data in payloads.items():
            ram_slot = mgr.stage_ram_expert(0, eid, data)
            assert 0 <= ram_slot < 4
            assert mgr.tier_of(0, eid) == OFFLOAD_TIER_RAM
            assert torch.equal(mgr.get_ram_slot_tensor(ram_slot), data)

        # Promote experts 0 and 1 from RAM -> VRAM.
        slots_01 = mgr.wait_and_get_slots(0, [0, 1])
        assert len(slots_01) == 2
        assert slots_01[0] != slots_01[1]
        assert mgr.tier_of(0, 0) == OFFLOAD_TIER_VRAM
        assert mgr.tier_of(0, 1) == OFFLOAD_TIER_VRAM
        assert torch.equal(mgr.get_vram_slot_tensor(slots_01[0]), payloads[0])
        assert torch.equal(mgr.get_vram_slot_tensor(slots_01[1]), payloads[1])

        st = mgr.stats()
        assert st["ram_hits"] == 2
        assert st["vram_hits"] == 0
        assert st["nvme_hits"] == 0
        assert st["bytes_h2d"] == 2 * expert_bytes
        assert st["vram_evictions"] == 0

        # Touch expert 0 so expert 1 becomes the LRU victim.
        slots_0 = mgr.wait_and_get_slots(0, [0])
        assert slots_0 == [slots_01[0]]
        assert mgr.stats()["vram_hits"] == 1

        # Fetch expert 2 -> must evict LRU victim (expert 1), NOT expert 0.
        slots_2 = mgr.wait_and_get_slots(0, [2])
        assert slots_2 == [slots_01[1]]
        assert mgr.tier_of(0, 0) == OFFLOAD_TIER_VRAM
        assert mgr.tier_of(0, 2) == OFFLOAD_TIER_VRAM
        assert mgr.tier_of(0, 1) == OFFLOAD_TIER_RAM
        assert torch.equal(mgr.get_vram_slot_tensor(slots_2[0]), payloads[2])

        st = mgr.stats()
        assert st["vram_evictions"] == 1
        assert st["ram_hits"] == 3
        assert st["bytes_h2d"] == 3 * expert_bytes

        # Re-fetching evicted expert 1 hits RAM (not NVMe) and restores exact bytes.
        slots_1_again = mgr.wait_and_get_slots(0, [1])
        assert torch.equal(mgr.get_vram_slot_tensor(slots_1_again[0]), payloads[1])
        assert mgr.stats()["ram_hits"] == 4
        assert mgr.stats()["nvme_hits"] == 0

        # Duplicate IDs in one batch resolve to the same slot without double-counting hits.
        dup_slots = mgr.wait_and_get_slots(0, [1, 2, 1])
        assert dup_slots[0] == dup_slots[2]
        assert dup_slots[0] != dup_slots[1]


def test_vram_staged_expert_demotes_losslessly_to_ram():
    expert_bytes = 128
    with MateAsyncOffloadManager(
        vram_slots=1,
        ram_slots=2,
        expert_bytes=expert_bytes,
        force_fallback=True,
    ) as mgr:
        d0 = torch.arange(expert_bytes, dtype=torch.uint8)
        d1 = (torch.arange(expert_bytes, dtype=torch.uint8) ^ 0x5A)

        s0 = mgr.stage_vram_expert(1, 0, d0, pin=False)
        assert s0 == 0
        assert mgr.tier_of(1, 0) == OFFLOAD_TIER_VRAM

        # Staging (1, 1) evicts (1, 0) from VRAM and demotes it into RAM slab.
        s1 = mgr.stage_vram_expert(1, 1, d1, pin=False)
        assert s1 == 0
        assert mgr.tier_of(1, 1) == OFFLOAD_TIER_VRAM
        assert mgr.tier_of(1, 0) == OFFLOAD_TIER_RAM

        # Fetching (1, 0) back hits RAM and reproduces exact bytes.
        s0_back = mgr.wait_and_get_slots(1, [0])[0]
        assert torch.equal(mgr.get_vram_slot_tensor(s0_back), d0)
        assert mgr.stats()["ram_hits"] == 1
        assert mgr.stats()["nvme_hits"] == 0


def test_nvme_raw_pread_prefetch_ram_eviction_and_telemetry(tmp_path: Path):
    expert_bytes = 512
    num_experts = 6
    nvme_file = tmp_path / "raw_experts.bin"

    # Build a raw binary backing file with distinct byte patterns per expert.
    expected: dict[int, torch.Tensor] = {}
    chunks: list[bytes] = []
    for eid in range(num_experts):
        pattern = torch.tensor(
            [((eid + 1) * 31 + j * 7) & 0xFF for j in range(expert_bytes)],
            dtype=torch.uint8,
        )
        expected[eid] = pattern
        chunks.append(bytes(pattern.tolist()))
    nvme_file.write_bytes(b"".join(chunks))

    with MateAsyncOffloadManager(
        vram_slots=2,
        ram_slots=3,
        expert_bytes=expert_bytes,
        nvme_path=nvme_file,
        io_threads=2,
        force_fallback=True,
    ) as mgr:
        for eid in range(num_experts):
            mgr.register_nvme_expert(0, eid, eid * expert_bytes, expert_bytes)
            assert mgr.tier_of(0, eid) == OFFLOAD_TIER_NVME
            assert mgr.get_slot(0, eid) == (OFFLOAD_TIER_NVME, -1)

        # Async prefetch experts 0 and 1 from NVMe into pinned RAM + VRAM.
        pf_slots = mgr.prefetch_experts(0, [0, 1])
        assert len(pf_slots) == 2
        assert pf_slots[0] != pf_slots[1]

        # Wait on prefetched experts -> should count as VRAM hits (zero duplicate NVMe reads).
        got_slots = mgr.wait_and_get_slots(0, [0, 1])
        assert got_slots == pf_slots
        assert torch.equal(mgr.get_vram_slot_tensor(got_slots[0]), expected[0])
        assert torch.equal(mgr.get_vram_slot_tensor(got_slots[1]), expected[1])

        st = mgr.stats()
        assert st["nvme_hits"] == 2
        assert st["ram_hits"] == 0
        assert st["vram_hits"] == 2
        assert st["prefetch_issued"] == 2
        assert st["bytes_nvme"] == 2 * expert_bytes
        assert st["bytes_h2d"] == 2 * expert_bytes

        # Prefetching already-resident experts must not re-read NVMe or inflate vram_hits.
        mgr.prefetch_experts(0, [0, 1])
        st_after_noop_pf = mgr.stats()
        assert st_after_noop_pf["nvme_hits"] == 2
        assert st_after_noop_pf["vram_hits"] == 2
        assert st_after_noop_pf["bytes_nvme"] == 2 * expert_bytes

        # Load experts 2 and 3 from NVMe (ram_slots=3 -> evicts oldest RAM entry 0 back to NVMe).
        s23 = mgr.wait_and_get_slots(0, [2, 3])
        assert torch.equal(mgr.get_vram_slot_tensor(s23[0]), expected[2])
        assert torch.equal(mgr.get_vram_slot_tensor(s23[1]), expected[3])

        st = mgr.stats()
        assert st["nvme_hits"] == 4
        assert st["bytes_nvme"] == 4 * expert_bytes
        assert st["bytes_h2d"] == 4 * expert_bytes
        assert st["ram_evictions"] == 1
        assert st["vram_evictions"] == 2

        # Exactly one of {0, 1} remains in RAM (ram_slots=3 holds {survivor, 2, 3}),
        # while the other was evicted back to NVMe (completion order across io_threads=2
        # determines which of the two parallel prefetches entered RAM LRU first).
        tiers_01 = {eid: mgr.tier_of(0, eid) for eid in (0, 1)}
        assert set(tiers_01.values()) == {OFFLOAD_TIER_RAM, OFFLOAD_TIER_NVME}
        ram_eid = next(eid for eid, tier in tiers_01.items() if tier == OFFLOAD_TIER_RAM)
        nvme_eid = next(eid for eid, tier in tiers_01.items() if tier == OFFLOAD_TIER_NVME)

        # Fetching the RAM-resident expert hits RAM (zero NVMe bytes added);
        # fetching the evicted expert hits NVMe.
        s_ram = mgr.wait_and_get_slots(0, [ram_eid])[0]
        assert torch.equal(mgr.get_vram_slot_tensor(s_ram), expected[ram_eid])
        st = mgr.stats()
        assert st["ram_hits"] == 1
        assert st["nvme_hits"] == 4
        assert st["bytes_nvme"] == 4 * expert_bytes
        assert st["bytes_h2d"] == 5 * expert_bytes

        s_nvme = mgr.wait_and_get_slots(0, [nvme_eid])[0]
        assert torch.equal(mgr.get_vram_slot_tensor(s_nvme), expected[nvme_eid])
        st = mgr.stats()
        assert st["nvme_hits"] == 5
        assert st["bytes_nvme"] == 5 * expert_bytes
        assert st["bytes_h2d"] == 6 * expert_bytes

        # Verify reset_stats clears counters while keeping residency intact.
        mgr.reset_stats()
        st_reset = mgr.stats()
        assert st_reset["vram_hits"] == 0
        assert st_reset["ram_hits"] == 0
        assert st_reset["nvme_hits"] == 0
        assert st_reset["bytes_h2d"] == 0
        assert st_reset["bytes_nvme"] == 0
        assert st_reset["vram_used"] == 2


def test_nvme_experts_mate_auto_index_parsing(tmp_path: Path):
    gen = torch.Generator().manual_seed(42)

    def _make_tiny_expert(seed: int) -> QuantizedExpertFFN:
        g = nn.Linear(16, 16, bias=False)
        u = nn.Linear(16, 16, bias=False)
        d = nn.Linear(16, 16, bias=False)
        with torch.no_grad():
            g.weight.normal_(0.0, 0.05, generator=gen)
            u.weight.normal_(0.0, 0.05, generator=gen)
            d.weight.normal_(0.0, 0.05, generator=gen)
        return QuantizedExpertFFN(
            TrellisLinear.from_linear(g, bits=2, trellis_depth=8, seed=seed, role="routed_expert"),
            TrellisLinear.from_linear(u, bits=2, trellis_depth=8, seed=seed + 1, role="routed_expert"),
            TrellisLinear.from_linear(d, bits=2, trellis_depth=8, seed=seed + 2, role="routed_expert"),
        )

    experts = [[_make_tiny_expert(lid * 10 + eid) for eid in range(3)] for lid in range(2)]
    mate_path = tmp_path / "experts.mate"
    with ExpertsMateWriter(mate_path, num_layers=2, num_experts_per_layer=3) as writer:
        descs = writer.write_layers(experts)

    max_payload = max(d.payload_bytes for d in descs.values())
    with MateAsyncOffloadManager(
        vram_slots=3,
        ram_slots=4,
        expert_bytes=max_payload,
        io_threads=2,
        force_fallback=True,
    ) as mgr:
        n_indexed = mgr.open_nvme_file(mate_path, parse_experts_mate=True)
        assert n_indexed == 6
        for lid in range(2):
            for eid in range(3):
                assert mgr.tier_of(lid, eid) == OFFLOAD_TIER_NVME

        # Prefetch layer 1 experts and verify exact serialized bytes loaded via pread.
        mgr.prefetch_experts(1, [0, 1, 2])
        slots = mgr.wait_and_get_slots(1, [0, 1, 2])
        for eid, slot in zip((0, 1, 2), slots):
            expected_blob, _ = serialize_expert_blob(experts[1][eid])
            actual_slice = bytes(mgr.get_vram_slot_tensor(slot)[: len(expected_blob)].tolist())
            assert actual_slice == expected_blob

        st = mgr.stats()
        assert st["nvme_hits"] == 3
        assert st["vram_hits"] == 3
        assert st["bytes_nvme"] == sum(descs[(1, e)].payload_bytes for e in range(3))


def test_hot_expert_pinning_and_all_pinned_guard():
    expert_bytes = 64
    with MateAsyncOffloadManager(
        vram_slots=3,
        ram_slots=8,
        expert_bytes=expert_bytes,
        force_fallback=True,
    ) as mgr:
        for eid in range(8):
            data = torch.full((expert_bytes,), eid + 1, dtype=torch.uint8)
            mgr.stage_ram_expert(0, eid, data)

        # Pre-pin expert 0 before loading, and pin expert 1 after loading.
        assert mgr.pin_expert(0, 0) is False
        assert mgr.is_pinned(0, 0) is True
        slots_01 = mgr.wait_and_get_slots(0, [0, 1])
        assert mgr.pin_expert(0, 1) is True
        assert mgr.stats()["pinned_count"] == 2

        pinned_slot_0, pinned_slot_1 = slots_01

        # Stream experts 2..7 through the single remaining unpinned VRAM slot.
        for eid in range(2, 8):
            s = mgr.wait_and_get_slots(0, [eid])[0]
            assert s not in (pinned_slot_0, pinned_slot_1)
            assert mgr.get_slot(0, 0) == (OFFLOAD_TIER_VRAM, pinned_slot_0)
            assert mgr.get_slot(0, 1) == (OFFLOAD_TIER_VRAM, pinned_slot_1)

        # Pinned experts remain hot hits in their original VRAM slots.
        hits_before = mgr.stats()["vram_hits"]
        assert mgr.wait_and_get_slots(0, [0, 1]) == [pinned_slot_0, pinned_slot_1]
        assert mgr.stats()["vram_hits"] == hits_before + 2

        # Pinning the 3rd resident expert fills all VRAM slots with pins; eviction must raise.
        assert mgr.pin_experts(0, [7]) == 1
        assert mgr.stats()["pinned_count"] == 3
        with pytest.raises(RuntimeError, match="no evictable VRAM slots"):
            mgr.wait_and_get_slots(0, [2])

        # Unpinning expert 1 restores evictability immediately.
        assert mgr.unpin_expert(0, 1) is True
        assert mgr.is_pinned(0, 1) is False
        new_slot_2 = mgr.wait_and_get_slots(0, [2])[0]
        assert new_slot_2 == pinned_slot_1
        assert mgr.tier_of(0, 1) == OFFLOAD_TIER_RAM
        assert mgr.tier_of(0, 0) == OFFLOAD_TIER_VRAM


def test_validation_and_lifecycle_edge_cases():
    with pytest.raises(ValueError):
        MateAsyncOffloadManager(vram_slots=0, ram_slots=1, expert_bytes=64, force_fallback=True)
    with pytest.raises(ValueError):
        MateAsyncOffloadManager(vram_slots=1, ram_slots=1, expert_bytes=0, force_fallback=True)

    mgr = MateAsyncOffloadManager(vram_slots=2, ram_slots=2, expert_bytes=64, force_fallback=True)
    try:
        assert mgr.tier_of(0, 99) == OFFLOAD_TIER_NONE
        assert mgr.get_slot(0, 99) == (OFFLOAD_TIER_NONE, -1)
        assert mgr.prefetch_experts(0, []) == []
        assert mgr.wait_and_get_slots(0, []) == []

        with pytest.raises(RuntimeError, match="not in VRAM, RAM, or NVMe"):
            mgr.wait_and_get_slots(0, [99])

        with pytest.raises(ValueError, match="more unique experts than vram_slots"):
            mgr.wait_and_get_slots(0, [0, 1, 2])

        mgr.record_compute_done([0, 1])
        mgr.flush()
    finally:
        mgr.close()
        # Idempotent close.
        mgr.close()

    # has_offload_async_ops must return a bool cleanly without crashing on CPU.
    assert isinstance(has_offload_async_ops(), bool)
