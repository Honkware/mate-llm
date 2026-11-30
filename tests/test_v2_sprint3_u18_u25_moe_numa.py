"""MATE v2 Sprint 3 tests for U18 (Ostinato + S2-MoE) and U25 (NUMA + io_uring/O_DIRECT)."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from mate.cuda_ext._ops_doorbell import (
    alloc_doorbell_mailbox,
    build_graph_slot_ids,
    doorbell_kick,
    read_mailbox_misses,
)
from mate.cuda_ext._ops_offload import create_async_offload_manager
from mate.linear import TrellisLinear
from mate.moe import QuantizedExpertFFN
from mate.offload_engine import (
    DoorbellOffloadEngine,
    ExpertsMateReader,
    ExpertsMateWriter,
    S2MoECandidateAggregate,
    S2MoEExpansionPlan,
    S2MoELosslessSpecHelper,
    ThreeTierExpertStore,
    encode_mixed_slot_entry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

M1_OWNED_FILES = [
    "mate/offload_engine.py",
    "mate/csrc/mate_offload_async.cu",
    "mate/csrc/mate_offload_async.cuh",
    "mate/cuda_ext/_ops_offload.py",
    "mate/csrc/mate_doorbell_moe.cu",
    "mate/csrc/mate_doorbell_moe.cuh",
    "mate/cuda_ext/_ops_doorbell.py",
    "mojo/runtime.mojo",
    "mate/csrc/runtime/arena.hpp",
    "mate/csrc/runtime/safetensors_mmap.hpp",
    "tests/test_v2_sprint3_u18_u25_moe_numa.py",
]


def _make_dummy_expert(
    hidden: int = 32,
    inter: int = 64,
    *,
    seed: int = 0,
    bits: int = 2,
) -> QuantizedExpertFFN:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    g = nn.Linear(hidden, inter, bias=False)
    u = nn.Linear(hidden, inter, bias=False)
    d = nn.Linear(inter, hidden, bias=False)
    with torch.no_grad():
        g.weight.normal_(0.0, 0.03, generator=gen)
        u.weight.normal_(0.0, 0.03, generator=gen)
        d.weight.normal_(0.0, 0.03, generator=gen)
    return QuantizedExpertFFN(
        gate_proj=TrellisLinear.from_linear(
            g, bits=bits, trellis_depth=8, seed=seed, role="routed_expert"
        ),
        up_proj=TrellisLinear.from_linear(
            u, bits=bits, trellis_depth=8, seed=seed, role="routed_expert"
        ),
        down_proj=TrellisLinear.from_linear(
            d, bits=bits, trellis_depth=8, seed=seed + 100, role="routed_expert"
        ),
    )


def _write_experts_mate(
    path: Path,
    num_layers: int,
    num_experts: int,
    hidden: int = 32,
    inter: int = 64,
) -> dict[tuple[int, int], QuantizedExpertFFN]:
    experts: dict[tuple[int, int], QuantizedExpertFFN] = {}
    with ExpertsMateWriter(path, num_layers=num_layers, num_experts_per_layer=num_experts) as w:
        for lid in range(num_layers):
            for eid in range(num_experts):
                exp = _make_dummy_expert(hidden=hidden, inter=inter, seed=100 * lid + eid + 1)
                experts[(lid, eid)] = exp
                w.add_expert(lid, eid, exp)
    return experts


# U18a: Ostinato All-Zero Dummy Slot & Doorbell Cold-Miss Detection


def test_u18_async_offload_manager_zero_slot_default_and_reserved() -> None:
    mgr_default = create_async_offload_manager(
        vram_slots=3, ram_slots=2, expert_bytes=4096, force_fallback=True
    )
    try:
        assert mgr_default.has_zero_slot is False
        assert mgr_default.zero_slot_index == -1
        assert mgr_default.vram_capacity == 3
        assert tuple(mgr_default.vram_slab().shape) == (3, 4096)
        with pytest.raises(RuntimeError):
            mgr_default.get_zero_slot_tensor()
    finally:
        mgr_default.close()

    mgr_zero = create_async_offload_manager(
        vram_slots=3,
        ram_slots=2,
        expert_bytes=4096,
        reserve_zero_slot=True,
        force_fallback=True,
    )
    try:
        assert mgr_zero.has_zero_slot is True
        assert mgr_zero.zero_slot_index == 3
        assert mgr_zero.vram_capacity == 3
        assert tuple(mgr_zero.vram_slab().shape) == (4, 4096)

        # Stage more experts than vram_capacity to force LRU eviction; zero slot must stay untouched.
        for eid in range(6):
            payload = torch.full((4096,), (eid + 1) * 17 % 251 + 1, dtype=torch.uint8)
            slot = mgr_zero.stage_vram_expert(0, eid, payload)
            assert 0 <= slot < 3
            assert slot != mgr_zero.zero_slot_index

        z_tensor = mgr_zero.get_zero_slot_tensor()
        assert tuple(z_tensor.shape) == (4096,)
        assert int(z_tensor.sum().item()) == 0
        assert torch.equal(mgr_zero.get_vram_slot_tensor(3), z_tensor)
    finally:
        mgr_zero.close()


def test_u18_doorbell_kick_and_build_graph_slot_ids_with_zero_slot() -> None:
    zero_slot_id = 4
    # Experts 0 and 2 are hot (slots 0 and mixed-bit slot 1); experts 1 and 3 are mapped to zero_slot_id;
    # expert 4 is -1 (cold).
    slot_table = torch.tensor(
        [0, zero_slot_id, encode_mixed_slot_entry(1, 3), zero_slot_id, -1],
        dtype=torch.int32,
    )
    topk_ids = torch.tensor([[0, 1, 2], [3, 4, 0]], dtype=torch.int32)

    mb_default = alloc_doorbell_mailbox(max_misses=16, pinned=False)
    doorbell_kick(mb_default, topk_ids, slot_table, layer_id=2)
    _, lid_def, misses_def = read_mailbox_misses(mb_default)
    assert lid_def == 2
    assert misses_def == [4]

    mb_zero = alloc_doorbell_mailbox(max_misses=16, pinned=False)
    doorbell_kick(mb_zero, topk_ids, slot_table, layer_id=2, zero_slot_id=zero_slot_id)
    _, lid_z, misses_z = read_mailbox_misses(mb_zero)
    assert lid_z == 2
    assert misses_z == [1, 3, 4]

    graph_slots = build_graph_slot_ids(topk_ids, slot_table, zero_slot_id)
    expected_slots = torch.tensor([[0, zero_slot_id, 1], [zero_slot_id, zero_slot_id, 0]], dtype=torch.int32)
    assert torch.equal(graph_slots, expected_slots)


# U18b: Ostinato Zero-PCIe-Copy Split CPU/GPU MoE Bit-Identical Parity


def test_u18_ostinato_zero_pcie_copy_bit_identical_parity(tmp_path: Path) -> None:
    mate_path = tmp_path / "experts.mate"
    num_layers = 2
    num_experts = 6
    hidden = 32
    inter = 64
    experts = _write_experts_mate(mate_path, num_layers, num_experts, hidden=hidden, inter=inter)

    with ExpertsMateReader(mate_path) as reader:
        # Only 2 hot VRAM slots per layer -> experts 2..5 are cold.
        store_ost = ThreeTierExpertStore(
            reader,
            total_vram_slots=4,
            ram_victim_slots=8,
            early_layers=0,
            reserve_zero_slot=True,
        )
        store_res = ThreeTierExpertStore(
            reader,
            total_vram_slots=num_layers * num_experts,
            ram_victim_slots=4,
            early_layers=0,
            reserve_zero_slot=False,
        )
        assert store_ost.zero_slot_id_for_layer(0) == store_ost.vram_slot_capacities[0]
        assert store_res.zero_slot_id_for_layer(0) == -1
        assert store_ost.stats()["zero_slot_reserved"] is True

        graph_tbl = store_ost.build_graph_slot_table(0)
        assert int((graph_tbl == store_ost.zero_slot_id_for_layer(0)).sum().item()) == (
            num_experts - store_ost.vram_slot_capacities[0]
        )

        eng_ost = DoorbellOffloadEngine(
            store_ost,
            async_doorbell_worker=False,
            async_prefetch_worker=False,
            ostinato_zero_pcie_copy=True,
        )
        eng_res = DoorbellOffloadEngine(
            store_res,
            async_doorbell_worker=False,
            async_prefetch_worker=False,
        )
        try:
            g = torch.Generator(device="cpu").manual_seed(42)
            for batch_m in (1, 4):
                x = torch.randn((batch_m, hidden), generator=g, dtype=torch.float32)
                # Mix hot (0, 1) and repeated cold (2, 4) experts across batch.
                topk_ids = torch.tensor([[0, 2, 4]] * batch_m, dtype=torch.int32)
                topk_w = torch.tensor([[0.5, 0.3, 0.2]] * batch_m, dtype=torch.float32)

                graph_slot_ids, cold_mask = eng_ost.build_ostinato_graph_dispatch(0, topk_ids)
                assert tuple(graph_slot_ids.shape) == (batch_m, 3)
                assert cold_mask[:, 0].any().item() is False
                assert cold_mask[:, 1:].all().item() is True

                out_ost = eng_ost.forward_layer(0, x, topk_ids, topk_w)
                out_res = eng_res.forward_layer(0, x, topk_ids, topk_w)
                max_diff = float((out_ost - out_res).abs().max().item())
                assert max_diff == 0.0, f"expected 0.000e+00 diff, got {max_diff}"

            st = eng_ost.stats()
            assert st["ostinato_zero_pcie_copy"] is True
            assert st["ostinato_zero_pcie_steps"] >= 2
            assert st["total_pcie_cold_routes"] == 0
            assert st["total_cpu_cold_routes"] > 0
        finally:
            eng_ost.close()
            eng_res.close()
    assert len(experts) == num_layers * num_experts


# U18c: S2-MoE Strictly-Lossless Adaptive Spec Helper


def test_u18_s2_moe_lossless_spec_helper_expansion_and_aggregation(tmp_path: Path) -> None:
    mate_path = tmp_path / "s2_experts.mate"
    _write_experts_mate(mate_path, num_layers=2, num_experts=8)

    with ExpertsMateReader(mate_path) as reader:
        store = ThreeTierExpertStore(
            reader, total_vram_slots=4, ram_victim_slots=4, early_layers=0
        )
        engine = DoorbellOffloadEngine(
            store, async_doorbell_worker=False, async_prefetch_worker=False
        )
        try:
            helper = S2MoELosslessSpecHelper(
                engine, min_draft_width=1, max_draft_width=6, cold_budget_per_layer=3
            )

            # High confidence with shared experts expands draft width > 1.
            high_plan = helper.plan_adaptive_expansion(
                [0.95, 0.92, 0.90, 0.88, 0.85],
                predicted_experts_by_layer={
                    0: [[0, 2], [0, 2], [1, 2], [0, 3], [1, 3]],
                },
            )
            assert isinstance(high_plan, S2MoEExpansionPlan)
            assert 2 <= high_plan.draft_width <= 5
            assert high_plan.estimated_verify_ms > 0.0

            # Cold budget cap stops expansion when unique cold experts exceed budget (3),
            # without dropping any experts.
            capped_plan = helper.plan_adaptive_expansion(
                [0.99, 0.99, 0.99, 0.99, 0.99],
                predicted_experts_by_layer={
                    0: [[2, 3], [4, 5], [6, 7], [2, 4], [3, 5]],
                },
            )
            assert capped_plan.draft_width == 1

            # Shared-KV candidate aggregation deduplicates cold experts accurately.
            agg = helper.aggregate_shared_kv_candidates(
                {
                    0: [[0, 2, 4], [0, 2, 5], [1, 2, 4]],
                    1: [[0, 3], [0, 3], [0, 3]],
                },
                prefix_keys=[10, 10, 20],
            )
            assert isinstance(agg, S2MoECandidateAggregate)
            assert agg.unique_experts_by_layer[0] == [0, 1, 2, 4, 5]
            assert agg.multiplicity_by_layer[0][2] == 3
            assert agg.multiplicity_by_layer[0][4] == 2
            assert agg.shared_prefix_groups == {10: [0, 1], 20: [2]}
            assert agg.dedup_savings_ratio > 0.5
            # Hot experts (0, 1 in layer 0) are excluded from cold_experts_by_layer.
            for hot_e in store._vram_hot_sets[0]:
                assert hot_e not in agg.cold_experts_by_layer[0]

            helper.observe_verify_outcome(k_drafted=4, n_accepted=3, unique_cold_experts=4)
            st = helper.stats()
            assert st["total_observations"] == 1
            assert st["total_drafted"] == 4
            assert st["total_accepted"] == 3
        finally:
            engine.close()


# U25b: ExpertsMateReader io_uring + O_DIRECT with Clean Fallback


def test_u25_experts_mate_reader_io_uring_and_direct_io_parity(tmp_path: Path) -> None:
    mate_path = tmp_path / "u25_experts.mate"
    _write_experts_mate(mate_path, num_layers=2, num_experts=4)

    keys = [(0, 0), (0, 2), (1, 1), (1, 3)]
    with ExpertsMateReader(mate_path) as ref_reader:
        assert ref_reader.direct_io_active is False
        assert ref_reader.io_uring_active is False
        ref_single = {k: ref_reader.read_expert_raw(*k, verify_checksum=True) for k in keys}
        ref_batch = ref_reader.read_experts_batch(keys, verify_checksum=True)
        assert ref_batch == ref_single

    with ExpertsMateReader(mate_path, use_direct_io=True, use_io_uring=True) as fast_reader:
        got_single = {k: fast_reader.read_expert_raw(*k, verify_checksum=True) for k in keys}
        got_batch = fast_reader.read_experts_batch(keys, verify_checksum=True)
        assert got_single == ref_single
        assert got_batch == ref_batch
        assert fast_reader.pread_count >= len(keys) * 2
        assert fast_reader.bytes_read > 0


def test_u25_io_uring_error_batch_drains_cqes_before_retry(tmp_path: Path) -> None:
    import os
    from mate.offload_engine import _IoUringBatchReader

    if sys.platform != "linux":
        pytest.skip("io_uring is Linux-only")

    try:
        reader = _IoUringBatchReader(entries=64)
    except OSError:
        pytest.skip("io_uring unavailable in this kernel environment")

    blob_path = tmp_path / "uring_drain.bin"
    blob_path.write_bytes(b"A" * 4096 + b"B" * 4096 + b"C" * 4096 + b"D" * 4096)
    fd = os.open(str(blob_path), os.O_RDONLY)
    try:
        # 1. Failing 4-SQE batch (SQE 0 reads past EOF, SQEs 1..3 are valid).
        #    Must drain all 4 CQEs before returning None so the CQ ring is clean.
        r1 = reader.read_batch(
            fd,
            [(10**9, 4096, 100), (0, 4096, 16), (4096, 4096, 16), (8192, 4096, 16)],
        )
        assert r1 is None

        # 2. Immediately follow with a smaller valid 2-SQE batch on the SAME reader.
        r2 = reader.read_batch(fd, [(0, 4096, 16), (4096, 4096, 16)])
        assert r2 == [b"A" * 16, b"B" * 16]

        # 3. Failing 2-SQE batch where both SQEs read past EOF, followed by valid 3-SQE batch.
        r3 = reader.read_batch(fd, [(10**9, 4096, 4096), (10**9 + 4096, 4096, 4096)])
        assert r3 is None

        r4 = reader.read_batch(fd, [(0, 4096, 32), (4096, 4096, 32), (8192, 4096, 32)])
        assert r4 == [b"A" * 32, b"B" * 32, b"C" * 32]
    finally:
        reader.close()
        os.close(fd)


# U25a: Compiled C++20 NUMA Arena + SafetensorsMmap Replication Test


def _write_mini_safetensors(path: Path) -> bytes:
    payload = bytes((i * 37 + 13) % 256 for i in range(256))
    header = {
        "router.weight": {
            "dtype": "U8",
            "shape": [256],
            "data_offsets": [0, len(payload)],
        }
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
    hdr_bytes += b" " * pad
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        fp.write(payload)
    return payload


def test_u25_cpp20_numa_arena_and_safetensors_replication(tmp_path: Path) -> None:
    st_path = tmp_path / "mini.safetensors"
    expected_payload = _write_mini_safetensors(st_path)

    cpp_src = tmp_path / "test_u25_numa.cpp"
    cpp_bin = tmp_path / "test_u25_numa"
    cpp_src.write_text(
        """
#include <cassert>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "arena.hpp"
#include "safetensors_mmap.hpp"

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string st_path = argv[1];

    // 1. VramArena NUMA + 2 MiB THP mmap allocation and move semantics.
    mate::runtime::NumaAllocOptions opts;
    opts.numa_node = 0;
    opts.use_thp_2m = true;
    opts.strict_bind = false;

    mate::runtime::VramArena arena(65536, opts);
    assert(arena.is_mmap());
    assert(arena.capacity() >= 65536);
    float* buf = arena.alloc_typed<float>(128);
    for (int i = 0; i < 128; ++i) buf[i] = static_cast<float>(i) * 0.5f;
    for (int i = 0; i < 128; ++i) assert(buf[i] == static_cast<float>(i) * 0.5f);

    mate::runtime::VramArena moved(std::move(arena));
    assert(moved.is_mmap());
    assert(arena.base_ptr() == nullptr);
    moved.release();
    assert(!moved.is_mmap());

    // 2. SafetensorsMmap open with NUMA/THP + replicate_tensor_to_numa byte parity.
    mate::runtime::SafetensorsMmap mm(st_path, 0, true);
    assert(mm.is_open());
    const auto& info = mm.tensor("router.weight");
    assert(info.nbytes == 256);

    auto rep = mm.replicate_tensor_to_numa("router.weight", 0, true);
    assert(!rep.empty());
    assert(rep.size() == info.nbytes);
    assert(std::memcmp(rep.data(), info.data, info.nbytes) == 0);

    auto rep_moved = std::move(rep);
    assert(rep.empty());
    assert(std::memcmp(rep_moved.data(), info.data, info.nbytes) == 0);

    std::cout << "U25_CPP20_NUMA_OK\\n";
    return 0;
}
""",
        encoding="ascii",
    )

    compile_cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{REPO_ROOT / 'mate/csrc/runtime'}",
        str(cpp_src),
        "-o",
        str(cpp_bin),
    ]
    res_cc = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    assert res_cc.returncode == 0, f"g++ failed:\n{res_cc.stderr}"
    assert res_cc.stderr == "", f"expected zero compiler warnings, got:\n{res_cc.stderr}"

    res_run = subprocess.run([str(cpp_bin), str(st_path)], capture_output=True, text=True, check=False)
    assert res_run.returncode == 0, f"binary failed:\n{res_run.stderr}"
    assert "U25_CPP20_NUMA_OK" in res_run.stdout
    assert len(expected_payload) == 256


# Source Verification & Strict Repo Hygiene Gate


def test_u18_u25_source_invariants_and_ascii_hygiene() -> None:
    runtime_mojo = (REPO_ROOT / "mojo/runtime.mojo").read_text(encoding="utf-8")
    assert "MAX_RUNTIME_THREADS = 256" in runtime_mojo
    assert "def numa_alloc_thp(" in runtime_mojo
    assert "def numa_free_thp(" in runtime_mojo
    assert "_MADV_HUGEPAGE" in runtime_mojo
    assert "_SYS_MBIND_X86_64" in runtime_mojo
    assert "if n > 64:" not in runtime_mojo
    assert "elif req > 64:" not in runtime_mojo

    offload_cu = (REPO_ROOT / "mate/csrc/mate_offload_async.cu").read_text(encoding="utf-8")
    assert "reserve_zero_slot" in offload_cu
    assert "cudaMemset(" in offload_cu
    assert "O_DIRECT" in offload_cu
    assert "get_zero_slot_tensor" in offload_cu

    doorbell_cu = (REPO_ROOT / "mate/csrc/mate_doorbell_moe.cu").read_text(encoding="utf-8")
    assert "zero_slot_id" in doorbell_cu
    assert "build_graph_slot_ids_kernel" in doorbell_cu
    assert "mate_cuda_build_graph_slot_ids" in doorbell_cu

    banned = "pre" + "set"
    for rel in M1_OWNED_FILES:
        data = (REPO_ROOT / rel).read_bytes()
        non_ascii = [b for b in data if b > 0x7F]
        assert not non_ascii, f"Non-ASCII byte(s) found in {rel}: {non_ascii[:8]}"
        text = data.decode("ascii")
        assert banned not in text.lower(), f"Forbidden term found in {rel}"
