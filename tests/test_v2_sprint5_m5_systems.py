"""Sprint 5 M5 tests: FlatCakeKvPool (U30), TrellisSweepPrefillExecutor, and SlackKV."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from mate.engram import encode_gaterq1_rows
from mate.linear import TrellisLinear
from mate.moe import QuantizedExpertFFN
from mate.offload_engine import (
    ExpertsMateReader,
    ExpertsMateWriter,
    ThreeTierExpertStore,
    TrellisSweepLayerPlan,
    TrellisSweepPrefillExecutor,
    TrellisSweepStats,
)
from mate.sparse_kv import (
    GateRQKeySignIndex,
    SlackKVLookaheadController,
    SparseR4KVCache,
    pack_gaterq_key_signs,
    score_gaterq_key_signs,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "mate" / "csrc" / "runtime"

S5_M5_OWNED_FILES = [
    "mate/offload_engine.py",
    "mate/sparse_kv.py",
    "mate/csrc/runtime/arena.hpp",
    "tests/test_v2_sprint5_m5_systems.py",
]


def _compile_and_run_cpp(tmp_path: Path, name: str, source: str) -> subprocess.CompletedProcess[str]:
    src_path = tmp_path / f"{name}.cpp"
    bin_path = tmp_path / name
    src_path.write_text(source, encoding="utf-8")
    compile_res = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f"-I{RUNTIME_DIR}",
            str(src_path),
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, (
        f"Compilation failed:\nstdout:\n{compile_res.stdout}\nstderr:\n{compile_res.stderr}"
    )
    assert compile_res.stderr == "", f"Unexpected compiler warnings:\n{compile_res.stderr}"

    run_res = subprocess.run(
        [str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, (
        f"Test binary failed (rc={run_res.returncode}):\n"
        f"stdout:\n{run_res.stdout}\nstderr:\n{run_res.stderr}"
    )
    return run_res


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
            u, bits=bits, trellis_depth=8, seed=seed + 17, role="routed_expert"
        ),
        down_proj=TrellisLinear.from_linear(
            d, bits=bits, trellis_depth=8, seed=seed + 101, role="routed_expert"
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
                w.add_expert(lid, eid, exp)
                experts[(lid, eid)] = exp
    return experts


def _resident_moe_reference(
    experts: dict[tuple[int, int], QuantizedExpertFFN],
    layer_id: int,
    x_tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_expert: nn.Module | None = None,
) -> torch.Tensor:
    orig_shape = x_tokens.shape
    orig_dtype = x_tokens.dtype
    x2d = x_tokens.reshape(-1, x_tokens.shape[-1]).float()
    num_tokens, hidden_dim = int(x2d.shape[0]), int(x2d.shape[1])
    ids = topk_ids.reshape(num_tokens, -1).tolist()
    ws = topk_weights.reshape(num_tokens, -1).float().tolist()
    with torch.no_grad():
        out = (
            shared_expert(x2d).float()
            if shared_expert is not None
            else torch.zeros((num_tokens, hidden_dim), dtype=torch.float32)
        )
        for tok in range(num_tokens):
            pairs = sorted(
                [(int(eid), float(w)) for eid, w in zip(ids[tok], ws[tok])],
                key=lambda item: item[0],
            )
            for eid, w in pairs:
                y = experts[(layer_id, eid)](x2d[tok : tok + 1]).float()[0]
                out[tok] = out[tok] + w * y
    return out.to(dtype=orig_dtype).reshape(orig_shape)


# ---------------------------------------------------------------------------
# 1. U30 FlatCakeKvPool C++20 Harness Tests
# ---------------------------------------------------------------------------


def test_flatcake_kv_pool_cpp20_dram_nvme_pingpong(tmp_path: Path) -> None:
    nvme_file = tmp_path / "flatcake_kv.bin"
    cpp_src = f"""
#include "arena.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

int main() {{
    using namespace mate::runtime;

    static_assert(kFlatCakePageAlign == 4096, "FlatCake page align must be 4 KiB");

    // Verify existing VramArena and KvPagePool are completely untouched.
    VramArena arena(64 * 1024);
    KvPagePool legacy_pool(arena, 8, 1024);
    int32_t p0 = legacy_pool.alloc_page();
    assert(p0 == 0);
    assert(legacy_pool.free_page(p0));

    // Configure FlatCakeKvPool: 3 layers, 6 slots/layer (2 DRAM + 4 NVMe), 3000B payload -> 4096B stride.
    FlatCakeConfig cfg;
    cfg.num_layers = 3;
    cfg.slots_per_layer = 6;
    cfg.page_bytes = 3000;
    cfg.dram_slots_per_layer = 2;
    cfg.ping_pong_slots = 2;
    cfg.window_pages = 4;
    cfg.nvme_backing_path = "{nvme_file.as_posix()}";
    cfg.use_direct_io = true;

    FlatCakeKvPool pool(cfg);
    assert(pool.page_stride() == 4096);
    assert(pool.num_layers() == 3);
    assert(pool.dram_slots_per_layer() == 2);
    assert(pool.nvme_slots_per_layer() == 4);
    assert(pool.ping_pong_slots() == 2);

    // Check tier mapping and 4 KiB alignment invariants.
    for (uint32_t l = 0; l < 3; ++l) {{
        for (uint32_t s = 0; s < 2; ++s) {{
            assert(pool.tier_of(l, s) == FlatCakeTier::kDram);
            void* ptr = pool.dram_page_ptr(l, s);
            assert(ptr != nullptr);
            assert((reinterpret_cast<uintptr_t>(ptr) % kFlatCakePageAlign) == 0);
        }}
        for (uint32_t s = 2; s < 6; ++s) {{
            assert(pool.tier_of(l, s) == FlatCakeTier::kNvme);
            assert(pool.dram_page_ptr(l, s) == nullptr);
            assert((pool.nvme_page_offset(l, s) % kFlatCakePageAlign) == 0);
        }}
        assert(pool.tier_of(l, 6) == FlatCakeTier::kNone);
    }}
    for (uint32_t w = 0; w < 2; ++w) {{
        for (size_t i = 0; i < 4; ++i) {{
            void* wptr = pool.window_ptr(w, i);
            assert(wptr != nullptr);
            assert((reinterpret_cast<uintptr_t>(wptr) % kFlatCakePageAlign) == 0);
        }}
    }}

    // Write unique patterns to every (layer, slot) across DRAM and NVMe tiers.
    std::vector<uint8_t> payload(3000);
    std::vector<uint8_t> readback(3000);
    for (uint32_t l = 0; l < 3; ++l) {{
        for (uint32_t s = 0; s < 6; ++s) {{
            for (size_t i = 0; i < payload.size(); ++i) {{
                payload[i] = static_cast<uint8_t>((l * 53 + s * 17 + i) & 0xFF);
            }}
            assert(pool.write_page(l, s, payload.data(), payload.size()));
        }}
    }}

    // Verify exact roundtrip for both DRAM and NVMe tiers.
    for (uint32_t l = 0; l < 3; ++l) {{
        for (uint32_t s = 0; s < 6; ++s) {{
            std::memset(readback.data(), 0, readback.size());
            assert(pool.read_page(l, s, readback.data(), readback.size()));
            for (size_t i = 0; i < readback.size(); ++i) {{
                uint8_t expected = static_cast<uint8_t>((l * 53 + s * 17 + i) & 0xFF);
                assert(readback[i] == expected);
            }}
        }}
    }}

    // Verify ping-pong staging window (mix of DRAM and NVMe slots for layer 1 and layer 2).
    const int32_t slots_l1[4] = {{0, 3, 1, 5}};
    const size_t staged1 = pool.stage_layer_to_window(1, slots_l1, 4);
    assert(staged1 == 4);
    const uint32_t wslot1 = pool.window_slot(1);
    assert(wslot1 == 1);
    for (size_t idx = 0; idx < 4; ++idx) {{
        const uint8_t* wptr = static_cast<const uint8_t*>(pool.window_ptr(wslot1, idx));
        assert(wptr != nullptr);
        uint32_t s = static_cast<uint32_t>(slots_l1[idx]);
        for (size_t i = 0; i < 3000; ++i) {{
            uint8_t expected = static_cast<uint8_t>((1 * 53 + s * 17 + i) & 0xFF);
            assert(wptr[i] == expected);
        }}
    }}

    // Stage single NVMe slot directly to ping-pong window slot 0.
    void* direct_stage = pool.stage_to_ping_pong(2, 4, 0, 0);
    assert(direct_stage != nullptr);
    const uint8_t* dptr = static_cast<const uint8_t*>(direct_stage);
    for (size_t i = 0; i < 3000; ++i) {{
        uint8_t expected = static_cast<uint8_t>((2 * 53 + 4 * 17 + i) & 0xFF);
        assert(dptr[i] == expected);
    }}

    // Verify stats counters.
    assert(pool.dram_hits() == 3 * 2 * 2 + 2);
    assert(pool.nvme_writes() == 3 * 4);
    assert(pool.nvme_reads() == 3 * 4 + 3);
    assert(pool.ping_pong_stages() == 5);
    // is_direct_io_active() may be true or false depending on tmpfs/ext4; just verify callable.
    (void)pool.is_direct_io_active();

    std::cout << "FLATCAKE_OK direct_io=" << (pool.is_direct_io_active() ? 1 : 0) << "\\n";
    return 0;
}}
"""
    res = _compile_and_run_cpp(tmp_path, "test_flatcake_pool", cpp_src)
    assert "FLATCAKE_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. TrellisSweepPrefillExecutor Tests
# ---------------------------------------------------------------------------


def test_trellis_sweep_pareto_split_and_exact_parity(tmp_path: Path) -> None:
    mate_path = tmp_path / "experts.mate"
    num_layers = 2
    num_experts = 8
    hidden = 32
    inter = 64
    experts = _write_experts_mate(mate_path, num_layers, num_experts, hidden=hidden, inter=inter)

    with ExpertsMateReader(mate_path) as reader:
        # 2 VRAM hot slots per layer (experts 0, 1); experts 2..7 are cold on NVMe.
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=4,
            ram_victim_slots=0,
            min_slots_per_layer=2,
            preload_initial_hot=True,
        )
        executor = TrellisSweepPrefillExecutor(
            store,
            heavy_token_fraction=0.75,
            min_heavy_tokens=4,
            device="cpu",
        )

        # Build a skewed routing table for 20 tokens, top-2:
        # Experts 0,1 (VRAM hot) + Expert 2 (cold heavy, 12 routes) carry >= 75% of routes,
        # while experts 4, 5, 6, 7 are cold low-multiplicity tail experts (1-2 routes each).
        rows_l0 = (
            [[0, 2]] * 9
            + [[1, 2]] * 4
            + [[0, 3]] * 2
            + [[1, 4]] * 2
            + [[5, 6]] * 1
            + [[6, 7]] * 1
            + [[4, 7]] * 1
        )
        assert len(rows_l0) == 20
        topk_ids_l0 = torch.tensor(rows_l0, dtype=torch.int64)
        gen = torch.Generator().manual_seed(123)
        topk_w_l0 = torch.softmax(torch.randn(20, 2, generator=gen), dim=-1)
        x_tokens = torch.randn(20, hidden, generator=gen, dtype=torch.float32)

        plan0 = executor.plan_layer(0, topk_ids_l0)
        assert isinstance(plan0, TrellisSweepLayerPlan)
        assert set(plan0.vram_hot_experts) == {0, 1}
        assert 2 in plan0.heavy_gpu_experts
        assert set(plan0.heavy_gpu_experts).isdisjoint(set(plan0.tail_cpu_experts))
        assert len(plan0.tail_cpu_experts) >= 3
        assert plan0.heavy_token_fraction_actual >= 0.75

        preads_before = reader.pread_count
        y_sweep0, _ = executor.sweep_layer(0, x_tokens, topk_ids_l0, topk_w_l0)
        preads_delta = reader.pread_count - preads_before

        # Weight-once invariant: at most 1 NVMe read per unique cold expert (6 cold experts: 2..7).
        assert preads_delta == len(plan0.cold_reads_needed)
        assert preads_delta == 6

        y_ref0 = _resident_moe_reference(experts, 0, x_tokens, topk_ids_l0, topk_w_l0)
        torch.testing.assert_close(y_sweep0, y_ref0, rtol=1e-5, atol=1e-5)

        # Multi-layer sweep with shared experts and residual chaining.
        rows_l1 = [[0, 3]] * 10 + [[1, 5]] * 6 + [[2, 4]] * 2 + [[6, 7]] * 2
        topk_ids_l1 = torch.tensor(rows_l1, dtype=torch.int64)
        topk_w_l1 = torch.softmax(torch.randn(20, 2, generator=gen), dim=-1)
        shared_0 = nn.Linear(hidden, hidden, bias=False)
        shared_1 = nn.Linear(hidden, hidden, bias=False)

        executor.reset_stats()
        outs, plans, stats = executor.sweep_layers(
            x_tokens,
            [topk_ids_l0, topk_ids_l1],
            [topk_w_l0, topk_w_l1],
            shared_experts=[shared_0, shared_1],
            residual=True,
        )
        assert isinstance(stats, TrellisSweepStats)
        assert stats.layers_swept == 2
        assert stats.total_tokens == 40
        assert stats.total_routes == 80
        assert stats.weight_once_violations == 0
        assert stats.gpu_heavy_routes + stats.cpu_tail_routes == 80
        assert len(outs) == 2 and len(plans) == 2

        ref_0 = _resident_moe_reference(
            experts, 0, x_tokens, topk_ids_l0, topk_w_l0, shared_expert=shared_0
        )
        ref_1 = _resident_moe_reference(
            experts, 1, x_tokens + ref_0, topk_ids_l1, topk_w_l1, shared_expert=shared_1
        )
        torch.testing.assert_close(outs[0], ref_0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(outs[1], ref_1, rtol=1e-5, atol=1e-5)


def test_trellis_sweep_empty_t0_layer(tmp_path: Path) -> None:
    mate_path = tmp_path / "experts_t0.mate"
    hidden = 16
    _write_experts_mate(mate_path, num_layers=2, num_experts=2, hidden=hidden, inter=32)

    with ExpertsMateReader(mate_path) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=2,
            ram_victim_slots=0,
            min_slots_per_layer=1,
            preload_initial_hot=True,
        )
        executor = TrellisSweepPrefillExecutor(store, device="cpu")

        x_empty = torch.empty((0, hidden), dtype=torch.float32)
        ids_empty = torch.empty((0, 2), dtype=torch.long)
        w_empty = torch.empty((0, 2), dtype=torch.float32)

        y0, plan0 = executor.sweep_layer(0, x_empty, ids_empty, w_empty)
        assert y0.shape == (0, hidden)
        assert y0.dtype == torch.float32
        assert plan0.layer_id == 0
        assert plan0.heavy_gpu_experts == ()
        assert plan0.tail_cpu_experts == ()
        assert plan0.cold_reads_needed == ()
        assert executor.stats().layers_swept == 1
        assert executor.stats().total_tokens == 0
        assert executor.stats().total_routes == 0

        executor.reset_stats()
        outs, plans, stats = executor.sweep_layers(
            x_empty,
            [ids_empty, ids_empty],
            [w_empty, w_empty],
            residual=True,
        )
        assert len(outs) == 2 and len(plans) == 2
        assert outs[0].shape == (0, hidden) and outs[1].shape == (0, hidden)
        assert stats.layers_swept == 2
        assert stats.total_tokens == 0
        assert stats.total_routes == 0


# ---------------------------------------------------------------------------
# 3. SlackKV (GateRQ 1-Bit Key-Sign Index + Q-Lookahead + SparseR4KVCache)
# ---------------------------------------------------------------------------


def test_pack_gaterq_key_signs_matches_engram_layout() -> None:
    gen = torch.Generator().manual_seed(7)
    k = torch.randn(16, 128, generator=gen, dtype=torch.float32)
    packed, scales = pack_gaterq_key_signs(k)

    # Compare bit-for-bit against mate/engram.py:encode_gaterq1_rows.
    engram_rows, meta = encode_gaterq1_rows(k, tile_len=128)
    assert meta["row_stride"] == 18  # 16 sign bytes + 2 scale bytes
    expected_packed = torch.from_numpy(engram_rows[:, :16].copy())
    expected_scales = torch.from_numpy(engram_rows[:, 16:18].copy().view(np.float16).reshape(16))

    assert torch.equal(packed, expected_packed)
    assert torch.equal(scales, expected_scales)

    # Non-multiple-of-8 dimension should pack cleanly without error.
    k_odd = torch.randn(4, 13, generator=gen, dtype=torch.float32)
    p_odd, s_odd = pack_gaterq_key_signs(k_odd)
    assert p_odd.shape == (4, 2)
    assert s_odd.shape == (4,)
    q_odd = torch.randn(4, 13, generator=gen, dtype=torch.float32)
    sc_odd = score_gaterq_key_signs(q_odd, p_odd, s_odd, dim=13)
    assert sc_odd.shape == (4,)
    assert torch.isfinite(sc_odd).all()


def test_gaterq_key_sign_index_compression_and_correlation() -> None:
    gen = torch.Generator().manual_seed(99)
    num_layers = 4
    n_blocks = 128
    d_idx = 256
    idx = GateRQKeySignIndex(
        num_layers=num_layers,
        max_blocks_per_seq=n_blocks,
        h_idx_k=1,
        d_idx=d_idx,
    )
    # 256 FP16 = 512 bytes vs 32 sign bytes + 2 scale bytes = 34 bytes -> ~15.06x compression.
    ratio = idx.compression_ratio_vs_fp16()
    assert 14.0 < ratio < 16.0

    # For d_idx=512: 1024 bytes vs 66 bytes -> ~15.52x (approaching 16x).
    idx_512 = GateRQKeySignIndex(num_layers=1, max_blocks_per_seq=32, h_idx_k=1, d_idx=512)
    assert idx_512.compression_ratio_vs_fp16() > 15.5

    k_sum = torch.randn(n_blocks, 1, d_idx, generator=gen, dtype=torch.float32)
    q = torch.randn(1, d_idx, generator=gen, dtype=torch.float32)
    idx.update_blocks(0, range(n_blocks), k_sum)

    _, gaterq_scores = idx.score_blocks(0, q, num_valid_blocks=n_blocks)
    exact_scores = (k_sum[:, 0, :] * q).sum(dim=-1)

    # Pearson correlation between 1-bit GateRQ scores and exact FP32 dot products should be high.
    corr = float(
        torch.corrcoef(torch.stack([gaterq_scores, exact_scores]))[0, 1].item()
    )
    assert corr > 0.75, f"Expected strong correlation > 0.75, got {corr:.4f}"

    # Verify sink and local protection during top-K selection.
    sel_ids, _ = idx.score_blocks(
        0, q, num_valid_blocks=n_blocks, top_k=24, n_sink_blocks=4, n_local_blocks=8
    )
    sel_set = set(sel_ids.tolist())
    assert len(sel_set) == 24
    for sb in range(4):
        assert sb in sel_set
    for lb in range(n_blocks - 8, n_blocks):
        assert lb in sel_set


def test_slack_kv_lookahead_controller_convergence_and_prefetch() -> None:
    gen = torch.Generator().manual_seed(2026)
    num_layers = 6
    hidden_dim = 32
    d_idx = 32

    ctrl = SlackKVLookaheadController(
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        d_idx=d_idx,
        lookahead_horizon=1,
        lr=0.8,
        slack_min_layer=2,
    )

    # True unknown cross-layer linear map from layer 2 residual -> layer 3 query.
    true_map = torch.randn(d_idx, hidden_dim, generator=gen) / (hidden_dim**0.5)
    eval_x = torch.randn(16, hidden_dim, generator=gen)
    eval_y = eval_x @ true_map.T

    cos_init = float(
        torch.nn.functional.cosine_similarity(
            ctrl.predict_next_query(2, eval_x), eval_y, dim=-1
        ).mean().item()
    )

    for _ in range(200):
        batch_x = torch.randn(8, hidden_dim, generator=gen)
        batch_y = batch_x @ true_map.T
        ctrl.online_update(2, batch_x, batch_y)

    cos_after = float(
        torch.nn.functional.cosine_similarity(
            ctrl.predict_next_query(2, eval_x), eval_y, dim=-1
        ).mean().item()
    )
    assert cos_after > cos_init + 0.35
    assert cos_after > 0.90

    # Verify plan_prefetch_blocks enforces slack_min_layer and sink/local protection.
    sign_idx = GateRQKeySignIndex(num_layers=num_layers, max_blocks_per_seq=64, h_idx_k=1, d_idx=d_idx)
    k_sum = torch.randn(64, 1, d_idx, generator=gen)
    sign_idx.update_blocks(3, range(64), k_sum)

    # src_layer=0 -> target_layer=1 < slack_min_layer=2 -> returns -1 and empty tensor.
    tgt_early, blks_early = ctrl.plan_prefetch_blocks(
        0, eval_x[0], sign_idx, top_k_blocks=16, n_sink_blocks=4, n_local_blocks=6, num_valid_blocks=64
    )
    assert tgt_early == -1
    assert blks_early.numel() == 0

    # src_layer=2 -> target_layer=3 >= slack_min_layer=2 -> valid prefetch plan with sink+local.
    tgt_slack, blks_slack = ctrl.plan_prefetch_blocks(
        2, eval_x[0], sign_idx, top_k_blocks=16, n_sink_blocks=4, n_local_blocks=6, num_valid_blocks=64
    )
    assert tgt_slack == 3
    assert blks_slack.numel() == 16
    blks_set = set(blks_slack.tolist())
    assert {0, 1, 2, 3}.issubset(blks_set)
    assert set(range(58, 64)).issubset(blks_set)


def test_sparse_r4kv_cache_opt_in_slack_kv() -> None:
    gen = torch.Generator().manual_seed(11)

    # Default enable_slack_kv=False: zero overhead, gaterq_sign_index is None.
    cache_default = SparseR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=32,
        max_seq_len=128,
        page_size=4,
        top_k_blocks=12,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=1,
        d_idx=32,
    )
    assert cache_default.enable_slack_kv is False
    assert cache_default.gaterq_sign_index is None
    with pytest.raises(RuntimeError, match="enable_slack_kv=True"):
        cache_default.select_blocks_gaterq_1bit(0, torch.randn(1, 32))

    # Opt-in enable_slack_kv=True maintains gaterq_sign_index automatically on write_range.
    cache_slack = SparseR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=32,
        max_seq_len=128,
        page_size=4,
        top_k_blocks=12,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=1,
        d_idx=32,
        enable_slack_kv=True,
    )
    assert cache_slack.enable_slack_kv is True
    assert cache_slack.gaterq_sign_index is not None

    k = torch.randn(1, 2, 96, 32, generator=gen, dtype=torch.float32)
    v = torch.randn(1, 2, 96, 32, generator=gen, dtype=torch.float32)
    k_idx = torch.randn(1, 96, 1, 32, generator=gen, dtype=torch.float32)
    cache_slack.write_range(0, k, v, start_pos=0, k_idx=k_idx)

    q_idx = torch.randn(1, 1, 1, 32, generator=gen, dtype=torch.float32)
    sel_1b, sc_1b = cache_slack.select_blocks_gaterq_1bit(0, q_idx)
    assert sel_1b.shape == (12,)
    assert sc_1b.shape == (12,)
    sel_set = set(sel_1b.tolist())
    # 96 tokens / page_size 4 = 24 valid blocks: sink {0,1}, local {20,21,22,23}.
    assert {0, 1}.issubset(sel_set)
    assert {20, 21, 22, 23}.issubset(sel_set)

    # Reset zeroes the 1-bit sign index cleanly.
    cache_slack.reset()
    assert int(cache_slack.gaterq_sign_index.sign_packed[0].sum().item()) == 0
    assert float(cache_slack.gaterq_sign_index.scales_f16[0].abs().sum().item()) == 0.0


# ---------------------------------------------------------------------------
# 4. Repo Hygiene & C++20 Runtime Header Purity
# ---------------------------------------------------------------------------


def test_s5_m5_repo_hygiene_and_header_purity() -> None:
    forbidden = "pre" + "set"
    for rel in S5_M5_OWNED_FILES:
        path = REPO_ROOT / rel
        raw = path.read_bytes()
        non_ascii = [i for i, b in enumerate(raw) if b >= 128]
        assert not non_ascii, f"Non-ASCII byte in {rel} at offsets {non_ascii[:8]}"
        text = raw.decode("ascii")
        assert "\u2014" not in text, f"Em-dash found in {rel}"
        assert forbidden not in text.lower(), f"Forbidden token found in {rel}"

    arena_text = (RUNTIME_DIR / "arena.hpp").read_text(encoding="ascii")
    assert "<torch/extension.h>" not in arena_text
    assert "<Python.h>" not in arena_text
