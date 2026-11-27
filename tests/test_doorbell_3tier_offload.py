"""Tests for 3-tier strictly-lossless GPU doorbell MoE offload, experts.mate, and oracle prefetch."""
from __future__ import annotations

import os
from pathlib import Path
import threading
import time

import pytest
import torch
import torch.nn as nn

from mate import _bridge
from mate.cuda_ext._ops_doorbell import (
    DOORBELL_FLAG_HAS_MISSES,
    DOORBELL_FLAG_TIMEOUT,
    DOORBELL_OFF_DONE_SEQ,
    DOORBELL_OFF_KICK_SEQ,
    DOORBELL_OFF_STATUS_FLAGS,
    alloc_doorbell_mailbox,
    complete_mailbox_seq,
    doorbell_kick,
    doorbell_wait,
    has_doorbell_ops,
    psr_merge_partials,
    read_mailbox_misses,
)
from mate.linear import TrellisLinear
from mate.moe import (
    FreeTokenCoExecutor,
    QuantizedExpertFFN,
    RimuruPagePool,
    RoleQuantPolicy,
    TrellisMoEBlock,
)
from mate.offload_engine import (
    EXPERTS_MATE_ALIGNMENT,
    DoorbellOffloadEngine,
    DualHorizonOraclePrefetcher,
    ExpertsMateReader,
    ExpertsMateWriter,
    LearnedResidualLookaheadPredictor,
    SpecterSpeculativePrefetcher,
    ThreeTierExpertStore,
    allocate_nonuniform_vram_slots,
    decode_mixed_slot_entry,
    encode_mixed_slot_entry,
)


def _make_expert(hidden_dim: int, expert_dim: int, bits: int, seed: int) -> QuantizedExpertFFN:
    gen = torch.Generator().manual_seed(seed)
    g = nn.Linear(hidden_dim, expert_dim, bias=False)
    u = nn.Linear(hidden_dim, expert_dim, bias=False)
    d = nn.Linear(expert_dim, hidden_dim, bias=False)
    with torch.no_grad():
        g.weight.normal_(0.0, 0.03, generator=gen)
        u.weight.normal_(0.0, 0.03, generator=gen)
        d.weight.normal_(0.0, 0.03, generator=gen)
    return QuantizedExpertFFN(
        TrellisLinear.from_linear(g, bits=bits, trellis_depth=8, seed=seed, role="routed_expert"),
        TrellisLinear.from_linear(u, bits=bits, trellis_depth=8, seed=seed, role="routed_expert"),
        TrellisLinear.from_linear(d, bits=bits, trellis_depth=8, seed=seed + 100, role="routed_expert"),
    )


def test_doorbell_kick_wait_protocol_and_psr_merge_bit_exactness():
    mb = alloc_doorbell_mailbox(max_misses=16, device="cpu", pinned=False)
    slot_table = torch.tensor([0, -1, 1, -1, 2, -1, -1, 3], dtype=torch.int32)
    topk_ids = torch.tensor([[5, 0, 3], [6, 5, 1]], dtype=torch.int32)

    # KICK writes sorted unique cold expert IDs [1, 3, 5, 6].
    seq1 = doorbell_kick(mb, topk_ids, slot_table, layer_id=7, skip_if_no_miss=True)
    assert seq1 == 1
    k_seq, lid, misses = read_mailbox_misses(mb)
    assert k_seq == 1
    assert lid == 7
    assert misses == [1, 3, 5, 6]
    assert int(mb[DOORBELL_OFF_STATUS_FLAGS].item()) & DOORBELL_FLAG_HAS_MISSES

    # Bounded spin times out cleanly when done_seq has not advanced.
    ok_timeout = doorbell_wait(mb, expected_seq=seq1, sleep_ns=100, max_spins=3)
    assert not ok_timeout
    assert int(mb[DOORBELL_OFF_STATUS_FLAGS].item()) & DOORBELL_FLAG_TIMEOUT

    # Background worker completing done_seq unblocks doorbell_wait cleanly.
    def _complete_later() -> None:
        time.sleep(0.005)
        complete_mailbox_seq(mb, seq1)

    t = threading.Thread(target=_complete_later)
    t.start()
    assert doorbell_wait(mb, expected_seq=seq1, sleep_ns=1000, max_spins=0)
    t.join()
    assert int(mb[DOORBELL_OFF_DONE_SEQ].item()) == seq1

    # Zero-miss fast path advances both kick_seq and done_seq immediately.
    hot_only_ids = torch.tensor([[0, 2, 4], [7, 0, 2]], dtype=torch.int32)
    seq2 = doorbell_kick(mb, hot_only_ids, slot_table, layer_id=8, skip_if_no_miss=True)
    assert seq2 == 2
    assert int(mb[DOORBELL_OFF_KICK_SEQ].item()) == 2
    assert int(mb[DOORBELL_OFF_DONE_SEQ].item()) == 2
    assert read_mailbox_misses(mb)[2] == []
    assert doorbell_wait(mb, expected_seq=seq2, sleep_ns=0, max_spins=1)

    # Deterministic PSR merge: 0.000e+00 max abs diff across arbitrary 3-way splits & permutations.
    torch.manual_seed(101)
    m_batch, top_k, h_dim = 4, 5, 64
    eids_all = torch.tensor(
        [[7, 2, 5, 0, 3], [1, 6, 4, 2, 0], [5, 3, 7, 1, 2], [4, 0, 6, 3, 5]], dtype=torch.int32
    )
    vals_all = torch.randn((m_batch, top_k, h_dim), dtype=torch.float32)
    weights_all = torch.softmax(torch.randn((m_batch, top_k), dtype=torch.float32), dim=-1)
    shared = torch.randn((m_batch, h_dim), dtype=torch.float32)

    # Reference: 100% in hot source.
    y_ref = psr_merge_partials(
        vals_all,
        eids_all,
        hot_weights=weights_all,
        shared_out=shared,
        out_dtype=torch.float32,
    )

    # 3-way split: eids {0, 2} -> hot, {3, 5, 7} -> PCIe, {1, 4, 6} -> CPU, plus reversed columns!
    hot_e = torch.where((eids_all == 0) | (eids_all == 2), eids_all, torch.full_like(eids_all, -1))
    pcie_e = torch.where(
        (eids_all == 3) | (eids_all == 5) | (eids_all == 7), eids_all, torch.full_like(eids_all, -1)
    )
    cpu_e = torch.where(
        (eids_all == 1) | (eids_all == 4) | (eids_all == 6), eids_all, torch.full_like(eids_all, -1)
    )

    y_split = psr_merge_partials(
        torch.flip(vals_all, dims=[1]),
        torch.flip(hot_e, dims=[1]),
        vals_all,
        pcie_e,
        torch.roll(vals_all, shifts=2, dims=1),
        torch.roll(cpu_e, shifts=2, dims=1),
        hot_weights=torch.flip(weights_all, dims=[1]),
        pcie_weights=weights_all,
        cpu_weights=torch.roll(weights_all, shifts=2, dims=1),
        shared_out=shared,
        out_dtype=torch.float32,
    )
    max_diff = float((y_ref - y_split).abs().max().item())
    assert max_diff == 0.0
    assert torch.equal(y_ref, y_split)
    assert isinstance(has_doorbell_ops(), bool)


def test_experts_mate_4k_alignment_single_pread_and_roundtrip(tmp_path: Path, monkeypatch):
    container_path = tmp_path / "experts.mate"
    num_layers, num_experts = 2, 4
    bits_grid = [[4, 3, 2, 2], [3, 4, 2, 2]]
    originals: list[list[QuantizedExpertFFN]] = []
    for lid in range(num_layers):
        row = []
        for eid in range(num_experts):
            row.append(_make_expert(128, 128, bits=bits_grid[lid][eid], seed=100 * lid + eid + 1))
        originals.append(row)

    with ExpertsMateWriter(
        container_path,
        num_layers=num_layers,
        num_experts_per_layer=num_experts,
    ) as writer:
        descs = writer.write_layers(originals)

    assert len(descs) == num_layers * num_experts
    for (lid, eid), d in descs.items():
        assert d.file_offset % EXPERTS_MATE_ALIGNMENT == 0
        assert d.aligned_bytes % EXPERTS_MATE_ALIGNMENT == 0
        assert d.file_offset >= EXPERTS_MATE_ALIGNMENT
        assert d.aligned_bytes >= d.payload_bytes > 0
        assert d.bits == bits_grid[lid][eid]

    # Spy on os.pread to prove each cold NVMe fetch takes exactly ONE 4 KiB-aligned syscall.
    real_pread = os.pread
    pread_calls: list[tuple[int, int]] = []

    def _spy_pread(fd: int, n: int, offset: int) -> bytes:
        pread_calls.append((n, offset))
        return real_pread(fd, n, offset)

    with ExpertsMateReader(container_path) as reader:
        assert reader.data_offset == EXPERTS_MATE_ALIGNMENT
        assert reader.index_offset % EXPERTS_MATE_ALIGNMENT == 0

        monkeypatch.setattr(os, "pread", _spy_pread)
        x = torch.randn((3, 128), dtype=torch.float32)

        for lid in range(num_layers):
            for eid in range(num_experts):
                before_calls = len(pread_calls)
                loaded = reader.read_expert(lid, eid, verify_checksum=True)
                after_calls = len(pread_calls)
                assert after_calls - before_calls == 1
                read_len, read_off = pread_calls[-1]
                assert read_len % EXPERTS_MATE_ALIGNMENT == 0
                assert read_off % EXPERTS_MATE_ALIGNMENT == 0

                orig = originals[lid][eid]
                for proj_name in ("gate_proj", "up_proj", "down_proj"):
                    p_orig = getattr(orig, proj_name)
                    p_load = getattr(loaded, proj_name)
                    assert p_load.bits == p_orig.bits
                    assert torch.equal(p_load.packed, p_orig.packed)
                    assert torch.equal(p_load.tile_scales, p_orig.tile_scales)
                    assert torch.equal(p_load.lut_f32, p_orig.lut_f32)
                    assert torch.equal(p_load.lut_i8, p_orig.lut_i8)
                    assert torch.equal(p_load.lut_e2m5, p_orig.lut_e2m5)
                    assert torch.equal(p_load.signs_in, p_orig.signs_in)
                assert torch.equal(loaded(x), orig(x))

        assert reader.pread_count == num_layers * num_experts


def test_strictly_exclusive_3tier_hierarchy_and_mixed_slot_table(tmp_path: Path):
    # Verify mixed-bit slot_table encoding/decoding round-trip.
    for slot_id in (0, 1, 7, 511):
        for b in (2, 3, 4):
            word = encode_mixed_slot_entry(slot_id, b)
            dec_slot, dec_bits = decode_mixed_slot_entry(word)
            assert (dec_slot, dec_bits) == (slot_id, b)
    assert decode_mixed_slot_entry(-1) == (-1, 0)

    container_path = tmp_path / "exclusive.mate"
    layers = [[_make_expert(128, 128, bits=(2 + (eid % 3)), seed=50 * lid + eid) for eid in range(6)] for lid in range(2)]
    with ExpertsMateWriter(container_path, num_layers=2, num_experts_per_layer=6) as w:
        w.write_layers(layers)

    with ExpertsMateReader(container_path) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=4,       # Layer 0 gets more (early slack), Layer 1 gets fewer
            ram_victim_slots=3,
            early_layers=1,
            early_slack_weight=3.0,
            mixed_bit_slot_table=True,
            preload_initial_hot=True,
        )
        store.assert_strict_exclusivity()

        # Verify mixed-bit words are populated on hot slots and -1 on cold slots.
        for eid in range(6):
            word = int(store.slot_tables[0][eid].item())
            if store.is_vram_hot(0, eid):
                slot_idx, bits_val = decode_mixed_slot_entry(word)
                assert slot_idx >= 0
                assert bits_val == (2 + (eid % 3))
            else:
                assert word == -1

        # Trigger promotions, evictions to RAM victim, RAM-to-VRAM MOE_DROP_MMAP promotions,
        # cold fetches, and RAM victim LRU evictions to NVMe.
        access_seq = [
            (0, 5), (0, 4), (0, 3), (0, 0), (0, 1), (0, 2),
            (1, 5), (1, 4), (1, 3), (1, 2), (1, 0), (0, 5),
        ]
        for lid, eid in access_seq:
            store.fetch_cold_expert(lid, eid, cache_in_victim=True)
            store.assert_strict_exclusivity()
            store.promote_to_vram(lid, eid)
            store.assert_strict_exclusivity()
            assert store.tier_of(lid, eid) == "vram"
            assert not store.victim_cache.contains((lid, eid))

        st = store.stats()
        assert st["vram_evictions"] > 0
        assert st["victim_cache"]["drops_on_promote"] > 0
        assert st["victim_cache"]["evictions_to_nvme"] > 0
        assert st["ram_victim_hits"] > 0


def test_strictly_lossless_3tier_offload_bit_exact_220_randomized_steps(tmp_path: Path):
    torch.manual_seed(77)
    pol = RoleQuantPolicy(routed_expert_bits=2, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=128,
        expert_dim=128,
        num_experts=8,
        top_k=3,
        shared_dim=64,
        policy=pol,
        seed=17,
    )
    assert moe.routed_experts is not None

    container_path = tmp_path / "moe_220.mate"
    with ExpertsMateWriter(container_path, num_layers=1, num_experts_per_layer=8) as w:
        w.write_layers([list(moe.routed_experts)])

    with ExpertsMateReader(container_path) as reader:
        # Only 3 of 8 experts fit in VRAM; 3 in RAM victim; 2 on NVMe -> exercises ALL 3 tiers!
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=3,
            ram_victim_slots=3,
            preload_initial_hot=True,
        )
        # Configure q* = 0.5 so cold misses split across BOTH PCIe DMA->GPU and CPU Mojo HRQ.
        co_exec = FreeTokenCoExecutor(pcie_gbps=25.0, cpu_hrq_gbps=25.0, gpu_gbps=1000.0)
        engine = DoorbellOffloadEngine(
            store,
            co_executor=co_exec,
            max_misses_per_layer=32,
            async_doorbell_worker=True,
            adaptive_q_star=False,
            promote_cold_on_miss=True,
        )
        try:
            gen = torch.Generator().manual_seed(2026)
            total_expected_routes = 0
            n_steps = 220

            for step in range(n_steps):
                batch_m = (step % 3) + 1
                x = torch.randn((batch_m, 128), generator=gen, dtype=torch.float32)
                rand_logits = torch.randn((batch_m, 8), generator=gen, dtype=torch.float32)
                top_vals, top_idx = torch.topk(rand_logits, k=3, dim=-1)
                top_w = torch.softmax(top_vals, dim=-1, dtype=torch.float32)

                # Reference: 100% resident MoE forward_hybrid_psr (all 8 experts resident).
                moe.psr_cache.set_hot_experts(list(range(8)))  # type: ignore[union-attr]
                y_resident = moe.forward_hybrid_psr(x, topk_ids=top_idx, topk_weights=top_w)

                # Randomly permute topk columns on alternate steps to stress PSR order invariance.
                if step % 2 == 1:
                    ids_in = torch.flip(top_idx, dims=[-1])
                    w_in = torch.flip(top_w, dims=[-1])
                else:
                    ids_in = top_idx
                    w_in = top_w

                y_offload = engine.forward_layer(
                    0,
                    x,
                    ids_in.to(torch.int32),
                    w_in,
                    shared_expert=moe.shared_expert,
                )
                max_abs_diff = float((y_resident - y_offload).abs().max().item())
                assert max_abs_diff == 0.0, f"step {step} diff={max_abs_diff:.3e}"
                assert torch.equal(y_resident, y_offload)
                total_expected_routes += batch_m * 3

                if step % 20 == 0:
                    store.assert_strict_exclusivity()

            store.assert_strict_exclusivity()
            st = engine.stats()
            assert st["total_steps"] == n_steps
            assert st["total_hot_routes"] > 0
            assert st["total_pcie_cold_routes"] > 0
            assert st["total_cpu_cold_routes"] > 0
            # Strictly lossless: EVERY routed (token, k) slot was computed; ZERO dropped!
            assert (
                st["total_hot_routes"] + st["total_pcie_cold_routes"] + st["total_cpu_cold_routes"]
                == total_expected_routes
            )

            # Verify TrellisMoEBlock.attach_offload_engine integration matches resident forward bit-exact.
            x_block = torch.randn((2, 128), generator=gen, dtype=torch.float32)
            y_res_fwd = moe(x_block)
            moe.attach_offload_engine(engine, layer_id=0)
            y_off_fwd = moe(x_block)
            assert torch.equal(y_res_fwd, y_off_fwd)
            moe.detach_offload_engine()
            assert torch.equal(y_res_fwd, moe(x_block))
        finally:
            engine.close()


def test_arrival_slack_loop_count_allocation_and_prompt_buffer_lending(tmp_path: Path):
    # 1. Standard 24-layer arrival-slack allocation: early layers 0-4 get strictly more than tail.
    slots_std = allocate_nonuniform_vram_slots(
        num_layers=24,
        total_vram_slots=2400,
        num_experts_per_layer=512,
        early_layers=5,
        early_slack_weight=3.0,
    )
    assert sum(slots_std) == 2400
    assert slots_std[0] > slots_std[4] > slots_std[10]
    assert sum(slots_std[:5]) / 5.0 > sum(slots_std[5:]) / 19.0

    # 2. Inkling-2-Mini looped config: prelude L0..5 (1x), core L6..17 (3x), coda L18..23 (1x).
    inkling_loops = [1] * 6 + [3] * 12 + [1] * 6
    slots_loop = allocate_nonuniform_vram_slots(
        num_layers=24,
        total_vram_slots=1200,
        num_experts_per_layer=128,
        early_layers=5,
        early_slack_weight=2.5,
        loop_counts=inkling_loops,
    )
    assert sum(slots_loop) == 1200
    assert all(0 <= s <= 128 for s in slots_loop)
    avg_core = sum(slots_loop[6:18]) / 12.0
    avg_coda = sum(slots_loop[18:]) / 6.0
    assert avg_core > avg_coda * 2.2
    assert slots_loop[0] > slots_loop[18]

    # 3. Rimuru prompt-buffer lending on both RimuruPagePool and ThreeTierExpertStore.
    pool = RimuruPagePool(total_pages=10, page_bytes=2 * 1024 * 1024, min_kv_pages=2, min_moe_pages=2)
    lent_pages = pool.lend_prefill_scratch_bytes(8 * 1024 * 1024)
    assert lent_pages == 4
    assert pool.stats()["total_pages"] == 14
    assert pool.stats()["lent_prefill_pages"] == 4
    moe_pids = pool.alloc_pages(12, owner="moe:decode", priority=1.0)
    assert len(moe_pids) == 12
    evicted_from_loan: list[int] = []
    pool.register_eviction_callback("moe:", lambda pids: evicted_from_loan.extend(pids))
    reclaimed_pages = pool.reclaim_prefill_scratch_bytes()
    assert reclaimed_pages == 4
    assert pool.stats()["total_pages"] == 10
    assert pool.stats()["lent_prefill_pages"] == 0
    assert len(evicted_from_loan) > 0

    container_path = tmp_path / "lending.mate"
    layers = [[_make_expert(128, 128, bits=2, seed=20 * lid + eid) for eid in range(6)] for lid in range(3)]
    with ExpertsMateWriter(container_path, num_layers=3, num_experts_per_layer=6) as w:
        w.write_layers(layers)

    with ExpertsMateReader(container_path) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=6,
            ram_victim_slots=12,
            early_layers=2,
            loop_counts=[1, 3, 1],
            preload_initial_hot=True,
        )
        base_caps = list(store.vram_slot_capacities)
        slot_bytes = store.estimate_expert_slot_bytes()
        expanded_caps = store.lend_prefill_scratch_bytes(slot_bytes * 6)
        assert sum(expanded_caps) == sum(base_caps) + 6
        # Fill the lent decode VRAM slots.
        for lid in range(3):
            for eid in range(expanded_caps[lid]):
                store.promote_to_vram(lid, eid)
        store.assert_strict_exclusivity()

        # Reclaim before next prefill: excess experts move to RAM victim cache, zero dropped.
        reclaimed_slots = store.reclaim_prefill_scratch_bytes()
        assert reclaimed_slots == 6
        assert store.vram_slot_capacities == base_caps
        store.assert_strict_exclusivity()
        assert store.stats()["vram_resident_counts"] == base_caps
        assert store.victim_cache.stats()["slots_used"] >= 6


def test_dual_horizon_oracle_prefetch_and_learned_residual_lookahead_gain(tmp_path: Path):
    # Verify ~5.1 MB footprint at Qwen3.8-Flash-Next scale (48L, H=2560, E=512, r=16, FP16).
    est_bytes = LearnedResidualLookaheadPredictor.estimate_footprint_bytes(
        num_layers=48, hidden_dim=2560, num_experts=512, rank=16, horizons=(1,), dtype_bytes=2
    )
    assert 4.0 * 1024 * 1024 <= est_bytes <= 5.5 * 1024 * 1024

    # Online SGD accuracy gain on correlated low-rank residual -> layer L+1 top-K routing stream.
    torch.manual_seed(33)
    hidden_dim, num_experts, top_k, rank = 64, 16, 2, 8
    true_u = torch.randn((num_experts, rank), dtype=torch.float32)
    true_v = torch.randn((rank, hidden_dim), dtype=torch.float32)
    true_router_l1 = (true_u @ true_v) * 0.25
    pred = LearnedResidualLookaheadPredictor(
        num_layers=4,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        rank=rank,
        horizons=(1, 2),
        lr=1.5,
        storage_dtype=torch.float32,
        seed=9,
    )
    assert pred.parameter_bytes() > 0

    # Generate correlated synthetic residual stream (layer 0 residual -> layer 1 expert routes).
    n_eval = 48
    x_eval = torch.randn((n_eval, hidden_dim), dtype=torch.float32)
    y_eval_true = torch.topk(x_eval @ true_router_l1.T, k=top_k, dim=-1).indices

    def _topk_recall(pred_ids: torch.Tensor, true_ids: torch.Tensor) -> float:
        hits = 0
        total = int(true_ids.numel())
        for i in range(int(true_ids.shape[0])):
            p_set = set(pred_ids[i].tolist())
            for e in true_ids[i].tolist():
                if e in p_set:
                    hits += 1
        return float(hits) / float(total)

    recall_before = _topk_recall(pred.predict_topk(0, x_eval, top_k=top_k, horizon=1), y_eval_true)
    losses: list[float] = []
    for _step in range(240):
        x_step = torch.randn((8, hidden_dim), dtype=torch.float32)
        true_eids = torch.topk(x_step @ true_router_l1.T, k=top_k, dim=-1).indices
        loss = pred.online_update(0, x_step, true_eids, horizon=1)
        losses.append(loss)

    recall_after = _topk_recall(pred.predict_topk(0, x_eval, top_k=top_k, horizon=1), y_eval_true)
    assert pred.update_steps == 240
    assert sum(losses[-20:]) / 20.0 < sum(losses[:20]) / 20.0
    assert recall_after > recall_before + 0.40
    assert recall_after >= 0.70

    # Verify DualHorizonOraclePrefetcher stages cold experts into Tier 2 RAM victim cache losslessly.
    container_path = tmp_path / "prefetch.mate"
    layers = [[_make_expert(128, 128, bits=2, seed=40 * lid + eid) for eid in range(6)] for lid in range(2)]
    with ExpertsMateWriter(container_path, num_layers=2, num_experts_per_layer=6) as w:
        w.write_layers(layers)

    with ExpertsMateReader(container_path) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=2,
            ram_victim_slots=12,
            preload_initial_hot=True,
        )
        small_pred = LearnedResidualLookaheadPredictor(
            num_layers=2, hidden_dim=128, num_experts=6, rank=4, horizons=(1,), seed=5
        )
        oracle = DualHorizonOraclePrefetcher(
            store,
            specter=SpecterSpeculativePrefetcher(),
            residual_predictor=small_pred,
        )
        draft_h = torch.randn((3, 128), dtype=torch.float32)
        router_w = {1: torch.randn((6, 128), dtype=torch.float32)}
        draft_preds = oracle.prefetch_from_speculative_draft(draft_h, router_w, top_k=2)
        assert 1 in draft_preds and len(draft_preds[1]) > 0
        for eid in draft_preds[1]:
            assert store.tier_of(1, eid) in ("vram", "ram_victim")

        res_preds = oracle.prefetch_from_residual(0, draft_h[:1], top_k=2)
        assert 1 in res_preds and len(res_preds[1]) == 2
        store.assert_strict_exclusivity()


def test_async_hrq_hook_fallback_and_native_dispatch(monkeypatch):
    co = FreeTokenCoExecutor()
    exp = _make_expert(128, 128, bits=2, seed=19)
    x = torch.randn((2, 128), dtype=torch.float32)

    # Default path falls back to exact deterministic execution.
    ticket_sync = co.submit_cold_experts_async(x, [0, 1], [0, 0], [0.5, 0.5], [exp])
    out_sync = co.wait_cold_experts_async(ticket_sync)
    out_ref = co.execute_cold_experts(x, [0, 1], [0, 0], [0.5, 0.5], [exp])
    assert torch.equal(out_sync, out_ref)

    # Native Mojo async spin-pool hooks are invoked when exported on mate._bridge.
    waited: list[int] = []

    def _fake_submit(*args):
        args[-1].fill_(7.5)
        return 1234

    def _fake_wait(handle: int):
        waited.append(handle)
        return 0

    monkeypatch.setattr(_bridge, "hrq_moe_submit_async", _fake_submit, raising=False)
    monkeypatch.setattr(_bridge, "hrq_moe_wait", _fake_wait, raising=False)
    fake_bufs = {
        "pool_ptr": 1,
        "gate_up_ptrs": 0,
        "gate_up_sc": 0,
        "down_ptrs": 0,
        "down_sc": 0,
        "signs_in": 0,
        "down_signs": 0,
        "inter_size": 128,
    }
    ticket_nat = co.submit_cold_experts_async(
        x, [0, 1], [0, 0], [0.5, 0.5], [exp], hrq_buffers=fake_bufs
    )
    out_nat = co.wait_cold_experts_async(ticket_nat)
    assert waited == [1234]
    assert torch.all(out_nat == 7.5)


def test_cuda_doorbell_sources_plain_ascii_and_balanced_delimiters():
    root = Path(__file__).resolve().parent.parent
    targets = [
        root / "mate" / "csrc" / "mate_doorbell_moe.cuh",
        root / "mate" / "csrc" / "mate_doorbell_moe.cu",
        root / "mate" / "cuda_ext" / "_ops_doorbell.py",
        root / "mate" / "offload_engine.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in text), f"non-ASCII character found in {path}"
        assert "\u2014" not in text, f"em dash found in {path}"

    # Verify balanced braces/parens/brackets on CUDA sources outside comments and string literals.
    for cu_path in targets[:2]:
        src = cu_path.read_text(encoding="ascii")
        stack: list[str] = []
        pairs = {")": "(", "}": "{", "]": "["}
        i = 0
        n = len(src)
        while i < n:
            ch = src[i]
            if ch == "/" and i + 1 < n and src[i + 1] == "/":
                while i < n and src[i] != "\n":
                    i += 1
                continue
            if ch == "/" and i + 1 < n and src[i + 1] == "*":
                i += 2
                while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                    i += 1
                i += 2
                continue
            if ch in ('"', "'"):
                quote = ch
                i += 1
                while i < n and src[i] != quote:
                    if src[i] == "\\":
                        i += 2
                    else:
                        i += 1
                i += 1
                continue
            if ch in "({[":
                stack.append(ch)
            elif ch in ")}]":
                assert stack and stack[-1] == pairs[ch], f"unbalanced {ch!r} in {cu_path}"
                stack.pop()
            i += 1
        assert not stack, f"unclosed delimiters {stack} in {cu_path}"
