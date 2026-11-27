"""Tests for Wave 3 lossless MoE offload, async prefetch, Mode 3A/3B self-spec, and runner wiring."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.hybrid_decode import HybridFastDecodeRunner
from mate.linear import TrellisLinear
from mate.moe import FreeTokenCoExecutor, QuantizedExpertFFN, RoleQuantPolicy, TrellisMoEBlock
from mate.offload_engine import (
    DoorbellOffloadEngine,
    DualHorizonOraclePrefetcher,
    ExpertsMateReader,
    ExpertsMateWriter,
    ResidentExpertSelfDrafter,
    SpecterSpeculativePrefetcher,
    ThreeTierExpertStore,
)
from mate.sparse_kv import SparseR4KVCache
from mate.speculative import lossless_verify_chain

_REPO_ROOT = Path(__file__).resolve().parent.parent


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
        TrellisLinear.from_linear(u, bits=bits, trellis_depth=8, seed=seed + 1, role="routed_expert"),
        TrellisLinear.from_linear(d, bits=bits, trellis_depth=8, seed=seed + 2, role="routed_expert"),
    )


def _write_test_container(
    path: Path,
    num_layers: int,
    num_experts: int,
    *,
    hidden_dim: int = 128,
    expert_dim: int = 128,
    bits: int = 2,
    seed_base: int = 100,
) -> list[list[QuantizedExpertFFN]]:
    layers = [
        [
            _make_expert(hidden_dim, expert_dim, bits=bits, seed=seed_base + lid * 31 + eid * 7)
            for eid in range(num_experts)
        ]
        for lid in range(num_layers)
    ]
    with ExpertsMateWriter(path, num_layers=num_layers, num_experts_per_layer=num_experts) as w:
        w.write_layers(layers)
    return layers


class _TinyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class _TinyRotary(nn.Module):
    def __init__(self, head_dim: int, max_pos: int = 256) -> None:
        super().__init__()
        half = head_dim // 2
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / max(half, 1)))
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del x
        p = pos.reshape(-1)
        return self.cos_cached[p].unsqueeze(0), self.sin_cached[p].unsqueeze(0)


class _TinySelfAttn(nn.Module):
    def __init__(self, hidden: int, num_heads: int, num_kv_heads: int, head_dim: int, gen: torch.Generator) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = float(head_dim ** -0.5)
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=False)
        with torch.no_grad():
            for mod in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                mod.weight.normal_(0.0, 0.05, generator=gen)


class _TinyMoELayer(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int, seed: int, gen: torch.Generator) -> None:
        super().__init__()
        self.layer_type = "full_attention"
        self.input_layernorm = _TinyRMSNorm(hidden)
        self.post_attention_layernorm = _TinyRMSNorm(hidden)
        self.self_attn = _TinySelfAttn(hidden, num_heads=2, num_kv_heads=2, head_dim=64, gen=gen)
        pol = RoleQuantPolicy(routed_expert_bits=2, shared_expert_bits=4, trellis_depth=8)
        self.mlp = TrellisMoEBlock(
            hidden_dim=hidden,
            expert_dim=128,
            num_experts=num_experts,
            top_k=top_k,
            shared_dim=64,
            policy=pol,
            seed=seed,
        )


class _TinyMoEModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 64,
        hidden: int = 128,
        num_layers: int = 2,
        num_experts: int = 6,
        top_k: int = 2,
        seed: int = 41,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        layers = [
            _TinyMoELayer(hidden, num_experts, top_k, seed=seed + 100 * (i + 1), gen=gen)
            for i in range(num_layers)
        ]
        self.config = SimpleNamespace(
            model_type="qwen3_8_flash_next",
            vocab_size=vocab_size,
            hidden_size=hidden,
            num_hidden_layers=num_layers,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["full_attention"] * num_layers,
        )
        inner = nn.Module()
        inner.embed_tokens = nn.Embedding(vocab_size, hidden)
        inner.layers = nn.ModuleList(layers)
        inner.norm = _TinyRMSNorm(hidden)
        inner.rotary_emb = _TinyRotary(64)
        self.model = inner
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        with torch.no_grad():
            inner.embed_tokens.weight.normal_(0.0, 0.15, generator=gen)
            self.lm_head.weight.normal_(0.0, 0.15, generator=gen)


# (a) Async prefetch worker never blocks store._lock, never deadlocks, shuts down cleanly on close()


def test_async_prefetch_nonblocking_under_lock_contention_and_clean_close(tmp_path: Path) -> None:
    container = tmp_path / "async_pf.mate"
    _write_test_container(container, num_layers=3, num_experts=6, seed_base=11)

    with ExpertsMateReader(container) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=3,
            ram_victim_slots=18,
            preload_initial_hot=True,
        )
        oracle = DualHorizonOraclePrefetcher(
            store,
            specter=SpecterSpeculativePrefetcher(),
            async_worker=True,
        )
        engine = DoorbellOffloadEngine(
            store,
            async_doorbell_worker=True,
            async_prefetch_worker=True,
            prefetcher=oracle,
        )
        try:
            # Hold store._lock in another thread and prove schedule_speculative_prefetch
            # and prefetch_from_speculative_draft(async_prefetch=True) return immediately.
            lock_acquired = threading.Event()
            release_lock = threading.Event()

            def _hold_store_lock() -> None:
                with store._lock:
                    lock_acquired.set()
                    release_lock.wait(timeout=2.0)

            holder = threading.Thread(target=_hold_store_lock, daemon=True)
            holder.start()
            assert lock_acquired.wait(timeout=1.0)

            try:
                t0 = time.perf_counter()
                scheduled = engine.schedule_speculative_prefetch(
                    predicted_experts_by_layer={0: [3, 4], 1: [3, 4], 2: [4, 5]},
                    current_layer=-1,
                    draft_remaining_ms=5.0,
                    layer_compute_ms=1.0,
                    pcie_ms_per_expert=0.25,
                )
                dt_engine = time.perf_counter() - t0
                assert dt_engine < 0.25, f"schedule_speculative_prefetch blocked: {dt_engine:.3f}s"
                assert sum(len(v) for v in scheduled.values()) > 0

                draft_h = torch.randn((2, 128), dtype=torch.float32)
                router_w = {1: torch.randn((6, 128), dtype=torch.float32)}
                t1 = time.perf_counter()
                oracle.prefetch_from_speculative_draft(
                    draft_h,
                    router_w,
                    top_k=2,
                    async_prefetch=True,
                )
                dt_oracle = time.perf_counter() - t1
                assert dt_oracle < 0.25, f"oracle async prefetch blocked: {dt_oracle:.3f}s"
            finally:
                release_lock.set()
                holder.join(timeout=1.0)

            assert engine.flush_prefetch_queue(timeout=3.0)
            store.assert_strict_exclusivity()
            for lid, eids in scheduled.items():
                for eid in eids:
                    assert store.tier_of(lid, eid) in ("vram", "ram_victim")

            st = engine.stats()
            assert st["prefetch_scheduled"] >= sum(len(v) for v in scheduled.values())
            assert st["prefetch_completed"] >= sum(len(v) for v in scheduled.values())
        finally:
            engine.close()
            # Idempotent double-close must never hang or raise.
            engine.close()
            assert engine._prefetch_worker is None
            assert oracle._async_worker is None


# (b) SP-MoE cutoff-layer slack gate skips negative-slack layers and schedules positive-slack layers


def test_sp_moe_cutoff_layer_slack_gate(tmp_path: Path) -> None:
    container = tmp_path / "slack_gate.mate"
    _write_test_container(container, num_layers=4, num_experts=6, seed_base=73)

    with ExpertsMateReader(container) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=4,
            ram_victim_slots=24,
            preload_initial_hot=True,
        )
        engine = DoorbellOffloadEngine(
            store,
            async_doorbell_worker=False,
            async_prefetch_worker=True,
        )
        try:
            # Layer 0 has 0 layers ahead (current_layer=0) and draft_remaining_ms=-0.2 -> negative slack (SKIP).
            # Layer 1 has 1 * 0.6 - 0.2 = 0.4 ms slack < pcie_ms_per_expert=0.5 -> insufficient slack (SKIP).
            # Layer 2 has 2 * 0.6 - 0.2 = 1.0 ms slack >= 0.5 -> schedules up to 2 cold experts!
            # Layer 3 exceeds explicit cutoff_layer=2 -> SKIP.
            preds = {
                0: [4, 5],
                1: [4, 5],
                2: [4, 5],
                3: [4, 5],
            }
            scheduled = engine.schedule_speculative_prefetch(
                predicted_experts_by_layer=preds,
                current_layer=0,
                draft_remaining_ms=-0.2,
                layer_compute_ms=0.6,
                pcie_ms_per_expert=0.5,
                cutoff_layer=2,
            )
            assert 0 not in scheduled
            assert 1 not in scheduled
            assert 2 in scheduled and len(scheduled[2]) == 2
            assert 3 not in scheduled

            st = engine.stats()
            assert st["prefetch_slack_skipped"] == 3
            assert st["prefetch_scheduled"] == 2
            assert engine.flush_prefetch_queue(timeout=2.0)
            for eid in scheduled[2]:
                assert store.tier_of(2, eid) in ("vram", "ram_victim")
        finally:
            engine.close()


# (c) MoE-SpAc verify-batch multiplicity routing + K=4 utility + exact PSR parity + tier_cost_summary


def test_moe_spac_multiplicity_routing_utility_eviction_and_exact_psr_parity(tmp_path: Path) -> None:
    pol = RoleQuantPolicy(routed_expert_bits=2, shared_expert_bits=4, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=128,
        expert_dim=128,
        num_experts=8,
        top_k=2,
        shared_dim=64,
        policy=pol,
        seed=55,
    )
    assert moe.routed_experts is not None

    container = tmp_path / "spac.mate"
    with ExpertsMateWriter(container, num_layers=1, num_experts_per_layer=8) as w:
        w.write_layers([list(moe.routed_experts)])

    with ExpertsMateReader(container) as reader:
        # Hold experts {0, 1} in Tier 1 VRAM; {2..7} start cold!
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=2,
            ram_victim_slots=6,
            preload_initial_hot=True,
        )
        engine = DoorbellOffloadEngine(
            store,
            co_executor=FreeTokenCoExecutor(pcie_gbps=25.0, cpu_hrq_gbps=25.0, gpu_gbps=900.0),
            async_doorbell_worker=True,
            async_prefetch_worker=False,
            promote_cold_on_miss=False,
            promote_multi_hit_to_vram=True,
            multiplicity_routing=True,
            multi_hit_threshold=2,
        )
        try:
            # Verify batch M=4:
            # - Cold expert 4 is hit 3 times (multi-hit -> PCIe DMA->GPU + VRAM promotion)
            # - Cold expert 5 is hit 2 times (multi-hit -> PCIe DMA->GPU + VRAM promotion)
            # - Cold experts 6 and 7 are hit 1 time each (1-hit -> CPU Mojo HRQ!)
            # - Hot expert 0 is hit 1 time (VRAM hot)
            gen = torch.Generator().manual_seed(999)
            x = torch.randn((4, 128), generator=gen, dtype=torch.float32)
            topk_ids = torch.tensor(
                [[4, 0], [4, 5], [4, 6], [5, 7]],
                dtype=torch.int32,
            )
            topk_w = torch.tensor(
                [[0.6, 0.4], [0.55, 0.45], [0.7, 0.3], [0.65, 0.35]],
                dtype=torch.float32,
            )

            # Reference: 100% resident PSR forward.
            moe.psr_cache.set_hot_experts(list(range(8)))  # type: ignore[union-attr]
            y_ref = moe.forward_hybrid_psr(x, topk_ids=topk_ids.to(torch.long), topk_weights=topk_w)

            y_off = engine.forward_layer(
                0,
                x,
                topk_ids,
                topk_w,
                shared_expert=moe.shared_expert,
            )

            # Strict bit-exact PSR merge parity (0.000e+00 max abs diff!).
            max_diff = float((y_ref - y_off).abs().max().item())
            assert max_diff == 0.0
            assert torch.equal(y_ref, y_off)

            # Confirm exact MoE-SpAc multiplicity partition: {4, 5} -> PCIe, {6, 7} -> CPU HRQ.
            assert set(engine._last_cold_partition["pcie"]) == {4, 5}
            assert set(engine._last_cold_partition["cpu"]) == {6, 7}

            # Multi-hit cold experts {4, 5} got promoted into Tier 1 VRAM (replacing low-utility {0, 1}).
            assert store.is_vram_hot(0, 4)
            assert store.is_vram_hot(0, 5)
            assert not store.is_vram_hot(0, 6)
            assert not store.is_vram_hot(0, 7)
            store.assert_strict_exclusivity()

            # Check K=4 inertial utility scores and live tier_cost_summary().
            assert store.expert_utility(0, 4) == 2
            assert store.expert_utility(0, 5) == 2
            assert store.expert_utility(0, 6) == 1

            costs = engine.tier_cost_summary()
            assert set(costs.keys()) == {"hot_ms", "pcie_ms", "cpu_hrq_ms", "cold_miss_ms"}
            for k_name, v_ms in costs.items():
                assert isinstance(v_ms, float) and v_ms > 0.0, f"bad cost {k_name}={v_ms}"

            st = engine.stats()
            assert st["multi_hit_promotions"] == 2
            assert st["single_hit_cpu_routes"] == 2
            assert st["last_unique_experts"] == 5
        finally:
            engine.close()


# (d) Mode 3A draft_resident_only=True + Cascade break-even gate + 100% lossless greedy match


def test_mode_3a_resident_only_drafting_cascade_gate_and_lossless_verify(tmp_path: Path) -> None:
    model = _TinyMoEModel(vocab_size=48, hidden=128, num_layers=2, num_experts=6, top_k=2, seed=29)
    layers_experts = [list(layer.mlp.routed_experts) for layer in model.model.layers]
    container = tmp_path / "mode3a.mate"
    with ExpertsMateWriter(container, num_layers=2, num_experts_per_layer=6) as w:
        w.write_layers(layers_experts)

    with ExpertsMateReader(container) as reader:
        # Hold 3 of 6 experts per layer in VRAM so cold experts exist in every layer.
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=6,
            ram_victim_slots=12,
            preload_initial_hot=True,
        )
        engine = DoorbellOffloadEngine(
            store,
            async_doorbell_worker=False,
            async_prefetch_worker=False,
            promote_cold_on_miss=False,
            promote_multi_hit_to_vram=False,
        )
        try:
            # 1. Prove draft_resident_only=True touches ZERO cold/NVMe experts and ZERO doorbell kicks.
            preads_before = reader.pread_count
            kicks_before = engine.total_kicks
            nvme_before = store.nvme_misses
            ram_before = store.ram_victim_hits

            x_probe = torch.randn((2, 128), dtype=torch.float32)
            # Include both VRAM-hot (0) and strictly-cold (5) experts.
            ids_probe = torch.tensor([[0, 5], [5, 4]], dtype=torch.int32)
            w_probe = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

            out_draft = engine.forward_layer(
                0,
                x_probe,
                ids_probe,
                w_probe,
                shared_expert=model.model.layers[0].mlp.shared_expert,
                draft_resident_only=True,
                record_draft_predictions=True,
            )
            assert out_draft.shape == x_probe.shape
            assert reader.pread_count == preads_before
            assert engine.total_kicks == kicks_before
            assert store.nvme_misses == nvme_before
            assert store.ram_victim_hits == ram_before
            assert engine.total_draft_resident_only_steps == 1
            assert 5 in engine._last_draft_predicted_experts.get(0, [])

            # 2. Prove Mode 3A ResidentExpertSelfDrafter + full target verify yields 100% exact greedy match vs M=1!
            runner_ref = HybridFastDecodeRunner(
                model, max_seq_len=128, kv_mode="r4kv", use_cuda_graph=False, offload_engine=engine
            )
            runner_spec = HybridFastDecodeRunner(
                model, max_seq_len=128, kv_mode="r4kv", use_cuda_graph=False, offload_engine=engine
            )
            prompt = torch.tensor([[3, 7, 11, 15, 19, 23]], dtype=torch.long)

            # Pure M=1 reference trajectory (12 tokens).
            l0_ref = runner_ref.prefill(prompt)
            tok_ref = int(torch.argmax(l0_ref[0]).item())
            m1_seq = [tok_ref]
            for step in range(11):
                lg = runner_ref.decode_one(torch.tensor([[tok_ref]], dtype=torch.long), pos=prompt.shape[1] + step)
                tok_ref = int(torch.argmax(lg[0]).item())
                m1_seq.append(tok_ref)

            # Mode 3A self-drafting using ONLY VRAM-resident experts (no cold fetches during draft),
            # verified strictly against full target runner (draft_resident_only=False).
            def _resident_draft_step(tok_id: int, _step_i: int) -> torch.Tensor:
                with torch.no_grad():
                    h = model.model.embed_tokens(torch.tensor([[tok_id]], dtype=torch.long))
                    for lid, layer in enumerate(model.model.layers):
                        h_norm = layer.post_attention_layernorm(h)
                        r_logits = layer.mlp.router(h_norm.reshape(-1, h_norm.shape[-1]))
                        tv, ti = torch.topk(r_logits, k=2, dim=-1)
                        tw = torch.softmax(tv, dim=-1, dtype=torch.float32)
                        mlp_out = engine.forward_layer(
                            lid,
                            h_norm,
                            ti.to(torch.int32),
                            tw,
                            shared_expert=layer.mlp.shared_expert,
                            draft_resident_only=True,
                        )
                        h = h + mlp_out
                    return model.lm_head(model.model.norm(h))[0, 0, :]

            drafter = ResidentExpertSelfDrafter(
                engine,
                _resident_draft_step,
                max_draft_tokens=3,
                breakeven_accept_rate=0.0,  # keep open for trajectory parity test
                schedule_prefetch_after_draft=False,
            )

            l0_sp = runner_spec.prefill(prompt)
            anchor = int(torch.argmax(l0_sp[0]).item())
            spec_seq = [anchor]
            cur_pos = int(prompt.shape[1])
            while len(spec_seq) < len(m1_seq):
                need = len(m1_seq) - len(spec_seq)
                k_req = min(3, need)
                preads_pre_draft = reader.pread_count
                d_ids, d_dists, _confs = drafter.propose_with_dists(anchor, k=k_req, temperature=0.0)
                assert reader.pread_count == preads_pre_draft, "drafting must trigger 0 NVMe reads"

                v_in = torch.tensor([[anchor, *d_ids]], dtype=torch.long)
                v_logits = runner_spec.verify_tokens(v_in, start_pos=cur_pos)
                ver = lossless_verify_chain(v_logits, d_ids, d_dists, temperature=0.0)
                keep_len = cur_pos + ver.n_accepted + 1
                runner_spec.crop(keep_len)
                drafter.on_verify(ver.n_accepted, keep_len)
                for t in ver.emitted_tokens:
                    if len(spec_seq) >= len(m1_seq):
                        break
                    spec_seq.append(t)
                anchor = ver.next_token
                cur_pos = keep_len

            assert spec_seq == m1_seq

            # 3. Verify Cascade break-even auto-gate disables Mode 3A after sustained low acceptance.
            gated_drafter = ResidentExpertSelfDrafter(
                engine,
                _resident_draft_step,
                max_draft_tokens=3,
                breakeven_accept_rate=0.30,
                min_observations=4,
                schedule_prefetch_after_draft=False,
            )
            gated_drafter.reset()
            assert gated_drafter.is_enabled()
            for _ in range(5):
                ids_g, _, _ = gated_drafter.propose_with_dists(0, k=3, temperature=0.0)
                if not ids_g:
                    break
                gated_drafter.on_verify(0, 10)
            assert gated_drafter.cascade_auto_disabled
            assert not gated_drafter.is_enabled()
            empty_ids, empty_dists, empty_confs = gated_drafter.propose_with_dists(0, k=3)
            assert empty_ids == [] and empty_dists == [] and empty_confs == []
        finally:
            engine.close()


# (e) Mode 3B SparseR4KVCache tight-TopK draft + uncommitted GPU tail slab commit/rollback


@pytest.mark.parametrize("kv_tier", ["vram", "pinned_ram"])
def test_mode_3b_sparse_kv_tight_topk_and_tail_slab_commit_rollback(kv_tier: str, monkeypatch) -> None:
    torch.manual_seed(303)
    cache = SparseR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=256,
        rate="r4v4",
        page_size=4,
        top_k_blocks=32,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=1,
        d_idx=16,
        kv_tier=kv_tier,
        device="cpu",
        dtype=torch.float32,
        max_spec_tokens=16,
    )

    # Populate 64 committed tokens (16 pages > draft_topk_pages=6).
    k_init = torch.randn((1, 2, 64, 64), dtype=torch.float32)
    v_init = torch.randn((1, 2, 64, 64), dtype=torch.float32)
    for li in range(2):
        cache.write_range(li, k_init, v_init, start_pos=0, seq_id=0)

    k_before_0, v_before_0 = cache.unpack_sequence_r4kv(0, seq_id=0)
    k_before_1, v_before_1 = cache.unpack_sequence_r4kv(1, seq_id=0)
    pool_k0_snap = cache.k_pool_packed[0].clone()
    pool_v0_snap = cache.v_pool_packed[0].clone()
    seq_len_before = int(cache.seq_lens[0].item())
    assert seq_len_before == 64

    # Fail test if stage_selected_blocks (pinned-RAM DMA) is ever called during Mode 3B drafting!
    stage_calls = 0
    orig_stage = cache.stage_selected_blocks

    def _spy_stage(*args: Any, **kwargs: Any):
        nonlocal stage_calls
        stage_calls += 1
        return orig_stage(*args, **kwargs)

    monkeypatch.setattr(cache, "stage_selected_blocks", _spy_stage)

    # Draft 3 speculative tokens into the uncommitted GPU tail slab and attend via tight-TopK.
    k_spec = torch.randn((1, 2, 3, 64), dtype=torch.float32)
    v_spec = torch.randn((1, 2, 3, 64), dtype=torch.float32)
    q_draft = torch.randn((1, 4, 1, 64), dtype=torch.float32)
    q_idx = torch.randn((1, 1, 4, 16), dtype=torch.float32)

    for step in range(3):
        for li in range(2):
            out_d = cache.draft_attend_tight_topk(
                li,
                q_draft,
                q_idx=q_idx,
                draft_topk_pages=6,
                seq_id=0,
                k_new=k_spec[:, :, step : step + 1, :],
                v_new=v_spec[:, :, step : step + 1, :],
            )
            assert out_d.shape == q_draft.shape
            assert torch.isfinite(out_d).all()

    assert stage_calls == 0, "Mode 3B drafting must perform ZERO pinned-RAM staging transfers"
    assert cache.draft_pinned_ram_transfers == 0
    assert cache.tail_slab_len(seq_id=0) == 3
    assert int(cache.seq_lens[0].item()) == seq_len_before
    # Persistent R4KV pools MUST be untouched during speculative drafting.
    assert torch.equal(cache.k_pool_packed[0], pool_k0_snap)
    assert torch.equal(cache.v_pool_packed[0], pool_v0_snap)

    # 1. Rollback path: O(1) rollback leaves full persistent KV bit-exact unchanged!
    rolled_len = cache.rollback_tail_slab(seq_id=0)
    assert rolled_len == seq_len_before
    assert cache.tail_slab_len(seq_id=0) == 0
    k_after_rb_0, v_after_rb_0 = cache.unpack_sequence_r4kv(0, seq_id=0)
    k_after_rb_1, v_after_rb_1 = cache.unpack_sequence_r4kv(1, seq_id=0)
    assert torch.equal(k_after_rb_0, k_before_0)
    assert torch.equal(v_after_rb_0, v_before_0)
    assert torch.equal(k_after_rb_1, k_before_1)
    assert torch.equal(v_after_rb_1, v_before_1)
    assert torch.equal(cache.k_pool_packed[0], pool_k0_snap)

    # 2. Commit path: write 3 tokens to tail slab, accept 2 -> exact parity vs direct write_range(2)!
    for li in range(2):
        cache.write_tail_slab(li, k_spec, v_spec, seq_id=0)
    assert cache.tail_slab_len(seq_id=0) == 3
    new_len = cache.commit_tail_slab(n_accept=2, seq_id=0)
    assert new_len == 66
    assert cache.tail_slab_len(seq_id=0) == 0

    ref_cache = SparseR4KVCache(
        num_layers=2,
        n_kv_heads=2,
        head_dim=64,
        max_seq_len=256,
        rate="r4v4",
        page_size=4,
        top_k_blocks=32,
        n_sink_blocks=2,
        n_local_blocks=4,
        h_idx_k=1,
        d_idx=16,
        kv_tier=kv_tier,
        device="cpu",
        dtype=torch.float32,
    )
    for li in range(2):
        ref_cache.write_range(li, k_init, v_init, start_pos=0, seq_id=0)
        ref_cache.write_range(li, k_spec[:, :, :2, :], v_spec[:, :, :2, :], start_pos=64, seq_id=0)

    for li in range(2):
        kc, vc = cache.unpack_sequence_r4kv(li, seq_id=0)
        kr, vr = ref_cache.unpack_sequence_r4kv(li, seq_id=0)
        assert torch.equal(kc, kr)
        assert torch.equal(vc, vr)


# (f) HybridFastDecodeRunner passes unique_experts_observed, honors skip_draft_kv_update, schedules prefetch


@dataclass
class _MockRoutedProposal:
    draft_tokens: list[int]
    tree: Any = None
    skip_draft_kv_update: bool = False


class _RecordingRoutedSpeculator:
    """Mock routed speculator verifying unique_experts_observed & skip_draft_kv_update wiring."""

    needs_hidden_states: bool = True

    def __init__(self, proposals: list[_MockRoutedProposal]) -> None:
        self._proposals = list(proposals)
        self._idx = 0
        self.observed_unique_experts: list[int | None] = []
        self.observe_calls: list[dict[str, Any]] = []

    def reset(self) -> None:
        self._idx = 0
        self.observed_unique_experts.clear()
        self.observe_calls.clear()

    def observe_tokens(
        self,
        token_ids: list[int],
        *,
        hidden: torch.Tensor | None = None,
        target_features: Any = None,
        target_visits: Any = None,
    ) -> None:
        self.observe_calls.append(
            {
                "tokens": list(token_ids),
                "has_hidden": hidden is not None,
                "has_features": target_features is not None,
                "has_visits": target_visits is not None,
            }
        )

    def propose_route(
        self,
        last_token: int,
        *,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> _MockRoutedProposal:
        del last_token, temperature, top_p
        if self._idx < len(self._proposals):
            prop = self._proposals[self._idx]
            self._idx += 1
            return _MockRoutedProposal(
                draft_tokens=list(prop.draft_tokens[:max_k]),
                tree=prop.tree,
                skip_draft_kv_update=prop.skip_draft_kv_update,
            )
        return _MockRoutedProposal(draft_tokens=[], skip_draft_kv_update=True)

    def verify_and_update(
        self,
        proposal: _MockRoutedProposal,
        target_logits: torch.Tensor,
        *,
        target_kv_len_before: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        anchor_token: int | None = None,
        unique_experts_observed: int | None = None,
    ) -> SimpleNamespace:
        del target_kv_len_before, temperature, top_p, anchor_token
        self.observed_unique_experts.append(unique_experts_observed)
        tgt_toks = torch.argmax(target_logits, dim=-1).detach().cpu().tolist()
        n_acc = 0
        while n_acc < len(proposal.draft_tokens) and tgt_toks[n_acc] == proposal.draft_tokens[n_acc]:
            n_acc += 1
        bonus = int(tgt_toks[n_acc])
        emitted = list(proposal.draft_tokens[:n_acc]) + [bonus]
        return SimpleNamespace(
            n_accepted=n_acc,
            emitted_tokens=emitted,
            accepted_path_indices=list(range(n_acc + 1)),
            next_token=bonus,
        )


def test_hybrid_runner_telemetry_skip_draft_kv_update_and_offload_prefetch(tmp_path: Path) -> None:
    model = _TinyMoEModel(vocab_size=48, hidden=128, num_layers=2, num_experts=6, top_k=2, seed=61)
    layers_experts = [list(layer.mlp.routed_experts) for layer in model.model.layers]
    container = tmp_path / "runner_wire.mate"
    with ExpertsMateWriter(container, num_layers=2, num_experts_per_layer=6) as w:
        w.write_layers(layers_experts)

    with ExpertsMateReader(container) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=4,
            ram_victim_slots=12,
            preload_initial_hot=True,
        )
        engine = DoorbellOffloadEngine(
            store,
            async_doorbell_worker=True,
            async_prefetch_worker=True,
        )
        prefetch_calls: list[int] = []
        orig_schedule = engine.schedule_speculative_prefetch

        def _spy_schedule(*args: Any, **kwargs: Any):
            res = orig_schedule(*args, **kwargs)
            prefetch_calls.append(len(res))
            return res

        engine.schedule_speculative_prefetch = _spy_schedule  # type: ignore[method-assign]

        try:
            runner = HybridFastDecodeRunner(
                model,
                max_seq_len=128,
                kv_mode="r4kv",
                use_cuda_graph=False,
                offload_engine=engine,
            )
            assert runner._offload_engine is engine

            # Case A: k=2 verify with skip_draft_kv_update=False (captures hidden + reports unique_experts_observed)
            # Case B: k=0 TableTune true-off with skip_draft_kv_update=True (skips hidden/feature tap update)
            # Case C: k=2 verify with skip_draft_kv_update=True (skips hidden/feature tap update, still reports unique_experts)
            spec = _RecordingRoutedSpeculator(
                proposals=[
                    _MockRoutedProposal(draft_tokens=[1, 2], skip_draft_kv_update=False),
                    _MockRoutedProposal(draft_tokens=[], skip_draft_kv_update=True),
                    _MockRoutedProposal(draft_tokens=[3, 4], skip_draft_kv_update=True),
                ]
            )
            res = runner.generate([5, 6, 7, 8], max_new_tokens=6, temperature=0.0, speculator=spec)
            assert len(res["token_ids"]) == 6

            # Live unique_experts_observed passed into verify_and_update on every verify call!
            assert len(spec.observed_unique_experts) >= 2
            for u_obs in spec.observed_unique_experts:
                assert isinstance(u_obs, int) and 2 <= u_obs <= 6

            # Offload schedule_speculative_prefetch was invoked ahead of verify_tokens!
            assert len(prefetch_calls) >= 2

            # Observe calls:
            # [0]: initial prefill observe_tokens (has_hidden=True)
            # [1]: Step 1 verify with skip_draft_kv_update=False (has_hidden=True, has_features=True)
            # [2]: Step 2 k=0 with skip_draft_kv_update=True (has_hidden=False, has_features=False!)
            # [3]: Step 3 verify with skip_draft_kv_update=True (has_hidden=False, has_features=False!)
            assert len(spec.observe_calls) >= 4
            assert spec.observe_calls[0]["has_hidden"] is True
            assert spec.observe_calls[1]["has_hidden"] is True
            assert spec.observe_calls[1]["has_features"] is True
            assert spec.observe_calls[2]["has_hidden"] is False
            assert spec.observe_calls[2]["has_features"] is False
            assert spec.observe_calls[3]["has_hidden"] is False
            assert spec.observe_calls[3]["has_features"] is False
        finally:
            engine.close()


# (g) Cross-agent Tier 2.5 router integration & architectural hygiene


def test_resident_self_drafter_plugs_into_unified_speculator_router_tier25(tmp_path: Path) -> None:
    from mate.speculative import UnifiedSpeculatorRouter, UnifiedSpeculatorRouterConfig

    model = _TinyMoEModel(vocab_size=48, hidden=128, num_layers=2, num_experts=6, top_k=2, seed=83)
    layers_experts = [list(layer.mlp.routed_experts) for layer in model.model.layers]
    container = tmp_path / "router_t25.mate"
    with ExpertsMateWriter(container, num_layers=2, num_experts_per_layer=6) as w:
        w.write_layers(layers_experts)

    with ExpertsMateReader(container) as reader:
        store = ThreeTierExpertStore(
            reader,
            total_vram_slots=6,
            ram_victim_slots=12,
            preload_initial_hot=True,
        )
        engine = DoorbellOffloadEngine(
            store,
            async_doorbell_worker=False,
            async_prefetch_worker=False,
        )
        try:
            def _step_fn(tok_id: int, _step_i: int) -> torch.Tensor:
                with torch.no_grad():
                    h = model.model.embed_tokens(torch.tensor([[tok_id]], dtype=torch.long))
                    return model.lm_head(model.model.norm(h))[0, 0, :]

            drafter = ResidentExpertSelfDrafter(
                engine,
                _step_fn,
                max_draft_tokens=3,
                schedule_prefetch_after_draft=False,
            )
            router = UnifiedSpeculatorRouter(
                config=UnifiedSpeculatorRouterConfig(
                    max_verify_len=4,
                    use_mojo_suffix=False,
                    use_sam_suffix=False,
                    use_token_recycling=False,
                    use_tree_verify=False,
                ),
                self_spec_drafter=drafter,
            )
            prop = router.propose_route(
                last_token=5,
                max_k=3,
                temperature=0.0,
                tier_cost_summary=engine.tier_cost_summary(),
            )
            assert len(prop.draft_tokens) == 3
            assert prop.source.startswith("self_spec")
            assert len(prop.draft_dists) == 3
        finally:
            engine.close()


def test_offload_and_sparse_kv_zero_scc_cycles_and_ascii_hygiene() -> None:
    forbidden_modules = {"speculative", "hybrid_decode"}
    for rel in ("mate/offload_engine.py", "mate/sparse_kv.py"):
        fpath = _REPO_ROOT / rel
        src = fpath.read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in src), f"non-ASCII char in {rel}"
        assert "\u2014" not in src, f"em dash in {rel}"
        tree = ast.parse(src, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_modules:
                        assert bad not in alias.name.split("."), f"forbidden import {alias.name} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_modules:
                    assert bad not in mod.split("."), f"forbidden from-import {mod} in {rel}"
                for alias in node.names:
                    assert alias.name not in forbidden_modules, f"forbidden import {alias.name} in {rel}"
