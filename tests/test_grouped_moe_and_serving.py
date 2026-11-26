"""Tests for grouped MoE, Rimuru page pool, FreeToken, PSR, and B=64 Basin/RR-Evict server."""
from __future__ import annotations

import json
import math
import threading
import urllib.request
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from loom import _bridge
from loom._protocols import EngineStepBackend, GroupedMoEProtocol, PagePoolProtocol
from loom.cuda_ext import _ops_moe
from loom.moe import (
    FreeTokenCoExecutor,
    PSRExpertCache,
    RimuruPagePool,
    RoleQuantPolicy,
    TrellisMoEBlock,
    _quantize_rot_i8,
    compute_freetoken_q_star,
)
from loom.server import (
    BasinAdmissionController,
    ContinuousBatchScheduler,
    KVProvenance,
    LoomEngine,
    RadixPrefixCache,
    compute_kv_provenance_hash,
    create_server,
)


class _SimpleTokenizer:
    def __init__(self) -> None:
        self._words = ["<pad>", "<bos>", "<eos>", "alpha", "beta", "gamma", "delta", "loom"]
        self._w2i = {w: i for i, w in enumerate(self._words)}
        self.eos_token_id = 2

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        toks = [1] + [self._w2i.get(tok, 3) for tok in text.lower().split()]
        ids = torch.tensor([toks], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        ids = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        out = []
        for idx in ids:
            w = self._words[int(idx) % len(self._words)]
            if skip_special_tokens and w in ("<pad>", "<bos>", "<eos>"):
                continue
            out.append(w)
        return " ".join(out)


class _StubEngineBackend:
    """Minimal EngineStepBackend-conforming stub for scheduler and LoomEngine tests."""

    def __init__(self, seq_tokens: list[int], vocab_size: int = 16) -> None:
        self.seq_tokens = list(seq_tokens)
        self.vocab_size = vocab_size
        self.reset_calls = 0
        self.prefill_calls = 0
        self.decode_calls = 0
        self._step = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self._step = 0

    def crop(self, seq_len: int) -> None:
        self._step = max(0, min(self._step, int(seq_len)))

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.prefill_calls += 1
        self._step = 0
        tok = self.seq_tokens[0] if self.seq_tokens else 2
        logits = torch.full((1, input_ids.shape[1], self.vocab_size), -10.0)
        logits[:, -1, tok] = 10.0
        return logits

    def decode_one(self, token_ids: torch.Tensor, pos: int) -> torch.Tensor:
        self.decode_calls += 1
        self._step += 1
        tok = self.seq_tokens[self._step] if self._step < len(self.seq_tokens) else 2
        logits = torch.full((1, 1, self.vocab_size), -10.0)
        logits[:, -1, tok] = 10.0
        return logits

    def verify_tokens(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        ancestor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = int(token_ids.shape[1])
        return torch.zeros((1, m, self.vocab_size))

    def memory_stats(self) -> dict[str, float]:
        return {"compression_ratio": 4.25}


def test_rimuru_page_pool_elastic_kv_moe_transfer_no_oom():
    pool = RimuruPagePool(total_pages=16, page_bytes=2 * 1024 * 1024, min_kv_pages=2, min_moe_pages=2)
    assert isinstance(pool, PagePoolProtocol)

    evicted_log: list[int] = []
    pool.register_eviction_callback("moe:", lambda pids: evicted_log.extend(pids))

    # Short context: KV uses 4 pages (2 active high-prio, 2 idle low-prio).
    kv_active = pool.alloc_pages(2, owner="kv:req_0", priority=10.0)
    pool.set_donatable(kv_active, False)
    kv_idle = pool.alloc_pages(2, owner="kv:idle_0", priority=0.5)

    # MoE expands into remaining 12 free pages + borrows 2 idle KV pages -> 14 MoE pages, 0 OOM.
    moe_hot = pool.alloc_pages(14, owner="moe:layer_0", priority=2.0)
    assert len(moe_hot) == 14
    st1 = pool.stats()
    assert st1["moe_pages"] == 14
    assert st1["kv_pages"] == 2
    assert st1["free_pages"] == 0
    assert st1["donations_kv_to_moe"] == 2
    assert len(kv_idle) == 2

    # Long-context KV burst: KV needs 10 more pages and reclaims them from MoE down to min_moe_pages=2.
    kv_burst = pool.alloc_pages(10, owner="kv:req_1", priority=10.0)
    pool.set_donatable(kv_burst, False)
    assert len(kv_burst) == 10
    st2 = pool.stats()
    assert st2["kv_pages"] == 12
    assert st2["moe_pages"] == 4
    assert st2["donations_moe_to_kv"] == 10
    assert len(evicted_log) == 10

    # Respects min_moe_pages=2 floor: asking for 4 more pages when only 2 MoE pages are above floor fails cleanly.
    with pytest.raises(MemoryError):
        pool.alloc_pages(4, owner="kv:req_2", priority=10.0)
    assert pool.stats()["moe_pages"] >= 2

    # Releasing everything restores 100% of pages with zero leaks.
    for owner in ("kv:req_0", "kv:req_1", "moe:layer_0"):
        pool.free_pages(pool.pages_for_owner(owner))
    st3 = pool.stats()
    assert st3["free_pages"] == 16
    assert st3["used_pages"] == 0
    assert st3["kv_pages"] == 0
    assert st3["moe_pages"] == 0


def test_freetoken_q_star_math_fallback_parity_and_pre_attn_prefetch(monkeypatch):
    # Analytical FreeToken q* limits and monotonicity.
    assert compute_freetoken_q_star(0.0, 100.0, 1800.0) == 0.0
    assert compute_freetoken_q_star(25.0, 0.0, 1800.0) == 1.0
    assert compute_freetoken_q_star(25.0, 100.0, 0.0) == 0.0

    q_5090 = compute_freetoken_q_star(pcie_gbps=25.0, cpu_hrq_gbps=100.0, gpu_gbps=1792.0)
    expected = ((25.0 * 1792.0) / (25.0 + 1792.0)) / (
        ((25.0 * 1792.0) / (25.0 + 1792.0)) + 100.0
    )
    assert math.isclose(q_5090, expected, rel_tol=1e-9)
    assert 0.15 < q_5090 < 0.25

    # Higher PCIe bandwidth increases q*; higher CPU HRQ bandwidth decreases q*.
    assert compute_freetoken_q_star(50.0, 100.0, 1792.0) > q_5090
    assert compute_freetoken_q_star(25.0, 200.0, 1792.0) < q_5090

    with pytest.raises(ValueError):
        compute_freetoken_q_star(-1.0, 100.0, 1000.0)

    co = FreeTokenCoExecutor(pcie_gbps=25.0, cpu_hrq_gbps=25.0, gpu_gbps=1000.0)
    pcie_ids, cpu_ids = co.split_cold_experts([7, 1, 5, 3, 1])
    assert sorted(pcie_ids + cpu_ids) == [1, 3, 5, 7]
    assert len(pcie_ids) == 2 and len(cpu_ids) == 2

    # Cold-expert CPU fallback parity against direct expert evaluation.
    torch.manual_seed(11)
    pol = RoleQuantPolicy(routed_expert_bits=2, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=128, expert_dim=128, num_experts=4, top_k=2, policy=pol, seed=3
    )
    assert moe.routed_experts is not None
    x = torch.randn(3, 128)
    tok_ids = [0, 0, 1, 2, 2]
    exp_ids = [3, 1, 2, 0, 3]
    weights = [0.6, 0.4, 1.0, 0.3, 0.7]

    y_co = co.execute_cold_experts(x, tok_ids, exp_ids, weights, list(moe.routed_experts))
    assert co.torch_fallback_dispatches == 1

    # Reference in PSR ascending logical expert_id order.
    y_ref = torch.zeros_like(x)
    for t_i, e_i, w_i in sorted(zip(tok_ids, exp_ids, weights), key=lambda r: (r[1], r[0])):
        y_ref[t_i] = y_ref[t_i] + moe.routed_experts[e_i](x[t_i : t_i + 1])[0] * w_i
    assert torch.equal(y_co, y_ref)

    # Verify native Mojo C-ABI hook is invoked when present on loom._bridge.
    called_native: list[int] = []

    def _fake_native_pool(*args):
        called_native.append(len(args))
        out_f32 = args[-1]
        out_f32.fill_(42.0)
        return 0

    monkeypatch.setattr(_bridge, "hrq_moe_cold_experts_pool", _fake_native_pool, raising=False)
    fake_hrq_bufs = {
        "pool_ptr": 1,
        "gate_up_ptrs": 0,
        "gate_up_sc": 0,
        "down_ptrs": 0,
        "down_sc": 0,
        "signs_in": 0,
        "down_signs": 0,
        "inter_size": 128,
    }
    y_nat = co.execute_cold_experts(
        x, tok_ids, exp_ids, weights, list(moe.routed_experts), hrq_buffers=fake_hrq_bufs
    )
    assert called_native == [16]
    assert co.native_dispatches == 1
    assert torch.all(y_nat == 42.0)

    # Pre-attention router prefetch test.
    prefetched: list[int] = []
    pred = co.predict_and_prefetch_experts(
        x,
        moe.router.weight.detach(),
        top_k=2,
        prefetch_fn=lambda ids: prefetched.extend(ids),
    )
    assert pred.shape == (3, 2)
    expected_top = torch.topk(moe.router(x), k=2, dim=-1).indices
    assert torch.equal(pred, expected_top)
    assert prefetched == sorted(set(expected_top.reshape(-1).tolist()))


def test_psr_deterministic_bit_exact_invariance_across_three_residency_splits():
    torch.manual_seed(23)
    pol = RoleQuantPolicy(routed_expert_bits=2, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=128, expert_dim=128, num_experts=6, top_k=3, shared_dim=64, policy=pol, seed=5
    )
    assert isinstance(moe, GroupedMoEProtocol)
    assert moe.psr_cache is not None

    x = torch.randn(4, 128, dtype=torch.float32)
    logits = moe.router(x)
    top_vals, top_idx = torch.topk(logits, k=3, dim=-1)
    top_w = torch.softmax(top_vals, dim=-1, dtype=torch.float32)

    # Split 1: 100% hot in identity slot order [0, 1, 2, 3, 4, 5].
    moe.psr_cache.set_hot_experts([0, 1, 2, 3, 4, 5])
    y_split1 = moe.forward_hybrid_psr(x, topk_ids=top_idx, topk_weights=top_w)

    # Split 2: 50% hot in permuted slot order {5: 0, 2: 1, 0: 2}; experts 1, 3, 4 cold on CPU.
    moe.psr_cache.set_slot_mapping({5: 0, 2: 1, 0: 2})
    y_split2 = moe.forward_hybrid_psr(x, topk_ids=top_idx, topk_weights=top_w)

    # Split 3: 0% hot (100% cold on CPU via FreeTokenCoExecutor) + reversed topk column order!
    moe.psr_cache.set_hot_experts([])
    y_split3 = moe.forward_hybrid_psr(
        x, topk_ids=torch.flip(top_idx, dims=[-1]), topk_weights=torch.flip(top_w, dims=[-1])
    )

    # Exact 0-bit invariance across all 3 residency splits & column permutations!
    assert torch.equal(y_split1, y_split2), "PSR output differed between 100%-hot and 50%-hot splits"
    assert torch.equal(y_split1, y_split3), "PSR output differed between 100%-hot and 0%-hot splits"

    # Also verify RimuruPagePool integration evicts hot slots into slot_table == -1 cleanly.
    pool = RimuruPagePool(total_pages=8, min_kv_pages=0, min_moe_pages=0)
    moe.psr_cache.set_hot_experts([0, 1, 2, 3, 4, 5])
    moe.set_page_pool(pool)
    assert pool.stats()["moe_pages"] == 6
    kv_reclaim = pool.alloc_pages(5, owner="kv:long_ctx", priority=10.0)
    assert len(kv_reclaim) == 5
    # At least 3 MoE experts must have been evicted to cold (-1) in slot_table.
    cold_count = int((moe.psr_cache.slot_table < 0).sum().item())
    assert cold_count >= 3


def test_radix_rr_evict_and_basin_prevent_metastable_collapse_under_3x_burst():
    # Compare naive unconstrained LRU vs Basin + RR-Evict under a 3x arrival burst
    # hitting a server with warm multi-turn agent sessions.
    # Setup:
    #   - Total KV pool = 48 pages (chunk_size = 16 tokens).
    #   - 6 warm multi-turn sessions, each with a 4-chunk (64-token) history = 24 pages.
    #   - A 3x burst of 12 one-shot requests arrives simultaneously, each demanding 4 active pages
    #     (48 active pages total -> equals 100% of KV pool!).
    #   - Under naive LRU (no Basin admission cap), admitting all 12 burst requests simultaneously
    #     evicts ALL 24 pages of the 6 warm multi-turn sessions -> next turn hit rate collapses (<15%)!
    #   - Under Basin (prefix_reserve_ratio=0.50 -> 24 protected prefix pages, 24 active pages) +
    #     RR-Evict, burst requests are admitted in bounded batches without invading the prefix basin,
    #     so warm multi-turn sessions retain >70% prefix hit rate across the entire 3x burst!
    total_pages = 48
    chunk_size = 16
    prov = KVProvenance(model_id="qwen3-8b", quant_bits=4, tenant_salt="bench")

    n_sessions = 6
    session_histories = [
        [1000 + s * 200 + i for i in range(4 * chunk_size)]  # 4 chunks (64 tokens) each
        for s in range(n_sessions)
    ]

    def _simulate(use_basin_and_rr: bool) -> float:
        cache = RadixPrefixCache(
            capacity_pages=total_pages,
            chunk_size=chunk_size,
            eviction_policy="rr_evict" if use_basin_and_rr else "lru",
        )
        basin = (
            BasinAdmissionController(
                total_kv_pages=total_pages,
                prefix_reserve_ratio=0.50,
                max_active_sessions=64,
                chunk_size=chunk_size,
            )
            if use_basin_and_rr
            else None
        )

        # Warm the 6 multi-turn sessions (24 pages total).
        for s, hist in enumerate(session_histories):
            cache.insert_prefix(hist, prov, session_id=f"agent_{s}")

        turn_token_hits: list[float] = []

        # Run 3 consecutive waves of (3x one-shot burst -> multi-turn agent follow-up turns).
        for wave in range(3):
            burst_reqs = [
                (
                    f"burst_w{wave}_r{r}",
                    [20_000 + wave * 5000 + r * 200 + i for i in range(4 * chunk_size)],
                    0,
                )
                for r in range(12)  # 12 * 4 = 48 pages (3x normal concurrency of 4)
            ]

            if not use_basin_and_rr:
                # Naive server admits all 12 burst requests at once, allocating 48 active pages
                # on a 48-page pool and wiping all 6 idle multi-turn sessions via LRU!
                active_nodes = []
                for rid, prompt, _ in burst_reqs:
                    node = cache.insert_prefix(prompt, prov, session_id=rid, pin=True)
                    active_nodes.append(node)
                for node in active_nodes:
                    cache.unpin_chain(node)
            else:
                # Basin admits only batches fitting active_budget_pages (24 pages = 6 requests)
                # and bounds active KV eviction so the protected prefix reserve stays intact.
                assert basin is not None
                pending = list(burst_reqs)
                while pending:
                    admitted = []
                    waiting = []
                    for item in pending:
                        rid, prompt, new_toks = item
                        if basin.try_admit(
                            rid,
                            prompt_tokens=len(prompt),
                            max_new_tokens=new_toks,
                            matched_prefix_tokens=0,
                        ):
                            admitted.append(item)
                        else:
                            waiting.append(item)

                    # Reserve active pages strictly inside active_budget_pages while prefix basin
                    # remains protected (evicting only excess non-basin pages via RR-Evict).
                    active_nodes = []
                    for rid, prompt, _ in admitted:
                        node = cache.insert_prefix(prompt, prov, session_id=rid, pin=True)
                        active_nodes.append((rid, node))
                    for rid, node in active_nodes:
                        cache.unpin_chain(node)
                        # Remove completed one-shot burst tail so active pages return to pool
                        # immediately on completion while multi-turn sessions stay cached.
                        cur = node
                        while cur is not None and cur.parent is not None and not cur.children:
                            parent = cur.parent
                            cache._remove_leaf_node(cur)
                            cur = parent
                        basin.release(rid)
                    pending = waiting

            # Multi-turn agent sessions now send their next turn (reusing their 4-chunk history).
            for s, hist in enumerate(session_histories):
                next_turn = hist + [90_000 + wave * 1000 + s * 100 + i for i in range(chunk_size)]
                match = cache.match_prefix(next_turn, prov, pin=False)
                turn_token_hits.append(match.matched_tokens / float(len(hist)))
                # Re-insert history so subsequent waves test steady-state collapse vs stability.
                cache.insert_prefix(hist, prov, session_id=f"agent_{s}")

        return sum(turn_token_hits) / float(len(turn_token_hits))

    lru_hit_rate = _simulate(use_basin_and_rr=False)
    basin_hit_rate = _simulate(use_basin_and_rr=True)

    # Naive LRU suffers full metastable prefix collapse (< 15% hit rate)!
    assert lru_hit_rate < 0.15, f"expected LRU metastable collapse < 0.15, got {lru_hit_rate:.3f}"
    # Basin + RR-Evict preserves the prefix basin with 0% collapse (> 70% hit rate)!
    assert basin_hit_rate > 0.70, f"expected Basin+RR hit rate > 0.70, got {basin_hit_rate:.3f}"


def test_rr_evict_trims_tails_round_robin_instead_of_wiping_oldest_session():
    # 3 idle sessions, each with 3 chunks (total 9 pages), capacity 9.
    # Insert 3 new chunks -> evict 3 pages.
    # RR-Evict must evict 1 tail chunk from EACH of the 3 sessions (preserving 2 chunks per session),
    # whereas LRU wipes ALL 3 chunks of session 0!
    prov = KVProvenance(model_id="m", quant_bits=4)
    rr_cache = RadixPrefixCache(capacity_pages=9, chunk_size=4, eviction_policy="rr_evict")
    lru_cache = RadixPrefixCache(capacity_pages=9, chunk_size=4, eviction_policy="lru")

    sess_prompts = [
        [100 + s * 20 + i for i in range(12)]  # 3 chunks of 4 tokens each
        for s in range(3)
    ]
    for s, p in enumerate(sess_prompts):
        rr_cache.insert_prefix(p, prov, session_id=f"s{s}")
        lru_cache.insert_prefix(p, prov, session_id=f"s{s}")

    # Evict 3 pages on each cache.
    assert rr_cache.evict(3) == 3
    assert lru_cache.evict(3) == 3

    rr_matches = [rr_cache.match_prefix(p, prov).matched_tokens for p in sess_prompts]
    lru_matches = [lru_cache.match_prefix(p, prov).matched_tokens for p in sess_prompts]

    # RR-Evict keeps 8 tokens (2 chunks) warm for ALL 3 sessions (zero full-session wipe!).
    assert rr_matches == [8, 8, 8], f"expected round-robin tail trim [8, 8, 8], got {rr_matches}"
    # LRU completely wiped session 0 (0 tokens remaining)!
    assert lru_matches[0] == 0


def test_kv_provenance_64bit_injective_isolation():
    # Verify injective length-prefixed hashing prevents concatenation ambiguity.
    h1 = compute_kv_provenance_hash("ab", 4, "c", "t", 3)
    h2 = compute_kv_provenance_hash("a", 4, "bc", "t", 3)
    assert h1 != h2
    assert 0 <= h1 < (1 << 64)
    assert 0 <= h2 < (1 << 64)

    cache = RadixPrefixCache(capacity_pages=64, chunk_size=8, eviction_policy="rr_evict")
    prompt = list(range(1, 33))  # 4 chunks

    prov_tenant_a = KVProvenance(model_id="qwen3-8b", quant_bits=4, adapter_id="lora_v1", tenant_salt="tenant_a", kv_bits=3)
    prov_tenant_b = KVProvenance(model_id="qwen3-8b", quant_bits=4, adapter_id="lora_v1", tenant_salt="tenant_b", kv_bits=3)
    prov_adapter_2 = KVProvenance(model_id="qwen3-8b", quant_bits=4, adapter_id="lora_v2", tenant_salt="tenant_a", kv_bits=3)
    prov_kv4 = KVProvenance(model_id="qwen3-8b", quant_bits=4, adapter_id="lora_v1", tenant_salt="tenant_a", kv_bits=4)
    prov_q3 = KVProvenance(model_id="qwen3-8b", quant_bits=3, adapter_id="lora_v1", tenant_salt="tenant_a", kv_bits=3)

    cache.insert_prefix(prompt, prov_tenant_a, session_id="a_sess")

    # Same provenance gets 100% hit.
    hit = cache.match_prefix(prompt, prov_tenant_a)
    assert hit.matched_tokens == 32
    assert hit.provenance_hash == prov_tenant_a.hash64

    # Different tenant, adapter, kv_bits, or quant_bits get ZERO hits (0 silent leaks).
    for isolated in (prov_tenant_b, prov_adapter_2, prov_kv4, prov_q3):
        miss = cache.match_prefix(prompt, isolated)
        assert miss.matched_tokens == 0
        assert miss.leaf is None
        assert miss.provenance_hash != prov_tenant_a.hash64


def test_continuous_batch_scheduler_multi_request_batching_and_backend():
    tok = _SimpleTokenizer()
    observed_batch_sizes: list[int] = []

    # Batched step function returning deterministic token sequence per request slot.
    def _batch_step(slots, token_ids_b1: torch.Tensor) -> torch.Tensor:
        b = len(slots)
        observed_batch_sizes.append(b)
        logits = torch.full((b, 1, 16), -10.0)
        for i, slot in enumerate(slots):
            step = len(slot.generated_ids)
            if step == 0:
                next_t = 3  # "alpha"
            elif step == 1:
                next_t = 4  # "beta"
            elif step == 2:
                next_t = 7  # "loom"
            else:
                next_t = 2  # "<eos>"
            logits[i, 0, next_t] = 10.0
        return logits

    sched = ContinuousBatchScheduler(
        tokenizer=tok,
        batch_step_fn=_batch_step,
        max_batch_size=64,
        auto_start=False,
    )

    prov = KVProvenance(model_id="batch-test", quant_bits=4, tenant_salt="t1")
    handles = [
        sched.submit(
            [1, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7],
            max_tokens=8,
            temperature=0.0,
            provenance=prov,
            session_id=f"sess_{i}",
        )
        for i in range(16)
    ]

    steps = sched.run_until_idle()
    assert steps >= 4
    results = [h.collect() for h in handles]
    for r in results:
        assert r["text"] == "alpha beta loom"
        assert r["finish_reason"] == "stop"
        assert r["completion_tokens"] == 3

    st = sched.stats()
    assert st["peak_batch_size"] == 16
    assert st["completed_requests"] == 16
    assert st["active_requests"] == 0
    assert st["basin"]["active_sessions"] == 0
    assert max(observed_batch_sizes) == 16

    # EngineStepBackend wiring via LoomEngine + HTTP /v1/stats check.
    stub_backend = _StubEngineBackend(seq_tokens=[3, 4, 7, 2])
    assert isinstance(stub_backend, EngineStepBackend)
    engine = LoomEngine(
        model=None,
        tokenizer=tok,
        model_name="stub-runner-4b",
        backend=stub_backend,
        use_isoquant_kv=False,
    )
    try:
        res = engine.generate("alpha beta", max_tokens=8, tenant_id="org_a")
        assert res["text"] == "alpha beta loom"
        assert res["finish_reason"] == "stop"
        assert res["kv_compression_ratio"] == 4.25
        assert stub_backend.prefill_calls == 1
        assert stub_backend.decode_calls >= 3

        server = create_server(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/stats", timeout=5) as resp:
                assert resp.status == 200
                stats_json = json.loads(resp.read().decode("utf-8"))
                assert stats_json["max_batch_size"] == 64
                assert stats_json["completed_requests"] >= 1
                assert stats_json["prefix_cache"]["eviction_policy"] == "rr_evict"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    finally:
        engine.close()


def test_ops_moe_fake_op_meta_shape_and_dtype():
    m, padded_in, hidden, inter, top_k, n_exp, n_hot = 4, 128, 128, 128, 2, 6, 4
    n_groups = padded_in // 128
    with torch.device("meta"):
        x_i8 = torch.empty((m, padded_in), dtype=torch.int8)
        x_sc = torch.empty((m, n_groups), dtype=torch.float32)
        topk_ids = torch.empty((m, top_k), dtype=torch.int32)
        topk_w = torch.empty((m, top_k), dtype=torch.float32)
        slot_tbl = torch.empty((n_exp,), dtype=torch.int32)
        gu_p = torch.empty((n_hot, 1024), dtype=torch.int32)
        gu_s = torch.empty((n_hot, 64), dtype=torch.float32)
        dn_p = torch.empty((n_hot, 512), dtype=torch.int32)
        dn_s = torch.empty((n_hot, 32), dtype=torch.float32)
        dn_sg = torch.empty((n_hot, inter), dtype=torch.int8)
        lut = torch.empty((64,), dtype=torch.float32)

        out = _ops_moe._fake_grouped_moe_trellis_ffn(
            x_i8, x_sc, topk_ids, topk_w, slot_tbl,
            gu_p, gu_s, dn_p, dn_s, dn_sg, lut,
            hidden, inter, 128, 2, 8, 1, 1, 0, 2, True,
        )
        assert out.shape == (m, hidden)
        assert out.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("act_kind", [0, 1])
def test_gpu_grouped_moe_trellis_ffn_parity_and_psr_invariance(bits: int, act_kind: int):
    torch.manual_seed(31 + bits + act_kind)
    pol = RoleQuantPolicy(routed_expert_bits=bits, trellis_depth=8)
    moe = TrellisMoEBlock(
        hidden_dim=128,
        expert_dim=128,
        num_experts=4,
        top_k=2,
        policy=pol,
        seed=7,
        act_kind=act_kind,
        deterministic_psr=True,
    ).cuda()

    x = torch.randn(4, 128, device="cuda", dtype=torch.float32)
    logits = moe.router(x)
    top_vals, top_idx = torch.topk(logits, k=2, dim=-1)
    top_w = torch.softmax(top_vals, dim=-1, dtype=torch.float32)

    cache = moe._ensure_psr_cache(x.device)
    assert cache is not None and cache.slabs is not None
    slabs = cache.slabs
    x_rot_i8, x_scales = _quantize_rot_i8(
        x, slabs["input_signs_in"], slabs["subspace_dim"], slabs["padded_in"]
    )

    y_gpu = moe.forward_graph(
        x_rot_i8, x_scales, top_idx.to(torch.int32), top_w, out_dtype=torch.float32
    )

    # Permute physical slot table and reverse top_k column order: PSR output must be bit-exact!
    cache.set_slot_mapping({3: 0, 1: 1, 2: 2, 0: 3})
    y_gpu_perm = moe.forward_graph(
        x_rot_i8,
        x_scales,
        torch.flip(top_idx.to(torch.int32), dims=[-1]),
        torch.flip(top_w, dims=[-1]),
        out_dtype=torch.float32,
    )
    assert torch.equal(y_gpu, y_gpu_perm)

    if act_kind == 0:
        # Compare against sequential TrellisMoEBlock reference on GPU/CPU.
        y_ref = moe.forward_hybrid_psr(x, topk_ids=top_idx, topk_weights=top_w)
        max_diff = float((y_gpu - y_ref).abs().max().item())
        assert max_diff < 5e-2, f"grouped_moe_trellis_ffn diff {max_diff:.4e} too large"
