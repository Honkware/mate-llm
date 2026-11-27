"""Tests for ForeSpark B=64 continuous batching, EAGLE-4 width control, telemetry, watchdog, FSM, screened head, and ragged decode."""
from __future__ import annotations

import copy
import json
import math
import threading
import urllib.request

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from mate.cuda_ext import _ops_gemv
from mate.fast_decode import FastDecodeRunner
from mate.hf import quantize_model
from mate.linear import TrellisLinear
from mate.moe import RoleQuantPolicy
from mate.server import (
    BatchTelemetry,
    BitsetFSM,
    Eagle4WidthController,
    ForeSparkBatchScheduler,
    IsoMoEMicroBatcher,
    KVProvenance,
    MateEngine,
    MemoryPressureWatchdog,
    PDScopeController,
    apply_fsm_logits_mask,
    compute_ragged_draft_width,
    create_server,
    migrate_kv_cache_tier,
    pack_allowed_tokens_bitset,
    propose_suffix_draft,
)
from mate.sparse_kv import SparseR4KVCache


class _TokenTokenizer:
    """Deterministic integer-to-token tokenizer for serving tests."""

    def __init__(self, vocab_size: int = 128, eos_token_id: int | None = None) -> None:
        self.vocab_size = int(vocab_size)
        self.eos_token_id = eos_token_id

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = [1 + (ord(ch) % (self.vocab_size - 2)) for ch in text] or [3]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        return ",".join(str(int(t)) for t in token_ids)


def _make_qwen3(
    seed: int = 41,
    num_layers: int = 2,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    vocab_size: int = 128,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=256,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.q_norm.weight))
            layer.self_attn.k_norm.weight.copy_(0.5 + torch.rand_like(layer.self_attn.k_norm.weight))
    return model


def _quantize_with_trellis_head(model: Qwen3ForCausalLM, bits: int = 3) -> Qwen3ForCausalLM:
    q_model = copy.deepcopy(model)
    policy = RoleQuantPolicy(dense_bits=bits, trellis_depth=10)
    quantize_model(q_model, policy=policy, mode="mse", seed=13)
    q_model.lm_head = TrellisLinear.from_linear(
        q_model.lm_head, bits=bits, trellis_depth=10, mode="mse", seed=17
    )
    return q_model.eval()


# 1. EAGLE-4 Dynamic Width Table + Ragged Per-Request Confidence Truncation


def test_eagle4_dynamic_width_table_and_break_even_fallback() -> None:
    ctrl = Eagle4WidthController(
        break_even_acceptance=0.20,
        min_samples_for_fallback=3,
        probe_interval_steps=8,
    )

    p1 = ctrl.plan_for_batch(1)
    assert p1.topology == "tree" and 8 <= p1.max_verify_width <= 16
    p4 = ctrl.plan_for_batch(4)
    assert p4.topology == "tree" and 8 <= p4.max_verify_width <= 16
    assert p1.max_verify_width >= p4.max_verify_width

    p5 = ctrl.plan_for_batch(5)
    p16 = ctrl.plan_for_batch(16)
    assert p5.topology == "chain" and p5.max_verify_width == 6
    assert p16.topology == "chain" and p16.max_verify_width == 6

    p17 = ctrl.plan_for_batch(17)
    p64 = ctrl.plan_for_batch(64)
    assert p17.topology == "chain" and p17.max_verify_width == 4
    assert p64.topology == "chain" and p64.max_verify_width == 4

    p65 = ctrl.plan_for_batch(65)
    p384 = ctrl.plan_for_batch(384)
    assert p65.topology == "chain" and p65.max_verify_width == 3
    assert p384.topology == "chain" and p384.max_verify_width == 3

    # Pressure throttle caps width cleanly.
    p_cap = ctrl.plan_for_batch(2, pressure_width_cap=2)
    assert p_cap.max_verify_width == 2 and p_cap.reason == "memory_pressure_throttle"

    # Low acceptance drops automatically to W=1 fallback.
    for _ in range(5):
        ctrl.observe_verification(drafted=4, accepted=0)
    p_fb = ctrl.plan_for_batch(4, step_index=5)
    assert p_fb.max_verify_width == 1
    assert p_fb.max_draft_tokens == 0
    assert p_fb.topology == "greedy_m1"
    assert p_fb.reason == "low_acceptance_fallback"

    # Probe step allows periodic re-evaluation of speculation.
    p_probe = ctrl.plan_for_batch(4, step_index=8)
    assert p_probe.max_verify_width >= 8


def test_ragged_confidence_gated_width_ramps_as_slots_drain() -> None:
    confs = [0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.70, 0.70, 0.70, 0.70]
    w_at_64 = compute_ragged_draft_width(
        confs, active_slots=64, max_slots=64, base_verify_width=4, confidence_threshold=0.60, min_spec_width=1
    )
    w_at_16 = compute_ragged_draft_width(
        confs, active_slots=16, max_slots=64, base_verify_width=6, confidence_threshold=0.60, min_spec_width=1
    )
    w_at_2 = compute_ragged_draft_width(
        confs, active_slots=2, max_slots=64, base_verify_width=12, confidence_threshold=0.60, min_spec_width=1
    )

    assert w_at_64 < w_at_16 < w_at_2
    assert w_at_64 <= 3
    assert w_at_16 <= 5
    assert w_at_2 >= 7

    # min_spec_width floor keeps at least min_spec_width - 1 drafts when base_verify_width allows.
    w_floor = compute_ragged_draft_width(
        [0.05, 0.05, 0.05], active_slots=64, max_slots=64, base_verify_width=4, confidence_threshold=0.90, min_spec_width=2
    )
    assert w_floor == 1

    # W=1 disables all drafts regardless of confidence.
    assert (
        compute_ragged_draft_width(
            [0.99, 0.99], active_slots=1, max_slots=64, base_verify_width=1, confidence_threshold=0.10, min_spec_width=2
        )
        == 0
    )


# 2. ForeSparkBatchScheduler B=64+ Heterogeneous Lengths, Interleaving, Parity


def _oracle_next_token(req_seed: int, pos: int, prev_tok: int, vocab_size: int = 64) -> int:
    return 4 + ((req_seed * 13 + pos * 7 + prev_tok * 3) % (vocab_size - 5))


def test_forespark_b64_work_conserving_ragged_ramping_interleaving_and_greedy_identity() -> None:
    vocab_size = 64
    tok = _TokenTokenizer(vocab_size=vocab_size, eos_token_id=None)

    def _ragged_oracle(slots, token_batches, pos_batches):
        outs = []
        for slot, toks, positions in zip(slots, token_batches, pos_batches):
            req_seed = int(slot.req_id.split("_")[-1])
            lg = torch.full((len(toks), vocab_size), -10.0, dtype=torch.float32)
            for j, (t_in, p_in) in enumerate(zip(toks, positions)):
                nxt = _oracle_next_token(req_seed, p_in, t_in, vocab_size=vocab_size)
                lg[j, nxt] = 10.0
            outs.append(lg)
        return outs

    # Drafter proposes accurate drafts with decaying per-step confidence so tail requests
    # measurably widen their verified draft chain as active concurrency drains 64 -> 1.
    def _confident_drafter(slot, max_draft: int):
        req_seed = int(slot.req_id.split("_")[-1])
        cur_tok = slot.last_token_id
        cur_pos = slot.pos
        drafts: list[int] = []
        confs: list[float] = []
        for step_j in range(max_draft):
            nxt = _oracle_next_token(req_seed, cur_pos, cur_tok, vocab_size=vocab_size)
            # Inject an occasional miss on step 2 to exercise speculative partial-accept rollback.
            if step_j == 2 and (cur_pos % 5 == 0):
                nxt = 4 + ((nxt + 1) % (vocab_size - 5))
            drafts.append(nxt)
            confs.append(0.82)
            cur_tok = nxt
            cur_pos += 1
        return drafts, confs

    isomoe_calls: list[tuple[int, int]] = []

    def _isomoe_hook(idx_a, idx_b, exec_fn):
        isomoe_calls.append((len(idx_a), len(idx_b)))
        return exec_fn(idx_a), exec_fn(idx_b)

    sched = ForeSparkBatchScheduler(
        tokenizer=tok,
        ragged_step_fn=_ragged_oracle,
        draft_fn=_confident_drafter,
        max_batch_size=64,
        prefill_chunk_size=8,
        max_tokens_per_step=1024,
        enable_speculation=True,
        confidence_threshold=0.55,
        min_spec_width=1,
        isomoe_microbatch_hook=_isomoe_hook,
        auto_start=False,
    )

    # Submit 72 heterogeneous requests (> max_batch_size=64 to test work-conserving slot reuse):
    # - 4 long-tail decode requests (req_0..3, max_tokens=64) admitted at B=64 and outliving all others
    # - 8 long-prompt requests (req_4..11, prompt len=32, chunked prefill = 4 chunks of 8)
    # - 60 short/medium requests (req_12..71, prompt len 4..12, max_tokens 6..18)
    n_total = 72
    specs: list[tuple[str, list[int], int]] = []
    for i in range(n_total):
        rid = f"req_{i}"
        if i < 4:
            p_len = 8
            m_tok = 64
        elif i < 12:
            p_len = 32
            m_tok = 10
        else:
            p_len = 4 + (i % 9)
            m_tok = 6 + (i % 13)
        prompt = [4 + ((i + k) % 20) for k in range(p_len)]
        specs.append((rid, prompt, m_tok))

    prov = KVProvenance(model_id="forespark-b64", quant_bits=3, tenant_salt="bench")
    handles: dict[str, tuple[object, list[int], int]] = {}
    for rid, prompt, m_tok in specs:
        h = sched.submit(
            prompt,
            max_tokens=m_tok,
            temperature=0.0,
            provenance=prov,
            session_id=rid,
            req_id=rid,
        )
        handles[rid] = (h, prompt, m_tok)

    # Track per-request widths as concurrency drains.
    tail_widths_high_b: list[int] = []
    tail_widths_low_b: list[int] = []
    tail_ids = {f"req_{i}" for i in range(4)}

    steps = 0
    while steps < 5000:
        active_now = list(sched._active)
        if not active_now and not sched._waiting:
            break
        sched.step()
        steps += 1
        active_after = list(sched._active)
        b_now = len(active_after)
        for s in active_after:
            if s.req_id in tail_ids and s.verify_width_history:
                w_last = s.verify_width_history[-1]
                if b_now >= 32:
                    tail_widths_high_b.append(w_last)
                elif 1 <= b_now <= 4:
                    tail_widths_low_b.append(w_last)

    assert steps < 5000

    # Verify exact greedy token identity vs independent B=1 autoregressive oracle for ALL 72 requests!
    for rid, (handle, prompt, m_tok) in handles.items():
        res = handle.collect()
        assert res["completion_tokens"] == m_tok
        assert res["finish_reason"] == "length"

        req_seed = int(rid.split("_")[-1])
        expected_ids: list[int] = []
        # First token comes from last prompt token at position len(prompt) - 1.
        nxt = _oracle_next_token(req_seed, len(prompt) - 1, prompt[-1], vocab_size=vocab_size)
        expected_ids.append(nxt)
        cur_pos = len(prompt)
        while len(expected_ids) < m_tok:
            nxt = _oracle_next_token(req_seed, cur_pos, nxt, vocab_size=vocab_size)
            expected_ids.append(nxt)
            cur_pos += 1
        assert res["text"] == tok.decode(expected_ids), f"greedy mismatch on {rid}"

    st = sched.stats()
    assert st["peak_batch_size"] == 64
    assert st["completed_requests"] == n_total
    assert st["active_requests"] == 0
    assert st["forespark"]["slot_reuses"] >= 8
    assert st["forespark"]["chunked_prefill_steps"] > 0
    assert st["forespark"]["mixed_prefill_decode_steps"] > 0
    assert st["isomoe"]["dual_steps"] > 0
    assert len(isomoe_calls) > 0 and all(a > 0 and b > 0 for a, b in isomoe_calls)

    # Tail requests must ramp speculative width as active slots drain from B>=32 down to B<=4!
    assert tail_widths_high_b and tail_widths_low_b
    assert max(tail_widths_low_b) > max(tail_widths_high_b)
    assert (sum(tail_widths_low_b) / len(tail_widths_low_b)) > (
        sum(tail_widths_high_b) / len(tail_widths_high_b)
    )


# 3. Dual Batched Telemetry + /metrics & /v1/stats HTTP Exposition


def test_dual_batch_telemetry_inequality_percentiles_and_http_endpoints() -> None:
    clock = [0.0]

    def _now() -> float:
        return clock[0]

    tel = BatchTelemetry(clock_fn=_now)

    # 3 staggered overlapping requests:
    # r0: sent t=0.0, tok1 t=0.05 (TTFT=50ms), tok2 t=0.07 (ITL=20ms), tok3 t=0.09 (ITL=20ms), done t=0.10 (30 tok/s)
    # r1: sent t=0.02, tok1 t=0.12 (TTFT=100ms), tok2 t=0.16 (ITL=40ms), done t=0.22 (10 tok/s)
    # r2: sent t=0.04, tok1 t=0.24 (TTFT=200ms), tok2 t=0.30 (ITL=60ms), done t=0.44 (5 tok/s)
    tel.on_request_submit("r0", prompt_tokens=16, now=0.00)
    tel.on_request_submit("r1", prompt_tokens=16, now=0.02)
    tel.on_request_submit("r2", prompt_tokens=16, now=0.04)

    tel.on_token_emitted("r0", now=0.05)
    tel.on_token_emitted("r0", now=0.07)
    tel.on_token_emitted("r0", now=0.09)
    tel.on_request_complete("r0", now=0.10)

    tel.on_token_emitted("r1", now=0.12)
    tel.on_token_emitted("r1", now=0.16)
    tel.on_request_complete("r1", now=0.22)

    tel.on_token_emitted("r2", now=0.24)
    tel.on_token_emitted("r2", now=0.30)
    tel.on_request_complete("r2", now=0.44)

    snap = tel.snapshot()
    expected_wall = 7.0 / 0.44
    expected_summed = (3.0 / 0.10) + (2.0 / 0.20) + (2.0 / 0.40)

    assert math.isclose(snap["wall_clock_total_tok_s"], expected_wall, rel_tol=1e-6)
    assert math.isclose(snap["summed_stream_tok_s"], expected_summed, rel_tol=1e-6)
    assert snap["wall_clock_total_tok_s"] <= snap["summed_stream_tok_s"]
    assert snap["wall_clock_total_tok_s"] < snap["summed_stream_tok_s"]

    # TTFT sorted: [50, 100, 200] -> p50 = 100, p99 = 198.0
    assert math.isclose(snap["ttft_ms_p50"], 100.0, abs_tol=1e-4)
    assert 195.0 <= snap["ttft_ms_p99"] <= 200.0
    # ITL sorted: [20, 20, 40, 60] -> p50 = 30, p99 = 59.4
    assert math.isclose(snap["itl_ms_p50"], 30.0, abs_tol=1e-4)
    assert 58.0 <= snap["itl_ms_p99"] <= 60.0

    # Verify HTTP /metrics and /v1/stats expose dual batched metrics on a live MateHTTPServer.
    model = _make_qwen3(seed=51, num_layers=1, hidden_size=64, intermediate_size=128, head_dim=16, vocab_size=64)
    tok = _TokenTokenizer(vocab_size=64)
    runner = FastDecodeRunner(model, tokenizer=tok, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    engine = MateEngine(
        model=model,
        tokenizer=tok,
        model_name="forespark-http-test",
        backend=runner,
        use_isoquant_kv=False,
        max_batch_size=16,
    )
    try:
        res = engine.generate("hello", max_tokens=4, temperature=0.0)
        assert res["completion_tokens"] == 4

        server = create_server(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/stats", timeout=5) as r1:
                assert r1.status == 200
                st_json = json.loads(r1.read().decode("utf-8"))
                assert "wall_clock_total_tok_s" in st_json
                assert "summed_stream_tok_s" in st_json
                assert st_json["wall_clock_total_tok_s"] <= st_json["summed_stream_tok_s"] + 1e-9
                assert "ttft_ms_p50" in st_json and "ttft_ms_p99" in st_json
                assert "itl_ms_p50" in st_json and "itl_ms_p99" in st_json
                assert "forespark" in st_json and "memory_watchdog" in st_json

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r2:
                assert r2.status == 200
                body = r2.read().decode("utf-8")
                assert "mate_wall_clock_total_tok_s" in body
                assert "mate_summed_stream_tok_s" in body
                assert "mate_ttft_ms_p50" in body
                assert "mate_ttft_ms_p99" in body
                assert "mate_itl_ms_p50" in body
                assert "mate_itl_ms_p99" in body
        finally:
            server.shutdown()
            server.server_close()
            t.join(timeout=5)
    finally:
        engine.close()


# 4. PDScope Phase Switcher & MemoryPressureWatchdog (32 GB 5090 / 22 GB L4)


def test_pdscope_phase_switcher_and_isomoe_microbatcher() -> None:
    pd = PDScopeController(prefill_dominance_ratio=2.0, isomoe_min_batch=16)

    d_pre = pd.select_phase(prefill_tokens=512, decode_tokens=64, decode_slots=16, is_offloaded=True)
    assert d_pre.phase == "prefill_chunked"
    assert d_pre.layer_major_stream is True
    assert d_pre.use_isomoe_microbatch is False

    d_dec_small = pd.select_phase(prefill_tokens=0, decode_tokens=32, decode_slots=8, is_offloaded=True)
    assert d_dec_small.phase == "decode_batched"
    assert d_dec_small.layer_major_stream is False
    assert d_dec_small.use_isomoe_microbatch is False

    d_dec_b16 = pd.select_phase(prefill_tokens=32, decode_tokens=128, decode_slots=32, is_offloaded=False)
    assert d_dec_b16.phase == "decode_batched"
    assert d_dec_b16.use_isomoe_microbatch is True

    mb = IsoMoEMicroBatcher(min_batch_size=16)
    out = mb.execute(
        20,
        lambda idxs: [f"item_{i}" for i in idxs],
        weights=[1 + (i % 4) for i in range(20)],
        enable_dual=True,
    )
    assert out == [f"item_{i}" for i in range(20)]
    assert mb.stats()["dual_steps"] == 1


@pytest.mark.parametrize(
    "label,total_gb,base_gb",
    [
        ("rtx_5090_32gb", 32.0, 14.0),
        ("ada_l4_22gb", 22.0, 13.8),
    ],
)
def test_memory_pressure_watchdog_b64_8k_zero_oom_and_tier_roundtrip(
    label: str, total_gb: float, base_gb: float
) -> None:
    gib = 1024**3
    total_bytes = int(total_gb * gib)
    base_bytes = int(base_gb * gib)
    # 64 slots * 8K ctx * R4KV footprint (~220 MiB/slot -> ~14.08 GiB total KV if all in VRAM).
    slot_kv_bytes = int(220 * (1024**2))

    tier_events: list[tuple[int, str, str]] = []
    wd = MemoryPressureWatchdog(
        total_vram_bytes=total_bytes,
        base_vram_bytes=base_bytes,
        high_watermark=0.85,
        critical_watermark=0.92,
        low_watermark=0.72,
        on_tier_change=lambda sid, old, new: tier_events.append((sid, old, new)),
    )

    # Gradually admit 64 slots; watchdog must keep effective VRAM strictly < total_bytes (zero OOM!).
    for sid in range(64):
        wd.register_slot(
            sid,
            vram_bytes=slot_kv_bytes,
            kv_tier="vram",
            step_index=sid,
            is_idle=(sid % 4 == 0),
        )
        rep = wd.poll_and_adapt(step_index=sid)
        assert rep["used_bytes"] < total_bytes, f"{label}: simulated OOM at slot {sid}"

    st_peak = wd.stats()
    assert st_peak["migrations_to_pinned_ram"] > 0
    assert st_peak["pinned_ram_slots"] > 0
    assert st_peak["current_used_bytes"] < total_bytes

    # Idle slots should have been demoted before hotter active slots.
    idle_demoted = sum(1 for sid in range(0, 64, 4) if wd.slot_tier(sid) == "pinned_ram")
    assert idle_demoted > 0

    # Drain half the slots so VRAM drops below low_watermark -> watchdog promotes pinned_ram slots back to vram!
    for sid in range(32, 64):
        wd.unregister_slot(sid)
    rep_low = wd.poll_and_adapt(step_index=100)
    assert rep_low["used_bytes"] < total_bytes
    st_after = wd.stats()
    assert st_after["migrations_to_vram"] > 0
    assert st_after["draft_width_cap"] is None


def test_watchdog_migrates_real_sparse_r4kv_cache_vram_pinned_ram_roundtrip() -> None:
    torch.manual_seed(77)
    cache = SparseR4KVCache(
        num_layers=1,
        n_kv_heads=2,
        head_dim=32,
        max_seq_len=32,
        rate="r4v4",
        page_size=4,
        top_k_blocks=4,
        n_sink_blocks=1,
        n_local_blocks=2,
        max_batch_size=1,
        kv_tier="vram",
        device="cpu",
        dtype=torch.float32,
    )
    k = torch.randn(1, 2, 12, 32, dtype=torch.float32)
    v = torch.randn(1, 2, 12, 32, dtype=torch.float32)
    q = torch.randn(1, 2, 1, 32, dtype=torch.float32)
    q_idx = torch.randn(1, 1, 1, cache.d_idx, dtype=torch.float32)
    cache.write_range(0, k, v, start_pos=0, seq_id=0)
    out_vram = cache.attend_sparse(0, q, q_idx=q_idx, seq_id=0)
    assert cache.kv_tier == "vram"

    assert migrate_kv_cache_tier(cache, "pinned_ram") is True
    assert cache.kv_tier == "pinned_ram"
    out_ram = cache.attend_sparse(0, q, q_idx=q_idx, seq_id=0)
    assert torch.allclose(out_vram, out_ram, atol=1e-5)

    assert migrate_kv_cache_tier(cache, "vram") is True
    assert cache.kv_tier == "vram"
    out_back = cache.attend_sparse(0, q, q_idx=q_idx, seq_id=0)
    assert torch.allclose(out_vram, out_back, atol=1e-5)


# 5. Structured Output FSM Hook + CPU Suffix Proposal


def test_structured_output_fsm_mask_and_speculative_rollback_safety() -> None:
    vocab_size = 64
    allowed = [5, 11, 19, 42]
    bs = pack_allowed_tokens_bitset(allowed, vocab_size)
    logits = torch.randn(vocab_size, dtype=torch.float32)
    logits[3] = 100.0
    logits[19] = 2.5

    masked = apply_fsm_logits_mask(logits, bs)
    assert int(torch.argmax(masked).item()) == 19
    for tid in range(vocab_size):
        if tid in allowed:
            assert torch.isfinite(masked[tid])
        else:
            assert masked[tid].item() == float("-inf")

    # Stateful FSM constraining a 3-step JSON-like token sequence inside ForeSparkBatchScheduler.
    # State 0 allows {10}, transitions 10 -> 1; state 1 allows {20}, transitions 20 -> 2; state 2 allows {30}.
    fsm = BitsetFSM(
        vocab_size=vocab_size,
        allowed_by_state={0: [10], 1: [20], 2: [30]},
        transitions={0: {10: 1}, 1: {20: 2}},
        initial_state=0,
    )

    def _biased_step(slots, token_batches, pos_batches):
        outs = []
        for toks in token_batches:
            lg = torch.zeros((len(toks), vocab_size), dtype=torch.float32)
            lg[:, 7] = 50.0  # Unconstrained argmax is 7 (disallowed by FSM!)
            outs.append(lg)
        return outs

    # Propose a wrong draft [7, 7] so speculative verify rejects and must keep FSM state consistent!
    sched = ForeSparkBatchScheduler(
        tokenizer=_TokenTokenizer(vocab_size=vocab_size),
        ragged_step_fn=_biased_step,
        draft_fn=lambda slot, k: ([7] * k, [0.95] * k),
        max_batch_size=4,
        enable_speculation=True,
        auto_start=False,
    )
    h = sched.submit([1, 2, 3], max_tokens=3, temperature=0.0, fsm=fsm)
    sched.run_until_idle()
    res = h.collect()
    assert res["text"] == "10,20,30"

    # Also check suffix proposal helper matches exact longest suffix continuation.
    assert propose_suffix_draft([1, 2, 3, 4, 1, 2, 3], max_draft=4) == [4, 1, 2, 3]


# 6. FastDecodeRunner Screened LM-Head Greedy Identity + decode_batch_ragged Parity


def test_fast_decode_screened_head_greedy_identity_and_auto_threshold() -> None:
    model = _quantize_with_trellis_head(
        _make_qwen3(seed=61, num_layers=2, hidden_size=128, intermediate_size=256, head_dim=32, vocab_size=128),
        bits=3,
    )
    assert isinstance(model.lm_head, TrellisLinear)

    # Default "auto" stays inactive for V=128 < 131072, activates when min_vocab <= 128.
    r_auto_off = FastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, use_screened_head="auto")
    assert r_auto_off.screened_head_active is False

    r_auto_on = FastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head="auto",
        screened_head_min_vocab=128,
    )
    assert r_auto_on.screened_head_active is True

    r_screened = FastDecodeRunner(
        model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False, use_screened_head=True
    )
    assert r_screened.screened_head_active is True
    assert r_screened.memory_stats()["screened_head_active"] is True

    prompt = torch.tensor([[5, 19, 31, 47, 63, 12]], dtype=torch.long)
    p_len = int(prompt.shape[1])

    # Prefill both runners identically, then compare screened_head_argmax_i8 against exact DP4A full-vocab argmax.
    lg0 = r_auto_off.prefill(prompt)
    r_screened.prefill(prompt)
    cur_tok = int(torch.argmax(lg0[0]).item())

    for step_idx in range(6):
        pos = p_len + step_idx
        tok_screened = int(r_screened.decode_step_m1_greedy(cur_tok, pos=pos).item())

        # Compute exact DP4A full-vocab reference on the exact same hidden state produced by r_auto_off.
        lm_lin = r_auto_off._lm_head
        assert isinstance(lm_lin, TrellisLinear)
        r_auto_off._static_token_id.fill_(cur_tok)
        r_auto_off._static_pos.fill_(pos)
        r_auto_off._static_seq_len.fill_(pos + 1)
        hidden_ref = r_auto_off._forward_range(
            torch.tensor([[cur_tok]], dtype=torch.long), start_pos=pos, last_only=True, skip_lm_head=True
        )
        normed = r_auto_off._norm(hidden_ref)[:, 0, :].to(torch.float32)
        from mate._hadamard import _fwht_torch_subspace
        from mate._trellis_dispatch import quantize_rotated_group_i8

        x_rot = _fwht_torch_subspace(normed.contiguous(), lm_lin.signs_in, lm_lin.subspace_dim, inverse=False)
        x_i8, x_sc = quantize_rotated_group_i8(x_rot, subspace_dim=lm_lin.subspace_dim)
        all_rows = torch.arange(lm_lin.out_features, dtype=torch.int64)
        exact_scores = _ops_gemv._exact_dp4a_scores_for_rows_ref(
            x_i8[0],
            x_sc[0],
            lm_lin.packed,
            lm_lin.tile_scales,
            lm_lin.lut_f32,
            all_rows,
            lm_lin.padded_in,
            lm_lin.bits,
            lm_lin.trellis_depth,
            lm_lin.a0,
            lm_lin.a1,
            lm_lin.subspace_dim,
        )
        tok_dp4a_ref = int(torch.argmax(exact_scores).item())
        assert tok_screened == tok_dp4a_ref, f"step {step_idx}: screened={tok_screened} != dp4a_ref={tok_dp4a_ref}"
        cur_tok = tok_screened


@pytest.mark.parametrize("kv_mode", ["fp16", "r4kv"])
@pytest.mark.parametrize("quantized", [False, True])
def test_fast_decode_batch_ragged_exact_parity_vs_sequential_b1(
    kv_mode: str, quantized: bool
) -> None:
    model = _make_qwen3(
        seed=73,
        num_layers=2,
        hidden_size=128,
        intermediate_size=256,
        num_heads=4,
        num_kv_heads=2,
        head_dim=32,
        vocab_size=64,
    )
    if quantized:
        model = _quantize_with_trellis_head(model, bits=3)

    prompts = [
        [3, 11, 27, 41, 9],
        [7, 14, 21, 28, 35, 42, 49, 56],
        [2, 18, 34, 50],
        [5, 10, 15, 20, 25, 30],
    ]
    n_gen = 6

    # 1) Sequential B=1 reference (each prompt evaluated independently in slot 0).
    seq_runner = FastDecodeRunner(
        model, max_seq_len=64, kv_mode=kv_mode, use_cuda_graph=False
    )
    ref_tokens: list[list[int]] = []
    ref_logits: list[list[torch.Tensor]] = []
    for p in prompts:
        seq_runner.reset_slots()
        lg_pre = seq_runner.decode_batch_ragged([0], [p], [list(range(len(p)))])[0]
        toks_out = [int(torch.argmax(lg_pre[-1]).item())]
        lgs_out = [lg_pre[-1].detach().clone()]
        pos = len(p)
        for _ in range(n_gen - 1):
            lg_d = seq_runner.decode_batch_ragged([0], [[toks_out[-1]]], [[pos]])[0]
            toks_out.append(int(torch.argmax(lg_d[-1]).item()))
            lgs_out.append(lg_d[-1].detach().clone())
            pos += 1
        ref_tokens.append(toks_out)
        ref_logits.append(lgs_out)

    # 2) Concurrent ragged multi-slot execution mixing chunked prefill + M=1 decode + multi-token verify + crop!
    batch_runner = FastDecodeRunner(
        model, max_seq_len=64, kv_mode=kv_mode, use_cuda_graph=False
    )

    # Step A: prefill slots 0 & 2 completely, and only first chunk (4 tokens) of slots 1 & 3!
    out_a = batch_runner.decode_batch_ragged(
        [0, 1, 2, 3],
        [prompts[0], prompts[1][:4], prompts[2], prompts[3][:4]],
        [
            list(range(len(prompts[0]))),
            list(range(4)),
            list(range(len(prompts[2]))),
            list(range(4)),
        ],
    )
    got_tokens: list[list[int]] = [[], [], [], []]
    got_logits: list[list[torch.Tensor]] = [[], [], [], []]

    got_tokens[0].append(int(torch.argmax(out_a[0][-1]).item()))
    got_logits[0].append(out_a[0][-1].detach().clone())
    got_tokens[2].append(int(torch.argmax(out_a[2][-1]).item()))
    got_logits[2].append(out_a[2][-1].detach().clone())

    # Step B: mixed ragged step!
    # - slot 0: speculative verify of 2 tokens (anchor + 1 bogus draft, then crop back!)
    # - slot 1: remaining prefill chunk [4:8]
    # - slot 2: M=1 decode
    # - slot 3: remaining prefill chunk [4:6]
    bogus_draft = (got_tokens[0][0] + 1) % 64
    out_b = batch_runner.decode_batch_ragged(
        [0, 1, 2, 3],
        [[got_tokens[0][-1], bogus_draft], prompts[1][4:], [got_tokens[2][-1]], prompts[3][4:]],
        [
            [len(prompts[0]), len(prompts[0]) + 1],
            list(range(4, len(prompts[1]))),
            [len(prompts[2])],
            list(range(4, len(prompts[3]))),
        ],
    )
    # Slot 0 verified position 0 (anchor), crop away bogus draft at len(prompts[0]) + 1!
    got_tokens[0].append(int(torch.argmax(out_b[0][0]).item()))
    got_logits[0].append(out_b[0][0].detach().clone())
    batch_runner.crop_slot(0, len(prompts[0]) + 1)

    got_tokens[1].append(int(torch.argmax(out_b[1][-1]).item()))
    got_logits[1].append(out_b[1][-1].detach().clone())
    got_tokens[2].append(int(torch.argmax(out_b[2][-1]).item()))
    got_logits[2].append(out_b[2][-1].detach().clone())
    got_tokens[3].append(int(torch.argmax(out_b[3][-1]).item()))
    got_logits[3].append(out_b[3][-1].detach().clone())

    # Finish remaining decode tokens for all 4 slots concurrently.
    positions = [len(prompts[0]) + 1, len(prompts[1]), len(prompts[2]) + 1, len(prompts[3])]
    while any(len(g) < n_gen for g in got_tokens):
        active_i = [i for i in range(4) if len(got_tokens[i]) < n_gen]
        outs = batch_runner.decode_batch_ragged(
            active_i,
            [[got_tokens[i][-1]] for i in active_i],
            [[positions[i]] for i in active_i],
        )
        for j, i in enumerate(active_i):
            got_tokens[i].append(int(torch.argmax(outs[j][-1]).item()))
            got_logits[i].append(outs[j][-1].detach().clone())
            positions[i] += 1

    # Exact token & logit parity across all 4 heterogeneous requests!
    for i in range(4):
        assert got_tokens[i] == ref_tokens[i], f"kv_mode={kv_mode} q={quantized} slot {i} token mismatch"
        max_diff = max(
            float((a - b).abs().max().item()) for a, b in zip(got_logits[i], ref_logits[i])
        )
        assert max_diff < 1e-4, f"kv_mode={kv_mode} q={quantized} slot {i} max_diff={max_diff:.3e}"

    # Verify ForeSparkBatchScheduler wired directly to FastDecodeRunner produces identical greedy tokens!
    sched = ForeSparkBatchScheduler(
        tokenizer=_TokenTokenizer(vocab_size=64),
        backend=batch_runner,
        max_batch_size=8,
        prefill_chunk_size=3,
        enable_speculation=True,
        auto_start=False,
    )
    batch_runner.reset_slots()
    hs = [sched.submit(p, max_tokens=n_gen, temperature=0.0, req_id=f"fd_{i}") for i, p in enumerate(prompts)]
    sched.run_until_idle()
    for i, h in enumerate(hs):
        res = h.collect()
        assert res["text"] == _TokenTokenizer(vocab_size=64).decode(ref_tokens[i])


def test_cuda_ext_is_available_with_prebuilt_so_without_nvcc(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mate.cuda_ext import _build

    fake_so = tmp_path / "mate_cuda_ext_native.so"
    fake_so.write_bytes(b"prebuilt-stub")

    monkeypatch.delenv("MATE_DISABLE_CUDA_EXT", raising=False)
    monkeypatch.delenv("MATE_CUDA_FORCE_REBUILD", raising=False)
    monkeypatch.setenv("MATE_CUDA_EXT_PREBUILT", str(fake_so))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_build, "_find_nvcc", lambda: None)
    monkeypatch.setattr(_build, "_EXT_MOD", None)
    monkeypatch.setattr(_build, "_EXT_BUILD_FAILED", False)
    monkeypatch.setattr(_build, "_IS_AVAILABLE_CACHE", None)

    assert _build.is_available() is True

    monkeypatch.setenv("MATE_CUDA_EXT_PREBUILT", str(tmp_path / "missing.so"))
    monkeypatch.setattr(_build, "_IS_AVAILABLE_CACHE", None)
    monkeypatch.setattr(_build, "_bundled_prebuilt_candidates", lambda: ())
    assert _build.is_available() is False


def test_sse_handlers_emit_content_and_finish_when_chunk_carries_both() -> None:
    from mate.server import StreamChunk

    combined = StreamChunk(
        text="speculative reply",
        finish_reason="stop",
        prompt_tokens=5,
        completion_tokens=2,
        tok_per_sec=42.0,
        kv_compression_ratio=3.5,
    )

    class _StubEngine:
        model_name = "stub-spec-model"

        def stream_generate(self, prompt: str, **kwargs):
            del prompt, kwargs
            yield combined

        def stream_chat(self, messages, **kwargs):
            del messages, kwargs
            yield combined

        def close(self) -> None:
            pass

    def _parse_sse(raw: str) -> list[object]:
        events: list[object] = []
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[len("data: ") :].strip()
            if payload == "[DONE]":
                events.append("[DONE]")
            else:
                events.append(json.loads(payload))
        return events

    server = create_server(_StubEngine(), host="127.0.0.1", port=0)  # type: ignore[arg-type]
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        chat_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "stub-spec-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(chat_req, timeout=5) as resp:
            assert resp.status == 200
            chat_events = _parse_sse(resp.read().decode("utf-8"))

        assert len(chat_events) == 3
        assert chat_events[0]["choices"][0]["delta"] == {
            "content": "speculative reply",
            "role": "assistant",
        }
        assert chat_events[0]["choices"][0]["finish_reason"] is None
        assert chat_events[1]["choices"][0]["delta"] == {}
        assert chat_events[1]["choices"][0]["finish_reason"] == "stop"
        assert chat_events[1]["usage"]["completion_tokens"] == 2
        assert chat_events[2] == "[DONE]"

        cmpl_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps(
                {
                    "model": "stub-spec-model",
                    "prompt": "hi",
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(cmpl_req, timeout=5) as resp2:
            assert resp2.status == 200
            cmpl_events = _parse_sse(resp2.read().decode("utf-8"))

        assert len(cmpl_events) == 3
        assert cmpl_events[0]["choices"][0]["text"] == "speculative reply"
        assert cmpl_events[0]["choices"][0]["finish_reason"] is None
        assert cmpl_events[1]["choices"][0]["text"] == ""
        assert cmpl_events[1]["choices"][0]["finish_reason"] == "stop"
        assert cmpl_events[2] == "[DONE]"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_stream_generate_cancels_request_on_early_close() -> None:
    from mate.server import ScheduledRequest, StreamChunk

    class _TrackingRequest(ScheduledRequest):
        def __init__(self, req_id: str) -> None:
            super().__init__(req_id)
            self.cancel_calls = 0

        def cancel(self) -> None:
            self.cancel_calls += 1
            super().cancel()

    submitted: list[_TrackingRequest] = []

    class _FakeScheduler:
        def submit(self, prompt_ids, **kwargs):
            del prompt_ids, kwargs
            req = _TrackingRequest(f"track_{len(submitted)}")
            req._put(StreamChunk(text="a"))
            req._put(StreamChunk(text="b"))
            req._put(
                StreamChunk(
                    text="",
                    finish_reason="stop",
                    prompt_tokens=2,
                    completion_tokens=2,
                )
            )
            req._finish()
            submitted.append(req)
            return req

        def stop(self) -> None:
            pass

    model = _make_qwen3(seed=91, num_layers=1, hidden_size=64, intermediate_size=128, head_dim=16, vocab_size=64)
    tok = _TokenTokenizer(vocab_size=64)
    engine = MateEngine(
        model=model,
        tokenizer=tok,
        model_name="cancel-test",
        use_isoquant_kv=False,
        enable_continuous_batching=True,
    )
    engine.scheduler.stop()
    engine.scheduler = _FakeScheduler()  # type: ignore[assignment]

    gen = engine.stream_generate("hi", max_tokens=8)
    first = next(gen)
    assert first.text == "a"
    gen.close()

    assert len(submitted) == 1
    assert submitted[0].is_cancelled is True
    assert submitted[0].cancel_calls == 1

    # Full consumption completes cleanly without invoking cancel().
    chunks = list(engine.stream_generate("hi", max_tokens=8))
    assert [c.text for c in chunks] == ["a", "b", ""]
    assert len(submitted) == 2
    assert submitted[1].is_cancelled is False
    assert submitted[1].cancel_calls == 0


def test_cli_parser_fast_path_flags_and_auto_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from mate.cli import build_parser
    from mate.server import create_step_backend

    parser = build_parser()

    srv_args = parser.parse_args(
        [
            "serve",
            "Qwen/Qwen3-4B",
            "--backend",
            "auto",
            "--kv-backend",
            "r4kv",
            "--speculative",
            "auto",
            "--draft-model",
            "z-lab/Qwen3-4B-DFlash-b16",
            "--draft-bits",
            "4",
        ]
    )
    assert srv_args.backend == "auto"
    assert srv_args.kv_backend == "r4kv"
    assert srv_args.speculative == "auto"
    assert srv_args.draft_model == "z-lab/Qwen3-4B-DFlash-b16"
    assert srv_args.draft_bits == 4

    chat_args = parser.parse_args(
        [
            "chat",
            "Qwen/Qwen3-4B",
            "--backend",
            "fast",
            "--kv-backend",
            "kvarn",
            "--speculative",
            "router",
            "--draft-model",
            "Qwen/Qwen3-0.6B",
            "--draft-bits",
            "3",
        ]
    )
    assert chat_args.backend == "fast"
    assert chat_args.kv_backend == "kvarn"
    assert chat_args.speculative == "router"
    assert chat_args.draft_model == "Qwen/Qwen3-0.6B"
    assert chat_args.draft_bits == 3

    default_srv = parser.parse_args(["serve", "Qwen/Qwen3-4B"])
    assert default_srv.backend == "auto"
    assert default_srv.kv_backend == "auto"
    assert default_srv.speculative == "auto"

    model = _make_qwen3(seed=97, num_layers=1, hidden_size=64, intermediate_size=128, head_dim=16, vocab_size=64)
    assert create_step_backend(model, backend="eager") is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    resolved = create_step_backend(
        model,
        backend="auto",
        max_seq_len=64,
        kv_backend="r4kv",
    )
    assert isinstance(resolved, FastDecodeRunner)

