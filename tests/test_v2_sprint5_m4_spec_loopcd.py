"""Sprint 5 M4 tests: R4-TensorSpec + Vegas + Ostinato-Spec + U36 P-EAGLE/MFD + Opt-In LoopCD."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mate.cuda_ext._ops_kv import (
    _r4_fwht_ref,
    _r4kv_multiq_tree_verify_ref,
    _r4kv_tensorspec_verify_ref,
    r4kv_tensorspec_verify,
)
from mate.cuda_ext._ops_spec import (
    OSTINATO_PLAN_SIZE,
    OSTINATO_SLOT_ADAPTIVE_HORIZON,
    OSTINATO_SLOT_COLD_BUDGET,
    OSTINATO_SLOT_PREDICTED_COLD,
    OSTINATO_SLOT_STAGING_EPOCH,
    POLYGRAPH_PLAN_SIZE,
    POLYGRAPH_SLOT_ACTIVE_TILES,
    POLYGRAPH_SLOT_ACTIVE_TOKENS,
    ostinato_budget_horizon,
    polygraph_update_plan,
)
from mate.fast_decode import FastDecodeRunner
from mate.inkling2_exact import (
    Inkling2ExactAttention,
    Inkling2ExactConfig,
    Inkling2ExactDecoderLayer,
    Inkling2ExactDynamicShortConv,
    Inkling2ExactMessageGate,
    Inkling2ExactModel,
    Inkling2ExactRunner,
    Inkling2ExactStaticShortConv,
    Inkling2FusedRunner,
    apply_loopcd_hidden,
    apply_loopcd_logits,
    merge_inkling_message_queries,
)
from mate.speculative import (
    PEagleMFDConfig,
    PEagleMFDDrafter,
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    VegasCollect2QueryConfig,
    VegasSelfSpecDrafter,
    lossless_verify_chain,
    select_mfd_draft_span,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
R4KV_CU = REPO_ROOT / "mate" / "csrc" / "mate_r4kv.cu"
SPEC_GPU_CU = REPO_ROOT / "mate" / "csrc" / "mate_spec_gpu.cu"
OPS_KV_PY = REPO_ROOT / "mate" / "cuda_ext" / "_ops_kv.py"
OPS_SPEC_PY = REPO_ROOT / "mate" / "cuda_ext" / "_ops_spec.py"
SPECULATIVE_PY = REPO_ROOT / "mate" / "speculative.py"
FAST_DECODE_PY = REPO_ROOT / "mate" / "fast_decode.py"
INKLING2_PY = REPO_ROOT / "mate" / "inkling2_exact.py"


def _strip_cpp_comments_and_strings(src: str) -> str:
    pattern = re.compile(
        r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL,
    )
    return pattern.sub("", src)


def _check_balanced_delimiters(path: Path) -> None:
    cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in cleaned:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            assert stack and stack[-1] == pairs[ch], f"Unbalanced {ch!r} in {path.name}"
            stack.pop()
    assert not stack, f"Unclosed delimiters {stack[-5:]} in {path.name}"


def _pack_r4_tokens(x_unrot: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [B, H_kv, T, D] unrotated float tensor into R4KV (packed uint8, fp16 scales)."""
    b_sz, h_kv, t_len, dim = x_unrot.shape
    x_rot = _r4_fwht_ref(x_unrot.float(), dim)
    n_groups = dim // 32
    xg = x_rot.reshape(b_sz, h_kv, t_len, n_groups, 32)
    if bits == 4:
        max_abs = xg.abs().amax(dim=-1).clamp_min(1e-6)
        scales = (max_abs / 7.0).to(torch.float16)
        q = torch.round(xg / scales.float().unsqueeze(-1)).clamp(-7, 7).to(torch.int32) + 8
        lo = q[..., 0::2] & 0x0F
        hi = (q[..., 1::2] & 0x0F) << 4
        packed = (lo | hi).to(torch.uint8).reshape(b_sz, h_kv, t_len, dim // 2)
    elif bits == 2:
        max_abs = xg.abs().amax(dim=-1).clamp_min(1e-6)
        scales = (max_abs / 1.5).to(torch.float16)
        q = torch.round(xg / scales.float().unsqueeze(-1) + 1.5).clamp(0, 3).to(torch.int32)
        b0 = q[..., 0::4] & 0x03
        b1 = (q[..., 1::4] & 0x03) << 2
        b2 = (q[..., 2::4] & 0x03) << 4
        b3 = (q[..., 3::4] & 0x03) << 6
        packed = (b0 | b1 | b2 | b3).to(torch.uint8).reshape(b_sz, h_kv, t_len, dim // 4)
    else:
        raise ValueError(f"Unsupported bits={bits}")
    return packed.contiguous(), scales.contiguous()


# ---------------------------------------------------------------------------
# 1. R4-TensorSpec Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_bits,v_bits", [(4, 4), (4, 2), (2, 2)])
@pytest.mark.parametrize("is_paged", [False, True])
def test_r4kv_tensorspec_verify_cpu_parity(k_bits: int, v_bits: int, is_paged: bool) -> None:
    """R4-TensorSpec CPU reference matches multiq_tree_verify across contiguous/paged and 2b/4b."""
    torch.manual_seed(2026)
    b_sz, n_kv, gqa, m_tok, dim = 2, 2, 4, 4, 64
    n_q = n_kv * gqa
    pref_len = 40
    total_len = pref_len + m_tok
    attn_scale = dim**-0.5

    q_unrot = torch.randn(b_sz, n_q, m_tok, dim, dtype=torch.float32) * 0.5
    q_rot = _r4_fwht_ref(q_unrot, dim)
    k_raw = torch.randn(b_sz, n_kv, total_len, dim, dtype=torch.float32) * 0.5
    v_raw = torch.randn(b_sz, n_kv, total_len, dim, dtype=torch.float32) * 0.5
    kp, ks = _pack_r4_tokens(k_raw, k_bits)
    vp, vs = _pack_r4_tokens(v_raw, v_bits)

    # Branching SpecTree ancestor bitmasks: root(0) -> 1 -> 2, and root(0) -> 3.
    tree_mask = torch.tensor([0b0001, 0b0011, 0b0111, 0b1001], dtype=torch.int32)
    pref_t = torch.tensor([pref_len, pref_len - 5], dtype=torch.int64)

    if is_paged:
        page_size = 16
        n_pages_per_seq = (total_len + page_size - 1) // page_size
        num_blocks = b_sz * n_pages_per_seq
        kp_pool = torch.zeros((num_blocks, n_kv, page_size, kp.shape[-1]), dtype=torch.uint8)
        ks_pool = torch.zeros((num_blocks, n_kv, page_size, ks.shape[-1]), dtype=torch.float16)
        vp_pool = torch.zeros((num_blocks, n_kv, page_size, vp.shape[-1]), dtype=torch.uint8)
        vs_pool = torch.zeros((num_blocks, n_kv, page_size, vs.shape[-1]), dtype=torch.float16)
        bt = torch.zeros((b_sz, n_pages_per_seq), dtype=torch.int32)
        for b in range(b_sz):
            for lb in range(n_pages_per_seq):
                pb = (b * n_pages_per_seq + (n_pages_per_seq - 1 - lb))
                bt[b, lb] = pb
                t0 = lb * page_size
                t1 = min(total_len, t0 + page_size)
                kp_pool[pb, :, : t1 - t0, :] = kp[b, :, t0:t1, :]
                ks_pool[pb, :, : t1 - t0, :] = ks[b, :, t0:t1, :]
                vp_pool[pb, :, : t1 - t0, :] = vp[b, :, t0:t1, :]
                vs_pool[pb, :, : t1 - t0, :] = vs[b, :, t0:t1, :]
        k_in, k_sc, v_in, v_sc = kp_pool, ks_pool, vp_pool, vs_pool
    else:
        page_size = 16
        bt = None
        k_in, k_sc, v_in, v_sc = kp, ks, vp, vs

    ref = _r4kv_multiq_tree_verify_ref(
        q_rot, k_in, k_sc, v_in, v_sc, pref_t,
        k_bits, v_bits, attn_scale, q_is_rotated=True,
        tree_mask=tree_mask, block_table=bt, page_size=page_size,
    )
    out = r4kv_tensorspec_verify(
        q_rot, k_in, k_sc, v_in, v_sc, pref_t,
        k_bits, v_bits, attn_scale, q_is_rotated=True,
        tree_mask=tree_mask, block_table=bt, page_size=page_size,
    )
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_r4kv_tensorspec_block_blasst_skip_peaked() -> None:
    """Warp-uniform Block-BLASST skips entire 16-token V tiles on peaked attention with <1e-4 error."""
    torch.manual_seed(77)
    b_sz, n_kv, gqa, m_tok, dim = 1, 1, 2, 4, 64
    n_q = n_kv * gqa
    pref_len = 128
    attn_scale = 1.0

    # Anchor queries and first 16 prefix tokens along e_0 with strong positive score;
    # later 16-token tiles point along -e_0 so tile_max - row_m << R4_VSKIP_LOG2 (-16.591).
    q_unrot = torch.zeros((b_sz, n_q, m_tok, dim), dtype=torch.float32)
    q_unrot[..., 0] = 5.0
    q_rot = _r4_fwht_ref(q_unrot, dim)

    k_raw = torch.zeros((b_sz, n_kv, pref_len + m_tok, dim), dtype=torch.float32)
    k_raw[:, :, :16, 0] = 5.0
    k_raw[:, :, 16:pref_len, 0] = -4.0
    k_raw[:, :, pref_len:, 0] = 0.0
    v_raw = torch.randn((b_sz, n_kv, pref_len + m_tok, dim), dtype=torch.float32)

    kp, ks = _pack_r4_tokens(k_raw, 4)
    vp, vs = _pack_r4_tokens(v_raw, 4)
    pref_t = torch.tensor([pref_len], dtype=torch.int64)

    out_skip, stats = _r4kv_tensorspec_verify_ref(
        q_rot, kp, ks, vp, vs, pref_t, 4, 4, attn_scale,
        q_is_rotated=True, enable_block_blasst=True, return_stats=True,
    )
    out_noskip = _r4kv_tensorspec_verify_ref(
        q_rot, kp, ks, vp, vs, pref_t, 4, 4, attn_scale,
        q_is_rotated=True, enable_block_blasst=False, return_stats=False,
    )
    assert stats["total_tiles"] == pref_len // 16
    assert stats["skipped_tiles"] >= 6, f"Expected >=6 skipped 16-token tiles, got {stats}"
    torch.testing.assert_close(out_skip, out_noskip, atol=1e-4, rtol=1e-4)


def test_r4kv_tensorspec_cuda_source_invariants() -> None:
    """Verify m16n8k16 MMA, __ballot_sync Block-BLASST, Sprint 2 exp2 reuse, and sm_120a invariants."""
    src = R4KV_CU.read_text(encoding="utf-8")
    cleaned = _strip_cpp_comments_and_strings(src)
    _check_balanced_delimiters(R4KV_CU)

    assert "r4kv_tensorspec_verify_kernel" in src
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in src
    assert "__CUDA_ARCH__ >= 800" in src
    assert "__ballot_sync(0xFFFFFFFFu, lane_active)" in src
    assert "mate_cuda_r4kv_tensorspec_verify" in src

    # Extract kernel body and verify reuse of R4_VSKIP_LOG2 and r4_fast_exp2f.
    km = re.search(r"r4kv_tensorspec_verify_kernel\s*\((.*?)\n\}\n", src, re.DOTALL)
    assert km is not None
    kbody = km.group(1)
    assert "R4_VSKIP_LOG2" in kbody
    assert "r4_fast_exp2f(" in kbody
    assert "r4_mma_m16n8k16_f32_f16(" in kbody

    # STRICT sm_120a invariants: no tcgen05, wgmma, TMEM, or TMA multicast in mate_r4kv.cu.
    for forbidden in ("tcgen05", "wgmma", "TMEM", "tma.multicast", "multicast"):
        assert forbidden not in cleaned, f"Forbidden sm_120a construct {forbidden!r} in mate_r4kv.cu"

    # Zero raw expf/exp2f calls in mate_r4kv.cu (preserves Sprint 2 U10 invariant).
    raw_exp = re.findall(r"\b(?:exp2f|expf)\s*\(", cleaned)
    assert raw_exp == [], f"Found raw exp calls in mate_r4kv.cu: {raw_exp}"


def test_r4kv_tensorspec_dispatch_sets_dynamic_smem_attribute() -> None:
    """Verify dispatch_r4_tensorspec_verify configures >48 KiB dynamic SMEM for dim == 512."""
    src = R4KV_CU.read_text(encoding="utf-8")
    dm = re.search(
        r"dispatch_r4_tensorspec_verify\s*\((.*?)\n\}\n",
        src,
        re.DOTALL,
    )
    assert dm is not None, "dispatch_r4_tensorspec_verify not found in mate_r4kv.cu"
    dbody = dm.group(1)
    assert "smem_bytes > 48 * 1024" in dbody
    assert "cudaFuncSetAttribute(" in dbody
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in dbody
    assert "C10_CUDA_CHECK(" in dbody


# ---------------------------------------------------------------------------
# 2. Vegas Collect-2-Query & U36 P-EAGLE/MFD Tests
# ---------------------------------------------------------------------------


def test_vegas_collect_2query_lossless_and_tier25_router() -> None:
    """Vegas Collect-2-Query refreshes every 2 queries, plugs into Tier 2.5, and verifies losslessly."""
    vocab = 32
    observed_pages: list[tuple[int, ...]] = []

    def sparse_step(tok_id: int, active_pages: tuple[int, ...], step_idx: int) -> torch.Tensor:
        observed_pages.append(active_pages)
        logits = torch.full((vocab,), -2.0, dtype=torch.float32)
        nxt = (tok_id + 1 + step_idx) % vocab
        logits[nxt] = 3.0
        logits[(nxt + 1) % vocab] = 1.0
        return logits

    cfg = VegasCollect2QueryConfig(
        max_draft=4,
        top_k_pages=2,
        page_size=16,
        local_window=16,
        refresh_interval=2,
    )
    vegas = VegasSelfSpecDrafter(sparse_step, config=cfg)

    # Collect phase: 64 tokens (4 pages), pages 0 and 2 have highest importance.
    scores = torch.zeros((2, 64), dtype=torch.float32)
    scores[:, 3] = 9.0   # page 0
    scores[:, 35] = 8.0  # page 2
    active = vegas.collect_kv_importance(scores, layer_id=0)
    assert 0 in active and 2 in active and 3 in active  # top-2 (0, 2) union local page (3)
    assert vegas.collect_count == 1

    # 2-Query phase: 4 draft queries -> 2 refreshes (refresh_interval=2).
    toks, dists, confs = vegas.propose(last_token=5, max_k=4, temperature=0.0)
    assert len(toks) == 4
    assert len(dists) == 4
    assert len(confs) == 4
    assert vegas.draft_queries == 4
    assert vegas.sparse_index_refreshes == 2
    assert len(observed_pages) == 4

    # 100% lossless verification via lossless_verify_chain:
    # Target agrees on first 2 draft tokens and disagrees on token 3 -> exact target token emitted.
    target_logits = torch.full((5, vocab), -4.0, dtype=torch.float32)
    target_logits[0, toks[0]] = 5.0
    target_logits[1, toks[1]] = 5.0
    target_tok_2 = (toks[2] + 7) % vocab
    target_logits[2, target_tok_2] = 5.0
    ver = lossless_verify_chain(target_logits, toks, dists, temperature=0.0)
    assert ver.n_accepted == 2
    assert ver.accepted_tokens == toks[:2]
    assert ver.next_token == target_tok_2

    # Stochastic lossless verification check.
    g = torch.Generator().manual_seed(101)
    s_toks, s_dists, _ = vegas.propose(last_token=2, max_k=3, temperature=0.8, rng=g)
    s_target = torch.randn((4, vocab), dtype=torch.float32)
    s_ver = lossless_verify_chain(s_target, s_toks, s_dists, temperature=0.8, rng=g)
    assert 0 <= s_ver.n_accepted <= len(s_toks)
    assert 0 <= s_ver.next_token < vocab

    # Tier 2.5 UnifiedSpeculatorRouter integration.
    router = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            max_verify_len=5,
        ),
        self_spec_drafter=vegas,
    )
    prop = router.propose_route(last_token=5, max_k=4, temperature=0.0)
    assert prop.source == "self_spec"
    assert prop.tier == 2
    assert 1 <= len(prop.draft_tokens) <= 4
    assert prop.verify_m == len(prop.draft_tokens) + 1
    assert router.self_spec_hits == 1


def test_peagle_mfd_drafter_and_tier2_router() -> None:
    """U36 P-EAGLE/MFD performs one-pass drafting, MFD span selection, and Tier 2 router integration."""
    assert select_mfd_draft_span([], conf_threshold=0.5) == 0
    assert select_mfd_draft_span([0.9, 0.8, 0.2, 0.9], conf_threshold=0.5, min_span=1) == 2
    assert select_mfd_draft_span([0.1, 0.2, 0.3], conf_threshold=0.5, min_span=2) == 2
    assert select_mfd_draft_span([0.1, 0.2, 0.3], conf_threshold=0.0, max_span=2) == 2

    torch.manual_seed(42)
    cfg = PEagleMFDConfig(
        hidden_size=32,
        vocab_size=48,
        num_attention_heads=4,
        num_kv_heads=2,
        intermediate_size=64,
        num_layers=2,
        block_size=6,
        target_layer_ids=(0, -1),
        mfd_conf_threshold=0.0,
        mfd_min_span=1,
    )
    shared_embed = nn.Embedding(48, 32)
    shared_lm_head = nn.Linear(32, 48, bias=False)
    drafter = PEagleMFDDrafter(cfg, embed_tokens=shared_embed, lm_head=shared_lm_head)

    # Ingest target multi-layer features via reused FeatureSink.
    h0 = torch.randn(1, 3, 32)
    h1 = torch.randn(1, 3, 32)
    ctx = drafter.observe_context((h0, h1))
    assert ctx.shape == (1, 3, 32)
    assert drafter.seq_len == 3

    # One-pass greedy drafting.
    toks, dists, confs = drafter.propose(last_token=7, max_k=5, temperature=0.0)
    assert len(toks) == 5
    assert len(dists) == 5
    assert all(d.is_point_mass for d in dists)
    assert all(0.0 <= c <= 1.0 for c in confs)

    # One-pass stochastic drafting with exact full_probs for lossless verification.
    g = torch.Generator().manual_seed(9)
    s_toks, s_dists, s_confs = drafter.propose(last_token=7, max_k=4, temperature=0.7, top_p=0.9, rng=g)
    assert len(s_toks) == 4
    assert all((not d.is_point_mass) and (d.full_probs is not None) for d in s_dists)

    # Crop and reset work cleanly.
    drafter.crop(2)
    assert drafter.seq_len == 2

    # Tier 2 integration in UnifiedSpeculatorRouter.
    router = UnifiedSpeculatorRouter(
        config=UnifiedSpeculatorRouterConfig(
            use_mojo_suffix=False,
            use_sam_suffix=False,
            use_token_recycling=False,
            max_verify_len=6,
        ),
        block_drafter=drafter,
    )
    assert router.needs_hidden_tap is True
    assert router.target_layer_ids == (0, -1)
    prop = router.propose_route(last_token=7, max_k=5, temperature=0.0, target_features=(h0, h1))
    assert prop.tier == 2
    assert len(prop.draft_tokens) == 5
    assert prop.verify_m == 6


# ---------------------------------------------------------------------------
# 3. Ostinato-Spec Tests
# ---------------------------------------------------------------------------


def _build_tiny_causal_lm() -> nn.Module:
    vocab_size, hidden_size, inter_size, num_layers = 48, 32, 64, 2
    num_heads, num_kv_heads, head_dim = 4, 2, 8

    class _RMS(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype) * self.weight

    class _Rot(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.register_buffer("inv_freq", 1.0 / (10000.0 ** (torch.arange(0, d, 2).float() / d)), persistent=False)

        def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            f = pos.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
            e = torch.cat((f, f), dim=-1)
            return e.cos().to(x.dtype), e.sin().to(x.dtype)

    model = nn.Module()
    model.config = SimpleNamespace(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
    )
    backbone = nn.Module()
    backbone.embed_tokens = nn.Embedding(vocab_size, hidden_size)
    layers = []
    for _ in range(num_layers):
        lyr = nn.Module()
        lyr.input_layernorm = _RMS(hidden_size)
        lyr.post_attention_layernorm = _RMS(hidden_size)
        attn = nn.Module()
        attn.num_heads = num_heads
        attn.num_key_value_heads = num_kv_heads
        attn.head_dim = head_dim
        attn.scaling = head_dim**-0.5
        attn.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        attn.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        attn.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        attn.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        lyr.self_attn = attn
        mlp = nn.Module()
        mlp.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        mlp.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        mlp.down_proj = nn.Linear(inter_size, hidden_size, bias=False)
        mlp.act_fn = nn.SiLU()
        lyr.mlp = mlp
        layers.append(lyr)
    backbone.layers = nn.ModuleList(layers)
    backbone.norm = _RMS(hidden_size)
    backbone.rotary_emb = _Rot(head_dim)
    model.model = backbone
    model.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    return model


def test_ostinato_budget_horizon_and_sprint2_compat() -> None:
    """ostinato_budget_horizon deduplicates cold experts, respects min_horizon, and preserves int32[8] compat."""
    # Experts 0, 1 are hot; experts 2..7 are cold.
    hot_mask = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.uint8)
    # Pos 0: {0, 2} -> 1 cold ({2})
    # Pos 1: {1, 2} -> 1 cold ({2}, deduplicated!)
    # Pos 2: {2, 3} -> 2 cold ({2, 3})
    # Pos 3: {4, 5} -> 4 cold ({2, 3, 4, 5})
    topk = torch.tensor([[0, 2], [1, 2], [2, 3], [4, 5]], dtype=torch.int32)

    # 12-element extended Ostinato PlanBuffer.
    plan12 = torch.zeros((OSTINATO_PLAN_SIZE,), dtype=torch.int32)
    polygraph_update_plan(plan12, active_batch=1, max_batch=1, active_tokens=4, max_tokens=8, active_tiles=4, max_tiles=8, start_pos=10, seq_len=14)
    ostinato_budget_horizon(plan12, topk, hot_mask, max_horizon=4, cold_budget=2, min_horizon=1)
    assert int(plan12[POLYGRAPH_SLOT_ACTIVE_TOKENS].item()) == 3
    assert int(plan12[POLYGRAPH_SLOT_ACTIVE_TILES].item()) == 3
    assert int(plan12[OSTINATO_SLOT_ADAPTIVE_HORIZON].item()) == 3
    assert int(plan12[OSTINATO_SLOT_PREDICTED_COLD].item()) == 2
    assert int(plan12[OSTINATO_SLOT_COLD_BUDGET].item()) == 2
    assert int(plan12[OSTINATO_SLOT_STAGING_EPOCH].item()) == 1
    # Sprint 2 [0,1,3,5,6,7] slots remain intact.
    assert int(plan12[6].item()) == 10
    assert int(plan12[7].item()) == 14

    # Budget=0 still respects min_horizon=1 and increments staging_epoch.
    ostinato_budget_horizon(plan12, topk, hot_mask, max_horizon=4, cold_budget=0, min_horizon=1)
    assert int(plan12[OSTINATO_SLOT_ADAPTIVE_HORIZON].item()) == 1
    assert int(plan12[OSTINATO_SLOT_PREDICTED_COLD].item()) == 1
    assert int(plan12[OSTINATO_SLOT_STAGING_EPOCH].item()) == 2

    # Sprint 2 8-element PlanBuffer also works cleanly (updates slots 2 and 4 without OOB).
    plan8 = torch.zeros((POLYGRAPH_PLAN_SIZE,), dtype=torch.int32)
    ostinato_budget_horizon(plan8, topk, hot_mask, max_horizon=4, cold_budget=1, min_horizon=1)
    assert int(plan8[POLYGRAPH_SLOT_ACTIVE_TOKENS].item()) == 2
    assert int(plan8[POLYGRAPH_SLOT_ACTIVE_TILES].item()) == 2


def test_fast_decode_runner_ostinato_spec_staging_and_horizon() -> None:
    """FastDecodeRunner Ostinato-Spec is opt-in, keeps default 8-slot plan_buf, and stages cold experts."""
    torch.manual_seed(11)
    model = _build_tiny_causal_lm()

    runner_default = FastDecodeRunner(
        model, max_seq_len=32, kv_mode="fp16", use_cuda_graph=False, fuse_projections=False, use_polygraph=True, polygraph_max_m=8
    )
    assert runner_default._polygraph_plan_buf.shape == (POLYGRAPH_PLAN_SIZE,)

    staged_calls: list[tuple[int, list[int]]] = []
    runner_ost = FastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="fp16",
        use_cuda_graph=False,
        fuse_projections=False,
        use_polygraph=True,
        polygraph_max_m=8,
        ostinato_spec_cold_budget=2,
        ostinato_spec_min_horizon=1,
        ostinato_prefetch_cb=lambda lid, eids: staged_calls.append((lid, list(eids))),
    )
    assert runner_ost._polygraph_plan_buf.shape == (OSTINATO_PLAN_SIZE,)

    hot_mask = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.uint8)
    topk = torch.tensor([[0, 2], [1, 3], [4, 5]], dtype=torch.int32)
    h = runner_ost.compute_ostinato_spec_horizon(topk, hot_mask)
    assert h == 2
    assert runner_ost._polygraph_last_plan["adaptive_horizon"] == 2
    assert runner_ost._polygraph_last_plan["predicted_cold_experts"] == 2

    staged = runner_ost.stage_draft_window_cold_experts(
        {0: [0, 2, 2, 3], 1: [1, 4, 5, 4]},
        hot_experts_by_layer={0: {0, 1}, 1: {1}},
    )
    assert staged == {0: [2, 3], 1: [4, 5]}
    assert staged_calls == [(0, [2, 3]), (1, [4, 5])]


def test_ostinato_spec_cuda_source_invariants() -> None:
    """Verify mate_spec_gpu.cu preserves kPolyGraphPlanElems=8 and adds kOstinatoPlanElems=12."""
    src = SPEC_GPU_CU.read_text(encoding="utf-8")
    _check_balanced_delimiters(SPEC_GPU_CU)
    assert "kPolyGraphPlanElems = 8" in src
    assert "kOstinatoPlanElems = 12" in src
    assert "ostinato_budget_horizon_kernel" in src
    assert "mate_cuda_ostinato_budget_horizon" in src


# ---------------------------------------------------------------------------
# 4. Opt-In LoopCD-Hidden / LoopCD-Logits Tests
# ---------------------------------------------------------------------------


def _build_mini_inkling_model(seed: int = 19) -> Inkling2ExactModel:
    torch.manual_seed(seed)
    cfg = Inkling2ExactConfig(
        vocab_size=64,
        unpadded_vocab_size=58,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        d_rel=4,
        rel_extent=8,
        sliding_window_size=6,
        local_layer_ids=(0, 2, 4),
        conv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        rms_norm_eps=1e-6,
        qk_l2_clip_threshold=12.0,
        rel_l2_clip_threshold=5.0,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.1,
        final_logit_softcapping=30.0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        route_scale=8.0,
        loop_start=2,
        loop_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
    )
    h, n_h, n_kv, d, k_sz = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.conv_kernel_size
    embed = nn.Embedding(cfg.vocab_size, h)
    embed_norm_w = torch.randn(h) * 0.1 + 1.0
    final_norm_w = torch.randn(h) * 0.1 + 1.0
    final_res_q = torch.randn(h) * 0.2
    lm_head = nn.Linear(h, cfg.unpadded_vocab_size, bias=False)
    msg_q = merge_inkling_message_queries(
        torch.randn(2 * cfg.num_loop_layers, h) * 0.2,
        torch.randn(2 * cfg.num_loop_layers, h) * 0.2,
    )

    layers = []
    for lid in range(cfg.num_hidden_layers):
        is_sl = cfg.is_sliding(lid)
        rel_ext_l = cfg.sliding_window_size if is_sl else cfg.rel_extent
        if is_sl:
            k_sconv: nn.Module = Inkling2ExactStaticShortConv(torch.randn(n_kv * d, 1, k_sz) * 0.2)
            v_sconv: nn.Module = Inkling2ExactStaticShortConv(torch.randn(n_kv * d, 1, k_sz) * 0.2)
        else:
            k_sconv = Inkling2ExactDynamicShortConv(
                torch.randn(k_sz, n_kv * d) * 0.2,
                nn.Linear(h, n_kv * k_sz, bias=False),
                n_kv,
            )
            v_sconv = Inkling2ExactDynamicShortConv(
                torch.randn(k_sz, n_kv * d) * 0.2,
                nn.Linear(h, n_kv * k_sz, bias=False),
                n_kv,
            )

        attn = Inkling2ExactAttention(
            cfg,
            lid,
            q_proj=nn.Linear(h, n_h * d, bias=False),
            k_proj=nn.Linear(h, n_kv * d, bias=False),
            v_proj=nn.Linear(h, n_kv * d, bias=False),
            o_proj=nn.Linear(n_h * d, h, bias=False),
            gate_proj=nn.Linear(h, n_h * d, bias=False),
            sink_proj=nn.Linear(h, n_h, bias=False),
            rel_proj_linear=nn.Linear(h, n_h * cfg.d_rel, bias=False),
            rel_proj_table=torch.randn(cfg.d_rel, rel_ext_l) * 0.2,
            q_clip_scale=torch.randn(n_h, d) * 0.1 + 1.0,
            rel_clip_scale=torch.randn(n_h, cfg.d_rel) * 0.1 + 1.0,
            k_sconv=k_sconv,
            v_sconv=v_sconv,
        )
        attn_res_q = None
        if lid > 0:
            attn_res_q = torch.randn(h) * 0.2 if is_sl else torch.randn(3, h) * 0.2
        mlp_res_q = torch.randn(h) * 0.2

        q_mg = k_mg = v_mg = mlp_mg = None
        if cfg.is_loop_layer(lid):
            gates = [
                Inkling2ExactMessageGate(
                    torch.randn(cfg.loop_gate_rank, 2 * h) * 0.2,
                    torch.randn(h, cfg.loop_gate_rank) * 0.2,
                    torch.randn(h, cfg.loop_gate_rank) * 0.2,
                )
                for _ in range(4)
            ]
            q_mg, k_mg, v_mg, mlp_mg = gates

        mlp = nn.Sequential(
            nn.Linear(h, cfg.intermediate_size, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.intermediate_size, h, bias=False),
        )
        layers.append(
            Inkling2ExactDecoderLayer(
                cfg,
                lid,
                self_attn=attn,
                mlp=mlp,
                attn_res_query=attn_res_q,
                mlp_res_query=mlp_res_q,
                post_attn_sconv=Inkling2ExactStaticShortConv(torch.randn(h, 1, k_sz) * 0.2),
                post_mlp_sconv=Inkling2ExactStaticShortConv(torch.randn(h, 1, k_sz) * 0.2),
                input_norm_w=(torch.randn(h) * 0.1 + 1.0) if is_sl else None,
                q_norm_w=(torch.randn(h) * 0.1 + 1.0) if not is_sl else None,
                k_norm_w=(torch.randn(h) * 0.1 + 1.0) if not is_sl else None,
                v_norm_w=(torch.randn(h) * 0.1 + 1.0) if not is_sl else None,
                post_attn_norm_w=torch.randn(h) * 0.1 + 1.0,
                q_msg_gate=q_mg,
                k_msg_gate=k_mg,
                v_msg_gate=v_mg,
                mlp_msg_gate=mlp_mg,
            )
        )
    return Inkling2ExactModel(
        cfg,
        embed_tokens=embed,
        embed_norm_w=embed_norm_w,
        layers=layers,
        message_queries=msg_q,
        final_res_query=final_res_q,
        final_norm_w=final_norm_w,
        lm_head=lm_head,
    ).eval()


def test_loopcd_helpers_parity_and_plausibility() -> None:
    """apply_loopcd_hidden and apply_loopcd_logits match exact formulas and plausibility masking."""
    hf = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    he = torch.tensor([[0.5, 1.0, 4.0]], dtype=torch.float32)
    assert apply_loopcd_hidden(hf, he, alpha=0.0) is hf
    torch.testing.assert_close(apply_loopcd_hidden(hf, he, alpha=0.5), hf + 0.5 * (hf - he))

    lf = torch.tensor([[4.0, 3.5, -6.0, -8.0]], dtype=torch.float32)
    le = torch.tensor([[1.0, 3.0, -10.0, -12.0]], dtype=torch.float32)
    assert apply_loopcd_logits(lf, le, alpha=0.0, plausibility_beta=0.1) is lf

    # Without plausibility mask: pure linear contrast.
    out_raw = apply_loopcd_logits(lf, le, alpha=0.5, plausibility_beta=0.0)
    torch.testing.assert_close(out_raw, lf + 0.5 * (lf - le))

    # With plausibility_beta=0.1: tokens 0 & 1 survive, rare tokens 2 & 3 masked to -inf.
    out_plaus = apply_loopcd_logits(lf, le, alpha=0.5, plausibility_beta=0.1)
    assert torch.isfinite(out_plaus[0, 0]) and torch.isfinite(out_plaus[0, 1])
    assert torch.isneginf(out_plaus[0, 2]) and torch.isneginf(out_plaus[0, 3])
    torch.testing.assert_close(out_plaus[0, :2], out_raw[0, :2])


def test_inkling2_runners_loopcd_modes_and_default_bit_identity() -> None:
    """Default loopcd_mode='none' is bit-identical; 'hidden'/'logits' steer outputs and validate args."""
    model = _build_mini_inkling_model()
    prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)

    with pytest.raises(ValueError, match="loopcd_mode"):
        Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="invalid")
    with pytest.raises(ValueError, match="loopcd_early_pass"):
        Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="hidden", loopcd_early_pass=2)
    with pytest.raises(ValueError, match="loopcd_plausibility_beta"):
        Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="logits", loopcd_plausibility_beta=1.5)

    r_base = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32)
    r_none = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="none")
    r_hid0 = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="hidden", loopcd_alpha=0.0)
    r_hid = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="hidden", loopcd_alpha=0.3, loopcd_early_pass=0)
    r_log = Inkling2ExactRunner(model, max_seq_len=32, dtype=torch.float32, loopcd_mode="logits", loopcd_alpha=0.3, loopcd_early_pass=1, loopcd_plausibility_beta=0.1)

    l_base = r_base.prefill(prompt, return_all_logits=True)
    l_none = r_none.prefill(prompt, return_all_logits=True)
    l_hid0 = r_hid0.prefill(prompt, return_all_logits=True)
    l_hid = r_hid.prefill(prompt, return_all_logits=True)
    l_log = r_log.prefill(prompt, return_all_logits=True)

    torch.testing.assert_close(l_none, l_base, atol=0.0, rtol=0.0)
    torch.testing.assert_close(l_hid0, l_base, atol=0.0, rtol=0.0)
    assert not torch.allclose(l_hid, l_base)
    assert torch.isfinite(l_hid).all()
    assert torch.isneginf(l_log).any()  # plausibility_beta=0.1 masks implausible tail tokens
    assert torch.isfinite(l_log.max(dim=-1).values).all()

    # Inkling2FusedRunner parity for default 'none' vs ExactRunner, and 'hidden'/'logits' modes.
    f_none = Inkling2FusedRunner(model, max_seq_len=32, global_kv_mode="bf16", sliding_kv_mode="bf16", dtype=torch.float32, use_cuda_graph=False)
    f_hid = Inkling2FusedRunner(model, max_seq_len=32, global_kv_mode="bf16", sliding_kv_mode="bf16", dtype=torch.float32, use_cuda_graph=False, loopcd_mode="hidden", loopcd_alpha=0.3, loopcd_early_pass=0)
    f_log = Inkling2FusedRunner(model, max_seq_len=32, global_kv_mode="bf16", sliding_kv_mode="bf16", dtype=torch.float32, use_cuda_graph=False, loopcd_mode="logits", loopcd_alpha=0.3, loopcd_early_pass=1, loopcd_plausibility_beta=0.1)

    fl_none = f_none.prefill(prompt, return_all_logits=True)
    fl_hid = f_hid.prefill(prompt, return_all_logits=True)
    fl_log = f_log.prefill(prompt, return_all_logits=True)
    torch.testing.assert_close(fl_none, l_base, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(fl_hid, l_hid, atol=1e-4, rtol=1e-4)
    # Compare finite entries of LoopCD-Logits between Exact and Fused runners.
    fin_mask = torch.isfinite(l_log) & torch.isfinite(fl_log)
    assert fin_mask.any()
    torch.testing.assert_close(fl_log[fin_mask], l_log[fin_mask], atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. Repo Hygiene Test
# ---------------------------------------------------------------------------


def test_sprint5_m4_plain_ascii_and_hygiene() -> None:
    """All S5-M4 modified/created files are plain ASCII with zero em dashes and clean naming."""
    this_file = Path(__file__).resolve()
    for path in (
        R4KV_CU,
        SPEC_GPU_CU,
        OPS_KV_PY,
        OPS_SPEC_PY,
        SPECULATIVE_PY,
        FAST_DECODE_PY,
        INKLING2_PY,
        this_file,
    ):
        raw = path.read_bytes()
        non_ascii = [(i, b) for i, b in enumerate(raw) if b >= 0x80]
        assert not non_ascii, f"{path.name} contains non-ASCII bytes: {non_ascii[:5]}"
        text = raw.decode("ascii")
        assert "\u2014" not in text

    test_text = this_file.read_text(encoding="ascii")
    assert ("pre" + "set") not in test_text.lower()
