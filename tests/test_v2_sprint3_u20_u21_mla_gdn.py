"""MATE v2 Sprint 3 unit, CPU-parity, and CUDA source tests for U20, U21, and U18 server hook."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from mate.cuda_ext._ops_gdn import (
    GDN_STATE_FP32,
    GDN_STATE_H2_FP8,
    gdn_state_from_h2_fp8,
    gdn_state_to_h2_fp8,
    gdn_treewy_commit,
)
from mate.hybrid_decode import (
    GDN_STATE_DAMP,
    GDN_STATE_DUAL_FP8_FP32,
    GDN_STATE_LEAPQUANT,
    gdn_conv1d_tree_corrx0_ref,
    gdn_damp_compress_state,
    gdn_damp_decompress_state,
    gdn_flashqla_prefill_chunk_ref,
    gdn_leapquant_compress_state,
    gdn_leapquant_decompress_state,
)
from mate.server import (
    ForeSparkBatchScheduler,
    KVProvenance,
    RadixPrefixCache,
    S2MoEAdaptiveSpecController,
)
from mate.sparse_kv import (
    CSA2_FULL,
    CSA2_REINDEX,
    MLALatentFP4Cache,
    compute_raq_mla_dual_role_transform,
    fuse_raq_mla_weights,
    mla_dual2p5_pack_ref,
    mla_dual2p5_unpack_ref,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPARSE_KV_PY = REPO_ROOT / "mate" / "sparse_kv.py"
SPARSE_R4KV_CU = REPO_ROOT / "mate" / "csrc" / "mate_sparse_r4kv.cu"
GDN_CU = REPO_ROOT / "mate" / "csrc" / "mate_gdn.cu"
HYBRID_DECODE_PY = REPO_ROOT / "mate" / "hybrid_decode.py"
SERVER_PY = REPO_ROOT / "mate" / "server.py"
THIS_TEST_PY = Path(__file__).resolve()


def _strip_cpp_comments_and_strings(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _check_balanced_delimiters(path: Path) -> None:
    cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[str] = []
    for ch in cleaned:
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            assert stack and stack[-1] == closing[ch], f"Unbalanced {ch} in {path.name}"
            stack.pop()
    assert stack == [], f"Unclosed delimiters in {path.name}: {stack[:8]}"


# ---------------------------------------------------------------------------
# U20: RAQ-MLA + QuantMLA Dual-Role 2.5-Bit + MLI Concurrent DSA Indexer
# ---------------------------------------------------------------------------


def test_u20_raq_mla_offline_weight_folding_identity() -> None:
    torch.manual_seed(2026)
    d_c = 128
    d_q = 64
    d_out = 96
    n_calib = 256

    # Synthetic calibration latents with distinct outlier channels.
    c_calib = torch.randn(n_calib, d_c) * 0.5
    c_calib[:, :16] *= 8.0
    info = compute_raq_mla_dual_role_transform(c_calib, high_ratio=0.25, group_size=16)

    a_c = info["A_c"]
    a_c_inv = info["A_c_inv"]
    assert info["high_channels"] == 32
    assert abs(info["effective_bpe"] - 2.5) < 1e-9

    # Exact matrix inverse: A_c @ A_c_inv == I.
    ident = a_c @ a_c_inv
    assert torch.max(torch.abs(ident - torch.eye(d_c))).item() < 1e-5

    # Offline weight folding identity (0 online rotation):
    #   q_nope = h_q @ W_UK, c_tilde = c_kv @ A_c
    #   q_nope @ c_kv^T == (h_q @ W_UK_fused) @ c_tilde^T
    #   (probs @ c_kv) @ W_UV == (probs @ c_tilde) @ W_UV_fused
    h_q = torch.randn(4, d_q)
    c_kv = torch.randn(12, d_c)
    w_uk = torch.randn(d_q, d_c)
    w_uv = torch.randn(d_c, d_out)

    w_uk_fused, w_uv_fused = fuse_raq_mla_weights(w_uk, w_uv, a_c_inv)
    c_tilde = c_kv @ a_c

    logits_orig = (h_q @ w_uk) @ c_kv.T
    logits_fused = (h_q @ w_uk_fused) @ c_tilde.T
    assert torch.max(torch.abs(logits_orig - logits_fused)).item() < 1e-4

    probs = torch.softmax(logits_orig, dim=-1)
    out_orig = (probs @ c_kv) @ w_uv
    out_fused = (probs @ c_tilde) @ w_uv_fused
    assert torch.max(torch.abs(out_orig - out_fused)).item() < 1e-4

    # Also verify nn.Linear [D_out, D_c] layout for W_UV.
    w_uv_lin = w_uv.T.contiguous()
    _, w_uv_lin_fused = fuse_raq_mla_weights(w_uk, w_uv_lin, a_c_inv)
    out_lin_orig = F.linear(probs @ c_kv, w_uv_lin)
    out_lin_fused = F.linear(probs @ c_tilde, w_uv_lin_fused)
    assert torch.max(torch.abs(out_lin_orig - out_lin_fused)).item() < 1e-4


@pytest.mark.parametrize("group_size", [16, 32])
def test_u20_mla_dual2p5_pack_unpack_and_footprint(group_size: int) -> None:
    torch.manual_seed(7 + group_size)
    d_c = 512
    high_ch = 128
    d_rope = 64
    c_kv = torch.randn(2, 8, d_c)
    k_pe = torch.randn(2, 8, d_rope)

    packed, scales, kpe_out = mla_dual2p5_pack_ref(
        c_kv, k_pe, high_channels=high_ch, group_size=group_size
    )
    assert packed.shape == (2, 8, 160)
    assert scales.shape == (2, 8, d_c // group_size)
    assert kpe_out is k_pe

    rec = mla_dual2p5_unpack_ref(
        packed, scales, d_c=d_c, high_channels=high_ch, group_size=group_size
    )
    assert rec.shape == c_kv.shape

    err_hi = torch.mean((rec[..., :high_ch] - c_kv[..., :high_ch]) ** 2).item()
    err_lo = torch.mean((rec[..., high_ch:] - c_kv[..., high_ch:]) ** 2).item()
    assert err_hi < 0.05
    assert err_hi < err_lo

    # Verify exact byte reduction on MLALatentFP4Cache.
    cache_fp4 = MLALatentFP4Cache(num_layers=1, d_c=512, d_rope=64, max_seq_len=64, group_size=group_size)
    cache_2p5 = MLALatentFP4Cache(
        num_layers=1,
        d_c=512,
        d_rope=64,
        max_seq_len=64,
        group_size=group_size,
        quant_mode="raq_2p5b",
        raq_high_ratio=0.25,
    )
    assert cache_fp4.quant_mode == "fp4"
    assert cache_fp4.c_bpt == 256
    assert cache_2p5.c_bpt == 160
    assert cache_fp4.raw_latent_bytes_per_token() - cache_2p5.raw_latent_bytes_per_token() == 96


def test_u20_mla_cache_default_fp4_unchanged_and_raq_2p5b_attend() -> None:
    torch.manual_seed(99)
    d_c = 64
    d_rope = 32
    seq_len = 16
    cache_default = MLALatentFP4Cache(
        num_layers=1,
        d_c=d_c,
        d_rope=d_rope,
        max_seq_len=32,
        page_size=4,
        group_size=16,
        top_k_blocks=4,
    )
    assert cache_default.quant_mode == "fp4"
    assert cache_default.mli_concurrent_indexer is False
    assert cache_default.indexcache_reuse_interval == 1

    cache = MLALatentFP4Cache(
        num_layers=1,
        d_c=d_c,
        d_rope=d_rope,
        max_seq_len=32,
        page_size=4,
        group_size=16,
        top_k_blocks=4,
        quant_mode="raq_2p5b",
        raq_high_ratio=0.25,
        layer_csa2_modes=[CSA2_FULL],
    )
    c_kv = torch.randn(1, seq_len, d_c)
    k_pe = torch.randn(1, seq_len, d_rope)
    cache.write_range(0, c_kv, k_pe, start_pos=0)

    c_dec, kpe_dec = cache.unpack_sequence(0)
    assert c_dec.shape == (seq_len, d_c)
    assert kpe_dec.shape == (seq_len, d_rope)

    q_nope = torch.randn(1, 4, 1, d_c)
    q_pe = torch.randn(1, 4, 1, d_rope)
    scale = 1.0 / ((d_c + d_rope) ** 0.5)
    out = cache.attend(0, q_nope, q_pe, scaling=scale, csa2_mode=CSA2_FULL)

    # Exact match against unpacked latents.
    logits = (q_nope[0, :, 0] @ c_dec.T + q_pe[0, :, 0] @ kpe_dec.T) * scale
    ref = torch.softmax(logits, dim=-1) @ c_dec
    assert torch.max(torch.abs(out[0, :, 0] - ref)).item() < 1e-4
    stats = cache.memory_stats()
    assert stats["quant_mode"] == "raq_2p5b"
    assert stats["raq_high_channels"] == 16


def test_u20_mli_concurrent_indexer_and_indexcache_reuse() -> None:
    torch.manual_seed(123)
    cache = MLALatentFP4Cache(
        num_layers=1,
        d_c=64,
        d_rope=32,
        max_seq_len=64,
        page_size=4,
        group_size=16,
        top_k_blocks=4,
        n_sink_blocks=1,
        n_local_blocks=1,
        layer_csa2_modes=[CSA2_REINDEX],
        mli_concurrent_indexer=True,
        indexcache_reuse_interval=3,
    )
    c_kv = torch.randn(1, 32, 64)
    k_pe = torch.randn(1, 32, 32)
    cache.write_range(0, c_kv, k_pe, start_pos=0)

    q_idx = torch.randn(1, 1, 2, 64)
    ref_idx, _ = cache.select_blocks(0, q_idx)

    # Run 6 steps with reuse interval 3 -> steps 0 and 3 launch, steps 1, 2, 4, 5 reuse.
    for step in range(6):
        cache.launch_mli_indexer_async(0, q_idx)
        got_idx = cache.wait_mli_indexer(0)
        assert got_idx is not None
        if step == 0:
            assert torch.equal(got_idx, ref_idx)

    assert cache.mli_indexer_launches == 2
    assert cache.mli_indexer_reuses == 4
    stats = cache.memory_stats()
    assert stats["mli_concurrent_indexer"] is True
    assert stats["indexcache_reuse_interval"] == 3


def test_u20_cuda_source_dual2p5_and_zero_raw_exp() -> None:
    src = SPARSE_R4KV_CU.read_text(encoding="utf-8")
    cleaned = _strip_cpp_comments_and_strings(src)
    _check_balanced_delimiters(SPARSE_R4KV_CU)

    # CRITICAL Sprint 2 U10 invariant: ZERO raw expf/exp2f in mate_sparse_r4kv.cu.
    raw_exp = re.findall(r"\b(?:exp2f|expf)\s*\(", cleaned)
    assert raw_exp == [], f"Found raw exp calls in mate_sparse_r4kv.cu: {raw_exp}"

    for sym in (
        "dual2p5_quantize_2b",
        "dual2p5_dequantize_2b",
        "mla_dual2p5_pack_kernel",
        "mla_dual2p5_decode_kernel",
        "mate_cuda_mla_dual2p5_pack",
        "mate_cuda_mla_dual2p5_decode",
    ):
        assert sym in src, f"Missing symbol {sym} in mate_sparse_r4kv.cu"

    # Verify dual2p5 decode kernel uses FA-4 sparse_fast_exp2f + BLASST V-skip.
    km = re.search(r"mla_dual2p5_decode_kernel\s*\((.*?)\n\}\n", src, re.DOTALL)
    assert km is not None
    kbody = km.group(1)
    assert "attn_scale_log2 = attn_scale * SPARSE_LOG2E" in kbody
    assert "(dot - m_i) < SPARSE_VSKIP_LOG2" in kbody
    assert "sparse_fast_exp2f(" in kbody


# ---------------------------------------------------------------------------
# U21: GDN corrx0, ReplaySSM Dual-Precision, DAMP/LeapQuant, FlashQLA, FrontierReplay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dilation", [1, 2])
@pytest.mark.parametrize("apply_silu", [False, True])
def test_u21_corrx0_exact_tree_conv1d_parity(dilation: int, apply_silu: bool) -> None:
    torch.manual_seed(42 + dilation)
    bsz, channels, ksz = 2, 16, 4
    ring_len = (ksz - 1) * dilation + 2
    hist_len = 6
    tape_len = 2

    # Build a full linear history [hist_len] stored in ring_state + [tape_len] uncommitted raw tokens.
    hist_tokens = torch.randn(bsz, hist_len, channels)
    ring_state = torch.zeros(bsz, channels, ring_len)
    for t in range(hist_len):
        ring_state[:, :, t % ring_len] = hist_tokens[:, t, :]
    ring_pos = torch.full((bsz,), hist_len, dtype=torch.int32)

    tape_raw = torch.randn(bsz, 5, channels)
    weight = torch.randn(channels, ksz)
    bias = torch.randn(channels)

    # Multi-branch speculative tree:
    #   0 (root, parent=-1)
    #   1 (child of 0), 2 (child of 1)
    #   3 (branch child of 0), 4 (child of 3)
    parent_idx = [-1, 0, 1, 0, 3]
    x_spec = torch.randn(bsz, len(parent_idx), channels)

    got = gdn_conv1d_tree_corrx0_ref(
        x_spec,
        ring_state,
        ring_pos,
        weight,
        bias=bias,
        parent_idx=parent_idx,
        tape_raw=tape_raw,
        tape_len=tape_len,
        dilation=dilation,
        apply_silu=apply_silu,
    )

    # Naive exact per-path causal conv1d over [hist_tokens || tape_raw[:, :tape_len] || path].
    prefix = torch.cat([hist_tokens, tape_raw[:, :tape_len, :]], dim=1)
    prefix_len = prefix.shape[1]
    for node_i in range(len(parent_idx)):
        path_nodes: list[int] = []
        cur = node_i
        while cur >= 0:
            path_nodes.append(cur)
            cur = parent_idx[cur]
        path_nodes.reverse()
        path_x = torch.stack([x_spec[:, p, :] for p in path_nodes], dim=1)
        full_seq = torch.cat([prefix, path_x], dim=1)
        pos = prefix_len + len(path_nodes) - 1
        acc = bias.unsqueeze(0).expand(bsz, -1).clone()
        for k in range(ksz):
            src_pos = pos - (ksz - 1 - k) * dilation
            if src_pos >= 0:
                acc = acc + full_seq[:, src_pos, :] * weight[:, k].unsqueeze(0)
        if apply_silu:
            acc = F.silu(acc)
        assert torch.max(torch.abs(got[:, node_i, :] - acc)).item() < 1e-5


def test_u21_replayssm_dual_fp8_fp32_zero_drift() -> None:
    torch.manual_seed(314)
    bsz, n_kh, n_vh, dk, dv = 1, 2, 4, 16, 16
    conv_dim = 2 * n_kh * dk + n_vh * dv

    a_log = torch.randn(n_vh) * 0.2 - 1.0
    dt_bias = torch.randn(n_vh) * 0.1

    state_fp32_ref = torch.zeros(bsz, n_vh, dk, dv, dtype=torch.float32)
    state_dual_master = torch.zeros(bsz, n_vh, dk, dv, dtype=torch.float32)
    state_dual_fp8, state_dual_sc = gdn_state_to_h2_fp8(state_dual_master)

    state_fp8_only, state_fp8_only_sc = gdn_state_to_h2_fp8(state_fp32_ref)

    # Simulate 6 consecutive ReplaySSM fold commits of 2 tokens each.
    accept_path = torch.tensor([[0, 1]], dtype=torch.int32)
    for _ in range(6):
        tqkv = torch.randn(bsz, 2, conv_dim) * 0.5
        ta = torch.randn(bsz, 2, n_vh) * 0.3
        tb = torch.randn(bsz, 2, n_vh) * 0.3

        gdn_treewy_commit(
            tqkv, ta, tb, a_log, dt_bias, state_fp32_ref, accept_path,
            n_kh, n_vh, dk, dv, state_mode=GDN_STATE_FP32,
        )
        # Dual FP32-master + H2-FP8 shadow refresh:
        gdn_treewy_commit(
            tqkv, ta, tb, a_log, dt_bias, state_dual_master, accept_path,
            n_kh, n_vh, dk, dv, state_mode=GDN_STATE_FP32,
        )
        fp8_s, fp8_sc = gdn_state_to_h2_fp8(state_dual_master)
        state_dual_fp8.copy_(fp8_s)
        state_dual_sc.copy_(fp8_sc)

        # FP8-only direct commit (accumulates re-quantization drift):
        gdn_treewy_commit(
            tqkv, ta, tb, a_log, dt_bias, state_fp8_only, accept_path,
            n_kh, n_vh, dk, dv, state_row_scale_opt=state_fp8_only_sc, state_mode=GDN_STATE_H2_FP8,
        )

    # Dual FP32 master is bit-exact to pure FP32 reference.
    assert torch.max(torch.abs(state_dual_master - state_fp32_ref)).item() < 1e-6

    # Dual FP8 read shadow matches FP32 reference with strictly lower or equal drift than FP8-only.
    dual_shadow_dec = gdn_state_from_h2_fp8(state_dual_fp8, state_dual_sc)
    fp8_only_dec = gdn_state_from_h2_fp8(state_fp8_only, state_fp8_only_sc)
    err_dual = torch.mean((dual_shadow_dec - state_fp32_ref) ** 2).item()
    err_fp8_only = torch.mean((fp8_only_dec - state_fp32_ref) ** 2).item()
    assert err_dual < 1e-2
    assert err_dual <= err_fp8_only + 1e-5


def test_u21_damp_and_leapquant_state_compression() -> None:
    torch.manual_seed(77)
    st = torch.randn(1, 4, 32, 32, dtype=torch.float32) * 0.5
    # Amplify 25% of rows to simulate high-energy DAMP rows.
    st[:, :, :8, :] *= 6.0

    damp_payload = gdn_damp_compress_state(st, high_row_ratio=0.25)
    assert abs(damp_payload["effective_bpe"] - 10.0) < 1e-6
    damp_rec = gdn_damp_decompress_state(damp_payload)
    assert damp_rec.shape == st.shape
    rel_err_damp = (
        torch.norm(damp_rec - st) / torch.clamp(torch.norm(st), min=1e-6)
    ).item()
    assert rel_err_damp < 0.05

    # LeapQuant with sparse 50x outlier spikes.
    st_out = torch.randn(1, 2, 16, 32, dtype=torch.float32) * 0.25
    st_out[0, 0, 3, 7] = 25.0
    st_out[0, 1, 9, 14] = -30.0
    lq_payload = gdn_leapquant_compress_state(st_out, outlier_threshold=4.0)
    assert lq_payload["outlier_fraction"] > 0.0
    assert lq_payload["effective_bpe"] < 5.0
    lq_rec = gdn_leapquant_decompress_state(lq_payload)
    assert lq_rec.shape == st_out.shape
    # Outliers are preserved accurately via FP8 instead of being clipped by 4-bit range.
    assert abs(lq_rec[0, 0, 3, 7].item() - 25.0) < 2.0
    assert abs(lq_rec[0, 1, 9, 14].item() - (-30.0)) < 2.5


def test_u21_flashqla_prefill_chunk_parity() -> None:
    torch.manual_seed(88)
    bsz, n_h, seq_len, dk, dv = 2, 3, 25, 16, 16
    q = F.normalize(torch.randn(bsz, n_h, seq_len, dk), dim=-1)
    k = F.normalize(torch.randn(bsz, n_h, seq_len, dk), dim=-1)
    v = torch.randn(bsz, n_h, seq_len, dv)
    g = -F.softplus(torch.randn(bsz, n_h, seq_len)) * 0.1
    beta = torch.sigmoid(torch.randn(bsz, n_h, seq_len))
    init_state = torch.randn(bsz, n_h, dk, dv) * 0.1

    out_seq, st_seq = gdn_flashqla_prefill_chunk_ref(q, k, v, g, beta, init_state, chunk_size=1)
    for cs in (4, 16, 64):
        out_c, st_c = gdn_flashqla_prefill_chunk_ref(q, k, v, g, beta, init_state, chunk_size=cs)
        assert torch.max(torch.abs(out_c - out_seq)).item() < 1e-5
        assert torch.max(torch.abs(st_c - st_seq)).item() < 1e-5


def test_u21_frontier_replay_radix_cache() -> None:
    prov = KVProvenance(model_id="qwen35-9b", quant_bits=4, kv_bits=3)

    # Default cache has frontier replay disabled and preserves existing behavior.
    default_cache = RadixPrefixCache(capacity_pages=16, chunk_size=4)
    assert default_cache.enable_frontier_replay is False

    # FrontierReplay enabled cache with checkpoint byte budget.
    cache = RadixPrefixCache(
        capacity_pages=32,
        chunk_size=4,
        enable_frontier_replay=True,
        frontier_checkpoint_stride=2,
        max_ssm_checkpoint_bytes=200,
    )
    toks = list(range(1, 17))  # 4 chunks of 4 tokens
    leaf = cache.insert_prefix(toks, prov, session_id="s1")
    assert leaf is not None

    # Walk chain to get chunk nodes [n1, n2, n3, n4].
    chain = []
    cur = leaf
    while cur is not None and cur.parent is not None:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()
    assert len(chain) == 4

    # Attach non-frontier checkpoint at chunk 1 (4 tokens) and frontier checkpoint at chunk 2 (8 tokens).
    cache.attach_ssm_checkpoint(chain[0], {"step": 4}, nbytes=80, is_frontier=False)
    cache.attach_ssm_checkpoint(chain[1], {"step": 8}, nbytes=100, is_frontier=True)

    # Matching all 16 tokens finds deepest checkpoint at chunk 2 (8 tokens) -> replay_tokens = 8.
    m = cache.match_prefix_frontier(toks, prov)
    assert m.matched_tokens == 16
    assert m.frontier_node is chain[1]
    assert m.frontier_matched_tokens == 8
    assert m.replay_tokens == 8
    assert m.ssm_checkpoint == {"step": 8}

    # Attaching another 100-byte frontier checkpoint at chunk 4 exceeds 200-byte budget
    # -> evicts non-frontier checkpoint on chain[0] first while keeping frontier chain[1].
    cache.attach_ssm_checkpoint(chain[3], {"step": 16}, nbytes=100, is_frontier=True)
    assert chain[0].ssm_checkpoint is None
    assert chain[1].ssm_checkpoint == {"step": 8}
    assert chain[3].ssm_checkpoint == {"step": 16}

    m2 = cache.match_prefix_frontier(toks, prov)
    assert m2.frontier_node is chain[3]
    assert m2.frontier_matched_tokens == 16
    assert m2.replay_tokens == 0

    st = cache.stats()
    assert st["frontier_replay_enabled"] is True
    assert st["frontier_checkpoint_nodes"] == 2
    assert st["ssm_checkpoint_bytes"] == 200
    assert st["frontier_hits"] == 2
    assert st["frontier_replay_tokens"] == 8


def test_u21_cuda_source_gen1_delta_guard_and_symbols() -> None:
    src = GDN_CU.read_text(encoding="utf-8")
    _check_balanced_delimiters(GDN_CU)

    # State mode constants match Python exports.
    assert GDN_STATE_DUAL_FP8_FP32 == 3
    assert GDN_STATE_DAMP == 4
    assert GDN_STATE_LEAPQUANT == 5
    for decl in (
        "GDN_STATE_H2_FP8 = 2",
        "GDN_STATE_DUAL_FP8_FP32 = 3",
        "GDN_STATE_DAMP = 4",
        "GDN_STATE_LEAPQUANT = 5",
    ):
        assert decl in src, f"Missing {decl} in mate_gdn.cu"

    # New U21 symbols present.
    for sym in (
        "gdn_fp32_to_h2fp8_shadow_kernel",
        "mate_cuda_gdn_dual_commit_fp32_to_fp8",
        "gdn_damp_quantize_kernel",
        "gdn_damp_dequantize_kernel",
        "gdn_leapquant_quantize_kernel",
        "gdn_leapquant_dequantize_kernel",
        "gdn_flashqla_prefill_chunk_kernel",
        "mate_cuda_gdn_flashqla_prefill_chunk",
        "tape_raw_opt",
        "tape_len_opt",
    ):
        assert sym in src, f"Missing symbol {sym} in mate_gdn.cu"

    # Gen-1 Delta Guard item 2: existing kernels/functions NOT duplicated.
    assert len(re.findall(r"\bconv1d_ring_verify_kernel\s*\(", src)) == 1
    assert len(re.findall(r"\bmate_cuda_gdn_treewy_verify\s*\(", src)) == 1
    assert len(re.findall(r"\bmate_cuda_gdn_bole_tree_verify\s*\(", src)) == 1
    assert len(re.findall(r"\bvoid\s+mate_cuda_gdn_treewy_commit_impl\s*\(", src)) == 1
    assert "cudaStreamAttributeAccessPolicyWindow" in src
    assert len(re.findall(r"\bvoid\s+mate_cuda_gdn_set_l2_persistence\s*\(", src)) == 1

    # Verify mate_cuda_gdn_dual_commit_fp32_to_fp8 enforces contiguity and avoids
    # dangling .contiguous().data_ptr() temporaries on async kernel launch.
    dm = re.search(
        r"void\s+mate_cuda_gdn_dual_commit_fp32_to_fp8\s*\((.*?)\n\}\n",
        src,
        re.DOTALL,
    )
    assert dm is not None, "Missing mate_cuda_gdn_dual_commit_fp32_to_fp8 definition"
    dbody = dm.group(1)
    assert "state_fp32_master.is_contiguous()" in dbody
    assert "state_fp8_shadow.is_contiguous()" in dbody
    assert "state_row_scale.is_contiguous()" in dbody
    assert ".contiguous().data_ptr" not in dbody


@pytest.mark.parametrize("tape_prefix", [0, 1, 2, 4])
def test_u21_corrx0_eager_and_graphed_conv1d_tape_prefix_parity(tape_prefix: int) -> None:
    """Verify corrx0=True matches corrx0=False and sequential oracle across tape_prefix and rollback."""
    from mate.cuda_ext._ops_gdn import conv1d_ring_verify_rollback

    torch.manual_seed(123 + tape_prefix)
    bsz, channels, ksz = 1, 16, 4
    ckpt_seq_len = 6
    gdn_tape_len = 5  # Simulates speculative rollback when tape_prefix < gdn_tape_len.

    # Committed history up to ckpt_seq_len plus uncommitted tape tokens.
    ckpt_hist = torch.randn(bsz, ckpt_seq_len, channels)
    ckpt_conv = ckpt_hist[:, ckpt_seq_len - ksz : ckpt_seq_len, :].transpose(1, 2).contiguous()

    # Populate valid tape prefix tokens and poison stale future entries beyond tape_prefix
    # so any accidental read of gdn_tape_len instead of tape_prefix causes a large mismatch.
    tape_raw = torch.full((bsz, 8, channels), 100.0)
    if tape_prefix > 0:
        tape_raw[:, :tape_prefix, :] = torch.randn(bsz, tape_prefix, channels)

    weight = torch.randn(channels, ksz)
    bias = torch.randn(channels)
    parent_idx = [-1, 0, 1, 0, 3]
    parent_idx_t = torch.tensor(parent_idx, dtype=torch.int32)
    x_spec = torch.randn(bsz, len(parent_idx), channels)
    start_pos = ckpt_seq_len + tape_prefix

    # Reconstruct conv_state at start_pos exactly as HybridFastDecodeRunner._restore_gdn_conv_from_ckpt does.
    if tape_prefix <= 0:
        conv_lin = ckpt_conv.clone()
    elif tape_prefix >= ksz:
        conv_lin = tape_raw[:, tape_prefix - ksz : tape_prefix, :].transpose(1, 2).contiguous()
    else:
        raw_tail = tape_raw[:, :tape_prefix, :].transpose(1, 2)
        conv_lin = torch.cat([ckpt_conv[:, :, tape_prefix:], raw_tail], dim=-1).contiguous()

    # Non-corrx0 reference (both unrolled and fused-rolled conv_states).
    ref_unrolled = conv1d_ring_verify_rollback(
        x_spec,
        conv_lin,
        torch.tensor([ksz], dtype=torch.int32),
        weight,
        bias=bias,
        parent_idx_opt=parent_idx_t,
        dilation=1,
        apply_silu=True,
    )
    shift = start_pos % ksz
    conv_rolled = torch.roll(conv_lin, shifts=shift, dims=-1).contiguous() if shift != 0 else conv_lin
    ref_rolled = conv1d_ring_verify_rollback(
        x_spec,
        conv_rolled,
        torch.tensor([start_pos], dtype=torch.int32),
        weight,
        bias=bias,
        parent_idx_opt=parent_idx_t,
        dilation=1,
        apply_silu=True,
    )
    assert torch.max(torch.abs(ref_unrolled - ref_rolled)).item() < 1e-5

    # Graphed verify path with gdn_corrx0_enabled=True:
    # passes unshifted ckpt_conv with ring_pos=ksz plus tape_raw and tape_len=tape_prefix.
    got_graph_corrx0 = gdn_conv1d_tree_corrx0_ref(
        x_spec,
        ckpt_conv,
        torch.tensor([ksz], dtype=torch.int32),
        weight,
        bias=bias,
        parent_idx=parent_idx_t,
        tape_raw=tape_raw,
        tape_len=torch.tensor([tape_prefix], dtype=torch.int32),
        dilation=1,
        apply_silu=True,
    )
    assert torch.max(torch.abs(got_graph_corrx0 - ref_unrolled)).item() < 1e-5

    # Eager verify path with gdn_corrx0_enabled=True:
    # uses tape_prefix > 0 gate with ckpt_conv[:, :, 1:], ring_pos=ksz-1, and tape_len=tape_prefix.
    ring_pos_eager = torch.tensor([ksz - 1], dtype=torch.int32)
    if tape_prefix > 0:
        got_eager_corrx0 = gdn_conv1d_tree_corrx0_ref(
            x_spec,
            ckpt_conv[:, :, 1:].contiguous(),
            ring_pos_eager,
            weight,
            bias=bias,
            parent_idx=parent_idx_t,
            tape_raw=tape_raw,
            tape_len=int(tape_prefix),
            dilation=1,
            apply_silu=True,
        )
    else:
        got_eager_corrx0 = conv1d_ring_verify_rollback(
            x_spec,
            ckpt_conv[:, :, 1:].contiguous(),
            ring_pos_eager,
            weight,
            bias=bias,
            parent_idx_opt=parent_idx_t,
            dilation=1,
            apply_silu=True,
        )
    assert torch.max(torch.abs(got_eager_corrx0 - ref_unrolled)).item() < 1e-5

    # Verify naive sequential conv1d oracle agrees with all paths.
    prefix = (
        torch.cat([ckpt_hist, tape_raw[:, :tape_prefix, :]], dim=1)
        if tape_prefix > 0
        else ckpt_hist
    )
    for node_i in range(len(parent_idx)):
        path_nodes: list[int] = []
        cur = node_i
        while cur >= 0:
            path_nodes.append(cur)
            cur = parent_idx[cur]
        path_nodes.reverse()
        path_x = torch.stack([x_spec[:, p, :] for p in path_nodes], dim=1)
        full_seq = torch.cat([prefix, path_x], dim=1)
        pos = full_seq.shape[1] - 1
        acc = bias.unsqueeze(0).expand(bsz, -1).clone()
        for k in range(ksz):
            src_pos = pos - (ksz - 1 - k)
            if src_pos >= 0:
                acc = acc + full_seq[:, src_pos, :] * weight[:, k].unsqueeze(0)
        acc = F.silu(acc)
        assert torch.max(torch.abs(got_graph_corrx0[:, node_i, :] - acc)).item() < 1e-5
        assert torch.max(torch.abs(got_eager_corrx0[:, node_i, :] - acc)).item() < 1e-5

    # Source check: verify hybrid_decode.py wires tape_prefix (not _gdn_tape_len) on eager path
    # and _gdn_ckpt_conv_states[idx] + conv_kernel_size on graphed corrx0 path.
    assert gdn_tape_len > tape_prefix
    hd_src = HYBRID_DECODE_PY.read_text(encoding="utf-8")
    assert "if self.gdn_corrx0_enabled and tape_prefix > 0:" in hd_src
    assert "tape_len=int(tape_prefix)," in hd_src
    assert "if self.gdn_corrx0_enabled and self._gdn_tape_len > 0:" not in hd_src
    assert "tape_len=int(self._gdn_tape_len)," not in hd_src
    assert (
        "self._gdn_ckpt_conv_states[idx],\n"
        "                            self._get_static_i32_scalar(spec.conv_kernel_size),"
    ) in hd_src
    assert (
        "self._gdn_ckpt_conv_states[idx],\n"
        "                        self._get_static_i32_scalar(spec.conv_kernel_size),"
    ) in hd_src


# ---------------------------------------------------------------------------
# U18: Thin Lossless S2-MoE Server Hook
# ---------------------------------------------------------------------------


def test_u18_s2moe_adaptive_spec_controller_lossless() -> None:
    ctrl = S2MoEAdaptiveSpecController(min_width=1, max_width=12)

    # High expert overlap across draft positions -> expands draft width losslessly.
    p_hi = ctrl.plan_adaptive_width(
        [{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 4}],
        base_width=4,
        hot_experts={0, 1, 2, 3, 4},
    )
    assert p_hi.draft_width > 4
    assert p_hi.expert_overlap_ratio >= 0.5
    assert p_hi.reason == "high_overlap_expand"

    # Disjoint cold experts -> contracts draft width toward min_width.
    p_lo = ctrl.plan_adaptive_width(
        [{10, 11}, {12, 13}, {14, 15}],
        base_width=6,
        hot_experts={0, 1},
    )
    assert p_lo.draft_width < 6
    assert p_lo.reason == "cold_fanout_contract"

    # Shared-KV candidate aggregation preserves exact index restoration.
    cands = [
        [100, 200, 1],
        [100, 201, 2],
        [100, 200, 3],
        [100, 201, 4],
        [100, 200, 5],
    ]
    groups = ctrl.aggregate_shared_kv_candidates(cands)
    assert len(groups) == 2
    assert groups[0]["shared_prefix"] == (100, 200)
    assert groups[0]["orig_indices"] == (0, 2, 4)
    assert groups[1]["shared_prefix"] == (100, 201)
    assert groups[1]["orig_indices"] == (1, 3)

    # Simulate per-group outputs and verify exact restoration to original order.
    group_outs = [["out_0", "out_2", "out_4"], ["out_1", "out_3"]]
    restored = ctrl.restore_candidate_outputs(groups, group_outs)
    assert restored == ["out_0", "out_1", "out_2", "out_3", "out_4"]

    # ForeSparkBatchScheduler defaults to s2_moe_controller=None (bit-identical default).
    sched_default = ForeSparkBatchScheduler(auto_start=False)
    assert sched_default.s2_moe_controller is None
    assert sched_default.stats()["s2_moe"] is None

    sched_s2 = ForeSparkBatchScheduler(auto_start=False, s2_moe_controller=ctrl)
    assert sched_s2.s2_moe_controller is ctrl
    assert sched_s2.stats()["s2_moe"]["total_plans"] == 2


# ---------------------------------------------------------------------------
# Strict Repo Hygiene across ALL Worker M3 Modified/Created Files
# ---------------------------------------------------------------------------


def test_sprint3_m3_strict_hygiene() -> None:
    forbidden = "pre" + "set"
    for path in (
        SPARSE_KV_PY,
        SPARSE_R4KV_CU,
        GDN_CU,
        HYBRID_DECODE_PY,
        SERVER_PY,
        THIS_TEST_PY,
    ):
        raw = path.read_text(encoding="utf-8")
        assert "\u2014" not in raw, f"Em dash found in {path.name}"
        non_ascii = [(i + 1, ch) for i, ch in enumerate(raw) if ord(ch) >= 128]
        assert non_ascii == [], f"Non-ASCII chars in {path.name}: {non_ascii[:5]}"
        assert forbidden not in raw.lower(), f"Forbidden word found in {path.name}"
