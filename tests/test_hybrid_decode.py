"""Unit tests for HybridFastDecodeRunner (Qwen3.5/3.8 Gated DeltaNet and Gemma 4 Unified)."""
from __future__ import annotations

import pytest
import torch

from mate.hybrid_decode import HybridFastDecodeRunner, is_hybrid_supported_model


def test_hybrid_qwen35_exact_parity() -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    assert is_hybrid_supported_model(model)

    prompt = torch.tensor([[5, 11, 23, 42, 7, 19]])
    with torch.no_grad():
        ref_ids = model.generate(prompt, max_new_tokens=6, do_sample=False)[0, prompt.shape[1] :].tolist()

    runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    got_ids = runner.generate(prompt, max_new_tokens=6)["token_ids"]
    assert got_ids == ref_ids


def test_hybrid_gemma4_exact_parity_past_sliding_window() -> None:
    transformers_g4 = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
    cfg_mod = pytest.importorskip("transformers.models.gemma4_unified.configuration_gemma4_unified")

    torch.manual_seed(0)
    cfg = cfg_mod.Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=128,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        sliding_window=8,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    model = transformers_g4.Gemma4UnifiedForCausalLM(cfg).eval()
    assert is_hybrid_supported_model(model)

    prompt = torch.tensor([[5, 11, 23, 42, 7, 19, 31, 55, 61, 3]])
    with torch.no_grad():
        ref_ids = model.generate(prompt, max_new_tokens=6, do_sample=False)[0, prompt.shape[1] :].tolist()

    runner = HybridFastDecodeRunner(model, max_seq_len=64, kv_mode="fp16", use_cuda_graph=False)
    got_ids = runner.generate(prompt, max_new_tokens=6)["token_ids"]
    assert got_ids == ref_ids


def test_hybrid_fused_argmax_preq_returns_scalar_view(monkeypatch: pytest.MonkeyPatch) -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    import mate.hybrid_decode as hd
    from mate.linear import TrellisLinear
    from mate.quantize import quantize_matrix

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    qm = quantize_matrix(model.lm_head.weight.detach().float(), bits=4, trellis_depth=6, subspace_dim=64)
    model.lm_head = TrellisLinear(qm)

    runner = HybridFastDecodeRunner(
        model,
        max_seq_len=32,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head=False,
    )
    runner._exec_schedule = []
    runner._use_cuda_fusions = True
    monkeypatch.setattr(runner._lm_head, "uses_dp4a_i8", lambda _dtype: True)
    monkeypatch.setattr(hd.cuda_ext, "has_trellis_gemv_v3_i8_argmax_preq", lambda: True)
    monkeypatch.setattr(
        hd.cuda_ext,
        "residual_rmsnorm_fwht_i8",
        lambda x, *_a, **_kw: (
            torch.zeros((1, runner._lm_head.padded_in), dtype=torch.int8),
            torch.ones((1, 1), dtype=torch.float32),
            x,
        ),
    )

    def _fake_argmax(*_args, next_token_out=None, **_kwargs):
        out = next_token_out if next_token_out is not None else torch.zeros((1,), dtype=torch.long)
        out.fill_(42)
        return out

    monkeypatch.setattr(hd.cuda_ext, "trellis_gemv_v3_i8_argmax_preq", _fake_argmax)

    next_out = torch.zeros((1,), dtype=torch.long)
    tok_id = torch.tensor([[7]], dtype=torch.long)
    pos_t = torch.tensor([0], dtype=torch.long)
    seq_t = torch.tensor([1], dtype=torch.long)
    logits, next_tok = runner._decode_step_m1_body(
        tok_id,
        pos_t,
        seq_t,
        greedy_argmax_only=True,
        next_token_out=next_out,
    )
    assert logits is None
    assert next_tok.shape == ()
    assert int(next_tok.item()) == 42
    assert next_tok.data_ptr() == next_out.data_ptr()

    dst_1d = torch.empty((1,), dtype=torch.long)
    dst_1d.copy_(next_tok)
    assert int(dst_1d.item()) == 42


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_qwen35_cuda_graph_greedy_argmax_preq() -> None:
    transformers_q35 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")

    from mate.linear import TrellisLinear
    from mate.quantize import quantize_matrix

    torch.manual_seed(0)
    cfg = cfg_mod.Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        partial_rotary_factor=0.25,
    )
    model = transformers_q35.Qwen3_5ForCausalLM(cfg).eval()
    qm = quantize_matrix(model.lm_head.weight.detach().float(), bits=4, trellis_depth=6, subspace_dim=64)
    model.lm_head = TrellisLinear(qm)
    model = model.to(device="cuda", dtype=torch.float16)

    prompt = torch.tensor([[5, 11, 23, 42]], device="cuda")
    ref_runner = HybridFastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=False,
        use_screened_head=False,
    )
    graph_runner = HybridFastDecodeRunner(
        model,
        max_seq_len=64,
        kv_mode="fp16",
        use_cuda_graph=True,
        use_screened_head=False,
    )
    ref_ids = ref_runner.generate(prompt, max_new_tokens=6, temperature=0.0)["token_ids"]
    got_ids = graph_runner.generate(prompt, max_new_tokens=6, temperature=0.0)["token_ids"]
    assert got_ids == ref_ids


def _make_inkling_spec(
    *,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    sliding_window: int | None = None,
    rel_table: torch.Tensor | None = None,
    rel_extent: int = 12,
    rel_l2_clip: float = 4.0,
    qk_l2_clip: float = 6.0,
    v_norm_eps: float = 1e-6,
    sink_logit: torch.Tensor | None = None,
    log_scale_n_floor: int = 24,
    log_scale_alpha: float = 0.25,
) -> object:
    import torch.nn as nn

    from mate.hybrid_decode import _AttnLayerSpec

    ident = nn.Identity()
    return _AttnLayerSpec(
        layer_idx=0,
        kv_slot_idx=0,
        input_layernorm=ident,
        post_attention_layernorm=ident,
        pre_feedforward_layernorm=None,
        post_feedforward_layernorm=None,
        in_norm_params=None,
        post_attn_norm_params=None,
        pre_ffn_norm_params=None,
        post_ffn_norm_params=None,
        post_attn_fast=None,
        post_ffn_fast=None,
        has_gemma_norms=False,
        layer_scalar=None,
        q_proj=None,
        k_proj=None,
        v_proj=None,
        o_proj=ident,
        qkv_fused=None,
        q_norm=None,
        k_norm=None,
        v_norm=None,
        q_norm_params=None,
        k_norm_params=None,
        q_norm_fast=None,
        k_norm_fast=None,
        v_norm_eps=v_norm_eps,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scaling=float(head_dim) ** -0.5,
        has_attn_gate=False,
        k_eq_v=False,
        sliding_window=sliding_window,
        cos_cache=None,
        sin_cache=None,
        gate_proj=None,
        up_proj=None,
        down_proj=None,
        gate_up_fused=None,
        act_fn=None,
        is_silu=False,
        is_gelu_tanh=False,
        down_is_trellis=False,
        o_is_trellis=False,
        is_inkling_attn=True,
        no_rope=True,
        rel_table=rel_table,
        d_rel_dim=int(rel_table.shape[-1]) if rel_table is not None else 0,
        rel_extent=rel_extent,
        rel_l2_clip=rel_l2_clip,
        qk_l2_clip=qk_l2_clip,
        sink_logit=sink_logit,
        log_scale_n_floor=log_scale_n_floor,
        log_scale_alpha=log_scale_alpha,
    )


def _make_stub_inkling_runner(
    *,
    uniform_kv: object | None,
    max_seq_len: int,
    het_k_bufs: list[torch.Tensor] | None = None,
    het_v_bufs: list[torch.Tensor] | None = None,
    het_caps: list[int] | None = None,
) -> HybridFastDecodeRunner:
    runner = object.__new__(HybridFastDecodeRunner)
    runner._uniform_kv = uniform_kv  # type: ignore[assignment]
    runner._het_k_bufs = het_k_bufs or []
    runner._het_v_bufs = het_v_bufs or []
    runner._het_caps = het_caps or []
    runner.device = torch.device("cpu")
    runner.max_seq_len = max_seq_len
    return runner


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sliding_window", [0, 14])
@pytest.mark.parametrize("rel_mode", ["shared", "q_heads", "kv_heads"])
def test_inkling_vectorized_prefill_matches_sequential_ref(
    dtype: torch.dtype,
    sliding_window: int,
    rel_mode: str,
) -> None:
    """Vectorized m > 16 Inkling prefill must match sequential m = 1 ref across all features."""
    from mate.cuda_ext._ops_kv import _r4kv_inkling_decode_attn_ref
    from mate.static_kv import StaticFP16KVCache

    torch.manual_seed(17)
    h_q, h_kv, head_dim, d_rel = 4, 2, 64, 8
    rel_ext = 12
    n_pre, m_chunk = 20, 28
    total_len = n_pre + m_chunk
    max_seq_len = 64

    if rel_mode == "shared":
        rel_table = torch.randn(rel_ext, d_rel, dtype=torch.float32) * 3.0
    elif rel_mode == "q_heads":
        rel_table = torch.randn(h_q, rel_ext, d_rel, dtype=torch.float32) * 3.0
    else:
        rel_table = torch.randn(h_kv, rel_ext, d_rel, dtype=torch.float32) * 3.0

    sink_logit = torch.tensor([0.8, -0.4, 1.5, -1.2], dtype=torch.float32)
    spec = _make_inkling_spec(
        num_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        sliding_window=sliding_window if sliding_window > 0 else None,
        rel_table=rel_table,
        rel_extent=rel_ext,
        rel_l2_clip=4.0,
        qk_l2_clip=6.0,
        v_norm_eps=1e-5,
        sink_logit=sink_logit,
        log_scale_n_floor=24,
        log_scale_alpha=0.25,
    )

    q_all = (torch.randn(1, h_q, total_len, head_dim) * 2.5).to(dtype)
    k_all = (torch.randn(1, h_kv, total_len, head_dim) * 2.5).to(dtype)
    v_all = (torch.randn(1, h_kv, total_len, head_dim) * 2.0).to(dtype)
    q_rel_all = (torch.randn(1, h_q, total_len, d_rel) * 3.0).to(dtype)
    gate_all = (torch.randn(1, h_q, total_len, head_dim) * 1.5).to(dtype)

    kv_vec = StaticFP16KVCache(1, h_kv, head_dim, max_seq_len, device=torch.device("cpu"), dtype=dtype)
    runner_vec = _make_stub_inkling_runner(uniform_kv=kv_vec, max_seq_len=max_seq_len)

    pos0 = torch.arange(0, n_pre, dtype=torch.long)
    out0_vec = runner_vec._run_inkling_attend(
        spec,  # type: ignore[arg-type]
        0,
        q_all[:, :, :n_pre, :],
        k_all[:, :, :n_pre, :],
        v_all[:, :, :n_pre, :],
        q_rel_all[:, :, :n_pre, :],
        gate_all[:, :, :n_pre, :],
        start_pos=0,
        pos_vec=pos0,
        seq_len_t=None,
        tree_mask=None,
        update_cache=True,
    )
    pos1 = torch.arange(n_pre, total_len, dtype=torch.long)
    out1_vec = runner_vec._run_inkling_attend(
        spec,  # type: ignore[arg-type]
        0,
        q_all[:, :, n_pre:total_len, :],
        k_all[:, :, n_pre:total_len, :],
        v_all[:, :, n_pre:total_len, :],
        q_rel_all[:, :, n_pre:total_len, :],
        gate_all[:, :, n_pre:total_len, :],
        start_pos=n_pre,
        pos_vec=pos1,
        seq_len_t=None,
        tree_mask=None,
        update_cache=True,
    )
    got_full = torch.cat([out0_vec, out1_vec], dim=2)

    # Also test multi-block online softmax tiling explicitly (block_k=10 < total_len).
    got1_tiled = runner_vec._run_inkling_prefill_vectorized(
        spec,  # type: ignore[arg-type]
        q_all[:, :, n_pre:total_len, :],
        kv_vec.k_bufs[0],
        kv_vec.v_bufs[0],
        None,
        None,
        0,
        0,
        q_rel_all[:, :, n_pre:total_len, :],
        gate_all[:, :, n_pre:total_len, :],
        n_pre,
        pos1,
        block_k=10,
    )

    kv_ref = StaticFP16KVCache(1, h_kv, head_dim, max_seq_len, device=torch.device("cpu"), dtype=dtype)
    ref_outs: list[torch.Tensor] = []
    for t in range(total_len):
        kv_ref.write_range(0, k_all[:, :, t : t + 1, :], v_all[:, :, t : t + 1, :], t)
        o_t = _r4kv_inkling_decode_attn_ref(
            q_all[:, :, t : t + 1, :],
            kv_ref.k_bufs[0],
            None,
            kv_ref.v_bufs[0],
            None,
            torch.tensor([t + 1], dtype=torch.long),
            0,
            0,
            float(spec.scaling),  # type: ignore[attr-defined]
            q_is_rotated=False,
            q_rel=q_rel_all[:, :, t : t + 1, :],
            rel_table=rel_table,
            rel_extent=rel_ext,
            rel_l2_clip=4.0,
            qk_l2_clip=6.0,
            v_norm_eps=1e-5,
            sink_logit=sink_logit,
            attn_gate=gate_all[:, :, t : t + 1, :],
            log_scale_n_floor=24,
            log_scale_alpha=0.25,
            sliding_window=sliding_window,
            q_pos=torch.tensor([t], dtype=torch.long),
        ).to(dtype)
        ref_outs.append(o_t)
    ref_full = torch.cat(ref_outs, dim=2)

    tol = 1e-4 if dtype == torch.float32 else 1e-2
    max_diff = (got_full.float() - ref_full.float()).abs().max().item()
    tiled_diff = (got1_tiled.float() - ref_full[:, :, n_pre:total_len, :].float()).abs().max().item()
    assert max_diff < tol, f"vectorized prefill diff={max_diff:.3e} >= {tol} (dtype={dtype}, sw={sliding_window})"
    assert tiled_diff < tol, f"tiled online-softmax diff={tiled_diff:.3e} >= {tol}"


def test_inkling_vectorized_prefill_r4kv_and_wrapped_het_swa() -> None:
    """Verify R4KV tiled prefill and wrapped heterogeneous SWA ring-buffer prefill parity."""
    from mate.cuda_ext._ops_kv import _r4kv_inkling_decode_attn_ref
    from mate.static_kv import StaticR4KVCache

    torch.manual_seed(29)
    h_q, h_kv, head_dim, d_rel = 4, 2, 64, 8
    rel_ext = 10
    rel_table = torch.randn(h_q, rel_ext, d_rel, dtype=torch.float32) * 2.0
    sink_logit = torch.tensor([0.5, -0.3, 1.1, -0.7], dtype=torch.float32)

    # Part A: StaticR4KVCache global prefill with multi-block tiling.
    spec_r4 = _make_inkling_spec(
        num_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        sliding_window=None,
        rel_table=rel_table,
        rel_extent=rel_ext,
        qk_l2_clip=8.0,
        v_norm_eps=1e-5,
        sink_logit=sink_logit,
        log_scale_n_floor=16,
        log_scale_alpha=0.2,
    )
    m_total = 40
    q_r4 = torch.randn(1, h_q, m_total, head_dim, dtype=torch.float32) * 1.5
    k_r4 = torch.randn(1, h_kv, m_total, head_dim, dtype=torch.float32) * 1.5
    v_r4 = torch.randn(1, h_kv, m_total, head_dim, dtype=torch.float32) * 1.5
    qr_r4 = torch.randn(1, h_q, m_total, d_rel, dtype=torch.float32) * 2.0
    gate_r4 = torch.randn(1, h_q, m_total, head_dim, dtype=torch.float32)

    r4_kv = StaticR4KVCache(1, h_kv, head_dim, 64, rate="r4v4", device=torch.device("cpu"), dtype=torch.float32)
    runner_r4 = _make_stub_inkling_runner(uniform_kv=r4_kv, max_seq_len=64)
    pos_r4 = torch.arange(m_total, dtype=torch.long)
    out_r4_vec = runner_r4._run_inkling_attend(
        spec_r4,  # type: ignore[arg-type]
        0,
        q_r4,
        k_r4,
        v_r4,
        qr_r4,
        gate_r4,
        start_pos=0,
        pos_vec=pos_r4,
        seq_len_t=None,
        tree_mask=None,
        update_cache=True,
    )
    out_r4_tiled = runner_r4._run_inkling_prefill_vectorized(
        spec_r4,  # type: ignore[arg-type]
        q_r4,
        r4_kv.k_packed[0],
        r4_kv.v_packed[0],
        r4_kv.k_scales[0],
        r4_kv.v_scales[0],
        r4_kv.k_bits,
        r4_kv.v_bits,
        qr_r4,
        gate_r4,
        0,
        pos_r4,
        block_k=12,
    )
    ref_r4_list = []
    for t in range(m_total):
        ref_r4_list.append(
            _r4kv_inkling_decode_attn_ref(
                q_r4[:, :, t : t + 1, :],
                r4_kv.k_packed[0],
                r4_kv.k_scales[0],
                r4_kv.v_packed[0],
                r4_kv.v_scales[0],
                torch.tensor([t + 1], dtype=torch.long),
                r4_kv.k_bits,
                r4_kv.v_bits,
                float(spec_r4.scaling),  # type: ignore[attr-defined]
                q_is_rotated=False,
                q_rel=qr_r4[:, :, t : t + 1, :],
                rel_table=rel_table,
                rel_extent=rel_ext,
                rel_l2_clip=4.0,
                qk_l2_clip=8.0,
                v_norm_eps=1e-5,
                sink_logit=sink_logit,
                attn_gate=gate_r4[:, :, t : t + 1, :],
                log_scale_n_floor=16,
                log_scale_alpha=0.2,
                sliding_window=0,
                q_pos=torch.tensor([t], dtype=torch.long),
            )
        )
    ref_r4 = torch.cat(ref_r4_list, dim=2)
    assert (out_r4_vec - ref_r4).abs().max().item() < 1e-4
    assert (out_r4_tiled - ref_r4).abs().max().item() < 1e-4

    # Part B: Wrapped heterogeneous SWA ring buffer (cap = sw = 16) across two 20-token chunks.
    sw = 16
    spec_het = _make_inkling_spec(
        num_heads=h_q,
        num_kv_heads=h_kv,
        head_dim=head_dim,
        sliding_window=sw,
        rel_table=rel_table,
        rel_extent=rel_ext,
        qk_l2_clip=8.0,
        v_norm_eps=1e-5,
        sink_logit=sink_logit,
        log_scale_n_floor=100,
        log_scale_alpha=0.1,
    )
    k_buf = torch.zeros((1, h_kv, sw, head_dim), dtype=torch.float32)
    v_buf = torch.zeros((1, h_kv, sw, head_dim), dtype=torch.float32)
    runner_het = _make_stub_inkling_runner(
        uniform_kv=None,
        max_seq_len=64,
        het_k_bufs=[k_buf],
        het_v_bufs=[v_buf],
        het_caps=[sw],
    )
    c0, c1 = 20, 20
    out_h0 = runner_het._run_inkling_attend(
        spec_het,  # type: ignore[arg-type]
        0,
        q_r4[:, :, :c0, :],
        k_r4[:, :, :c0, :],
        v_r4[:, :, :c0, :],
        qr_r4[:, :, :c0, :],
        gate_r4[:, :, :c0, :],
        start_pos=0,
        pos_vec=torch.arange(0, c0, dtype=torch.long),
        seq_len_t=None,
        tree_mask=None,
        update_cache=True,
    )
    out_h1 = runner_het._run_inkling_attend(
        spec_het,  # type: ignore[arg-type]
        0,
        q_r4[:, :, c0 : c0 + c1, :],
        k_r4[:, :, c0 : c0 + c1, :],
        v_r4[:, :, c0 : c0 + c1, :],
        qr_r4[:, :, c0 : c0 + c1, :],
        gate_r4[:, :, c0 : c0 + c1, :],
        start_pos=c0,
        pos_vec=torch.arange(c0, c0 + c1, dtype=torch.long),
        seq_len_t=None,
        tree_mask=None,
        update_cache=True,
    )
    got_het = torch.cat([out_h0, out_h1], dim=2)
    ref_het_list = []
    for t in range(c0 + c1):
        ref_het_list.append(
            _r4kv_inkling_decode_attn_ref(
                q_r4[:, :, t : t + 1, :],
                k_r4,
                None,
                v_r4,
                None,
                torch.tensor([t + 1], dtype=torch.long),
                0,
                0,
                float(spec_het.scaling),  # type: ignore[attr-defined]
                q_is_rotated=False,
                q_rel=qr_r4[:, :, t : t + 1, :],
                rel_table=rel_table,
                rel_extent=rel_ext,
                rel_l2_clip=4.0,
                qk_l2_clip=8.0,
                v_norm_eps=1e-5,
                sink_logit=sink_logit,
                attn_gate=gate_r4[:, :, t : t + 1, :],
                log_scale_n_floor=100,
                log_scale_alpha=0.1,
                sliding_window=sw,
                q_pos=torch.tensor([t], dtype=torch.long),
            )
        )
    ref_het = torch.cat(ref_het_list, dim=2)
    assert (got_het - ref_het).abs().max().item() < 1e-4


@pytest.mark.parametrize(
    "start_pos,m,cap",
    [
        (0, 5, 32),
        (29, 7, 32),
        (0, 32, 32),
        (5, 512, 32),
        (17, 100, 32),
    ],
)
def test_inkling_dyn_conv4_vectorized_history_ring_write(start_pos: int, m: int, cap: int) -> None:
    """Vectorized ring-history update in _run_inkling_dyn_conv4 must match elementwise loop."""
    torch.manual_seed(3)
    h_kv, dim = 2, 16
    spec = _make_inkling_spec(num_heads=4, num_kv_heads=h_kv, head_dim=dim)
    spec.dyn_conv4_k_taps = torch.randn(h_kv, 4, dtype=torch.float32)  # type: ignore[attr-defined]

    runner = object.__new__(HybridFastDecodeRunner)
    runner._dyn_conv4_hist_cap = cap
    init_hist = torch.randn(1, h_kv, cap, dim, dtype=torch.float32)
    runner._dyn_conv4_k_hist = {(0, 0): init_hist.clone()}
    runner._dyn_conv4_k_rings = {(0, 0): torch.zeros(1, h_kv, 4, dim, dtype=torch.float32)}
    runner._dyn_conv4_k_pos = {(0, 0): torch.zeros((1,), dtype=torch.int64)}
    runner._dyn_conv4_v_hist = {}
    runner._dyn_conv4_v_rings = {}
    runner._dyn_conv4_v_pos = {}

    x_kv = torch.randn(1, h_kv, m, dim, dtype=torch.float32)
    h_src = torch.zeros(1, m, dim, dtype=torch.float32)
    runner._run_inkling_dyn_conv4(
        spec,  # type: ignore[arg-type]
        0,
        h_src,
        x_kv,
        is_v=False,
        start_pos=start_pos,
        update_cache=True,
    )

    ref_hist = init_hist.clone()
    for t_i in range(m):
        ref_hist[:, :, (start_pos + t_i) % cap, :].copy_(x_kv[:, :, t_i, :])
    assert torch.equal(runner._dyn_conv4_k_hist[(0, 0)], ref_hist)


def test_fwht_quantize_i8_cpu_cuda_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _fwht_quantize_i8_cpu dispatches CUDA tensors to bhsd_to_fwht_i8 and preserves shapes."""
    import mate.hybrid_decode as hd

    torch.manual_seed(11)
    x = torch.randn(2, 3, 96, dtype=torch.float32)
    signs = torch.where(torch.randn(128) >= 0, 1, -1).to(torch.int8)
    ref_q, ref_sc = hd._fwht_quantize_i8_cpu(x, signs, 128, 64)

    calls: list[tuple[tuple[int, ...], torch.dtype, int, int]] = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _fake_bhsd_to_fwht_i8(
        attn_bhsd: torch.Tensor,
        signs_in: torch.Tensor,
        padded_in: int,
        subspace_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((tuple(attn_bhsd.shape), signs_in.dtype, int(padded_in), int(subspace_dim)))
        raw = attn_bhsd.as_subclass(torch.Tensor).reshape(attn_bhsd.shape[2], attn_bhsd.shape[3])
        q_cpu, sc_cpu = hd._fwht_quantize_i8_cpu(raw, signs_in, padded_in, subspace_dim)
        return q_cpu.unsqueeze(0), sc_cpu.unsqueeze(0)

    monkeypatch.setattr(hd.cuda_ext, "is_available", lambda: True)
    monkeypatch.setattr(hd.cuda_ext, "bhsd_to_fwht_i8", _fake_bhsd_to_fwht_i8)

    x_fake = x.as_subclass(_FakeCudaTensor)
    got_q, got_sc = hd._fwht_quantize_i8_cpu(x_fake, signs, 128, 64)
    assert calls == [((1, 1, 6, 96), torch.int8, 128, 64)]
    assert got_q.shape == (2, 3, 128)
    assert got_sc.shape == (2, 3, 2)
    assert torch.equal(got_q, ref_q)
    assert torch.allclose(got_sc, ref_sc)

    # Unsupported subspace_dim falls back cleanly without calling bhsd_to_fwht_i8.
    calls.clear()
    q32, sc32 = hd._fwht_quantize_i8_cpu(x_fake, signs[:96], 96, 32)
    assert calls == []
    assert q32.shape == (2, 3, 96)
    assert sc32.shape == (2, 3, 3)


def test_decode_one_greedy_and_steps_replay_greedy_graph() -> None:
    """decode_one_greedy and decode_greedy_steps replay _greedy_graph when captured."""
    runner = object.__new__(HybridFastDecodeRunner)
    runner._gdn_tape_len = 0
    runner._engram_engine = None
    runner._pinned_embed_weight = None
    runner._specs = []
    runner.use_cuda_graph = False
    runner._uniform_kv = None
    runner._het_r4_caches = []
    runner.device = torch.device("cpu")
    runner.max_seq_len = 32
    runner._seq_len = 4
    runner._gdn_ckpt_seq_len = 4
    runner._static_token_id = torch.zeros((1, 1), dtype=torch.long)
    runner._static_pos = torch.zeros((1,), dtype=torch.long)
    runner._static_seq_len = torch.zeros((1,), dtype=torch.long)
    runner._greedy_next_token = torch.zeros((), dtype=torch.long)
    runner._greedy_has_step_advance = True
    runner._greedy_graph_r4_short = False
    runner._graph_captured = False
    runner._graph = None
    runner._static_next_token = None
    runner._graph_has_step_advance = False
    runner._graph_r4_short = False

    replays: list[tuple[int, int]] = []

    class _FakeGraph:
        def replay(self) -> None:
            cur_tok = int(runner._static_token_id.item())
            cur_pos = int(runner._static_pos.item())
            replays.append((cur_tok, cur_pos))
            nxt = cur_tok + 10
            runner._greedy_next_token.fill_(nxt)
            runner._static_token_id.fill_(nxt)
            runner._static_pos.fill_(cur_pos + 1)
            runner._static_seq_len.fill_(cur_pos + 2)

    runner._greedy_graph = _FakeGraph()
    runner._greedy_graph_captured = True

    tok1 = runner.decode_one_greedy(7, pos=4)
    assert tok1 == 17
    assert runner._seq_len == 5
    assert replays == [(7, 4)]

    replays.clear()
    toks = runner.decode_greedy_steps(17, n_steps=3)
    assert toks == [27, 37, 47]
    assert runner._seq_len == 8
    assert replays == [(17, 5), (27, 6), (37, 7)]


