"""Static CUDA checks and exact CPU parity tests for the fused Inkling-2-Mini engine ops."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mate.cuda_ext._ops_inkling import (
    KV_MODE_FP8_E4M3,
    KV_MODE_R4KV_4BIT,
    KV_MODE_UNCOMPRESSED,
    inkling_bf16_gemv_fused,
    inkling_bf16_gemv_qkv3,
    inkling_fp8_gemv_fused,
    inkling_fp8_gemv_qkv3,
    inkling_post_attn_mlp_pre,
    inkling_post_mlp_res,
    inkling_pre_attn_fused,
    inkling_qkv_sconv_clip_write,
    inkling_router_topk,
    inkling_splitk_attn_gate,
)
from mate.cuda_ext._ops_moe import moe_activation_mul
from mate.inkling2_exact import (
    Inkling2ConvHistory,
    Inkling2ExactAttention,
    Inkling2ExactConfig,
    Inkling2ExactDecoderLayer,
    Inkling2ExactDynamicShortConv,
    Inkling2ExactMessageGate,
    Inkling2ExactModel,
    Inkling2ExactRunner,
    Inkling2ExactStaticShortConv,
    Inkling2FusedRunner,
    _block_attn_res,
    _quantize_rowwise_fp8,
    _weighted_rms_norm,
    merge_inkling_message_queries,
    run_inkling_fused_batch_gpu,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_INKLING_CUH = _REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cuh"
_INKLING_CU = _REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cu"
_OPS_INKLING_PY = _REPO_ROOT / "mate" / "cuda_ext" / "_ops_inkling.py"

_EXPECTED_KERNEL_SYMBOLS: tuple[str, ...] = (
    "mate_cuda_inkling_pre_attn_fused",
    "mate_cuda_inkling_bf16_gemv_fused",
    "mate_cuda_inkling_bf16_gemv_qkv3",
    "mate_cuda_inkling_fp8_gemv_fused",
    "mate_cuda_inkling_fp8_gemv_qkv3",
    "mate_cuda_inkling_qkv_sconv_clip_write",
    "mate_cuda_inkling_splitk_attn_gate",
    "mate_cuda_inkling_post_attn_mlp_pre",
    "mate_cuda_inkling_post_mlp_res",
    "mate_cuda_inkling_router_topk",
)


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and string/char literals for delimiter balance checks."""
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
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _check_balanced_delimiters(text: str) -> None:
    cleaned = _strip_cpp_comments_and_strings(text)
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in cleaned:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            assert stack, f"unmatched closing delimiter {ch!r}"
            top = stack.pop()
            assert top == pairs[ch], f"mismatched delimiter: expected close for {top!r}, got {ch!r}"
    assert not stack, f"unclosed delimiters remaining: {stack!r}"


# 1. Static CUDA C++ syntax, ASCII, delimiter, and symbol checks


def test_inkling_cuda_sources_static_syntax_and_symbols() -> None:
    for path in (_INKLING_CUH, _INKLING_CU, _OPS_INKLING_PY):
        assert path.is_file(), f"missing owned file {path}"
        raw_bytes = path.read_bytes()
        non_ascii = [b for b in raw_bytes if b >= 128]
        assert not non_ascii, f"non-ASCII bytes found in {path}: count={len(non_ascii)}"
        text = raw_bytes.decode("ascii")
        assert "\u2014" not in text

    cuh_text = _INKLING_CUH.read_text(encoding="ascii")
    cu_text = _INKLING_CU.read_text(encoding="ascii")

    _check_balanced_delimiters(cuh_text)
    _check_balanced_delimiters(cu_text)

    assert "roundf(" not in cuh_text
    assert "roundf(" not in cu_text
    assert "cudaDeviceSynchronize" not in cu_text
    assert "cudaStreamSynchronize" not in cu_text
    assert ".item<" not in cu_text
    assert "#pragma once" in cuh_text
    assert "namespace mate_inkling" in cuh_text
    assert "namespace mate_inkling" in cu_text
    assert "void register_inkling_engine_ops(pybind11::module_& m)" in cuh_text
    assert "void register_inkling_engine_ops(pybind11::module_& m)" in cu_text

    for sym in _EXPECTED_KERNEL_SYMBOLS:
        assert sym in cuh_text, f"symbol {sym} missing from header"
        assert f'"{sym}"' in cu_text, f"pybind11 registration for {sym} missing from .cu"
        assert f"&{sym}" in cu_text, f"function pointer &{sym} missing from register_inkling_engine_ops"


# Helper: tiny exact Inkling2ExactModel matching test_inkling2_exact_parity


class _MiniMoE(nn.Module):
    def __init__(self, hidden: int, inter: int, gate_cap: float = 4.0, up_cap: float = 25.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden, inter, bias=False)
        self.w_up = nn.Linear(hidden, inter, bias=False)
        self.w_down = nn.Linear(inter, hidden, bias=False)
        self.gate_cap = gate_cap
        self.up_cap = up_cap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.w_gate(x).float()
        u = self.w_up(x).float()
        act = moe_activation_mul(g, u, act_kind=3, gate_cap=self.gate_cap, up_cap=self.up_cap)
        return self.w_down(act.to(x.dtype))


def _build_mini_model(seed: int = 19, *, head_dim: int = 8) -> tuple[Inkling2ExactModel, Inkling2ExactConfig]:
    torch.manual_seed(seed)
    cfg = Inkling2ExactConfig(
        vocab_size=64,
        unpadded_vocab_size=58,
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        d_rel=4,
        rel_extent=6,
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
    h = cfg.hidden_size
    n_h = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    d = cfg.head_dim
    k_sz = cfg.conv_kernel_size

    embed = nn.Embedding(cfg.vocab_size, h)
    embed_norm_w = torch.randn(h) * 0.1 + 1.0
    final_norm_w = torch.randn(h) * 0.1 + 1.0
    final_res_q = torch.randn(h) * 0.2
    lm_head = nn.Linear(h, cfg.unpadded_vocab_size, bias=False)

    raw_q = torch.randn(2 * cfg.num_loop_layers, h) * 0.2
    raw_kv = torch.randn(2 * cfg.num_loop_layers, h) * 0.2
    msg_q = merge_inkling_message_queries(raw_q, raw_kv)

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

        layers.append(
            Inkling2ExactDecoderLayer(
                cfg,
                lid,
                self_attn=attn,
                mlp=_MiniMoE(h, cfg.intermediate_size),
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

    model = Inkling2ExactModel(
        cfg,
        embed_tokens=embed,
        embed_norm_w=embed_norm_w,
        layers=layers,
        message_queries=msg_q,
        final_res_query=final_res_q,
        final_norm_w=final_norm_w,
        lm_head=lm_head,
    )
    model.eval()
    return model, cfg


class _FusedOpsEngineDriver:
    """Runs an Inkling2ExactModel using exclusively the 6 fused ops in _ops_inkling.py."""

    def __init__(
        self,
        model: Inkling2ExactModel,
        *,
        batch_cap: int = 8,
        max_seq_len: int = 32,
        conv_cap: int = 64,
        sliding_ring_pad: int = 0,
        dtype: torch.dtype = torch.float32,
        global_kv_mode: int = KV_MODE_UNCOMPRESSED,
        use_r4_fwht: bool = False,
    ) -> None:
        self.model = model
        self.cfg = model.cfg
        self.batch_cap = batch_cap
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.global_kv_mode = global_kv_mode
        self.use_r4_fwht = use_r4_fwht

        n_visits = self.cfg.total_visits
        h_kv = self.cfg.num_key_value_heads
        d = self.cfg.head_dim
        h = self.cfg.hidden_size
        sw_ring = self.cfg.sliding_window_size + int(sliding_ring_pad)

        self.k_caches: list[torch.Tensor] = []
        self.v_caches: list[torch.Tensor] = []
        self.k_scales: list[torch.Tensor | None] = []
        self.v_scales: list[torch.Tensor | None] = []
        self.k_convs: list[torch.Tensor] = []
        self.v_convs: list[torch.Tensor] = []
        self.attn_convs: list[torch.Tensor] = []
        self.mlp_convs: list[torch.Tensor] = []

        visit_lids = (
            list(range(0, self.cfg.loop_start))
            + list(range(self.cfg.loop_start, self.cfg.loop_end)) * self.cfg.loop_num_passes
            + list(range(self.cfg.loop_end, self.cfg.num_hidden_layers))
        )
        assert len(visit_lids) == n_visits
        self.visit_lids = visit_lids

        for lid in visit_lids:
            is_sl = self.cfg.is_sliding(lid)
            if is_sl:
                self.k_caches.append(torch.zeros((batch_cap, h_kv, sw_ring, d), dtype=dtype))
                self.v_caches.append(torch.zeros((batch_cap, h_kv, sw_ring, d), dtype=dtype))
                self.k_scales.append(None)
                self.v_scales.append(None)
            elif global_kv_mode == KV_MODE_UNCOMPRESSED:
                self.k_caches.append(torch.zeros((batch_cap, h_kv, max_seq_len, d), dtype=dtype))
                self.v_caches.append(torch.zeros((batch_cap, h_kv, max_seq_len, d), dtype=dtype))
                self.k_scales.append(None)
                self.v_scales.append(None)
            elif global_kv_mode == KV_MODE_FP8_E4M3:
                self.k_caches.append(torch.zeros((batch_cap, h_kv, max_seq_len, d), dtype=torch.uint8))
                self.v_caches.append(torch.zeros((batch_cap, h_kv, max_seq_len, d), dtype=torch.uint8))
                self.k_scales.append(torch.ones((batch_cap, h_kv, max_seq_len), dtype=torch.float16))
                self.v_scales.append(torch.ones((batch_cap, h_kv, max_seq_len), dtype=torch.float16))
            elif global_kv_mode == KV_MODE_R4KV_4BIT:
                self.k_caches.append(torch.zeros((batch_cap, h_kv, max_seq_len, d // 2), dtype=torch.uint8))
                self.v_caches.append(torch.zeros((batch_cap, h_kv, max_seq_len, d // 2), dtype=torch.uint8))
                self.k_scales.append(torch.ones((batch_cap, h_kv, max_seq_len, d // 32), dtype=torch.float16))
                self.v_scales.append(torch.ones((batch_cap, h_kv, max_seq_len, d // 32), dtype=torch.float16))
            else:
                raise ValueError(f"unsupported global_kv_mode={global_kv_mode}")

            self.k_convs.append(torch.zeros((batch_cap, conv_cap, h_kv * d), dtype=torch.float32))
            self.v_convs.append(torch.zeros((batch_cap, conv_cap, h_kv * d), dtype=torch.float32))
            self.attn_convs.append(torch.zeros((batch_cap, conv_cap, h), dtype=torch.float32))
            self.mlp_convs.append(torch.zeros((batch_cap, conv_cap, h), dtype=torch.float32))

    def _run_visit(
        self,
        visit_idx: int,
        lid: int,
        hidden: torch.Tensor,
        block_states: torch.Tensor,
        n_blocks: int,
        slot_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        prev_blocks: torch.Tensor | None = None,
        prev_hidden: torch.Tensor | None = None,
        msg_query: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        cfg = self.cfg
        lyr = self.model.layers[lid]
        attn = lyr.self_attn
        is_sl = lyr.is_sliding

        msg_down_w = msg_forget_w = msg_gain_w = None
        if msg_query is not None:
            assert lyr.q_msg_gate is not None and lyr.k_msg_gate is not None and lyr.v_msg_gate is not None
            msg_down_w = torch.stack([lyr.q_msg_gate.down_w, lyr.k_msg_gate.down_w, lyr.v_msg_gate.down_w], dim=0)
            msg_forget_w = torch.stack(
                [lyr.q_msg_gate.forget_w, lyr.k_msg_gate.forget_w, lyr.v_msg_gate.forget_w], dim=0
            )
            msg_gain_w = torch.stack([lyr.q_msg_gate.gain_w, lyr.k_msg_gate.gain_w, lyr.v_msg_gate.gain_w], dim=0)

        # Kernel 1: pre_attn_fused
        q_in, k_in, v_in, mlp_msg = inkling_pre_attn_fused(
            hidden,
            block_states,
            n_blocks=n_blocks,
            attn_res_query=lyr.attn_res_query,
            q_norm_w=lyr.input_norm_w if is_sl else lyr.q_norm_w,
            k_norm_w=None if is_sl else lyr.k_norm_w,
            v_norm_w=None if is_sl else lyr.v_norm_w,
            is_sliding=is_sl,
            prev_blocks=prev_blocks,
            prev_hidden=prev_hidden,
            message_query=msg_query,
            msg_down_w=msg_down_w,
            msg_forget_w=msg_forget_w,
            msg_gain_w=msg_gain_w,
            rms_norm_eps=cfg.rms_norm_eps,
        )

        # Kernel 2: fused BF16/FP32 GEMV for QKV + rel + gate + sink
        if k_in is None:
            k_in = q_in
            v_in = q_in
            fused_w = torch.cat(
                [
                    attn.q_proj.weight,
                    attn.k_proj.weight,
                    attn.v_proj.weight,
                    attn.rel_proj_linear.weight,
                    attn.gate_proj.weight,
                    attn.sink_proj.weight,
                ],
                dim=0,
            )
            fused_out = inkling_bf16_gemv_fused(q_in, fused_w)
            n_q = cfg.num_attention_heads * cfg.head_dim
            n_kv = cfg.num_key_value_heads * cfg.head_dim
            n_rel = cfg.num_attention_heads * cfg.d_rel
            n_h = cfg.num_attention_heads
            o0 = n_q
            o1 = o0 + n_kv
            o2 = o1 + n_kv
            o3 = o2 + n_rel
            o4 = o3 + n_q
            q_raw = fused_out[:, :o0]
            k_raw = fused_out[:, o0:o1]
            v_raw = fused_out[:, o1:o2]
            rel_raw = fused_out[:, o2:o3]
            gate_raw = fused_out[:, o3:o4]
            sinks = fused_out[:, o4 : o4 + n_h]
        else:
            assert v_in is not None
            fused_q_w = torch.cat(
                [
                    attn.q_proj.weight,
                    attn.rel_proj_linear.weight,
                    attn.gate_proj.weight,
                    attn.sink_proj.weight,
                ],
                dim=0,
            )
            fq = inkling_bf16_gemv_fused(q_in, fused_q_w)
            n_q = cfg.num_attention_heads * cfg.head_dim
            n_rel = cfg.num_attention_heads * cfg.d_rel
            n_h = cfg.num_attention_heads
            q_raw = fq[:, :n_q]
            rel_raw = fq[:, n_q : n_q + n_rel]
            gate_raw = fq[:, n_q + n_rel : n_q + n_rel + n_q]
            sinks = fq[:, n_q + n_rel + n_q : n_q + n_rel + n_q + n_h]
            k_raw = inkling_bf16_gemv_fused(k_in, attn.k_proj.weight)
            v_raw = inkling_bf16_gemv_fused(v_in, attn.v_proj.weight)

        if isinstance(attn.k_sconv, Inkling2ExactDynamicShortConv):
            k_w_lag = attn.k_sconv.static_w.reshape(cfg.num_key_value_heads * cfg.head_dim, cfg.conv_kernel_size)
            v_w_lag = attn.v_sconv.static_w.reshape(cfg.num_key_value_heads * cfg.head_dim, cfg.conv_kernel_size)
            k_dyn_w = attn.k_sconv.weight_proj(k_in)
            v_dyn_w = attn.v_sconv.weight_proj(v_in)
        else:
            k_w_lag = attn.k_sconv.w_lag
            v_w_lag = attn.v_sconv.w_lag
            k_dyn_w = None
            v_dyn_w = None

        kv_mode = KV_MODE_UNCOMPRESSED if is_sl else self.global_kv_mode

        # Kernel 3: qkv_sconv_clip_write
        q_ready, rel_ready = inkling_qkv_sconv_clip_write(
            q_raw,
            k_raw,
            v_raw,
            rel_raw,
            attn.q_clip_scale,
            attn.rel_clip_scale,
            k_w_lag,
            v_w_lag,
            self.k_convs[visit_idx],
            self.v_convs[visit_idx],
            self.k_caches[visit_idx],
            self.v_caches[visit_idx],
            slot_ids,
            pos_ids,
            k_dyn_w=k_dyn_w,
            v_dyn_w=v_dyn_w,
            k_scales=self.k_scales[visit_idx],
            v_scales=self.v_scales[visit_idx],
            kv_mode=kv_mode,
            is_sliding=is_sl,
            is_ring_cache=is_sl,
            update_cache=True,
            use_r4_fwht=(not is_sl and self.use_r4_fwht),
            qk_clip_threshold=cfg.qk_l2_clip_threshold,
            rel_clip_threshold=cfg.rel_l2_clip_threshold,
            log_n_floor=cfg.log_scaling_n_floor,
            log_alpha=cfg.log_scaling_alpha,
            rms_norm_eps=cfg.rms_norm_eps,
        )

        # Kernel 4: splitk_attn_gate
        gated_attn = inkling_splitk_attn_gate(
            q_ready,
            rel_ready,
            attn.rel_table,
            sinks,
            self.k_caches[visit_idx],
            self.v_caches[visit_idx],
            slot_ids,
            pos_ids,
            gate_attn=gate_raw,
            k_scales=self.k_scales[visit_idx],
            v_scales=self.v_scales[visit_idx],
            kv_mode=kv_mode,
            sliding_window=cfg.sliding_window_size if is_sl else 0,
            is_ring_cache=is_sl,
            use_r4_fwht=(not is_sl and self.use_r4_fwht),
        )
        attn_out = attn.o_proj(gated_attn)

        # Kernel 5: post_attn_mlp_pre
        mlp_in, residual = inkling_post_attn_mlp_pre(
            attn_out,
            hidden,
            block_states,
            lyr.post_attn_sconv.w_lag,
            self.attn_convs[visit_idx],
            slot_ids,
            pos_ids,
            lyr.mlp_res_query,
            lyr.post_attn_norm_w,
            n_blocks=n_blocks,
            is_block_boundary=lyr.is_block_boundary,
            update_cache=True,
            mlp_msg=mlp_msg,
            mlp_msg_down_w=lyr.mlp_msg_gate.down_w if mlp_msg is not None else None,
            mlp_msg_forget_w=lyr.mlp_msg_gate.forget_w if mlp_msg is not None else None,
            mlp_msg_gain_w=lyr.mlp_msg_gate.gain_w if mlp_msg is not None else None,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        new_n_blocks = n_blocks + (1 if lyr.is_block_boundary else 0)

        mlp_out = lyr.mlp(mlp_in)

        # Kernel 6: post_mlp_res
        new_h = inkling_post_mlp_res(
            mlp_out,
            residual,
            lyr.post_mlp_sconv.w_lag,
            self.mlp_convs[visit_idx],
            slot_ids,
            pos_ids,
            update_cache=True,
        )
        return new_h, new_n_blocks

    @torch.inference_mode()
    def forward_tokens(
        self,
        token_ids: torch.Tensor,
        slot_ids: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run exact 48-visit (or mini 10-visit) forward for M tokens across arbitrary slots."""
        cfg = self.cfg
        m = self.model
        bsz_m = int(token_ids.numel())
        hidden = m.embed(token_ids.reshape(bsz_m)).to(self.dtype)
        max_blocks = cfg.total_visits
        block_states = hidden.new_zeros((bsz_m, max_blocks, cfg.hidden_size))
        n_blocks = 0
        visit_idx = 0

        for lid in range(0, cfg.loop_start):
            hidden, n_blocks = self._run_visit(visit_idx, lid, hidden, block_states, n_blocks, slot_ids, pos_ids)
            visit_idx += 1

        pre_loop_hidden = hidden.clone()
        pre_loop_n_blocks = n_blocks
        pre_loop_blocks = block_states[:, :pre_loop_n_blocks, :].clone()

        for lid in range(cfg.loop_start, cfg.loop_end):
            hidden, n_blocks = self._run_visit(visit_idx, lid, hidden, block_states, n_blocks, slot_ids, pos_ids)
            visit_idx += 1

        for _loop_iter in range(1, cfg.loop_num_passes):
            prev_blocks = block_states[:, pre_loop_n_blocks + 1 : n_blocks, :].clone()
            prev_hidden = hidden.clone()
            hidden = pre_loop_hidden.clone()
            block_states[:, :pre_loop_n_blocks, :].copy_(pre_loop_blocks)
            n_blocks = pre_loop_n_blocks
            for loop_layer_idx, lid in enumerate(range(cfg.loop_start, cfg.loop_end)):
                hidden, n_blocks = self._run_visit(
                    visit_idx,
                    lid,
                    hidden,
                    block_states,
                    n_blocks,
                    slot_ids,
                    pos_ids,
                    prev_blocks=prev_blocks,
                    prev_hidden=prev_hidden,
                    msg_query=m.message_queries[loop_layer_idx],
                )
                visit_idx += 1

        for lid in range(cfg.loop_end, cfg.num_hidden_layers):
            hidden, n_blocks = self._run_visit(visit_idx, lid, hidden, block_states, n_blocks, slot_ids, pos_ids)
            visit_idx += 1

        # Final BlockAttentionResidual + final RMSNorm via Kernel 1!
        h_norm, _, _, _ = inkling_pre_attn_fused(
            hidden,
            block_states,
            n_blocks=n_blocks,
            attn_res_query=m.final_res_query,
            q_norm_w=m.final_norm_w,
            is_sliding=True,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        return m.project_logits(h_norm)


# 2. End-to-end exact CPU parity tests against mate/inkling2_exact.py


def test_full_looped_model_m1_sequential_and_m5_verify_parity() -> None:
    """Verify <1e-4 parity for M=1 sequential decode and M=5 causal verify across all visits."""
    model, cfg = _build_mini_model(seed=23)
    tokens = torch.tensor([5, 12, 31, 7, 19, 44, 2, 18, 9, 27, 3, 50, 14, 22], dtype=torch.long)

    # Exact reference from mate/inkling2_exact.py
    ref_runner = Inkling2ExactRunner(model, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    ref_logits = ref_runner.prefill(tokens.unsqueeze(0), chunk_size=32, return_all_logits=True)[0]

    # Case A: M=1 sequential decode through all 6 fused ops (exercises sliding ring wrap pos>=6 + log_scale pos>=4)
    drv_m1 = _FusedOpsEngineDriver(model, batch_cap=1, max_seq_len=32, dtype=torch.float32)
    got_m1 = []
    for pos in range(tokens.numel()):
        lg = drv_m1.forward_tokens(
            tokens[pos : pos + 1],
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([pos], dtype=torch.int32),
        )
        got_m1.append(lg[0])
    got_m1_t = torch.stack(got_m1, dim=0)
    max_err_m1 = float((got_m1_t - ref_logits).abs().max().item())
    assert max_err_m1 < 1e-4, f"M=1 full looped parity failed: max_err={max_err_m1}"

    # Case B: Prefill 9 tokens (in chunks of 4 + 5) then M=5 causal speculative verify
    drv_m5 = _FusedOpsEngineDriver(model, batch_cap=1, max_seq_len=32, sliding_ring_pad=4, dtype=torch.float32)
    lg_a = drv_m5.forward_tokens(
        tokens[:4],
        torch.zeros(4, dtype=torch.int32),
        torch.arange(0, 4, dtype=torch.int32),
    )
    lg_b = drv_m5.forward_tokens(
        tokens[4:9],
        torch.zeros(5, dtype=torch.int32),
        torch.arange(4, 9, dtype=torch.int32),
    )
    lg_v = drv_m5.forward_tokens(
        tokens[9:14],
        torch.zeros(5, dtype=torch.int32),
        torch.arange(9, 14, dtype=torch.int32),
    )
    got_m5_t = torch.cat([lg_a, lg_b, lg_v], dim=0)
    max_err_m5 = float((got_m5_t - ref_logits).abs().max().item())
    assert max_err_m5 < 1e-4, f"M=5 causal verify parity failed: max_err={max_err_m5}"


def test_full_looped_model_b8_batched_decode_parity() -> None:
    """Verify <1e-4 parity for B=8 batched decode with distinct slot histories."""
    model, cfg = _build_mini_model(seed=41)
    bsz = 8
    g = torch.Generator().manual_seed(99)
    # Distinct prefix lengths [1..8] across 8 slots + 4 batched decode steps each
    prompts = [torch.randint(0, cfg.unpadded_vocab_size, (1 + b,), generator=g) for b in range(bsz)]
    decode_steps = torch.randint(0, cfg.unpadded_vocab_size, (bsz, 4), generator=g)

    # 8 independent Inkling2ExactRunner references
    ref_runners = [
        Inkling2ExactRunner(model, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
        for _ in range(bsz)
    ]
    ref_step_logits: list[list[torch.Tensor]] = [[] for _ in range(4)]
    for b in range(bsz):
        ref_runners[b].prefill(prompts[b].unsqueeze(0), chunk_size=32)
        for s in range(4):
            pos = int(prompts[b].numel()) + s
            lg = ref_runners[b].decode_one(int(decode_steps[b, s].item()), pos)
            ref_step_logits[s].append(lg[0])

    # Single batched driver with B=8 slots
    drv = _FusedOpsEngineDriver(model, batch_cap=bsz, max_seq_len=32, sliding_ring_pad=8, dtype=torch.float32)
    for b in range(bsz):
        p_len = int(prompts[b].numel())
        drv.forward_tokens(
            prompts[b],
            torch.full((p_len,), b, dtype=torch.int32),
            torch.arange(0, p_len, dtype=torch.int32),
        )

    for s in range(4):
        tok_b = decode_steps[:, s]
        slot_b = torch.arange(0, bsz, dtype=torch.int32)
        pos_b = torch.tensor([int(prompts[b].numel()) + s for b in range(bsz)], dtype=torch.int32)
        got_b = drv.forward_tokens(tok_b, slot_b, pos_b)
        ref_b = torch.stack(ref_step_logits[s], dim=0)
        max_err = float((got_b - ref_b).abs().max().item())
        assert max_err < 1e-4, f"B=8 step {s} parity failed: max_err={max_err}"


# 3. Per-op unit tests: BF16 GEMV, pre_attn, post_attn, post_mlp, FP8 & R4KV


@pytest.mark.parametrize("batch_m", [1, 4, 5, 8, 9, 16, 64])
def test_bf16_gemv_fused_shapes_and_parity(batch_m: int) -> None:
    torch.manual_seed(100 + batch_m)
    k_in = 128
    n_out = 264
    x = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    w = torch.randn((n_out, k_in), dtype=torch.bfloat16) * 0.25
    bias = torch.randn((n_out,), dtype=torch.bfloat16) * 0.1

    y = inkling_bf16_gemv_fused(x, w, bias=bias)
    y_ref = F.linear(x.float(), w.float(), bias.float()).to(torch.bfloat16)
    assert y.shape == (batch_m, n_out)
    assert y.dtype == torch.bfloat16
    assert float((y.float() - y_ref.float()).abs().max().item()) < 1e-4

    if batch_m == 1:
        y1d = inkling_bf16_gemv_fused(x[0], w)
        y1d_ref = F.linear(x[0].float(), w.float()).to(torch.bfloat16)
        assert y1d.shape == (n_out,)
        assert float((y1d.float() - y1d_ref.float()).abs().max().item()) < 1e-4


@pytest.mark.parametrize("is_sliding", [True, False])
@pytest.mark.parametrize("has_messages", [False, True])
def test_pre_attn_fused_all_layer_modes(is_sliding: bool, has_messages: bool) -> None:
    torch.manual_seed(200 + int(is_sliding) * 10 + int(has_messages))
    bsz_m, n_blk, h, r = 5, 3, 64, 16
    eps = 1e-6

    hidden = torch.randn(bsz_m, h)
    # Pre-allocated block_states with extra capacity to verify n_blocks slicing
    block_states = torch.randn(bsz_m, n_blk + 2, h)
    attn_q = torch.randn(h) * 0.2 if is_sliding else torch.randn(3, h) * 0.2
    q_nw = torch.randn(h) * 0.1 + 1.0
    k_nw = None if is_sliding else (torch.randn(h) * 0.1 + 1.0)
    v_nw = None if is_sliding else (torch.randn(h) * 0.1 + 1.0)

    prev_blocks = torch.randn(bsz_m, 2, h) if has_messages else None
    prev_hidden = torch.randn(bsz_m, h) if has_messages else None
    msg_q = torch.randn(4, h) * 0.2 if has_messages else None
    gates = (
        [
            Inkling2ExactMessageGate(
                torch.randn(r, 2 * h) * 0.2,
                torch.randn(h, r) * 0.2,
                torch.randn(h, r) * 0.2,
            )
            for _ in range(3)
        ]
        if has_messages
        else None
    )

    q_out, k_out, v_out, mlp_msg = inkling_pre_attn_fused(
        hidden,
        block_states,
        n_blocks=n_blk,
        attn_res_query=attn_q,
        q_norm_w=q_nw,
        k_norm_w=k_nw,
        v_norm_w=v_nw,
        is_sliding=is_sliding,
        prev_blocks=prev_blocks,
        prev_hidden=prev_hidden,
        message_query=msg_q,
        msg_down_w=torch.stack([g.down_w for g in gates], dim=0) if gates else None,
        msg_forget_w=torch.stack([g.forget_w for g in gates], dim=0) if gates else None,
        msg_gain_w=torch.stack([g.gain_w for g in gates], dim=0) if gates else None,
        rms_norm_eps=eps,
    )

    # Independent check against mate/inkling2_exact.py primitives
    active_blks = block_states[:, :n_blk, :].unsqueeze(0)
    h_3d = hidden.unsqueeze(0)
    if has_messages:
        assert prev_blocks is not None and prev_hidden is not None and msg_q is not None and gates is not None
        qm, km, vm, mm_ref = _block_attn_res(msg_q, prev_blocks.unsqueeze(0), prev_hidden.unsqueeze(0), eps=eps)
        assert mlp_msg is not None
        assert float((mlp_msg - mm_ref[0]).abs().max().item()) < 1e-5
    else:
        assert mlp_msg is None
        qm = km = vm = None

    if is_sliding:
        h_in = _block_attn_res(attn_q, active_blks, h_3d, eps=eps)[0]
        if not has_messages:
            assert k_out is None and v_out is None
            q_ref = _weighted_rms_norm(h_in, q_nw, eps)[0]
            assert float((q_out - q_ref).abs().max().item()) < 1e-5
        else:
            assert k_out is not None and v_out is not None and gates is not None
            assert qm is not None and km is not None and vm is not None
            q_ref = _weighted_rms_norm(gates[0](h_in, qm), q_nw, eps)[0]
            k_ref = _weighted_rms_norm(gates[1](h_in, km), q_nw, eps)[0]
            v_ref = _weighted_rms_norm(gates[2](h_in, vm), q_nw, eps)[0]
            assert float((q_out - q_ref).abs().max().item()) < 1e-5
            assert float((k_out - k_ref).abs().max().item()) < 1e-5
            assert float((v_out - v_ref).abs().max().item()) < 1e-5
    else:
        assert k_out is not None and v_out is not None and k_nw is not None and v_nw is not None
        qh, kh, vh = _block_attn_res(attn_q, active_blks, h_3d, eps=eps)
        if has_messages:
            assert gates is not None and qm is not None and km is not None and vm is not None
            qh = gates[0](qh, qm)
            kh = gates[1](kh, km)
            vh = gates[2](vh, vm)
        assert float((q_out - _weighted_rms_norm(qh, q_nw, eps)[0]).abs().max().item()) < 1e-5
        assert float((k_out - _weighted_rms_norm(kh, k_nw, eps)[0]).abs().max().item()) < 1e-5
        assert float((v_out - _weighted_rms_norm(vh, v_nw, eps)[0]).abs().max().item()) < 1e-5


@pytest.mark.parametrize("is_block_boundary", [False, True])
@pytest.mark.parametrize("with_msg", [False, True])
def test_post_attn_mlp_pre_and_post_mlp_res_parity(is_block_boundary: bool, with_msg: bool) -> None:
    torch.manual_seed(300 + int(is_block_boundary) * 10 + int(with_msg))
    bsz_m, n_blk, h, r, k_sz = 5, 2, 48, 12, 4
    eps = 1e-6

    attn_sconv = Inkling2ExactStaticShortConv(torch.randn(h, 1, k_sz) * 0.2)
    mlp_sconv = Inkling2ExactStaticShortConv(torch.randn(h, 1, k_sz) * 0.2)
    mlp_res_q = torch.randn(h) * 0.2
    post_attn_nw = torch.randn(h) * 0.1 + 1.0
    mlp_gate = (
        Inkling2ExactMessageGate(torch.randn(r, 2 * h) * 0.2, torch.randn(h, r) * 0.2, torch.randn(h, r) * 0.2)
        if with_msg
        else None
    )

    attn_out = torch.randn(bsz_m, h)
    block_res = torch.randn(bsz_m, h)
    mlp_out = torch.randn(bsz_m, h)
    mlp_msg = torch.randn(bsz_m, h) if with_msg else None

    # Pre-allocated block_states with room for boundary write
    blk_states = torch.randn(bsz_m, n_blk + 2, h)
    blk_orig = blk_states[:, :n_blk, :].clone()

    # Exact Inkling2ExactDecoderLayer reference
    a_hist = Inkling2ConvHistory(h, k_sz, history_cap=32, device=torch.device("cpu"))
    m_hist = Inkling2ConvHistory(h, k_sz, history_cap=32, device=torch.device("cpu"))
    a_conv_ref = attn_sconv(attn_out.unsqueeze(0), a_hist, 0, update=True)[0]
    if is_block_boundary:
        res_ref = a_conv_ref.float()
        blk_mlp_ref = torch.cat([blk_orig.unsqueeze(0), block_res.unsqueeze(0).unsqueeze(-2)], dim=-2)
    else:
        res_ref = block_res.float() + a_conv_ref.float()
        blk_mlp_ref = blk_orig.unsqueeze(0)
    h_mlp_ref = _block_attn_res(mlp_res_q, blk_mlp_ref, res_ref.unsqueeze(0), eps=eps)[0]
    if mlp_gate is not None and mlp_msg is not None:
        h_mlp_ref = mlp_gate(h_mlp_ref, mlp_msg.unsqueeze(0))
    mlp_in_ref = _weighted_rms_norm(h_mlp_ref, post_attn_nw, eps)[0]
    m_conv_ref = mlp_sconv(mlp_out.unsqueeze(0), m_hist, 0, update=True)[0]
    final_ref = res_ref + m_conv_ref.float()

    # Fused ops 5 & 6
    a_buf = torch.zeros((1, 32, h), dtype=torch.float32)
    m_buf = torch.zeros((1, 32, h), dtype=torch.float32)
    slot_ids = torch.zeros(bsz_m, dtype=torch.int32)
    pos_ids = torch.arange(bsz_m, dtype=torch.int32)

    mlp_in_got, res_got = inkling_post_attn_mlp_pre(
        attn_out,
        block_res,
        blk_states,
        attn_sconv.w_lag,
        a_buf,
        slot_ids,
        pos_ids,
        mlp_res_q,
        post_attn_nw,
        n_blocks=n_blk,
        is_block_boundary=is_block_boundary,
        update_cache=True,
        mlp_msg=mlp_msg,
        mlp_msg_down_w=mlp_gate.down_w if mlp_gate is not None else None,
        mlp_msg_forget_w=mlp_gate.forget_w if mlp_gate is not None else None,
        mlp_msg_gain_w=mlp_gate.gain_w if mlp_gate is not None else None,
        rms_norm_eps=eps,
    )
    if is_block_boundary:
        assert torch.allclose(blk_states[:, n_blk, :], block_res, atol=1e-6)
    assert float((mlp_in_got - mlp_in_ref).abs().max().item()) < 1e-5
    assert float((res_got - res_ref).abs().max().item()) < 1e-5

    final_got = inkling_post_mlp_res(
        mlp_out,
        res_got,
        mlp_sconv.w_lag,
        m_buf,
        slot_ids,
        pos_ids,
        update_cache=True,
    )
    assert float((final_got - final_ref).abs().max().item()) < 1e-5


@pytest.mark.parametrize(
    "kv_mode,use_r4_fwht",
    [
        (KV_MODE_UNCOMPRESSED, False),
        (KV_MODE_FP8_E4M3, False),
        (KV_MODE_R4KV_4BIT, False),
        (KV_MODE_R4KV_4BIT, True),
    ],
)
def test_global_kv_modes_d128_and_transposed_rel_table(kv_mode: int, use_r4_fwht: bool) -> None:
    """Verify D=128 global attention across BF16, FP8 E4M3, and R4KV 4-bit (with and without FWHT)."""
    torch.manual_seed(500 + kv_mode * 10 + int(use_r4_fwht))
    h_q, h_kv, d, d_rel, rel_ext, k_sz = 6, 2, 128, 16, 12, 4
    seq_len = 18

    q_clip = torch.randn(h_q, d) * 0.1 + 1.0
    rel_clip = torch.randn(h_q, d_rel) * 0.1 + 1.0
    rel_table = torch.randn(d_rel, rel_ext) * 0.15
    k_w = torch.randn(h_kv * d, k_sz) * 0.15
    v_w = torch.randn(h_kv * d, k_sz) * 0.15

    q_seq = torch.randn(seq_len, h_q, d) * 0.4
    k_seq = torch.randn(seq_len, h_kv, d) * 0.4
    v_seq = torch.randn(seq_len, h_kv, d) * 0.4
    rel_seq = torch.randn(seq_len, h_q, d_rel) * 0.4
    dyn_k = torch.randn(seq_len, h_kv, k_sz) * 0.1
    dyn_v = torch.randn(seq_len, h_kv, k_sz) * 0.1
    sinks = torch.randn(seq_len, h_q) * 0.3
    gate = torch.randn(seq_len, h_q, d) * 0.5

    # Exact FP32 baseline
    k_ref_cache = torch.zeros((1, h_kv, seq_len, d), dtype=torch.float32)
    v_ref_cache = torch.zeros((1, h_kv, seq_len, d), dtype=torch.float32)
    k_cb_ref = torch.zeros((1, 32, h_kv * d), dtype=torch.float32)
    v_cb_ref = torch.zeros((1, 32, h_kv * d), dtype=torch.float32)
    slot_all = torch.zeros(seq_len, dtype=torch.int32)
    pos_all = torch.arange(seq_len, dtype=torch.int32)

    q_ref_out, rel_ref_out = inkling_qkv_sconv_clip_write(
        q_seq, k_seq, v_seq, rel_seq, q_clip, rel_clip, k_w, v_w,
        k_cb_ref, v_cb_ref, k_ref_cache, v_ref_cache, slot_all, pos_all,
        k_dyn_w=dyn_k, v_dyn_w=dyn_v, kv_mode=KV_MODE_UNCOMPRESSED,
        is_sliding=False, is_ring_cache=False, log_n_floor=8,
    )
    out_ref = inkling_splitk_attn_gate(
        q_ref_out, rel_ref_out, rel_table, sinks, k_ref_cache, v_ref_cache,
        slot_all, pos_all, gate_attn=gate, kv_mode=KV_MODE_UNCOMPRESSED,
        sliding_window=0, is_ring_cache=False,
    )

    # Target KV mode
    if kv_mode == KV_MODE_UNCOMPRESSED:
        k_cache = torch.zeros((1, h_kv, seq_len, d), dtype=torch.float32)
        v_cache = torch.zeros((1, h_kv, seq_len, d), dtype=torch.float32)
        k_sc = v_sc = None
    elif kv_mode == KV_MODE_FP8_E4M3:
        k_cache = torch.zeros((1, h_kv, seq_len, d), dtype=torch.uint8)
        v_cache = torch.zeros((1, h_kv, seq_len, d), dtype=torch.uint8)
        k_sc = torch.ones((1, h_kv, seq_len, d // 32), dtype=torch.float16)
        v_sc = torch.ones((1, h_kv, seq_len, d // 32), dtype=torch.float16)
    else:
        k_cache = torch.zeros((1, h_kv, seq_len, d // 2), dtype=torch.uint8)
        v_cache = torch.zeros((1, h_kv, seq_len, d // 2), dtype=torch.uint8)
        k_sc = torch.ones((1, h_kv, seq_len, d // 32), dtype=torch.float16)
        v_sc = torch.ones((1, h_kv, seq_len, d // 32), dtype=torch.float16)

    k_cb = torch.zeros((1, 32, h_kv * d), dtype=torch.float32)
    v_cb = torch.zeros((1, 32, h_kv * d), dtype=torch.float32)

    q_got, rel_got = inkling_qkv_sconv_clip_write(
        q_seq, k_seq, v_seq, rel_seq, q_clip, rel_clip, k_w, v_w,
        k_cb, v_cb, k_cache, v_cache, slot_all, pos_all,
        k_dyn_w=dyn_k, v_dyn_w=dyn_v, k_scales=k_sc, v_scales=v_sc,
        kv_mode=kv_mode, is_sliding=False, is_ring_cache=False,
        use_r4_fwht=use_r4_fwht, log_n_floor=8,
    )
    out_got = inkling_splitk_attn_gate(
        q_got, rel_got, rel_table.transpose(0, 1).contiguous(), sinks, k_cache, v_cache,
        slot_all, pos_all, gate_attn=gate, k_scales=k_sc, v_scales=v_sc,
        kv_mode=kv_mode, sliding_window=0, is_ring_cache=False,
        rel_table_transposed=True, use_r4_fwht=use_r4_fwht,
    )

    cos = F.cosine_similarity(out_got.reshape(-1), out_ref.reshape(-1), dim=0).item()
    if kv_mode == KV_MODE_UNCOMPRESSED:
        assert float((out_got - out_ref).abs().max().item()) < 1e-5
    elif kv_mode == KV_MODE_FP8_E4M3:
        assert cos > 0.999, f"FP8 E4M3 attention cosine too low: {cos}"
    else:
        assert cos > 0.99, f"R4KV 4-bit (fwht={use_r4_fwht}) attention cosine too low: {cos}"


def test_inkling_cuda_optimized_kernel_invariants() -> None:
    """Verify Pass 4 fused MessageGate, FP8 GEMV/QKV3, grouped-slot attention, wide R4KV, and M=1..8 parity invariants."""
    cu_text = _INKLING_CU.read_text(encoding="ascii")
    for sym in (
        "acquire_ink_workspace",
        "acquire_ink_msg_tc_workspace",
        "acquire_ink_fp8_act_workspace",
        "acquire_ink_router_ws",
        "cudaStreamIsCapturing",
        "inkling_pre_attn_msg_stage1_kernel",
        "inkling_post_attn_msg_stage1_kernel",
        "inkling_msg_gate_down_kernel",
        "inkling_msg_gate_up_kernel",
        "inkling_msg_gate_rmsnorm_kernel",
        "inkling_msg_gate_fused_small_m_kernel",
        "inkling_msg_gate_apply_rmsnorm_kernel",
        "inkling_bf16_gemv_qkv3_vec_kernel",
        "inkling_fp8_gemv_vec16_kernel",
        "inkling_fp8_gemv_qkv3_vec16_kernel",
        "inkling_quantize_bf16_to_fp8_rowwise_kernel",
        "inkling_router_logits_small_m_kernel",
        "inkling_router_topk_select_kernel",
        "inkling_router_fused_small_m_kernel",
        "inkling_splitk_attn_gqa_d128_kernel",
        "inkling_splitk_attn_gqa_d128_grouped_slot_kernel",
        "ink_r4kv_load_block8",
        "ink_prepare_row_strided",
        "ink_ld_acquire_gpu_s32",
        "cvt.rn.f16x2.e4m3x2",
        "slots_grouped",
        "max_tokens_per_slot",
        "at::bmm_out",
        "at::_scaled_mm_out",
        "exp2f(",
    ):
        assert sym in cu_text, f"expected optimized symbol {sym} missing from mate_inkling_engine.cu"

    # M=1 GEMV must accumulate sequentially without split accumulators to stay bit-exact with M=2..8.
    assert "acc0_b" not in cu_text
    assert "acc1_b" not in cu_text
    # FP8 decode must be branchless PTX/SWAR with zero __constant__ lookup tables.
    assert "__constant__" not in cu_text


def test_fused_runner_bf16_msg_gates_and_splitk_heuristics() -> None:
    """Verify BF16 MessageGate caching, fused K/V dyn weights, split-K heuristics, and end-to-end CPU parity."""
    model_bf16, cfg = _build_mini_model(seed=61)
    model_bf16 = model_bf16.to(dtype=torch.bfloat16)
    runner_bf16 = Inkling2FusedRunner(
        model_bf16,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    for lid in range(cfg.loop_start, cfg.loop_end):
        lc = runner_bf16._layer_cache[lid]
        for key in (
            "msg_down_3",
            "msg_forget_3",
            "msg_gain_3",
            "mlp_msg_down_w",
            "mlp_msg_forget_w",
            "mlp_msg_gain_w",
        ):
            assert lc[key] is not None
            assert lc[key].dtype == torch.bfloat16

    n_kv = cfg.num_key_value_heads * cfg.head_dim
    n_dyn = cfg.num_key_value_heads * cfg.conv_kernel_size
    for lid in range(cfg.num_hidden_layers):
        lc = runner_bf16._layer_cache[lid]
        if cfg.is_sliding(lid):
            assert lc["k_proj_w_fused"] is None
            assert lc["v_proj_w_fused"] is None
        else:
            assert lc["k_proj_w_fused"] is not None
            assert lc["v_proj_w_fused"] is not None
            assert lc["k_proj_w_fused"].shape == (n_kv + n_dyn, cfg.hidden_size)
            assert lc["v_proj_w_fused"].shape == (n_kv + n_dyn, cfg.hidden_size)

    # Mini cfg has sliding_window_size=6 <= 64, so sliding splits stay at 1.
    for m_val in (1, 5, 8, 32):
        assert runner_bf16._choose_sliding_splits(m_val, kv_len_hint=1024) == 1
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=32) == 1

    # Global split-K must be identical across all m in 1..8 for M=1..8 bit-exact reduction parity:
    # S=1 at d<=64, S=4 at d<=256, S=8 at d<=1024, scaling up to S=256 at 1M.
    for m_val in (1, 2, 5, 8):
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=1048576) == 256
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=254000) == 128
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=32768) == 64
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=8192) == 32
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=2048) == 16
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=1024) == 8
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=512) == 8
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=256) == 4
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=128) == 4
    assert runner_bf16._choose_global_splits(9, kv_len_hint=8192) == 4
    assert runner_bf16._choose_global_splits(9, kv_len_hint=2048) == 2
    assert runner_bf16._choose_global_splits(9, kv_len_hint=384) == 1
    for m_val in (16, 32, 320):
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=8192) == 4
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=384) == 4
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=256) == 4
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=160) == 2
        assert runner_bf16._choose_global_splits(m_val, kv_len_hint=64) == 1

    # Check sliding split heuristic under full 1024 sliding window config.
    stub_runner = object.__new__(Inkling2FusedRunner)
    stub_runner.cfg = Inkling2ExactConfig()
    stub_runner.max_seq_len = 262144
    for m_val in (1, 5, 8):
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=1024) == 8
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=512) == 8
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=256) == 4
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=128) == 4
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=32) == 1
    assert stub_runner._choose_sliding_splits(9, kv_len_hint=1024) == 1
    for m_val in (16, 64, 320):
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=1024) == 4
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=384) == 4
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=160) == 2
        assert stub_runner._choose_sliding_splits(m_val, kv_len_hint=64) == 1

    # Exercise BF16 fused QKV3 + fused dyn proj path end-to-end on CPU.
    tokens = torch.tensor([[3, 14, 27, 8, 19, 41, 5, 22, 11, 33]], dtype=torch.long)
    got_bf16 = runner_bf16.prefill(tokens, chunk_size=16, return_all_logits=True)
    assert got_bf16.shape == (1, 10, cfg.unpadded_vocab_size)
    assert torch.isfinite(got_bf16).all()

    # End-to-end FP32 parity for Inkling2FusedRunner using cached mlp_msg_* weights and split-K path.
    model, _ = _build_mini_model(seed=61)
    runner_f32 = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_cuda_graph=False,
    )
    ref_runner = Inkling2ExactRunner(model, max_seq_len=32, device=torch.device("cpu"), dtype=torch.float32)
    ref_logits = ref_runner.prefill(tokens, chunk_size=16, return_all_logits=True)
    got_logits = runner_f32.prefill(tokens, chunk_size=16, return_all_logits=True)
    max_err = float((got_logits - ref_logits).abs().max().item())
    assert max_err < 1e-4, f"Inkling2FusedRunner prefill parity failed: max_err={max_err}"


@pytest.mark.parametrize("batch_m", [1, 5, 8, 9, 32])
def test_bf16_gemv_qkv3_shapes_and_parity(batch_m: int) -> None:
    torch.manual_seed(600 + batch_m)
    k_in = 128
    n_q, n_k, n_v = 200, 72, 88
    q_in = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    k_in_t = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    v_in = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    w_q = torch.randn((n_q, k_in), dtype=torch.bfloat16) * 0.25
    w_k = torch.randn((n_k, k_in), dtype=torch.bfloat16) * 0.25
    w_v = torch.randn((n_v, k_in), dtype=torch.bfloat16) * 0.25

    out_q, out_k, out_v = inkling_bf16_gemv_qkv3(q_in, w_q, k_in_t, w_k, v_in, w_v)
    ref_q = inkling_bf16_gemv_fused(q_in, w_q)
    ref_k = inkling_bf16_gemv_fused(k_in_t, w_k)
    ref_v = inkling_bf16_gemv_fused(v_in, w_v)

    assert out_q.shape == (batch_m, n_q) and out_q.dtype == torch.bfloat16
    assert out_k.shape == (batch_m, n_k) and out_k.dtype == torch.bfloat16
    assert out_v.shape == (batch_m, n_v) and out_v.dtype == torch.bfloat16
    assert float((out_q.float() - ref_q.float()).abs().max().item()) < 1e-4
    assert float((out_k.float() - ref_k.float()).abs().max().item()) < 1e-4
    assert float((out_v.float() - ref_v.float()).abs().max().item()) < 1e-4

    if batch_m == 1:
        oq1, ok1, ov1 = inkling_bf16_gemv_qkv3(q_in[0], w_q, k_in_t[0], w_k, v_in[0], w_v)
        assert oq1.shape == (n_q,) and ok1.shape == (n_k,) and ov1.shape == (n_v,)
        assert torch.equal(oq1, out_q[0])
        assert torch.equal(ok1, out_k[0])
        assert torch.equal(ov1, out_v[0])


@pytest.mark.parametrize("batch_m", [1, 5, 8, 9, 64])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("renorm", [True, False])
def test_inkling_router_topk_parity_and_determinism(batch_m: int, use_bias: bool, renorm: bool) -> None:
    torch.manual_seed(700 + batch_m * 10 + int(use_bias) * 2 + int(renorm))
    h_dim = 128
    n_exp = 32
    top_k = 8
    route_scale = 8.0

    x = torch.randn((batch_m, h_dim), dtype=torch.bfloat16) * 0.3
    gate_w = torch.randn((n_exp, h_dim), dtype=torch.bfloat16) * 0.3
    bias = (torch.randn((n_exp,), dtype=torch.float32) * 0.2) if use_bias else None

    ids, weights = inkling_router_topk(
        x,
        gate_w,
        bias,
        top_k=top_k,
        route_scale=route_scale,
        renorm=renorm,
    )
    assert ids.shape == (batch_m, top_k) and ids.dtype == torch.int32
    assert weights.shape == (batch_m, top_k) and weights.dtype == torch.float32

    logits_ref = F.linear(x.float(), gate_w.float())
    sig_ref = torch.sigmoid(logits_ref)
    sel_ref = sig_ref + bias.unsqueeze(0) if bias is not None else sig_ref
    _, order = torch.sort(sel_ref, dim=-1, descending=True, stable=True)
    ref_ids = order[:, :top_k].to(torch.int32)
    ref_w = torch.gather(sig_ref, dim=-1, index=ref_ids.long())
    if renorm:
        ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    ref_w = ref_w * route_scale

    assert torch.equal(ids, ref_ids)
    assert float((weights - ref_w).abs().max().item()) < 1e-5

    if batch_m == 5:
        ids1, w1 = inkling_router_topk(
            x[0:1],
            gate_w,
            bias,
            top_k=top_k,
            route_scale=route_scale,
            renorm=renorm,
        )
        assert torch.equal(ids[0:1], ids1)
        assert torch.allclose(weights[0:1], w1, atol=1e-6)

    # Explicit tie-break test: identical rows in gate_w must select lowest expert IDs [0..top_k-1].
    if batch_m == 1 and not use_bias and renorm:
        tied_w = torch.zeros((n_exp, h_dim), dtype=torch.bfloat16)
        tied_ids, tied_w_out = inkling_router_topk(x, tied_w, None, top_k=top_k, route_scale=route_scale, renorm=True)
        expected_ids = torch.arange(top_k, dtype=torch.int32).unsqueeze(0)
        assert torch.equal(tied_ids, expected_ids)
        assert float((tied_w_out - (route_scale / float(top_k))).abs().max().item()) < 1e-6


def test_slots_grouped_and_max_tokens_per_slot_multislot_parity() -> None:
    """Verify slots_grouped=True and max_tokens_per_slot match the general path when M > conv_cap - K_conv."""
    torch.manual_seed(801)
    bsz, w_len = 8, 5
    m_tot = bsz * w_len  # 40 > conv_cap - K_conv = 12, while w_len=5 <= 12
    conv_cap, k_sz = 16, 4
    h_q, h_kv, d, d_rel, h_dim = 4, 2, 16, 4, 32

    slot_ids = torch.arange(bsz, dtype=torch.int32).unsqueeze(1).expand(bsz, w_len).reshape(-1).contiguous()
    base_pos = torch.tensor([0, 2, 5, 7, 1, 9, 3, 6], dtype=torch.int32)
    pos_ids = (base_pos.unsqueeze(1) + torch.arange(w_len, dtype=torch.int32).unsqueeze(0)).reshape(-1).contiguous()

    q_raw = torch.randn(m_tot, h_q, d) * 0.3
    k_raw = torch.randn(m_tot, h_kv, d) * 0.3
    v_raw = torch.randn(m_tot, h_kv, d) * 0.3
    rel_raw = torch.randn(m_tot, h_q, d_rel) * 0.3
    q_clip = torch.randn(h_q, d) * 0.1 + 1.0
    rel_clip = torch.randn(h_q, d_rel) * 0.1 + 1.0
    k_w = torch.randn(h_kv * d, k_sz) * 0.15
    v_w = torch.randn(h_kv * d, k_sz) * 0.15

    k_cb_a = torch.randn(bsz, conv_cap, h_kv * d) * 0.1
    v_cb_a = torch.randn(bsz, conv_cap, h_kv * d) * 0.1
    k_cb_b = k_cb_a.clone()
    v_cb_b = v_cb_a.clone()
    k_cache_a = torch.zeros(bsz, h_kv, 32, d)
    v_cache_a = torch.zeros(bsz, h_kv, 32, d)
    k_cache_b = k_cache_a.clone()
    v_cache_b = v_cache_a.clone()

    qa, ra = inkling_qkv_sconv_clip_write(
        q_raw, k_raw, v_raw, rel_raw, q_clip, rel_clip, k_w, v_w,
        k_cb_a, v_cb_a, k_cache_a, v_cache_a, slot_ids, pos_ids,
        kv_mode=KV_MODE_UNCOMPRESSED, is_sliding=False, is_ring_cache=False,
        slots_grouped=False, max_tokens_per_slot=0,
    )
    qb, rb = inkling_qkv_sconv_clip_write(
        q_raw, k_raw, v_raw, rel_raw, q_clip, rel_clip, k_w, v_w,
        k_cb_b, v_cb_b, k_cache_b, v_cache_b, slot_ids, pos_ids,
        kv_mode=KV_MODE_UNCOMPRESSED, is_sliding=False, is_ring_cache=False,
        slots_grouped=True, max_tokens_per_slot=w_len,
    )
    assert torch.allclose(qa, qb, atol=1e-6)
    assert torch.allclose(ra, rb, atol=1e-6)
    assert torch.allclose(k_cache_a, k_cache_b, atol=1e-6)
    assert torch.allclose(v_cache_a, v_cache_b, atol=1e-6)
    assert torch.allclose(k_cb_a, k_cb_b, atol=1e-6)
    assert torch.allclose(v_cb_a, v_cb_b, atol=1e-6)

    attn_out = torch.randn(m_tot, h_dim) * 0.3
    block_res = torch.randn(m_tot, h_dim) * 0.3
    blk_a = torch.randn(m_tot, 4, h_dim) * 0.2
    blk_b = blk_a.clone()
    sconv_w = torch.randn(h_dim, k_sz) * 0.15
    a_cb_a = torch.randn(bsz, conv_cap, h_dim) * 0.1
    a_cb_b = a_cb_a.clone()
    mlp_q = torch.randn(h_dim) * 0.2
    norm_w = torch.randn(h_dim) * 0.1 + 1.0

    mi_a, res_a = inkling_post_attn_mlp_pre(
        attn_out, block_res, blk_a, sconv_w, a_cb_a, slot_ids, pos_ids, mlp_q, norm_w,
        n_blocks=2, is_block_boundary=False, slots_grouped=False, max_tokens_per_slot=0,
    )
    mi_b, res_b = inkling_post_attn_mlp_pre(
        attn_out, block_res, blk_b, sconv_w, a_cb_b, slot_ids, pos_ids, mlp_q, norm_w,
        n_blocks=2, is_block_boundary=False, slots_grouped=True, max_tokens_per_slot=w_len,
    )
    assert torch.allclose(mi_a, mi_b, atol=1e-6)
    assert torch.allclose(res_a, res_b, atol=1e-6)
    assert torch.allclose(a_cb_a, a_cb_b, atol=1e-6)

    mlp_out = torch.randn(m_tot, h_dim) * 0.3
    m_cb_a = torch.randn(bsz, conv_cap, h_dim) * 0.1
    m_cb_b = m_cb_a.clone()
    out_a = inkling_post_mlp_res(
        mlp_out, res_a, sconv_w, m_cb_a, slot_ids, pos_ids,
        slots_grouped=False, max_tokens_per_slot=0,
    )
    out_b = inkling_post_mlp_res(
        mlp_out, res_b, sconv_w, m_cb_b, slot_ids, pos_ids,
        slots_grouped=True, max_tokens_per_slot=w_len,
    )
    assert torch.allclose(out_a, out_b, atol=1e-6)
    assert torch.allclose(m_cb_a, m_cb_b, atol=1e-6)


def test_run_inkling_fused_batch_gpu_clamps_finished_slots_old_pos() -> None:
    """Verify finished slots in batched DSpark clamp old_pos and crop_gpu below total_cap - w_len - 1."""
    model, cfg = _build_mini_model(seed=91)
    max_seq_len = 28
    runner = Inkling2FusedRunner(
        model,
        max_batch_size=2,
        max_seq_len=max_seq_len,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_cuda_graph=False,
    )

    class _AsymmetricStubDrafter:
        def __init__(self, vocab: int) -> None:
            self.vocab = vocab
            self.seen_pos_max: list[int] = []
            self.seen_crop_max: list[int] = []
            self.config = type("Cfg", (), {"target_layer_ids": (1, 3)})()

        def reset_gpu(self) -> None:
            pass

        def append_context_gpu(self, taps: torch.Tensor, positions_gpu: torch.Tensor, expected_batch: int) -> None:
            assert int(positions_gpu.max().item()) < max_seq_len

        def crop_gpu(self, lengths: torch.Tensor) -> None:
            self.seen_crop_max.append(int(lengths.max().item()))

        def draft_block_gpu(
            self,
            anchor_b: torch.Tensor,
            *,
            pos_t: torch.Tensor,
            num_draft_tokens: int,
            block_len: int,
            temperature: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            self.seen_pos_max.append(int(pos_t.max().item()))
            bsz = int(anchor_b.shape[0])
            draft_ids = torch.zeros((bsz, num_draft_tokens), dtype=torch.int64, device=anchor_b.device)
            draft_logits = torch.zeros((bsz, num_draft_tokens, self.vocab), dtype=torch.float32, device=anchor_b.device)
            return draft_ids, draft_logits

    prompts = [[3, 10, 21, 7], [5, 11, 19, 2]]
    spec_k = 3
    w_len = spec_k + 1
    max_new_tokens = 12
    total_cap = max(len(p) for p in prompts) + max_new_tokens + w_len + 8
    max_pos_cap = min(total_cap, max_seq_len) - w_len - 1
    drafter = _AsymmetricStubDrafter(cfg.unpadded_vocab_size)

    res = run_inkling_fused_batch_gpu(
        runner,
        prompts,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        drafter=drafter,
        spec_k=spec_k,
        prefill_chunk=8,
    )
    assert res["used_dspark"] is True
    assert drafter.seen_pos_max
    assert max(drafter.seen_pos_max) <= max_pos_cap
    assert max(drafter.seen_crop_max) <= max_pos_cap


@pytest.mark.parametrize("batch_m", [1, 5, 8, 9, 32])
@pytest.mark.parametrize("use_u8_view", [False, True])
def test_fp8_gemv_and_qkv3_accuracy_and_m1_m5_parity(batch_m: int, use_u8_view: bool) -> None:
    """Verify per-row FP8 E4M3 GEMV and QKV3 hit cos > 0.999 and preserve M=1 == M=5 parity."""
    torch.manual_seed(900 + batch_m * 7 + int(use_u8_view))
    k_in = 128
    n_q, n_k, n_v = 256, 80, 96

    x = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    k_x = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    v_x = torch.randn((batch_m, k_in), dtype=torch.bfloat16) * 0.25
    w_q = torch.randn((n_q, k_in), dtype=torch.bfloat16) * 0.25
    w_k = torch.randn((n_k, k_in), dtype=torch.bfloat16) * 0.25
    w_v = torch.randn((n_v, k_in), dtype=torch.bfloat16) * 0.25
    bias = torch.randn((n_q,), dtype=torch.bfloat16) * 0.05

    wq_fp8, sq = _quantize_rowwise_fp8(w_q)
    wk_fp8, sk = _quantize_rowwise_fp8(w_k)
    wv_fp8, sv = _quantize_rowwise_fp8(w_v)
    if use_u8_view:
        wq_fp8 = wq_fp8.view(torch.uint8)
        wk_fp8 = wk_fp8.view(torch.uint8)
        wv_fp8 = wv_fp8.view(torch.uint8)

    y_fp8 = inkling_fp8_gemv_fused(x, wq_fp8, sq, bias=bias)
    y_bf16 = F.linear(x.float(), w_q.float(), bias.float()).to(torch.bfloat16)
    assert y_fp8.shape == (batch_m, n_q) and y_fp8.dtype == torch.bfloat16
    cos = F.cosine_similarity(y_fp8.float().reshape(-1), y_bf16.float().reshape(-1), dim=0).item()
    assert cos > 0.999, f"FP8 GEMV cosine too low for M={batch_m}: {cos}"

    oq, ok, ov = inkling_fp8_gemv_qkv3(x, wq_fp8, sq, k_x, wk_fp8, sk, v_x, wv_fp8, sv)
    ref_q = F.linear(x.float(), w_q.float())
    ref_k = F.linear(k_x.float(), w_k.float())
    ref_v = F.linear(v_x.float(), w_v.float())
    assert oq.shape == (batch_m, n_q) and ok.shape == (batch_m, n_k) and ov.shape == (batch_m, n_v)
    assert F.cosine_similarity(oq.float().reshape(-1), ref_q.reshape(-1), dim=0).item() > 0.999
    assert F.cosine_similarity(ok.float().reshape(-1), ref_k.reshape(-1), dim=0).item() > 0.999
    assert F.cosine_similarity(ov.float().reshape(-1), ref_v.reshape(-1), dim=0).item() > 0.999

    if batch_m == 1:
        y1d = inkling_fp8_gemv_fused(x[0], wq_fp8, sq)
        assert y1d.shape == (n_q,)
        assert torch.equal(y1d, oq[0])
        oq1, ok1, ov1 = inkling_fp8_gemv_qkv3(x[0], wq_fp8, sq, k_x[0], wk_fp8, sk, v_x[0], wv_fp8, sv)
        assert torch.equal(oq1, oq[0])
        assert torch.equal(ok1, ok[0])
        assert torch.equal(ov1, ov[0])
    elif batch_m == 5:
        for idx in range(5):
            y1 = inkling_fp8_gemv_fused(x[idx : idx + 1], wq_fp8, sq, bias=bias)
            assert torch.equal(y1[0], y_fp8[idx])


def test_fused_runner_dense_fp8_accuracy_and_lm_head_exposure() -> None:
    """Verify Inkling2FusedRunner(dense_fp8=True) quantizes dense weights + lm_head with cos > 0.999."""
    model_bf16, cfg = _build_mini_model(seed=109)
    model_bf16 = model_bf16.to(dtype=torch.bfloat16)

    runner_bf16 = Inkling2FusedRunner(
        model_bf16,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=False,
    )
    runner_fp8 = Inkling2FusedRunner(
        model_bf16,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=True,
    )

    assert runner_bf16.dense_fp8 is False
    assert runner_bf16.lm_head_fp8_w is None
    assert runner_bf16.lm_head_fp8_scale is None

    assert runner_fp8.dense_fp8 is True
    assert runner_fp8.lm_head_fp8_w is not None
    assert runner_fp8.lm_head_fp8_scale is not None
    assert runner_fp8.lm_head_fp8_w.dtype == torch.float8_e4m3fn
    assert runner_fp8.lm_head_fp8_w.shape == model_bf16.lm_head.weight.shape
    assert runner_fp8.lm_head_fp8_scale.dtype == torch.float32
    assert runner_fp8.lm_head_fp8_scale.shape == (cfg.unpadded_vocab_size,)

    for lid in range(cfg.num_hidden_layers):
        lc = runner_fp8._layer_cache[lid]
        assert lc["o_proj_fp8"] is not None
        assert lc["o_proj_fp8"][0].dtype == torch.float8_e4m3fn
        if cfg.is_sliding(lid) and not cfg.is_loop_layer(lid):
            assert lc["fused_all_fp8"] is not None
            assert int(lc["fused_all_fp8"][0].shape[0]) % 16 == 0
        else:
            if cfg.is_sliding(lid):
                assert lc["fused_all_fp8"] is None
            assert lc["fused_q_fp8"] is not None
            assert lc["k_proj_fp8"] is not None
            assert lc["v_proj_fp8"] is not None
            assert int(lc["fused_q_fp8"][0].shape[0]) % 16 == 0
            if not cfg.is_sliding(lid):
                # Dynamic conv projections stay in BF16.
                assert lc["k_dyn_proj_w"] is not None and lc["k_dyn_proj_w"].dtype == torch.bfloat16
                assert lc["v_dyn_proj_w"] is not None and lc["v_dyn_proj_w"].dtype == torch.bfloat16
        if cfg.is_loop_layer(lid):
            assert lc["msg_down_3"] is not None and lc["msg_down_3"].dtype == torch.bfloat16
            assert lc["mlp_msg_down_w"] is not None and lc["mlp_msg_down_w"].dtype == torch.bfloat16

    tokens = torch.tensor([[4, 17, 29, 8, 12, 35, 1, 23, 19, 42]], dtype=torch.long)
    lg_bf16 = runner_bf16.prefill(tokens, chunk_size=16, return_all_logits=True)
    lg_fp8 = runner_fp8.prefill(tokens, chunk_size=16, return_all_logits=True)
    assert lg_fp8.shape == lg_bf16.shape
    assert torch.isfinite(lg_fp8).all()
    cos = F.cosine_similarity(lg_fp8.float().reshape(-1), lg_bf16.float().reshape(-1), dim=0).item()
    assert cos > 0.99, f"Inkling2FusedRunner(dense_fp8=True) logit cosine too low: {cos}"

    # Verify zero slicing/padding bugs: dequantized FP8 weights run through BF16 path match dense_fp8 exactly.
    model_deq, _ = _build_mini_model(seed=109)
    model_deq = model_deq.to(dtype=torch.bfloat16)
    with torch.no_grad():
        for lyr in model_deq.layers:
            attn = lyr.self_attn
            for lin in (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                attn.o_proj,
                attn.rel_proj_linear,
                attn.gate_proj,
                attn.sink_proj,
            ):
                wf, sf = _quantize_rowwise_fp8(lin.weight)
                lin.weight.copy_((wf.float() * sf.unsqueeze(-1)).to(torch.bfloat16))
        lm_w, lm_s = _quantize_rowwise_fp8(model_deq.lm_head.weight)
        model_deq.lm_head.weight.copy_((lm_w.float() * lm_s.unsqueeze(-1)).to(torch.bfloat16))
    runner_deq = Inkling2FusedRunner(
        model_deq,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=False,
    )
    lg_deq = runner_deq.prefill(tokens, chunk_size=16, return_all_logits=True)
    deq_cos = F.cosine_similarity(lg_fp8.float().reshape(-1), lg_deq.float().reshape(-1), dim=0).item()
    assert deq_cos > 0.9995, f"dense_fp8 vs dequantized BF16 mismatch: cos={deq_cos}"


@pytest.mark.parametrize(
    "kv_mode,use_r4_fwht,is_sliding",
    [
        (KV_MODE_UNCOMPRESSED, False, True),
        (KV_MODE_FP8_E4M3, False, True),
        (KV_MODE_UNCOMPRESSED, False, False),
        (KV_MODE_R4KV_4BIT, True, False),
    ],
)
def test_grouped_slot_attention_parity_d128(kv_mode: int, use_r4_fwht: bool, is_sliding: bool) -> None:
    """Verify grouped-slot D=128 attention (M=40, B=8, W=5) with strided sinks/gate matches ungrouped path."""
    torch.manual_seed(1100 + kv_mode * 10 + int(use_r4_fwht) * 2 + int(is_sliding))
    bsz, w_len = 8, 5
    m_tot = bsz * w_len
    h_q, h_kv, d, d_rel, rel_ext, k_sz = 6, 2, 128, 16, 12, 4
    sw = 16 if is_sliding else 0
    cache_len = 24 if is_sliding else 40

    slot_ids = torch.arange(bsz, dtype=torch.int32).unsqueeze(1).expand(bsz, w_len).reshape(-1).contiguous()
    base_pos = torch.tensor([6, 9, 12, 15, 7, 18, 10, 14], dtype=torch.int32)
    pos_ids = (base_pos.unsqueeze(1) + torch.arange(w_len, dtype=torch.int32).unsqueeze(0)).reshape(-1).contiguous()

    # Populate prefix keys/values across all B slots up to base_pos[b] + w_len.
    max_pos = int(pos_ids.max().item()) + 1
    q_clip = torch.randn(h_q, d) * 0.1 + 1.0
    rel_clip = torch.randn(h_q, d_rel) * 0.1 + 1.0
    rel_table_t = torch.randn(rel_ext, d_rel) * 0.15
    k_w = torch.randn(h_kv * d, k_sz) * 0.15
    v_w = torch.randn(h_kv * d, k_sz) * 0.15

    if kv_mode == KV_MODE_UNCOMPRESSED:
        k_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.bfloat16)
        v_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.bfloat16)
        k_sc = v_sc = None
    elif kv_mode == KV_MODE_FP8_E4M3:
        k_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.uint8)
        v_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.uint8)
        k_sc = torch.ones((bsz, h_kv, cache_len, d // 32), dtype=torch.float16)
        v_sc = torch.ones((bsz, h_kv, cache_len, d // 32), dtype=torch.float16)
    else:
        k_cache = torch.zeros((bsz, h_kv, cache_len, d // 2), dtype=torch.uint8)
        v_cache = torch.zeros((bsz, h_kv, cache_len, d // 2), dtype=torch.uint8)
        k_sc = torch.ones((bsz, h_kv, cache_len, d // 32), dtype=torch.float16)
        v_sc = torch.ones((bsz, h_kv, cache_len, d // 32), dtype=torch.float16)

    k_cb = torch.zeros((bsz, 32, h_kv * d), dtype=torch.float32)
    v_cb = torch.zeros((bsz, 32, h_kv * d), dtype=torch.float32)

    pre_slots = torch.arange(bsz, dtype=torch.int32).unsqueeze(1).expand(bsz, max_pos).reshape(-1)
    pre_pos = torch.arange(max_pos, dtype=torch.int32).unsqueeze(0).expand(bsz, max_pos).reshape(-1)
    pre_m = int(pre_slots.numel())
    inkling_qkv_sconv_clip_write(
        torch.randn(pre_m, h_q * d, dtype=torch.bfloat16) * 0.3,
        torch.randn(pre_m, h_kv * d, dtype=torch.bfloat16) * 0.3,
        torch.randn(pre_m, h_kv * d, dtype=torch.bfloat16) * 0.3,
        torch.randn(pre_m, h_q * d_rel, dtype=torch.bfloat16) * 0.3,
        q_clip, rel_clip, k_w, v_w, k_cb, v_cb, k_cache, v_cache, pre_slots, pre_pos,
        k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode, is_sliding=is_sliding,
        is_ring_cache=is_sliding, use_r4_fwht=use_r4_fwht,
    )

    # Slice fused_out to create non-contiguous row-strided q/k/v/rel/gate/sinks (matching M=320 hot path).
    fused_cols = h_q * d + h_kv * d + h_kv * d + h_q * d_rel + h_q * d + h_q
    fused_out = torch.randn((m_tot, fused_cols), dtype=torch.bfloat16) * 0.3
    o0 = h_q * d
    o1 = o0 + h_kv * d
    o2 = o1 + h_kv * d
    o3 = o2 + h_q * d_rel
    o4 = o3 + h_q * d
    q_slice = fused_out[:, :o0]
    k_slice = fused_out[:, o0:o1]
    v_slice = fused_out[:, o1:o2]
    rel_slice = fused_out[:, o2:o3]
    gate_slice = fused_out[:, o3:o4]
    sink_slice = fused_out[:, o4 : o4 + h_q]
    assert not gate_slice.is_contiguous() and not sink_slice.is_contiguous()

    q_ready, rel_ready = inkling_qkv_sconv_clip_write(
        q_slice, k_slice, v_slice, rel_slice, q_clip, rel_clip, k_w, v_w,
        k_cb, v_cb, k_cache, v_cache, slot_ids, pos_ids,
        k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode, is_sliding=is_sliding,
        is_ring_cache=is_sliding, update_cache=False, use_r4_fwht=use_r4_fwht,
        slots_grouped=True, max_tokens_per_slot=w_len,
    )

    out_ungrouped = inkling_splitk_attn_gate(
        q_ready, rel_ready, rel_table_t, sink_slice, k_cache, v_cache, slot_ids, pos_ids,
        gate_attn=gate_slice, k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode,
        sliding_window=sw, is_ring_cache=is_sliding, rel_table_transposed=True,
        use_r4_fwht=use_r4_fwht, num_splits=1, slots_grouped=False, max_tokens_per_slot=0,
    )
    out_grouped = inkling_splitk_attn_gate(
        q_ready, rel_ready, rel_table_t, sink_slice, k_cache, v_cache, slot_ids, pos_ids,
        gate_attn=gate_slice, k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode,
        sliding_window=sw, is_ring_cache=is_sliding, rel_table_transposed=True,
        use_r4_fwht=use_r4_fwht, num_splits=1, slots_grouped=True, max_tokens_per_slot=w_len,
    )
    assert torch.allclose(out_grouped.float(), out_ungrouped.float(), atol=1e-4)


@pytest.mark.parametrize("dense_fp8", [False, True])
def test_fused_runner_m1_vs_m5_all_5_positions_parity(dense_fp8: bool) -> None:
    """Verify Inkling2FusedRunner M=1 sequential decode matches M=5 verify across all 5 positions (pos 0..4)."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model, _ = _build_mini_model(seed=131)
    model = model.to(device=dev, dtype=torch.bfloat16)

    prefix = torch.tensor([[6, 15, 28, 3, 19, 44, 11]], dtype=torch.long, device=dev)
    verify_toks = torch.tensor([9, 24, 37, 2, 16], dtype=torch.long, device=dev)
    start_pos = int(prefix.shape[1])

    r_m1 = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=dev,
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=dense_fp8,
    )
    r_m5 = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=dev,
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=dense_fp8,
    )

    r_m1.prefill(prefix, chunk_size=16)
    r_m5.prefill(prefix, chunk_size=16)

    m1_logits = []
    for off in range(5):
        lg = r_m1.decode_one(int(verify_toks[off].item()), start_pos + off, raw_logits=True)
        m1_logits.append(lg[0])
    m1_all = torch.stack(m1_logits, dim=0)

    m5_all = r_m5.verify_tokens(verify_toks, start_pos=start_pos, raw_logits=True)[0]
    assert m1_all.shape == m5_all.shape == (5, model.cfg.unpadded_vocab_size)
    tol = 0.0 if (dev.type == "cuda" or not dense_fp8) else 1e-2
    for pos_i in range(5):
        max_diff = float((m1_all[pos_i].float() - m5_all[pos_i].float()).abs().max().item())
        assert max_diff <= tol, f"M=1 vs M=5 mismatch at pos {pos_i} (dense_fp8={dense_fp8}, dev={dev}): diff={max_diff}"


@pytest.mark.parametrize("prompts", [[[3, 10, 21, 7, 14, 2, 9, 18, 5, 11], [6, 12, 19, 4, 8, 22, 1, 15, 7, 13]], [[3, 10, 21, 7, 14, 2, 9, 18, 5, 11], [6, 12, 19, 4, 8, 22]]])
def test_run_inkling_fused_batch_gpu_streams_prefill_taps_per_chunk(prompts: list[list[int]]) -> None:
    """Verify run_inkling_fused_batch_gpu captures draft graph before prefill and streams taps per chunk."""
    model, cfg = _build_mini_model(seed=149)
    bsz = len(prompts)
    max_p_len = max(len(p) for p in prompts)
    prefill_chunk = 4

    runner = Inkling2FusedRunner(
        model,
        max_batch_size=bsz,
        max_seq_len=40,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_cuda_graph=False,
    )

    class _StreamingCheckDrafter:
        def __init__(self, vocab: int) -> None:
            self.vocab = vocab
            self.events: list[str] = []
            self.prefill_chunk_widths: list[int] = []
            self.captured_before_append = False
            self.seen_crop: list[int] = []
            self.config = type("Cfg", (), {"target_layer_ids": (1, 3)})()

        def reset_gpu(self) -> None:
            self.events.append("reset")

        def capture_draft_graph(self, **kwargs: object) -> None:
            self.events.append("capture")

        def append_context_gpu(self, taps: torch.Tensor, positions_gpu: torch.Tensor, expected_batch: int) -> None:
            assert expected_batch == bsz
            assert int(taps.shape[0]) == bsz
            assert positions_gpu.shape == (bsz, int(taps.shape[1]))
            if "capture" in self.events and not self.prefill_chunk_widths:
                self.captured_before_append = True
            if not self.seen_crop:
                self.prefill_chunk_widths.append(int(taps.shape[1]))
            self.events.append(f"append:{int(taps.shape[1])}")

        def crop_gpu(self, lengths: torch.Tensor) -> None:
            if not self.seen_crop:
                self.seen_crop = [int(v) for v in lengths.tolist()]
            self.events.append("crop")

        def draft_block_gpu(
            self,
            anchor_b: torch.Tensor,
            *,
            pos_t: torch.Tensor,
            num_draft_tokens: int,
            block_len: int,
            temperature: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            draft_ids = torch.zeros((int(anchor_b.shape[0]), num_draft_tokens), dtype=torch.int64)
            draft_logits = torch.zeros((int(anchor_b.shape[0]), num_draft_tokens, self.vocab), dtype=torch.float32)
            return draft_ids, draft_logits

    drafter = _StreamingCheckDrafter(cfg.unpadded_vocab_size)
    res = run_inkling_fused_batch_gpu(
        runner,
        prompts,
        max_new_tokens=6,
        temperature=0.0,
        drafter=drafter,
        spec_k=2,
        prefill_chunk=prefill_chunk,
    )
    assert res["used_dspark"] is True
    assert drafter.captured_before_append is True
    assert len(drafter.prefill_chunk_widths) == math.ceil(max_p_len / prefill_chunk)
    assert all(1 <= w <= prefill_chunk for w in drafter.prefill_chunk_widths)
    assert sum(drafter.prefill_chunk_widths) == max_p_len
    assert drafter.seen_crop == [len(p) for p in prompts]


def test_pass5_cuda_static_invariants() -> None:
    """Verify Pass 5 CUDA kernel invariants and zero stale warning/guard regressions."""
    cu_text = _INKLING_CU.read_text(encoding="ascii")
    assert "ink_block_sum(" not in cu_text
    assert "gate_rank <= 128" not in cu_text
    assert cu_text.count("gate_rank <= kMsgFusedMaxRank") == 2
    assert "sh_down[M_STATIC][kMsgFusedMaxRank]" in cu_text
    assert "kGroupedSlotSmemStride = 136" in cu_text
    assert "__nv_bfloat16 sh_k[kGroupedSlotTileKv][kGroupedSlotSmemStride]" in cu_text
    assert "const bool use_gqa_d128 = (D == 128 && G >= 1);" in cu_text
    assert "inkling_router_fused_small_m_kernel" in cu_text
    assert "ink_ld_cg_f32" in cu_text
    assert "ink_fp8_gemv_row_vec16" in cu_text


def test_padded_lm_head_and_o_proj_fp8_slicing_and_views() -> None:
    """Verify padded lm_head FP8 and o_proj_fp8 pad rows to 16, slice cleanly, and preserve DSpark views."""
    model, cfg = _build_mini_model(seed=171)
    assert cfg.unpadded_vocab_size % 16 != 0
    model = model.to(dtype=torch.bfloat16)

    runner = Inkling2FusedRunner(
        model,
        max_batch_size=4,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=True,
    )

    assert runner._lm_head_fp8_w_pad is not None
    assert runner._lm_head_fp8_scale_pad is not None
    assert runner._lm_head_vocab_n == cfg.unpadded_vocab_size
    assert int(runner._lm_head_fp8_w_pad.shape[0]) % 16 == 0
    assert int(runner._lm_head_fp8_w_pad.shape[0]) > cfg.unpadded_vocab_size
    assert runner.lm_head_fp8_w is not None and runner.lm_head_fp8_scale is not None
    assert runner.lm_head_fp8_w.shape == (cfg.unpadded_vocab_size, cfg.hidden_size)
    assert runner.lm_head_fp8_scale.shape == (cfg.unpadded_vocab_size,)
    assert runner.lm_head_fp8_w.is_contiguous() and runner.lm_head_fp8_scale.is_contiguous()

    for lc in runner._layer_cache:
        assert lc["o_proj_fp8"] is not None
        assert int(lc["o_proj_fp8"][0].shape[0]) % 16 == 0

    # Verify raw_logits=True at M=10 (M>=9) returns contiguous sliced [10, unpadded_vocab_size]
    # compatible with .view(2, 5, -1) used in batched DSpark.
    toks = torch.randint(0, cfg.unpadded_vocab_size, (10,), dtype=torch.long)
    slots = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.int32)
    poss = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=torch.int32)
    lg_raw, _ = runner.forward_tokens_gpu(toks, slots, poss, raw_logits=True)
    assert lg_raw.shape == (10, cfg.unpadded_vocab_size)
    assert lg_raw.is_contiguous()
    assert lg_raw.view(2, 5, cfg.unpadded_vocab_size).shape == (2, 5, cfg.unpadded_vocab_size)

    # Also exercise non-multiple-of-16 hidden_size for o_proj_fp8 padding + slice.
    torch.manual_seed(172)
    w_o = torch.randn((40, 32), dtype=torch.bfloat16) * 0.2
    w_o_pad, s_o_pad = _quantize_rowwise_fp8(w_o, pad_rows_to_16=True)
    assert w_o_pad.shape == (48, 32)
    x_o = torch.randn((12, 32), dtype=torch.bfloat16) * 0.2
    y_pad = inkling_fp8_gemv_fused(x_o, w_o_pad, s_o_pad)
    y_slice = y_pad[:, :40].contiguous()
    y_unpad = inkling_fp8_gemv_fused(x_o, w_o_pad[:40], s_o_pad[:40])
    assert torch.equal(y_slice, y_unpad)


def test_release_bf16_dense_frees_quantized_weights_with_exact_parity() -> None:
    """Verify release_bf16_dense=True frees quantized BF16 linear weights while preserving exact outputs."""
    m_keep, cfg = _build_mini_model(seed=173)
    m_free, _ = _build_mini_model(seed=173)
    m_keep = m_keep.to(dtype=torch.bfloat16)
    m_free = m_free.to(dtype=torch.bfloat16)

    r_keep = Inkling2FusedRunner(
        m_keep,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=True,
        release_bf16_dense=False,
    )
    r_free = Inkling2FusedRunner(
        m_free,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=True,
        release_bf16_dense=True,
    )

    assert m_keep.lm_head.weight.numel() == cfg.unpadded_vocab_size * cfg.hidden_size
    assert m_free.lm_head.weight.numel() == 0
    assert m_free.lm_head.weight.dtype == torch.bfloat16
    assert m_free.embed_tokens.weight.numel() > 0

    for lid, lyr in enumerate(m_free.layers):
        attn = lyr.self_attn
        for lin in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.o_proj,
            attn.rel_proj_linear,
            attn.gate_proj,
            attn.sink_proj,
        ):
            assert lin.weight.numel() == 0
            assert lin.weight.dtype == torch.bfloat16
        assert lyr.mlp.w_gate.weight.numel() > 0
        if not cfg.is_sliding(lid):
            assert attn.k_sconv.weight_proj.weight.numel() > 0
            assert attn.v_sconv.weight_proj.weight.numel() > 0
        if cfg.is_loop_layer(lid):
            for mg in (lyr.q_msg_gate, lyr.k_msg_gate, lyr.v_msg_gate, lyr.mlp_msg_gate):
                assert mg is not None
                assert mg.down_w.numel() == 0
                assert mg.forget_w.numel() == 0
                assert mg.gain_w.numel() == 0

    tokens = torch.tensor([[3, 14, 27, 8, 19, 41, 6, 22]], dtype=torch.long)
    lg_keep = r_keep.prefill(tokens, chunk_size=16, return_all_logits=True)
    lg_free = r_free.prefill(tokens, chunk_size=16, return_all_logits=True)
    assert torch.equal(lg_keep, lg_free)

    d_keep = r_keep.decode_one(11, 8, raw_logits=True)
    d_free = r_free.decode_one(11, 8, raw_logits=True)
    assert torch.equal(d_keep, d_free)


@pytest.mark.parametrize("gate_rank", [192, 256])
def test_msg_gate_high_rank_192_256_m1_m5_parity(gate_rank: int) -> None:
    """Verify pre_attn and post_attn MessageGate parity for gate_rank in {192, 256} across M=1..8."""
    torch.manual_seed(180 + gate_rank)
    bsz_m, n_blk, h = 5, 2, 64
    eps = 1e-6

    hidden = torch.randn(bsz_m, h, dtype=torch.bfloat16) * 0.25
    block_states = torch.randn(bsz_m, n_blk + 2, h, dtype=torch.bfloat16) * 0.25
    attn_q = torch.randn(h) * 0.2
    q_nw = torch.randn(h) * 0.1 + 1.0
    prev_blocks = torch.randn(bsz_m, 2, h, dtype=torch.bfloat16) * 0.25
    prev_hidden = torch.randn(bsz_m, h, dtype=torch.bfloat16) * 0.25
    msg_q = torch.randn(4, h) * 0.2

    gates = [
        Inkling2ExactMessageGate(
            (torch.randn(gate_rank, 2 * h) * 0.1).to(torch.bfloat16),
            (torch.randn(h, gate_rank) * 0.1).to(torch.bfloat16),
            (torch.randn(h, gate_rank) * 0.1).to(torch.bfloat16),
        )
        for _ in range(4)
    ]
    down3 = torch.stack([g.down_w for g in gates[:3]], dim=0)
    forget3 = torch.stack([g.forget_w.to(torch.bfloat16) for g in gates[:3]], dim=0)
    gain3 = torch.stack([g.gain_w.to(torch.bfloat16) for g in gates[:3]], dim=0)

    q5, k5, v5, mlp_msg5 = inkling_pre_attn_fused(
        hidden,
        block_states,
        n_blocks=n_blk,
        attn_res_query=attn_q,
        q_norm_w=q_nw,
        is_sliding=True,
        prev_blocks=prev_blocks,
        prev_hidden=prev_hidden,
        message_query=msg_q,
        msg_down_w=down3,
        msg_forget_w=forget3,
        msg_gain_w=gain3,
        rms_norm_eps=eps,
        out_dtype=torch.bfloat16,
    )
    assert k5 is not None and v5 is not None and mlp_msg5 is not None

    q1, k1, v1, mlp_msg1 = inkling_pre_attn_fused(
        hidden[:1],
        block_states[:1],
        n_blocks=n_blk,
        attn_res_query=attn_q,
        q_norm_w=q_nw,
        is_sliding=True,
        prev_blocks=prev_blocks[:1],
        prev_hidden=prev_hidden[:1],
        message_query=msg_q,
        msg_down_w=down3,
        msg_forget_w=forget3,
        msg_gain_w=gain3,
        rms_norm_eps=eps,
        out_dtype=torch.bfloat16,
    )
    assert k1 is not None and v1 is not None and mlp_msg1 is not None
    assert float((q5[:1].float() - q1.float()).abs().max().item()) < 1e-4
    assert float((k5[:1].float() - k1.float()).abs().max().item()) < 1e-4
    assert float((v5[:1].float() - v1.float()).abs().max().item()) < 1e-4

    # Post-attn MLP message gate at gate_rank=192..256
    attn_out = torch.randn(bsz_m, h, dtype=torch.bfloat16) * 0.2
    sconv_w = torch.randn(h, 4) * 0.1
    conv_buf5 = torch.zeros(2, 16, h, dtype=torch.float32)
    conv_buf1 = torch.zeros(2, 16, h, dtype=torch.float32)
    mlp_res_q = torch.randn(h) * 0.2
    post_nw = torch.randn(h) * 0.1 + 1.0
    slots = torch.zeros(bsz_m, dtype=torch.int32)
    poss = torch.arange(bsz_m, dtype=torch.int32)

    mlp_in5, res5 = inkling_post_attn_mlp_pre(
        attn_out,
        hidden,
        block_states.clone(),
        sconv_w,
        conv_buf5,
        slots,
        poss,
        mlp_res_q,
        post_nw,
        n_blocks=n_blk,
        is_block_boundary=False,
        update_cache=True,
        mlp_msg=mlp_msg5,
        mlp_msg_down_w=gates[3].down_w,
        mlp_msg_forget_w=gates[3].forget_w.to(torch.bfloat16),
        mlp_msg_gain_w=gates[3].gain_w.to(torch.bfloat16),
        rms_norm_eps=eps,
        out_dtype=torch.bfloat16,
    )
    mlp_in1, res1 = inkling_post_attn_mlp_pre(
        attn_out[:1],
        hidden[:1],
        block_states[:1].clone(),
        sconv_w,
        conv_buf1,
        slots[:1],
        poss[:1],
        mlp_res_q,
        post_nw,
        n_blocks=n_blk,
        is_block_boundary=False,
        update_cache=True,
        mlp_msg=mlp_msg1,
        mlp_msg_down_w=gates[3].down_w,
        mlp_msg_forget_w=gates[3].forget_w.to(torch.bfloat16),
        mlp_msg_gain_w=gates[3].gain_w.to(torch.bfloat16),
        rms_norm_eps=eps,
        out_dtype=torch.bfloat16,
    )
    assert float((mlp_in5[:1].float() - mlp_in1.float()).abs().max().item()) < 1e-4
    assert float((res5[:1] - res1).abs().max().item()) < 1e-5


@pytest.mark.parametrize(
    "kv_mode,use_r4_fwht,is_sliding,num_splits",
    [
        (KV_MODE_UNCOMPRESSED, False, True, 4),
        (KV_MODE_FP8_E4M3, False, True, 4),
        (KV_MODE_R4KV_4BIT, True, False, 4),
        (KV_MODE_UNCOMPRESSED, False, False, 1),
    ],
)
def test_gqa_g8_gtile4_grouped_slot_attention_d128(
    kv_mode: int, use_r4_fwht: bool, is_sliding: bool, num_splits: int
) -> None:
    """Verify G=8 (H_q=16, H_kv=2, D=128) G_TILE=4 grouped-slot attention matches ungrouped path."""
    torch.manual_seed(1900 + kv_mode * 11 + int(is_sliding) * 3 + num_splits)
    bsz, w_len = 4, 5
    m_tot = bsz * w_len
    h_q, h_kv, d, d_rel, rel_ext, k_sz = 16, 2, 128, 16, 12, 4
    sw = 24 if is_sliding else 0
    cache_len = 32 if is_sliding else 48

    slot_ids = torch.arange(bsz, dtype=torch.int32).unsqueeze(1).expand(bsz, w_len).reshape(-1).contiguous()
    base_pos = torch.tensor([8, 12, 16, 20], dtype=torch.int32)
    pos_ids = (base_pos.unsqueeze(1) + torch.arange(w_len, dtype=torch.int32).unsqueeze(0)).reshape(-1).contiguous()
    max_pos = int(pos_ids.max().item()) + 1

    q_clip = torch.randn(h_q, d) * 0.1 + 1.0
    rel_clip = torch.randn(h_q, d_rel) * 0.1 + 1.0
    rel_table_t = torch.randn(rel_ext, d_rel) * 0.15
    k_w = torch.randn(h_kv * d, k_sz) * 0.15
    v_w = torch.randn(h_kv * d, k_sz) * 0.15

    if kv_mode == KV_MODE_UNCOMPRESSED:
        k_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.bfloat16)
        v_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.bfloat16)
        k_sc = v_sc = None
    elif kv_mode == KV_MODE_FP8_E4M3:
        k_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.uint8)
        v_cache = torch.zeros((bsz, h_kv, cache_len, d), dtype=torch.uint8)
        k_sc = v_sc = None
    else:
        k_cache = torch.zeros((bsz, h_kv, cache_len, d // 2), dtype=torch.uint8)
        v_cache = torch.zeros((bsz, h_kv, cache_len, d // 2), dtype=torch.uint8)
        k_sc = torch.ones((bsz, h_kv, cache_len, d // 32), dtype=torch.float16)
        v_sc = torch.ones((bsz, h_kv, cache_len, d // 32), dtype=torch.float16)

    k_cb = torch.zeros((bsz, 32, h_kv * d), dtype=torch.float32)
    v_cb = torch.zeros((bsz, 32, h_kv * d), dtype=torch.float32)

    pre_slots = torch.arange(bsz, dtype=torch.int32).unsqueeze(1).expand(bsz, max_pos).reshape(-1)
    pre_pos = torch.arange(max_pos, dtype=torch.int32).unsqueeze(0).expand(bsz, max_pos).reshape(-1)
    pre_m = int(pre_slots.numel())
    inkling_qkv_sconv_clip_write(
        torch.randn(pre_m, h_q * d, dtype=torch.bfloat16) * 0.3,
        torch.randn(pre_m, h_kv * d, dtype=torch.bfloat16) * 0.3,
        torch.randn(pre_m, h_kv * d, dtype=torch.bfloat16) * 0.3,
        torch.randn(pre_m, h_q * d_rel, dtype=torch.bfloat16) * 0.3,
        q_clip, rel_clip, k_w, v_w, k_cb, v_cb, k_cache, v_cache, pre_slots, pre_pos,
        k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode, is_sliding=is_sliding,
        is_ring_cache=is_sliding, use_r4_fwht=use_r4_fwht,
    )

    q_ready = torch.randn((m_tot, h_q, d), dtype=torch.bfloat16) * 0.3
    rel_ready = torch.randn((m_tot, h_q, d_rel), dtype=torch.bfloat16) * 0.3
    sinks = torch.randn((m_tot, h_q), dtype=torch.bfloat16) * 0.2
    gate = torch.randn((m_tot, h_q * d), dtype=torch.bfloat16) * 0.2

    out_ungrouped = inkling_splitk_attn_gate(
        q_ready, rel_ready, rel_table_t, sinks, k_cache, v_cache, slot_ids, pos_ids,
        gate_attn=gate, k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode,
        sliding_window=sw, is_ring_cache=is_sliding, rel_table_transposed=True,
        use_r4_fwht=use_r4_fwht, num_splits=num_splits, slots_grouped=False, max_tokens_per_slot=0,
    )
    out_grouped = inkling_splitk_attn_gate(
        q_ready, rel_ready, rel_table_t, sinks, k_cache, v_cache, slot_ids, pos_ids,
        gate_attn=gate, k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode,
        sliding_window=sw, is_ring_cache=is_sliding, rel_table_transposed=True,
        use_r4_fwht=use_r4_fwht, num_splits=num_splits, slots_grouped=True, max_tokens_per_slot=w_len,
    )
    tol = 1e-4 if kv_mode == KV_MODE_UNCOMPRESSED else 5e-3
    assert torch.allclose(out_grouped.float(), out_ungrouped.float(), atol=tol)


def test_splitk_schedule_m1_m8_identical_and_m320_occupancy() -> None:
    """Verify split-K schedules are identical across M=1..8 and launch S=4 at M=320 d=384."""
    model, _ = _build_mini_model(seed=199)
    runner = Inkling2FusedRunner(
        model,
        max_seq_len=16384,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_cuda_graph=False,
    )
    # M=1..8 identical splits: S=1 at <=64, S=4 at <=256, S=8 at 257..1024
    for hint in (32, 128, 129, 384, 512, 1024, 8192):
        sl_vals = [runner._choose_sliding_splits(m, kv_len_hint=hint) for m in (1, 2, 5, 8)]
        gl_vals = [runner._choose_global_splits(m, kv_len_hint=hint) for m in (1, 2, 5, 8)]
        assert len(set(sl_vals)) == 1
        assert len(set(gl_vals)) == 1
    assert runner._choose_sliding_splits(1, kv_len_hint=128) == 1
    assert runner._choose_global_splits(1, kv_len_hint=128) == 4
    assert runner._choose_global_splits(1, kv_len_hint=384) == 8
    assert runner._choose_global_splits(1, kv_len_hint=512) == 8
    assert runner._choose_global_splits(1, kv_len_hint=513) == 8

    # M >= 16 occupancy scaling
    assert runner._choose_sliding_splits(320, kv_len_hint=64) == 1
    assert runner._choose_global_splits(320, kv_len_hint=64) == 1
    assert runner._choose_global_splits(320, kv_len_hint=160) == 2
    assert runner._choose_global_splits(320, kv_len_hint=384) == 4


@pytest.mark.parametrize("num_experts,top_k", [(4, 2), (128, 8), (256, 8)])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_bias", [False, True])
def test_fused_router_m1_m5_m8_bit_exact_parity(
    num_experts: int, top_k: int, w_dtype: torch.dtype, use_bias: bool
) -> None:
    """Verify fused router top-K produces bit-identical ids and weights across M=1, M=5, and M=8."""
    torch.manual_seed(2000 + num_experts + int(use_bias) * 7)
    hidden = 64
    x8 = torch.randn((8, hidden), dtype=torch.bfloat16) * 0.3
    gate_w = (torch.randn((num_experts, hidden)) * 0.25).to(dtype=w_dtype)
    bias = (torch.randn((num_experts,), dtype=torch.float32) * 0.1) if use_bias else None

    ids8, wts8 = inkling_router_topk(x8, gate_w, router_bias=bias, top_k=top_k, route_scale=8.0, renorm=True)
    ids5, wts5 = inkling_router_topk(x8[:5], gate_w, router_bias=bias, top_k=top_k, route_scale=8.0, renorm=True)
    assert ids8.shape == (8, top_k) and wts8.shape == (8, top_k)
    assert torch.equal(ids8[:5], ids5)
    wt_tol = 0.0 if x8.is_cuda else 1e-6
    assert float((wts8[:5] - wts5).abs().max().item()) <= wt_tol

    for idx in range(5):
        ids1, wts1 = inkling_router_topk(
            x8[idx : idx + 1], gate_w, router_bias=bias, top_k=top_k, route_scale=8.0, renorm=True
        )
        assert torch.equal(ids1[0], ids5[idx])
        assert float((wts1[0] - wts5[idx]).abs().max().item()) <= wt_tol


def test_pass6_tc_grouped_slot_kernel_static_invariants() -> None:
    """Verify Pass 6/7 sm_80+ Tensor-Core grouped-slot D=128 GQA kernel, K_WARPS template, and PTX guards."""
    src_cu = (Path(__file__).resolve().parents[1] / "mate" / "csrc" / "mate_inkling_engine.cu").read_text()

    assert "inkling_splitk_attn_gqa_d128_grouped_slot_tc_kernel" in src_cu
    assert "template <int K_WARPS>" in src_cu
    assert "INK_LAUNCH_GROUPED_SLOT_TC" in src_cu
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in src_cu
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in src_cu
    assert "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" in src_cu
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)" in src_cu
    assert "ink_tc_rel_bias_row" in src_cu
    assert "use_tc_grouped" in src_cu
    assert "roundf(" not in src_cu
    assert "cudaDeviceSynchronize" not in src_cu
    assert "cudaStreamSynchronize" not in src_cu
    assert ".item<" not in src_cu

    # Ensure grouped_slot_tc_kernel uses kThreads / K_WARPS and never hardcoded kTcAttnThreads / kTcAttnWarps.
    tc_start = src_cu.index("template <int K_WARPS>")
    tc_end = src_cu.index("inkling_splitk_reduce_gate_kernel", tc_start)
    tc_body = src_cu[tc_start:tc_end]
    assert "kTcAttnThreads" not in tc_body
    assert "kTcAttnWarps" not in tc_body
    assert "cta_sync();" in tc_body
    assert "__syncwarp();" in tc_body


@pytest.mark.parametrize(
    "kv_mode,is_sliding,use_r4_fwht,d_rel,w_len,num_splits",
    [
        (KV_MODE_UNCOMPRESSED, True, False, 16, 5, 1),
        (KV_MODE_UNCOMPRESSED, True, False, 16, 8, 4),
        (KV_MODE_UNCOMPRESSED, False, False, 0, 5, 4),
        (KV_MODE_FP8_E4M3, True, False, 16, 5, 4),
        (KV_MODE_R4KV_4BIT, False, True, 16, 5, 4),
        (KV_MODE_R4KV_4BIT, False, True, 0, 8, 1),
        (KV_MODE_UNCOMPRESSED, False, False, 24, 5, 2),
    ],
)
def test_pass6_tc_grouped_slot_attn_parity(
    kv_mode: int,
    is_sliding: bool,
    use_r4_fwht: bool,
    d_rel: int,
    w_len: int,
    num_splits: int,
) -> None:
    """Verify Pass 6 TC grouped-slot D=128 GQA attention matches ungrouped reference across KV modes, rel_bias, FWHT, and mixed-slot tails."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    torch.manual_seed(2600 + kv_mode * 31 + int(is_sliding) * 13 + d_rel * 5 + w_len * 3 + num_splits)
    full_slots = 4
    tail_toks = 3
    total_slots = full_slots + 1
    m_tot = full_slots * w_len + tail_toks
    h_q, h_kv, d, k_sz = 16, 2, 128, 4
    rel_ext = 20 if d_rel > 0 else 1
    sw = 24 if is_sliding else 0
    cache_len = 32 if is_sliding else 48

    slot_list: list[int] = []
    pos_list: list[int] = []
    base_positions = [9, 14, 18, 22, 11]
    for b_idx in range(full_slots):
        for off in range(w_len):
            slot_list.append(b_idx)
            pos_list.append(base_positions[b_idx] + off)
    for off in range(tail_toks):
        slot_list.append(full_slots)
        pos_list.append(base_positions[full_slots] + off)

    slot_ids = torch.tensor(slot_list, dtype=torch.int32, device=dev)
    pos_ids = torch.tensor(pos_list, dtype=torch.int32, device=dev)
    max_pos = int(pos_ids.max().item()) + 1

    q_clip = torch.randn(h_q, d, device=dev) * 0.1 + 1.0
    rel_clip = torch.randn(h_q, max(d_rel, 1), device=dev) * 0.1 + 1.0
    rel_table_t = torch.randn(rel_ext, d_rel, device=dev, dtype=torch.bfloat16) * 0.15
    k_w = torch.randn(h_kv * d, k_sz, device=dev) * 0.15
    v_w = torch.randn(h_kv * d, k_sz, device=dev) * 0.15

    if kv_mode == KV_MODE_UNCOMPRESSED:
        k_cache = torch.zeros((total_slots, h_kv, cache_len, d), dtype=torch.bfloat16, device=dev)
        v_cache = torch.zeros((total_slots, h_kv, cache_len, d), dtype=torch.bfloat16, device=dev)
        k_sc = v_sc = None
    elif kv_mode == KV_MODE_FP8_E4M3:
        k_cache = torch.zeros((total_slots, h_kv, cache_len, d), dtype=torch.uint8, device=dev)
        v_cache = torch.zeros((total_slots, h_kv, cache_len, d), dtype=torch.uint8, device=dev)
        k_sc = torch.ones((total_slots, h_kv, cache_len, d // 32), dtype=torch.float16, device=dev)
        v_sc = torch.ones((total_slots, h_kv, cache_len, d // 32), dtype=torch.float16, device=dev)
    else:
        k_cache = torch.zeros((total_slots, h_kv, cache_len, d // 2), dtype=torch.uint8, device=dev)
        v_cache = torch.zeros((total_slots, h_kv, cache_len, d // 2), dtype=torch.uint8, device=dev)
        k_sc = torch.ones((total_slots, h_kv, cache_len, d // 32), dtype=torch.float16, device=dev)
        v_sc = torch.ones((total_slots, h_kv, cache_len, d // 32), dtype=torch.float16, device=dev)

    k_cb = torch.zeros((total_slots, 32, h_kv * d), dtype=torch.float32, device=dev)
    v_cb = torch.zeros((total_slots, 32, h_kv * d), dtype=torch.float32, device=dev)

    pre_slots = torch.arange(total_slots, dtype=torch.int32, device=dev).unsqueeze(1).expand(total_slots, max_pos).reshape(-1)
    pre_pos = torch.arange(max_pos, dtype=torch.int32, device=dev).unsqueeze(0).expand(total_slots, max_pos).reshape(-1)
    pre_m = int(pre_slots.numel())
    inkling_qkv_sconv_clip_write(
        torch.randn(pre_m, h_q * d, dtype=torch.bfloat16, device=dev) * 0.3,
        torch.randn(pre_m, h_kv * d, dtype=torch.bfloat16, device=dev) * 0.3,
        torch.randn(pre_m, h_kv * d, dtype=torch.bfloat16, device=dev) * 0.3,
        torch.randn(pre_m, h_q * max(d_rel, 1), dtype=torch.bfloat16, device=dev) * 0.3,
        q_clip, rel_clip, k_w, v_w, k_cb, v_cb, k_cache, v_cache, pre_slots, pre_pos,
        k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode, is_sliding=is_sliding,
        is_ring_cache=is_sliding, use_r4_fwht=use_r4_fwht,
    )

    q_ready = torch.randn((m_tot, h_q, d), dtype=torch.bfloat16, device=dev) * 0.3
    rel_ready = torch.randn((m_tot, h_q, d_rel), dtype=torch.bfloat16, device=dev) * 0.3
    sinks = torch.randn((m_tot, h_q), dtype=torch.bfloat16, device=dev) * 0.2
    gate = torch.randn((m_tot, h_q * d), dtype=torch.bfloat16, device=dev) * 0.2

    out_ungrouped = inkling_splitk_attn_gate(
        q_ready, rel_ready, rel_table_t, sinks, k_cache, v_cache, slot_ids, pos_ids,
        gate_attn=gate, k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode,
        sliding_window=sw, is_ring_cache=is_sliding, rel_table_transposed=True,
        use_r4_fwht=use_r4_fwht, num_splits=num_splits, slots_grouped=False, max_tokens_per_slot=0,
    )
    out_grouped = inkling_splitk_attn_gate(
        q_ready, rel_ready, rel_table_t, sinks, k_cache, v_cache, slot_ids, pos_ids,
        gate_attn=gate, k_scales=k_sc, v_scales=v_sc, kv_mode=kv_mode,
        sliding_window=sw, is_ring_cache=is_sliding, rel_table_transposed=True,
        use_r4_fwht=use_r4_fwht, num_splits=num_splits, slots_grouped=True, max_tokens_per_slot=w_len,
    )
    assert out_grouped.shape == out_ungrouped.shape
    assert torch.isfinite(out_grouped.float()).all()
    tol = 1e-2 if dev.type == "cuda" else 1e-4
    assert torch.allclose(out_grouped.float(), out_ungrouped.float(), atol=tol, rtol=tol)


def test_pass7_tap48_matches_final_norm_hidden() -> None:
    """Verify final visit tap in taps_out_buf is overwritten with post-final_res_query/final_norm_w h_norm."""
    model, cfg = _build_mini_model(seed=701)
    model = model.to(dtype=torch.bfloat16)
    runner = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    n_visits = cfg.total_visits
    tap_ids_1based = (1, max(2, n_visits // 2), n_visits)
    runner.set_tap_layers(tap_ids_1based)

    toks = torch.tensor([3, 9, 15, 22], dtype=torch.long)
    slots = torch.zeros((4,), dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    _, taps_buf = runner.forward_tokens_gpu(
        toks,
        slots,
        pos,
        capture_hidden=True,
        raw_logits=False,
        kv_len_hint=4,
        update_cache=True,
        slots_grouped=True,
        max_tokens_per_slot=4,
    )
    assert taps_buf is not None
    assert runner._last_hidden_tap is not None
    last_tap_slot = len(tap_ids_1based) - 1
    assert torch.equal(taps_buf[:, last_tap_slot, :], runner._last_hidden_tap)

    # Also verify prefill() propagates the final-normed last tap into _last_layer_taps.
    runner.prefill(toks.unsqueeze(0), chunk_size=4, capture_hidden=True)
    assert runner._last_layer_taps is not None
    assert runner._last_hidden_tap is not None
    assert torch.equal(runner._last_layer_taps[n_visits - 1], runner._last_hidden_tap)


def test_pass7_capture_graph_restores_pos0_kv_scales_and_reuses_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify capture_graph preserves slot-0 pos-0 KV caches/scales/convs and reuses a single capture stream."""
    model, cfg = _build_mini_model(seed=702, head_dim=32)
    model = model.to(dtype=torch.bfloat16)
    runner = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="r4kv",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    # Prefill to populate slot-0 pos-0 KV caches, R4KV scales, and conv rings.
    runner.prefill(torch.tensor([[5, 11, 17, 23]], dtype=torch.long), chunk_size=4)
    ref_k0 = [b[0, :, 0, :].clone() for b in runner._k_caches]
    ref_v0 = [b[0, :, 0, :].clone() for b in runner._v_caches]
    ref_ks0 = [s[0, :, 0, :].clone() if s is not None else None for s in runner._k_scales]
    ref_vs0 = [s[0, :, 0, :].clone() if s is not None else None for s in runner._v_scales]
    ref_kc0 = [b[0, 0, :].clone() for b in runner._k_convs]
    ref_vc0 = [b[0, 0, :].clone() for b in runner._v_convs]
    ref_ac0 = [b[0, 0, :].clone() for b in runner._attn_convs]
    ref_mc0 = [b[0, 0, :].clone() for b in runner._mlp_convs]

    created_streams: list[object] = []

    class _DummyStream:
        def __init__(self, device: object = None) -> None:
            self.device = device
            created_streams.append(self)

        def wait_stream(self, other: object) -> None:
            _ = other

    class _DummyCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
            _ = (exc_type, exc, tb)
            return False

    class _DummyGraph:
        pass

    monkeypatch.setattr(torch.cuda, "Stream", _DummyStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _DummyStream.__new__(_DummyStream))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _DummyCtx())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda g, stream=None: _DummyCtx())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    runner.use_cuda_graph = True

    e1 = runner.capture_graph(1, capture_hidden=False, raw_logits=True, kv_len_hint=16)
    e2 = runner.capture_graph(4, capture_hidden=False, raw_logits=True, kv_len_hint=16)
    assert e1 is not None and e2 is not None
    # Persistent capture stream allocated exactly once across multiple capture_graph calls.
    assert len(created_streams) == 1
    assert runner._capture_stream is created_streams[0]

    for b, r in zip(runner._k_caches, ref_k0):
        assert torch.equal(b[0, :, 0, :], r)
    for b, r in zip(runner._v_caches, ref_v0):
        assert torch.equal(b[0, :, 0, :], r)
    for s, r in zip(runner._k_scales, ref_ks0):
        if s is not None and r is not None:
            assert torch.equal(s[0, :, 0, :], r)
    for s, r in zip(runner._v_scales, ref_vs0):
        if s is not None and r is not None:
            assert torch.equal(s[0, :, 0, :], r)
    for b, r in zip(runner._k_convs, ref_kc0):
        assert torch.equal(b[0, 0, :], r)
    for b, r in zip(runner._v_convs, ref_vc0):
        assert torch.equal(b[0, 0, :], r)
    for b, r in zip(runner._attn_convs, ref_ac0):
        assert torch.equal(b[0, 0, :], r)
    for b, r in zip(runner._mlp_convs, ref_mc0):
        assert torch.equal(b[0, 0, :], r)


def test_pass7_chunked_fp8_quantize_and_16_bf16_conv_ring_rollback() -> None:
    """Verify chunked _quantize_rowwise_fp8 bit-exactness and 16-slot BF16 conv ring rollback parity."""
    torch.manual_seed(703)
    w = torch.randn((37, 64), dtype=torch.bfloat16) * 0.5
    w[5].zero_()
    w_full, s_full = _quantize_rowwise_fp8(w, pad_rows_to_16=True, chunk_rows=8192)
    w_chunk, s_chunk = _quantize_rowwise_fp8(w, pad_rows_to_16=True, chunk_rows=7)
    assert w_chunk.shape == (48, 64)
    assert torch.equal(w_chunk.view(torch.uint8), w_full.view(torch.uint8))
    assert torch.equal(s_chunk, s_full)

    model, _ = _build_mini_model(seed=704)
    model = model.to(dtype=torch.bfloat16)
    r_small = Inkling2FusedRunner(
        model,
        max_seq_len=64,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    r_ref = Inkling2FusedRunner(
        model,
        max_seq_len=64,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        conv_history_cap=64,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    assert r_small.conv_cap == 16
    assert r_small._k_convs[0].dtype == torch.bfloat16
    assert r_small._attn_convs[0].dtype == torch.bfloat16
    assert r_small._mlp_convs[0].dtype == torch.bfloat16

    prompt = torch.tensor([[2, 7, 13, 19, 25, 31, 4, 9, 14, 21]], dtype=torch.long)
    lg_a = r_small.prefill(prompt, chunk_size=10)
    lg_b = r_ref.prefill(prompt, chunk_size=10)
    assert torch.equal(lg_a, lg_b)

    # Simulate an 8-token speculative verify block at pos 10..17 where 0 drafts are accepted,
    # then decode pos 11 with a corrected token and confirm 16-slot ring rollback is exact.
    r_small.verify_tokens(torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long), start_pos=10)
    r_ref.decode_one(1, 10)
    d_small = r_small.decode_one(29, 11)
    d_ref = r_ref.decode_one(29, 11)
    assert torch.equal(d_small, d_ref)


def test_pass7_cuda_sources_static_hygiene_and_optimizations() -> None:
    """Verify Pass 7 Track A CUDA optimizations and static delimiter/ASCII hygiene across both .cu files."""
    inkling_cu = (_REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cu").read_text(encoding="ascii")
    spec_cu_path = _REPO_ROOT / "mate" / "csrc" / "mate_spec_gpu.cu"
    spec_raw = spec_cu_path.read_bytes()
    assert not [b for b in spec_raw if b >= 128]
    spec_cu = spec_raw.decode("ascii")
    _check_balanced_delimiters(spec_cu)

    # P0-2c: mixed-dtype stochastic verify without 134 MB cast allocation.
    assert "template <typename TargetT, typename DraftT, typename IdT>" in spec_cu
    assert "draft_logits.to(" not in spec_cu

    # P0-3a: device-keyed barriers and router counter.
    assert "struct InkDeviceSyncBufs" in inkling_cu
    assert "ink_device_sync_map()" in inkling_cu

    # P0-3b: M=1 L1 x-reads, R=2 rows/warp, and full-warp 8-element tail.
    assert "ink_fp8_gemv_2row_vec16" in inkling_cu
    assert "const bool use_sh_x = (M > 1)" in inkling_cu
    assert "ink_fp8x16_bf16x16_dot2_f32" in inkling_cu
    assert "ink_fp8x8_bf16x8_dot2_f32" in inkling_cu


def test_r4k_r2v_pack_unpack_and_runner_parity() -> None:
    """Verify R4K_R2V 2-bit mid-riser pack/unpack parity, zero-group handling, and Inkling2FusedRunner accuracy."""
    from mate.cuda_ext._ops_inkling import _fwht_last_dim
    from mate.inkling2_exact import (
        KV_MODE_R4K_R2V,
        _parse_kv_mode,
        _r2_pack_vec,
        _r2_unpack_vec,
    )

    assert KV_MODE_R4K_R2V == 3
    for alias in ("r4k_r2v", "r4r2", "r4k2v", "r4_r2"):
        assert _parse_kv_mode(alias) == KV_MODE_R4K_R2V

    # Exact mid-riser levels {-1.5, -0.5, +0.5, +1.5} must round-trip with 0 error and exact bit layout.
    exact_levels = torch.tensor([-1.5, -0.5, 0.5, 1.5] * 8, dtype=torch.float32).unsqueeze(0)
    packed_exact, sc_exact = _r2_pack_vec(exact_levels, torch.float16)
    assert packed_exact.shape == (1, 8)
    assert sc_exact.shape == (1, 1)
    assert float(sc_exact[0, 0].item()) == pytest.approx(1.0, abs=1e-4)
    # codes [0, 1, 2, 3] packed as 0 | (1<<2) | (2<<4) | (3<<6) = 0xE4 = 228.
    assert torch.all(packed_exact == 0xE4)
    unpacked_exact = _r2_unpack_vec(packed_exact, sc_exact)
    assert torch.allclose(unpacked_exact, exact_levels, atol=1e-5)

    # All-zero group must produce scale == 0 and exact 0.0 unpacked output.
    zeros = torch.zeros((2, 128), dtype=torch.float32)
    z_packed, z_sc = _r2_pack_vec(zeros, torch.float16)
    assert torch.all(z_sc == 0.0)
    assert torch.all(_r2_unpack_vec(z_packed, z_sc) == 0.0)

    # Random D=128 FWHT-rotated vectors achieve strong reconstruction cosine with 4x smaller V storage.
    torch.manual_seed(801)
    x = torch.randn((4, 128), dtype=torch.float32)
    x_rot = _fwht_last_dim(x)
    p_rot, s_rot = _r2_pack_vec(x_rot, torch.float16)
    assert p_rot.shape == (4, 32)
    x_rec = _fwht_last_dim(_r2_unpack_vec(p_rot, s_rot))
    cos_v = float(F.cosine_similarity(x_rec.reshape(-1), x.reshape(-1), dim=0).item())
    assert cos_v > 0.90, f"R2V FWHT cosine too low: {cos_v}"

    # End-to-end Inkling2FusedRunner with global_kv_mode='r4k_r2v' vs BF16 reference.
    model, cfg = _build_mini_model(seed=802, head_dim=32)
    model = model.to(dtype=torch.bfloat16)
    r_bf16 = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    r_r4r2 = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="r4k_r2v",
        sliding_kv_mode="bf16",
        use_r4_fwht=True,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    global_visits = [i for i, is_sl in enumerate(r_r4r2._visit_is_sliding) if not is_sl]
    assert len(global_visits) > 0
    for vi in global_visits:
        assert r_r4r2._k_caches[vi].shape[-1] == cfg.head_dim // 2
        assert r_r4r2._v_caches[vi].shape[-1] == cfg.head_dim // 4
        assert r_r4r2._v_caches[vi].nbytes == r_r4r2._k_caches[vi].nbytes // 2

    prompt = torch.tensor([[3, 11, 19, 27, 5, 14, 22, 31]], dtype=torch.long)
    lg_ref = r_bf16.prefill(prompt, chunk_size=8, return_all_logits=True)
    lg_r4r2 = r_r4r2.prefill(prompt, chunk_size=8, return_all_logits=True)
    assert torch.isfinite(lg_r4r2).all()
    cos_pre = float(F.cosine_similarity(lg_r4r2.float().reshape(-1), lg_ref.float().reshape(-1), dim=0).item())
    assert cos_pre > 0.92, f"r4k_r2v prefill cosine too low: {cos_pre}"

    dec_ref = r_bf16.decode_one(9, 8)
    dec_r4r2 = r_r4r2.decode_one(9, 8)
    assert torch.isfinite(dec_r4r2).all()
    cos_dec = float(F.cosine_similarity(dec_r4r2.float().reshape(-1), dec_ref.float().reshape(-1), dim=0).item())
    assert cos_dec > 0.92, f"r4k_r2v decode cosine too low: {cos_dec}"

    ver_ref = r_bf16.verify_tokens(torch.tensor([12, 18, 25], dtype=torch.long), start_pos=9)
    ver_r4r2 = r_r4r2.verify_tokens(torch.tensor([12, 18, 25], dtype=torch.long), start_pos=9)
    assert torch.isfinite(ver_r4r2).all()
    cos_ver = float(F.cosine_similarity(ver_r4r2.float().reshape(-1), ver_ref.float().reshape(-1), dim=0).item())
    assert cos_ver > 0.85, f"r4k_r2v verify cosine too low: {cos_ver}"

    # Verify r4k_r2v verify_tokens matches sequential decode_one identically.
    r_r4r2_seq = Inkling2FusedRunner(
        model,
        max_seq_len=32,
        global_kv_mode="r4k_r2v",
        sliding_kv_mode="bf16",
        use_r4_fwht=True,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    r_r4r2_seq.prefill(prompt, chunk_size=8)
    r_r4r2_seq.decode_one(9, 8)
    seq_ver = torch.stack(
        [r_r4r2_seq.decode_one(tok, 9 + i)[0] for i, tok in enumerate((12, 18, 25))], dim=0
    ).unsqueeze(0)
    assert torch.allclose(ver_r4r2.float(), seq_ver.float(), atol=1e-4, rtol=1e-4)


def test_embed_offload_cpu_bit_exact_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify embed_offload_cpu releases GPU embed weight and stays bit-exact with standard runner including graph replay."""
    m_ref, cfg = _build_mini_model(seed=803, head_dim=32)
    m_ref = m_ref.to(dtype=torch.bfloat16)
    m_off, _ = _build_mini_model(seed=803, head_dim=32)
    m_off = m_off.to(dtype=torch.bfloat16)

    r_ref = Inkling2FusedRunner(
        m_ref,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        embed_offload_cpu=False,
    )
    r_off = Inkling2FusedRunner(
        m_off,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        embed_offload_cpu=True,
    )
    assert m_off.embed_tokens.weight.numel() == 0
    assert r_off._embed_weight_cpu is not None
    assert r_off._embed_weight_cpu.shape == (cfg.vocab_size, cfg.hidden_size)

    prompt = torch.tensor([[4, 13, 21, 7, 16, 28]], dtype=torch.long)
    lg_ref = r_ref.prefill(prompt, chunk_size=6, return_all_logits=True)
    lg_off = r_off.prefill(prompt, chunk_size=6, return_all_logits=True)
    assert torch.equal(lg_off, lg_ref)

    d_ref_int = r_ref.decode_one(10, 6)
    d_off_int = r_off.decode_one(10, 6)
    assert torch.equal(d_off_int, d_ref_int)

    d_ref_t = r_ref.decode_one(torch.tensor([15], dtype=torch.long), 7)
    d_off_t = r_off.decode_one(torch.tensor([15], dtype=torch.long), 7)
    assert torch.equal(d_off_t, d_ref_t)

    v_toks = torch.tensor([2, 8, 19], dtype=torch.long)
    v_ref = r_ref.verify_tokens(v_toks, start_pos=8)
    v_off = r_off.verify_tokens(v_toks, start_pos=8)
    assert torch.equal(v_off, v_ref)

    # Verify capture_graph + replay populates static embed_in staging buffer without touching empty embed_tokens.
    replayed: list[bool] = []

    class _DummyStream:
        def __init__(self, device: object = None) -> None:
            self.device = device

        def wait_stream(self, other: object) -> None:
            _ = other

    class _DummyCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
            _ = (exc_type, exc, tb)
            return False

    class _DummyGraph:
        def replay(self) -> None:
            replayed.append(True)

    monkeypatch.setattr(torch.cuda, "Stream", _DummyStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _DummyStream.__new__(_DummyStream))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: _DummyCtx())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _DummyGraph)
    monkeypatch.setattr(torch.cuda, "graph", lambda g, stream=None: _DummyCtx())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    r_off.use_cuda_graph = True

    entry = r_off.capture_graph(1, capture_hidden=False, raw_logits=True, kv_len_hint=16)
    assert entry is not None
    assert entry["embed_in"] is not None
    assert entry["embed_in"].shape == (1, cfg.hidden_size)
    r_off.decode_one(11, 11, raw_logits=True)
    assert len(replayed) == 1
    assert torch.equal(entry["embed_in"][0], r_off._embed_weight_cpu[11])


def test_run_inkling_fused_batch_gpu_track_step_peak_and_e2e() -> None:
    """Verify e2e_wall_tok_s is always returned and track_step_peak reports peak >= p95 >= median > 0."""
    model, cfg = _build_mini_model(seed=804, head_dim=32)
    model = model.to(dtype=torch.bfloat16)
    runner = Inkling2FusedRunner(
        model,
        max_seq_len=48,
        max_batch_size=2,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
    )
    prompts = [[2, 5, 9, 13], [3, 7, 11, 15]]

    # Default track_step_peak=False: e2e_wall_tok_s present, peak keys omitted.
    out_default = run_inkling_fused_batch_gpu(
        runner, prompts, max_new_tokens=6, temperature=0.0, track_step_peak=False
    )
    assert "e2e_wall_tok_s" in out_default
    expected_e2e = float(out_default["total_emitted_tokens"]) / max(
        1e-9, float(out_default["prefill_s"]) + float(out_default["decode_s"])
    )
    assert out_default["e2e_wall_tok_s"] == pytest.approx(expected_e2e, rel=1e-6)
    assert "peak_step_tok_s" not in out_default
    assert "p95_step_tok_s" not in out_default
    assert "median_step_tok_s" not in out_default

    # Non-DSpark with track_step_peak=True.
    out_peak = run_inkling_fused_batch_gpu(
        runner, prompts, max_new_tokens=6, temperature=0.0, track_step_peak=True
    )
    assert "e2e_wall_tok_s" in out_peak
    assert out_peak["peak_step_tok_s"] >= out_peak["p95_step_tok_s"] >= out_peak["median_step_tok_s"] > 0.0

    # DSpark batched path with stub drafter and track_step_peak=True.
    class _StubDrafter:
        class _Cfg:
            target_layer_ids = (1, 2)

        config = _Cfg()

        def reset_gpu(self) -> None:
            return None

        def append_context_gpu(
            self, taps: torch.Tensor, positions_gpu: torch.Tensor | None = None, expected_batch: int = 1
        ) -> None:
            _ = (taps, positions_gpu, expected_batch)

        def crop_gpu(self, seq_lens: torch.Tensor) -> None:
            _ = seq_lens

        def draft_block_gpu(
            self,
            anchor_b: torch.Tensor,
            *,
            pos_t: torch.Tensor,
            num_draft_tokens: int,
            block_len: int,
            temperature: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _ = (pos_t, block_len, temperature)
            bsz_i = int(anchor_b.shape[0])
            draft_ids = torch.zeros((bsz_i, num_draft_tokens), device=anchor_b.device, dtype=torch.int64)
            draft_logits = torch.zeros(
                (bsz_i, num_draft_tokens, cfg.unpadded_vocab_size), device=anchor_b.device, dtype=torch.float32
            )
            return draft_ids, draft_logits

    out_dspark = run_inkling_fused_batch_gpu(
        runner,
        prompts,
        max_new_tokens=8,
        temperature=0.0,
        drafter=_StubDrafter(),
        spec_k=3,
        track_step_peak=True,
    )
    assert out_dspark["used_dspark"] is True
    assert out_dspark["e2e_wall_tok_s"] > 0.0
    assert out_dspark["peak_step_tok_s"] >= out_dspark["p95_step_tok_s"] >= out_dspark["median_step_tok_s"] > 0.0


def test_pass8_track_b_cuda_static_hygiene() -> None:
    """Verify Pass 8 Track B CUDA kernels (softcap-gumbel, 512T verify, R4K_R2V, PDL) and ASCII/delimiter hygiene."""
    inkling_raw = _INKLING_CU.read_bytes()
    inkling_cuh_path = _INKLING_CU.with_suffix(".cuh")
    inkling_cuh_raw = inkling_cuh_path.read_bytes()
    spec_path = _REPO_ROOT / "mate" / "csrc" / "mate_spec_gpu.cu"
    spec_raw = spec_path.read_bytes()
    assert not [b for b in inkling_raw if b >= 128]
    assert not [b for b in inkling_cuh_raw if b >= 128]
    assert not [b for b in spec_raw if b >= 128]
    inkling_cu = inkling_raw.decode("ascii")
    inkling_cuh = inkling_cuh_raw.decode("ascii")
    inkling_src = inkling_cuh + "\n" + inkling_cu
    spec_cu = spec_raw.decode("ascii")
    _check_balanced_delimiters(inkling_cu)
    _check_balanced_delimiters(inkling_cuh)
    _check_balanced_delimiters(spec_cu)

    for sym in (
        "kVerifyThreads = 512",
        "philox_u32x4",
        "online_softmax_add",
        "softcap_gumbel_sample_kernel",
        "increment_step_counter_kernel",
        "mate_cuda_softcap_gumbel_sample",
    ):
        assert sym in spec_cu, f"expected Pass 8 symbol {sym} missing from mate_spec_gpu.cu"

    for sym in (
        "KV_MODE_R4K_R2V = 3",
        "ink_r2_pack_warp",
        "ink_decode_r2_elem",
        "InkR4kR2vRaw",
        "InkR4kR2vBlock8",
        "ink_unpack_r2_u16_to_bf16x8",
        "ink_pdl_wait_dependents",
        "ink_pdl_trigger_launch_completion",
        "ink_launch_pdl",
        "cudaLaunchAttributeProgrammaticStreamSerialization",
        "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)",
    ):
        assert sym in inkling_src, f"expected Pass 8 symbol {sym} missing from mate_inkling_engine.{{cuh,cu}}"


def test_release_bf16_dense_lossless_rebinds_views_and_reuses_second_runner() -> None:
    """Lossless BF16 release_bf16_dense rebinds zero-copy slice views without destroying model or blocking a 2nd runner."""
    m_ref, cfg = _build_mini_model(seed=419)
    m_opt, _ = _build_mini_model(seed=419)
    m_ref = m_ref.to(dtype=torch.bfloat16)
    m_opt = m_opt.to(dtype=torch.bfloat16)

    r_ref = Inkling2FusedRunner(
        m_ref,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=False,
        release_bf16_dense=False,
    )
    r1 = Inkling2FusedRunner(
        m_opt,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=False,
        release_bf16_dense=True,
    )

    for lid, lyr in enumerate(m_opt.layers):
        attn = lyr.self_attn
        lc = r1._layer_cache[lid]
        if lc["fused_all_w"] is not None:
            base_ptr = lc["fused_all_w"].untyped_storage().data_ptr()
            for lin in (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                attn.rel_proj_linear,
                attn.gate_proj,
                attn.sink_proj,
            ):
                assert lin.weight.numel() > 0
                assert lin.weight.untyped_storage().data_ptr() == base_ptr
        else:
            q_ptr = lc["fused_q_w"].untyped_storage().data_ptr()
            for lin in (attn.q_proj, attn.rel_proj_linear, attn.gate_proj, attn.sink_proj):
                assert lin.weight.numel() > 0
                assert lin.weight.untyped_storage().data_ptr() == q_ptr
            if lc["k_proj_w_fused"] is not None:
                k_ptr = lc["k_proj_w_fused"].untyped_storage().data_ptr()
                assert attn.k_proj.weight.untyped_storage().data_ptr() == k_ptr
                assert attn.k_sconv.weight_proj.weight.untyped_storage().data_ptr() == k_ptr
            if lc["v_proj_w_fused"] is not None:
                v_ptr = lc["v_proj_w_fused"].untyped_storage().data_ptr()
                assert attn.v_proj.weight.untyped_storage().data_ptr() == v_ptr
                assert attn.v_sconv.weight_proj.weight.untyped_storage().data_ptr() == v_ptr
        assert attn.o_proj.weight.untyped_storage().data_ptr() == lc["o_proj_w"].untyped_storage().data_ptr()
        if cfg.is_loop_layer(lid):
            d_ptr = lc["msg_down_3"].untyped_storage().data_ptr()
            for mg in (lyr.q_msg_gate, lyr.k_msg_gate, lyr.v_msg_gate):
                assert mg is not None and mg.down_w.numel() > 0
                assert mg.down_w.untyped_storage().data_ptr() == d_ptr

    from mate.inkling2_exact import Inkling2ExactRunner

    prompt = torch.tensor([[3, 11, 17, 5, 9]], dtype=torch.long)
    out_ref = Inkling2ExactRunner(
        m_ref, max_seq_len=32, device=torch.device("cpu"), dtype=torch.bfloat16
    ).prefill(prompt, chunk_size=5, return_all_logits=True)
    out_opt = Inkling2ExactRunner(
        m_opt, max_seq_len=32, device=torch.device("cpu"), dtype=torch.bfloat16
    ).prefill(prompt, chunk_size=5, return_all_logits=True)
    assert float((out_opt - out_ref).abs().max().item()) < 2e-2

    r2 = Inkling2FusedRunner(
        m_opt,
        max_seq_len=32,
        global_kv_mode="bf16",
        sliding_kv_mode="bf16",
        use_r4_fwht=False,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        use_cuda_graph=False,
        dense_fp8=False,
        release_bf16_dense=True,
    )
    for lid in range(cfg.num_hidden_layers):
        lc1 = r1._layer_cache[lid]
        lc2 = r2._layer_cache[lid]
        for key in ("fused_all_w", "fused_q_w", "k_proj_w_fused", "v_proj_w_fused", "o_proj_w", "msg_down_3"):
            if lc1[key] is not None:
                assert lc2[key] is not None
                assert lc2[key].data_ptr() == lc1[key].data_ptr()

    lg_ref = r_ref.prefill(prompt, chunk_size=5, return_all_logits=True)
    lg_r1 = r1.prefill(prompt, chunk_size=5, return_all_logits=True)
    d_ref = r_ref.decode_one(14, 5)
    d_r1 = r1.decode_one(14, 5)
    del r1
    lg_r2 = r2.prefill(prompt, chunk_size=5, return_all_logits=True)
    d_r2 = r2.decode_one(14, 5)

    assert torch.equal(lg_r1, lg_ref)
    assert torch.equal(lg_r2, lg_r1)
    assert torch.equal(d_r1, d_ref)
    assert torch.equal(d_r2, d_r1)







