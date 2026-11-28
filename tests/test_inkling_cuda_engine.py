"""Static CUDA checks and exact CPU parity tests for the 6 fused Inkling-2-Mini engine ops."""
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
    inkling_post_attn_mlp_pre,
    inkling_post_mlp_res,
    inkling_pre_attn_fused,
    inkling_qkv_sconv_clip_write,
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
    _block_attn_res,
    _weighted_rms_norm,
    merge_inkling_message_queries,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_INKLING_CUH = _REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cuh"
_INKLING_CU = _REPO_ROOT / "mate" / "csrc" / "mate_inkling_engine.cu"
_OPS_INKLING_PY = _REPO_ROOT / "mate" / "cuda_ext" / "_ops_inkling.py"

_EXPECTED_KERNEL_SYMBOLS: tuple[str, ...] = (
    "mate_cuda_inkling_pre_attn_fused",
    "mate_cuda_inkling_bf16_gemv_fused",
    "mate_cuda_inkling_qkv_sconv_clip_write",
    "mate_cuda_inkling_splitk_attn_gate",
    "mate_cuda_inkling_post_attn_mlp_pre",
    "mate_cuda_inkling_post_mlp_res",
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
