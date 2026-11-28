"""Exact Inkling-2-Mini looped transformer forward, KV/conv cache, and rollback runner.

Implements the exact Inkling2LoopForCausalLM text architecture (24 physical layers,
layers 6..17 looped 3x for 48 visits) with zero-copy NVFP4/MXFP8 or CPTC trellis
linear/MoE layers, rollbackable per-visit KV and 4-tap short-convolution caches,
and visit-level hidden tap capture for Inkling MTP speculative decoding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Inkling2ExactConfig:
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    rel_extent: int = 1024
    sliding_window_size: int = 1024
    local_layer_ids: tuple[int, ...] = (
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22
    )
    conv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    final_logit_softcapping: float = 30.0
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    loop_start: int = 6
    loop_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64

    @property
    def num_loop_layers(self) -> int:
        return self.loop_end - self.loop_start

    @property
    def total_visits(self) -> int:
        return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

    def is_sliding(self, layer_idx: int) -> bool:
        return layer_idx in self.local_layer_ids

    def is_loop_layer(self, layer_idx: int) -> bool:
        return self.loop_start <= layer_idx < self.loop_end

    @classmethod
    def from_hf_dict(cls, raw: dict[str, Any]) -> "Inkling2ExactConfig":
        tcfg = raw.get("text_config", raw)
        lc = tcfg.get("loop_config") or raw.get("loop_config") or {}
        local_ids = tcfg.get("local_layer_ids")
        if local_ids is None:
            local_ids = cls.local_layer_ids
        return cls(
            vocab_size=int(tcfg.get("vocab_size", 201024)),
            unpadded_vocab_size=int(tcfg.get("unpadded_vocab_size", tcfg.get("vocab_size", 200058))),
            hidden_size=int(tcfg.get("hidden_size", 2304)),
            num_hidden_layers=int(tcfg.get("num_hidden_layers", 24)),
            num_attention_heads=int(tcfg.get("num_attention_heads", 24)),
            num_key_value_heads=int(tcfg.get("num_key_value_heads", 8)),
            head_dim=int(tcfg.get("head_dim", 128)),
            d_rel=int(tcfg.get("d_rel", 16)),
            rel_extent=int(tcfg.get("rel_extent", 1024)),
            sliding_window_size=int(tcfg.get("sliding_window_size", 1024)),
            local_layer_ids=tuple(int(i) for i in local_ids),
            conv_kernel_size=int(tcfg.get("sconv_kernel_size", tcfg.get("conv_kernel_size", 4))),
            n_layers_per_attn_res_block=int(tcfg.get("n_layers_per_attn_res_block", 6)),
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
            qk_l2_clip_threshold=float(tcfg.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tcfg.get("rel_l2_clip_threshold", 8.0)),
            log_scaling_n_floor=int(tcfg.get("log_scaling_n_floor", 8192)),
            log_scaling_alpha=float(tcfg.get("log_scaling_alpha", 0.1)),
            final_logit_softcapping=float(tcfg.get("final_logit_softcapping", 30.0)),
            n_routed_experts=int(tcfg.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tcfg.get("num_experts_per_tok", 8)),
            intermediate_size=int(tcfg.get("intermediate_size", 1152)),
            mlp_gate_softcap=float(tcfg.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tcfg.get("mlp_up_softcap", 25.0)),
            route_scale=float(tcfg.get("route_scale", tcfg.get("routed_scaling_factor", 8.0))),
            loop_start=int(lc.get("core_start", tcfg.get("loop_layer_index_start", 6))),
            loop_end=int(lc.get("core_end", tcfg.get("loop_layer_index_end", 18))),
            loop_num_passes=int(lc.get("num_passes", tcfg.get("loop_num_passes", 3))),
            loop_gate_rank=int(lc.get("gate_rank", tcfg.get("loop_gate_rank", 64))),
        )


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return xf.to(in_dtype)


def _weighted_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * weight.float()).to(in_dtype)


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(in_dtype)


def _scaled_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
    position_ids: torch.Tensor | None = None,
    *,
    log_scaling: bool = False,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    if scale is not None:
        xf = xf * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    xf = (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(in_dtype)
    if log_scaling and position_ids is not None:
        tau = 1.0 + log_alpha * torch.log(((position_ids + 1).float() / float(log_n_floor)).clamp(min=1.0))
        xf = (xf.float() * tau[..., None, None]).to(in_dtype)
    return xf


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return x
    return torch.tanh(x / cap) * cap


class Inkling2ConvHistory:
    """Rollbackable causal history ring buffer for a single 4-tap short convolution."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        *,
        history_cap: int = 64,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.cap = max(int(history_cap), int(kernel_size) + 8)
        self.buf = torch.zeros((1, self.cap, self.channels), device=device, dtype=dtype)
        self.seq_len = 0

    def reset(self) -> None:
        self.buf.zero_()
        self.seq_len = 0

    def crop(self, seq_len: int) -> None:
        self.seq_len = max(0, int(seq_len))

    def get_windows(self, x_f32: torch.Tensor, start_pos: int, *, update: bool = True) -> torch.Tensor:
        """Return causal lag windows [B, T, C, K] where index lag=0 is current token."""
        bsz, seq_len, ch = x_f32.shape
        k = self.kernel_size
        k_minus_1 = k - 1
        assert bsz == 1 and ch == self.channels

        if k_minus_1 > 0:
            prev_pos = [start_pos - k_minus_1 + i for i in range(k_minus_1)]
            prefix = x_f32.new_zeros((1, k_minus_1, ch))
            for i, p in enumerate(prev_pos):
                if 0 <= p < self.seq_len:
                    prefix[:, i, :].copy_(self.buf[:, p % self.cap, :])
            ctx = torch.cat([prefix, x_f32], dim=1)
        else:
            ctx = x_f32

        if update and seq_len > 0:
            take = min(seq_len, self.cap)
            src = x_f32[:, seq_len - take :, :]
            s_off = (start_pos + seq_len - take) % self.cap
            first = min(take, self.cap - s_off)
            self.buf[:, s_off : s_off + first, :].copy_(src[:, :first, :])
            if first < take:
                self.buf[:, : take - first, :].copy_(src[:, first:, :])
            self.seq_len = start_pos + seq_len

        # ctx: [1, T + K - 1, C] -> unfold along dim=1 -> [1, T, C, K], flip so lag=0 is x[t]
        return ctx.unfold(1, k, 1).flip(-1)


class Inkling2ExactStaticShortConv(nn.Module):
    """Exact Inkling2LoopShortConvolution: (conv1d(x) + x) / sqrt(K + 1)."""

    def __init__(self, weight_c1k: torch.Tensor) -> None:
        super().__init__()
        # weight_c1k: [C, 1, K] in conv1d order (last index is lag 0). Flip to lag-first [C, K].
        w = weight_c1k.detach().float()
        if w.ndim == 3 and w.shape[1] == 1:
            w = w[:, 0, :]
        elif w.ndim == 2 and w.shape[0] <= 8 and w.shape[1] > 8:
            # Already [K, C] lag-first static_w format
            self.register_buffer("w_lag", w.transpose(0, 1).contiguous())
            self.kernel_size = int(self.w_lag.shape[1])
            self.out_scale = 1.0 / math.sqrt(float(self.kernel_size + 1))
            return
        self.register_buffer("w_lag", w.flip(-1).contiguous())
        self.kernel_size = int(self.w_lag.shape[1])
        self.out_scale = 1.0 / math.sqrt(float(self.kernel_size + 1))

    def forward(
        self,
        x: torch.Tensor,
        hist: Inkling2ConvHistory,
        start_pos: int,
        *,
        update: bool = True,
    ) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        win = hist.get_windows(xf, start_pos, update=update)  # [1, T, C, K]
        conv_out = (win * self.w_lag.view(1, 1, -1, self.kernel_size)).sum(dim=-1)
        return ((conv_out + xf) * self.out_scale).to(in_dtype)


class Inkling2ExactDynamicShortConv(nn.Module):
    """Exact Inkling2LoopDynamicShortConvolution: (sum(w * x_lag) + x) / sqrt(2*K + 1)."""

    def __init__(
        self,
        static_weight_kc: torch.Tensor,
        weight_proj: nn.Module,
        num_kv_heads: int,
    ) -> None:
        super().__init__()
        # static_weight_kc: [K, C], lag=0 is index 0
        self.num_kv_heads = int(num_kv_heads)
        self.kernel_size = int(static_weight_kc.shape[0])
        self.head_dim = int(static_weight_kc.shape[1]) // self.num_kv_heads
        self.register_buffer(
            "static_w",
            static_weight_kc.detach().float().transpose(0, 1).contiguous().view(
                1, 1, self.num_kv_heads, self.head_dim, self.kernel_size
            ),
        )
        self.weight_proj = weight_proj
        self.out_scale = 1.0 / math.sqrt(float(2 * self.kernel_size + 1))

    def forward(
        self,
        x: torch.Tensor,
        dynamic_input: torch.Tensor,
        hist: Inkling2ConvHistory,
        start_pos: int,
        *,
        update: bool = True,
    ) -> torch.Tensor:
        in_dtype = x.dtype
        bsz, seq_len, channels = x.shape
        dyn_w = self.weight_proj(dynamic_input).float().view(
            bsz, seq_len, self.num_kv_heads, 1, self.kernel_size
        )
        w = self.static_w + dyn_w
        xf = x.float()
        win = hist.get_windows(xf, start_pos, update=update).view(
            bsz, seq_len, self.num_kv_heads, self.head_dim, self.kernel_size
        )
        conv_out = (win * w).sum(dim=-1).reshape(bsz, seq_len, channels)
        return ((conv_out + xf) * self.out_scale).to(in_dtype)


class Inkling2ExactMessageGate(nn.Module):
    """Exact Inkling2LoopMessageGate: (1 - tanh(f)) * h + tanh(g) * m."""

    def __init__(
        self,
        down_weight: torch.Tensor,
        forget_weight: torch.Tensor,
        gain_weight: torch.Tensor,
        *,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("down_w", down_weight.detach().contiguous())
        self.register_buffer("forget_w", forget_weight.detach().float().contiguous())
        self.register_buffer("gain_w", gain_weight.detach().float().contiguous())

    def forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        hf = hidden_states.float()
        mf = message.float()
        cat_in = torch.cat(
            [_unweighted_rms_norm(hf, self.eps), _unweighted_rms_norm(mf, self.eps)], dim=-1
        )
        down = F.linear(cat_in.to(self.down_w.dtype), self.down_w).float()
        forget_gate = torch.tanh(F.linear(down, self.forget_w))
        msg_gate = torch.tanh(F.linear(down, self.gain_w))
        return (1.0 - forget_gate) * hf + msg_gate * mf


def _block_attn_res(
    query: torch.Tensor,
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Exact Inkling2LoopBlockAttentionResidual / MessageAttentionResidual."""
    # block_states: [B, T, N_blk, H], partial_state: [B, T, H]
    stacked = torch.cat([block_states.float(), partial_state.float().unsqueeze(-2)], dim=-2)
    stacked_norm = _unweighted_rms_norm(stacked, eps)
    hidden_size = int(stacked_norm.shape[-1])
    q = query.float().view(-1, hidden_size)  # [Q, H]
    # scores: [B, T, Q, N_blk + 1]
    scores = torch.matmul(stacked_norm, q.transpose(0, 1)).transpose(-2, -1) * (hidden_size ** -0.5)
    weights = F.softmax(scores, dim=-1, dtype=torch.float32)
    out = torch.matmul(weights, stacked_norm)  # [B, T, Q, H]
    return out.unbind(dim=-2)


class Inkling2ExactAttention(nn.Module):
    """Exact Inkling2LoopSlidingAttention or Inkling2LoopFullAttention."""

    def __init__(
        self,
        cfg: Inkling2ExactConfig,
        layer_idx: int,
        *,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        gate_proj: nn.Module,
        sink_proj: nn.Module,
        rel_proj_linear: nn.Module,
        rel_proj_table: torch.Tensor,
        q_clip_scale: torch.Tensor,
        rel_clip_scale: torch.Tensor,
        k_sconv: nn.Module,
        v_sconv: nn.Module,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.is_sliding = cfg.is_sliding(layer_idx)
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        self.d_rel = cfg.d_rel
        self.sliding_window = cfg.sliding_window_size if self.is_sliding else None
        self.rel_extent = cfg.sliding_window_size if self.is_sliding else cfg.rel_extent
        self.scaling = self.head_dim ** -0.5

        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.gate_proj = gate_proj
        self.sink_proj = sink_proj
        self.rel_proj_linear = rel_proj_linear
        self.k_sconv = k_sconv
        self.v_sconv = v_sconv

        self.register_buffer("rel_table", rel_proj_table.detach().contiguous())
        self.register_buffer("q_clip_scale", q_clip_scale.detach().float().contiguous())
        self.register_buffer("rel_clip_scale", rel_clip_scale.detach().float().contiguous())

    def forward(
        self,
        q_hidden: torch.Tensor,
        k_hidden: torch.Tensor,
        v_hidden: torch.Tensor,
        *,
        start_pos: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_hist: Inkling2ConvHistory,
        v_hist: Inkling2ConvHistory,
        update_cache: bool = True,
    ) -> torch.Tensor:
        bsz, seq_len, _ = q_hidden.shape
        dev = q_hidden.device
        dtype = q_hidden.dtype
        pos_ids = torch.arange(start_pos, start_pos + seq_len, device=dev, dtype=torch.long).unsqueeze(0)
        use_log = not self.is_sliding

        # Query projection + scaled L2 clip (+ log scale on full layers)
        q = self.q_proj(q_hidden).view(bsz, seq_len, self.num_heads, self.head_dim)
        q = _scaled_l2_clip(
            q,
            self.q_clip_scale,
            self.cfg.qk_l2_clip_threshold,
            pos_ids,
            log_scaling=use_log,
            log_n_floor=self.cfg.log_scaling_n_floor,
            log_alpha=self.cfg.log_scaling_alpha,
        ).transpose(1, 2)  # [1, H, T, D]

        # Key projection + short conv + L2 clip
        k_lin = self.k_proj(k_hidden)
        if isinstance(self.k_sconv, Inkling2ExactDynamicShortConv):
            k_conv = self.k_sconv(k_lin, k_hidden, k_hist, start_pos, update=update_cache)
        else:
            k_conv = self.k_sconv(k_lin, k_hist, start_pos, update=update_cache)
        k = _l2_clip(
            k_conv.view(bsz, seq_len, self.num_kv_heads, self.head_dim),
            self.cfg.qk_l2_clip_threshold,
        ).transpose(1, 2)  # [1, H_kv, T, D]

        # Value projection + short conv + unweighted RMS norm
        v_lin = self.v_proj(v_hidden)
        if isinstance(self.v_sconv, Inkling2ExactDynamicShortConv):
            v_conv = self.v_sconv(v_lin, v_hidden, v_hist, start_pos, update=update_cache)
        else:
            v_conv = self.v_sconv(v_lin, v_hist, start_pos, update=update_cache)
        v = _unweighted_rms_norm(
            v_conv.view(bsz, seq_len, self.num_kv_heads, self.head_dim),
            self.cfg.rms_norm_eps,
        ).transpose(1, 2)  # [1, H_kv, T, D]

        # Write KV cache
        end_pos = start_pos + seq_len
        if update_cache:
            k_cache[:, :, start_pos:end_pos, :].copy_(k)
            v_cache[:, :, start_pos:end_pos, :].copy_(v)

        # Determine active KV span
        kv_start = max(0, start_pos - self.sliding_window + 1) if self.sliding_window is not None else 0
        k_span = k_cache[:, :, kv_start:end_pos, :]
        v_span = v_cache[:, :, kv_start:end_pos, :]
        kv_len = int(k_span.shape[2])

        # Relative position bias
        rel_states = self.rel_proj_linear(q_hidden).view(bsz, seq_len, self.num_heads, self.d_rel)
        rel_states = _scaled_l2_clip(
            rel_states,
            self.rel_clip_scale,
            self.cfg.rel_l2_clip_threshold,
            pos_ids,
            log_scaling=use_log,
            log_n_floor=self.cfg.log_scaling_n_floor,
            log_alpha=self.cfg.log_scaling_alpha,
        )
        rel_logits = torch.matmul(rel_states.float(), self.rel_table.float()).transpose(1, 2)  # [1, H, T, E]

        q_pos_col = torch.arange(start_pos, end_pos, device=dev, dtype=torch.long)[:, None]
        kv_pos_row = torch.arange(kv_start, end_pos, device=dev, dtype=torch.long)[None, :]
        rel_dist = q_pos_col - kv_pos_row  # [T, KV]

        # Per-token sink logit
        sinks = self.sink_proj(q_hidden).float().transpose(1, 2).unsqueeze(-1)  # [1, H, T, 1]

        # Chunked exact attention over KV span to keep VRAM bounded at long context
        block_k = 2048
        if kv_len <= block_k:
            k_rep = k_span.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k_span
            v_rep = v_span.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v_span
            scores = torch.matmul(q, k_rep.transpose(-2, -1)).float() * self.scaling
            gather_idx = rel_dist.clamp(0, self.rel_extent - 1).view(1, 1, seq_len, kv_len).expand(
                bsz, self.num_heads, seq_len, kv_len
            )
            pos_bias = rel_logits.gather(-1, gather_idx)
            valid_rel = (rel_dist >= 0) & (rel_dist < self.rel_extent)
            pos_bias = pos_bias.masked_fill(~valid_rel.view(1, 1, seq_len, kv_len), 0.0)
            scores = scores + pos_bias
            valid_attn = rel_dist >= 0
            if self.sliding_window is not None:
                valid_attn = valid_attn & (rel_dist < self.sliding_window)
            scores = scores.masked_fill(~valid_attn.view(1, 1, seq_len, kv_len), float("-inf"))
            combined = torch.cat([scores, sinks], dim=-1)
            probs = F.softmax(combined, dim=-1)[..., :-1].to(dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(bsz, seq_len, -1)
        else:
            m_i = sinks.clone()
            l_i = torch.ones_like(sinks)
            acc = torch.zeros((bsz, self.num_heads, seq_len, self.head_dim), device=dev, dtype=torch.float32)
            for k0 in range(0, kv_len, block_k):
                k1 = min(k0 + block_k, kv_len)
                kb = k_span[:, :, k0:k1, :]
                vb = v_span[:, :, k0:k1, :]
                if self.num_kv_groups > 1:
                    kb = kb.repeat_interleave(self.num_kv_groups, dim=1)
                    vb = vb.repeat_interleave(self.num_kv_groups, dim=1)
                scores = torch.matmul(q, kb.transpose(-2, -1)).float() * self.scaling
                rd_blk = rel_dist[:, k0:k1]
                g_idx = rd_blk.clamp(0, self.rel_extent - 1).view(1, 1, seq_len, k1 - k0).expand(
                    bsz, self.num_heads, seq_len, k1 - k0
                )
                pb = rel_logits.gather(-1, g_idx)
                v_rel = (rd_blk >= 0) & (rd_blk < self.rel_extent)
                pb = pb.masked_fill(~v_rel.view(1, 1, seq_len, k1 - k0), 0.0)
                scores = scores + pb
                v_att = rd_blk >= 0
                if self.sliding_window is not None:
                    v_att = v_att & (rd_blk < self.sliding_window)
                scores = scores.masked_fill(~v_att.view(1, 1, seq_len, k1 - k0), float("-inf"))
                m_blk = scores.amax(dim=-1, keepdim=True)
                m_new = torch.maximum(m_i, m_blk)
                alpha = torch.exp(m_i - m_new)
                p = torch.exp(scores - m_new)
                l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
                acc = acc * alpha + torch.matmul(p.to(dtype), vb).float()
                m_i = m_new
            attn_out = (acc / l_i.clamp(min=1e-12)).to(dtype).transpose(1, 2).reshape(bsz, seq_len, -1)

        gate = torch.sigmoid(self.gate_proj(q_hidden).float())
        gated = (attn_out.float() * gate).to(dtype)
        return self.o_proj(gated)


class Inkling2ExactDecoderLayer(nn.Module):
    """Exact Inkling2Loop decoder layer (sliding/full, non-loop/loop)."""

    def __init__(
        self,
        cfg: Inkling2ExactConfig,
        layer_idx: int,
        *,
        self_attn: Inkling2ExactAttention,
        mlp: nn.Module,
        attn_res_query: torch.Tensor | None,
        mlp_res_query: torch.Tensor,
        post_attn_sconv: Inkling2ExactStaticShortConv,
        post_mlp_sconv: Inkling2ExactStaticShortConv,
        input_norm_w: torch.Tensor | None = None,
        q_norm_w: torch.Tensor | None = None,
        k_norm_w: torch.Tensor | None = None,
        v_norm_w: torch.Tensor | None = None,
        post_attn_norm_w: torch.Tensor,
        q_msg_gate: Inkling2ExactMessageGate | None = None,
        k_msg_gate: Inkling2ExactMessageGate | None = None,
        v_msg_gate: Inkling2ExactMessageGate | None = None,
        mlp_msg_gate: Inkling2ExactMessageGate | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.is_sliding = cfg.is_sliding(layer_idx)
        self.is_block_boundary = (self.layer_idx % cfg.n_layers_per_attn_res_block) == 0
        self.self_attn = self_attn
        self.mlp = mlp
        self.post_attn_sconv = post_attn_sconv
        self.post_mlp_sconv = post_mlp_sconv
        self.q_msg_gate = q_msg_gate
        self.k_msg_gate = k_msg_gate
        self.v_msg_gate = v_msg_gate
        self.mlp_msg_gate = mlp_msg_gate

        if attn_res_query is not None:
            self.register_buffer("attn_res_query", attn_res_query.detach().float().contiguous())
        else:
            self.attn_res_query = None
        self.register_buffer("mlp_res_query", mlp_res_query.detach().float().contiguous())
        if input_norm_w is not None:
            self.register_buffer("input_norm_w", input_norm_w.detach().float().contiguous())
        else:
            self.input_norm_w = None
        if q_norm_w is not None:
            self.register_buffer("q_norm_w", q_norm_w.detach().float().contiguous())
            self.register_buffer("k_norm_w", k_norm_w.detach().float().contiguous())
            self.register_buffer("v_norm_w", v_norm_w.detach().float().contiguous())
        else:
            self.q_norm_w = None
            self.k_norm_w = None
            self.v_norm_w = None
        self.register_buffer("post_attn_norm_w", post_attn_norm_w.detach().float().contiguous())

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        *,
        messages: torch.Tensor | None,
        start_pos: int,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        convs: tuple[Inkling2ConvHistory, Inkling2ConvHistory, Inkling2ConvHistory, Inkling2ConvHistory],
        update_cache: bool = True,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        eps = self.cfg.rms_norm_eps
        k_hist, v_hist, attn_hist, mlp_hist = convs
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states
            if self.attn_res_query is not None:
                h_in = _block_attn_res(self.attn_res_query, block_states, h_in, eps=eps)[0]
            if messages is None:
                q_h = k_h = v_h = _weighted_rms_norm(h_in, self.input_norm_w, eps).to(dtype)
                mlp_msg = None
            else:
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(dim=-2)
                assert self.q_msg_gate is not None and self.k_msg_gate is not None and self.v_msg_gate is not None
                q_h = _weighted_rms_norm(self.q_msg_gate(h_in, q_msg), self.input_norm_w, eps).to(dtype)
                k_h = _weighted_rms_norm(self.k_msg_gate(h_in, k_msg), self.input_norm_w, eps).to(dtype)
                v_h = _weighted_rms_norm(self.v_msg_gate(h_in, v_msg), self.input_norm_w, eps).to(dtype)
        else:
            if self.attn_res_query is not None:
                q_h, k_h, v_h = _block_attn_res(self.attn_res_query, block_states, hidden_states, eps=eps)
            else:
                q_h = k_h = v_h = hidden_states
            if messages is not None:
                q_msg, k_msg, v_msg, mlp_msg = messages.unbind(dim=-2)
                assert self.q_msg_gate is not None and self.k_msg_gate is not None and self.v_msg_gate is not None
                q_h = self.q_msg_gate(q_h, q_msg)
                k_h = self.k_msg_gate(k_h, k_msg)
                v_h = self.v_msg_gate(v_h, v_msg)
            else:
                mlp_msg = None
            q_h = _weighted_rms_norm(q_h, self.q_norm_w, eps).to(dtype)
            k_h = _weighted_rms_norm(k_h, self.k_norm_w, eps).to(dtype)
            v_h = _weighted_rms_norm(v_h, self.v_norm_w, eps).to(dtype)

        attn_out = self.self_attn(
            q_h,
            k_h,
            v_h,
            start_pos=start_pos,
            k_cache=k_cache,
            v_cache=v_cache,
            k_hist=k_hist,
            v_hist=v_hist,
            update_cache=update_cache,
        )
        attn_out = self.post_attn_sconv(attn_out, attn_hist, start_pos, update=update_cache)

        residual = h_mid = attn_out.float()
        if self.is_block_boundary:
            block_states_mlp = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            block_states_mlp = block_states
            residual = h_mid = block_residual.float() + h_mid

        h_mlp = _block_attn_res(self.mlp_res_query, block_states_mlp, h_mid, eps=eps)[0]
        if mlp_msg is not None and self.mlp_msg_gate is not None:
            h_mlp = self.mlp_msg_gate(h_mlp, mlp_msg)
        h_mlp_in = _weighted_rms_norm(h_mlp, self.post_attn_norm_w, eps).to(dtype)
        mlp_out = self.mlp(h_mlp_in)
        mlp_out = self.post_mlp_sconv(mlp_out, mlp_hist, start_pos, update=update_cache)
        return (residual + mlp_out.float()).to(dtype)


class Inkling2ExactModel(nn.Module):
    """Exact 24-layer / 48-visit Inkling2LoopForCausalLM text model."""

    def __init__(
        self,
        cfg: Inkling2ExactConfig,
        *,
        embed_tokens: nn.Embedding,
        embed_norm_w: torch.Tensor,
        layers: Sequence[Inkling2ExactDecoderLayer],
        message_queries: torch.Tensor,
        final_res_query: torch.Tensor,
        final_norm_w: torch.Tensor,
        lm_head: nn.Module,
    ) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.cfg = cfg
        self.config = SimpleNamespace(
            model_type="inkling2_loop",
            vocab_size=cfg.vocab_size,
            unpadded_vocab_size=cfg.unpadded_vocab_size,
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            intermediate_size=cfg.intermediate_size,
            rms_norm_eps=cfg.rms_norm_eps,
            final_logit_softcapping=cfg.final_logit_softcapping,
            loop_config={
                "core_start": cfg.loop_start,
                "core_end": cfg.loop_end,
                "num_passes": cfg.loop_num_passes,
                "gate_rank": cfg.loop_gate_rank,
                "block_size": cfg.n_layers_per_attn_res_block,
            },
        )
        self.embed_tokens = embed_tokens
        self.layers = nn.ModuleList(layers)
        self.lm_head = lm_head
        self.register_buffer("embed_norm_w", embed_norm_w.detach().float().contiguous())
        self.register_buffer("message_queries", message_queries.detach().float().contiguous())
        self.register_buffer("final_res_query", final_res_query.detach().float().contiguous())
        self.register_buffer("final_norm_w", final_norm_w.detach().float().contiguous())

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return _weighted_rms_norm(self.embed_tokens(input_ids), self.embed_norm_w, self.cfg.rms_norm_eps)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden).float()
        if int(logits.shape[-1]) > self.cfg.unpadded_vocab_size:
            logits = logits[..., : self.cfg.unpadded_vocab_size]
        return _softcap(logits, self.cfg.final_logit_softcapping)


class Inkling2ExactRunner:
    """Exact prefill/decode/verify/crop runner for Inkling2ExactModel."""

    def __init__(
        self,
        model: Inkling2ExactModel,
        *,
        max_seq_len: int = 8192,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        conv_history_cap: int = 64,
    ) -> None:
        self.model = model
        self.cfg = model.cfg
        self.device = device or next(model.parameters()).device
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)
        self._seq_len = 0
        self._tap_indices: tuple[int, ...] = ()
        self._last_hidden_tap: torch.Tensor | None = None
        self._last_layer_taps: dict[int, torch.Tensor] | None = None

        # Provide a hookable _norm module for callers that register norm hooks.
        self._norm = nn.Identity()

        n_visits = self.cfg.total_visits
        h_kv = self.cfg.num_key_value_heads
        d_head = self.cfg.head_dim
        h_dim = self.cfg.hidden_size
        k_sz = self.cfg.conv_kernel_size

        self._k_caches = [
            torch.zeros((1, h_kv, self.max_seq_len, d_head), device=self.device, dtype=self.dtype)
            for _ in range(n_visits)
        ]
        self._v_caches = [
            torch.zeros((1, h_kv, self.max_seq_len, d_head), device=self.device, dtype=self.dtype)
            for _ in range(n_visits)
        ]
        self._convs: list[tuple[Inkling2ConvHistory, Inkling2ConvHistory, Inkling2ConvHistory, Inkling2ConvHistory]] = [
            (
                Inkling2ConvHistory(h_kv * d_head, k_sz, history_cap=conv_history_cap, device=self.device),
                Inkling2ConvHistory(h_kv * d_head, k_sz, history_cap=conv_history_cap, device=self.device),
                Inkling2ConvHistory(h_dim, k_sz, history_cap=conv_history_cap, device=self.device),
                Inkling2ConvHistory(h_dim, k_sz, history_cap=conv_history_cap, device=self.device),
            )
            for _ in range(n_visits)
        ]

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def set_tap_layers(self, tap_ids: Sequence[int] | None) -> None:
        if not tap_ids:
            self._tap_indices = ()
            return
        n_visits = self.cfg.total_visits
        raw = [int(t) for t in tap_ids]
        # Convert 1-based visit indices (e.g. (5, 23, 41, 48)) to 0-based (4, 22, 40, 47).
        if max(raw) == n_visits and min(raw) >= 1:
            resolved = [t - 1 for t in raw]
        else:
            resolved = raw
        self._tap_indices = tuple(resolved)

    def reset(self) -> None:
        self._seq_len = 0
        self._last_hidden_tap = None
        self._last_layer_taps = None
        for conv_quad in self._convs:
            for ch in conv_quad:
                ch.reset()

    def crop(self, seq_len: int) -> None:
        target = max(0, int(seq_len))
        self._seq_len = target
        for conv_quad in self._convs:
            for ch in conv_quad:
                ch.crop(target)

    def capture_cuda_graphs(self, widths: Sequence[int] = (1,)) -> None:
        # Exact runner executes directly in eager mode with native CUDA MoE kernels.
        _ = widths

    def _forward_chunk(
        self,
        token_ids: torch.Tensor,
        start_pos: int,
        *,
        capture_hidden: bool = False,
        update_cache: bool = True,
    ) -> torch.Tensor:
        """Run exact 48-visit forward for token_ids [1, T] starting at start_pos. Returns logits [1, T, V]."""
        cfg = self.cfg
        m = self.model
        loop_start = cfg.loop_start
        loop_end = cfg.loop_end
        eps = cfg.rms_norm_eps

        hidden = m.embed(token_ids)
        block_states = hidden.new_zeros((hidden.shape[0], hidden.shape[1], 0, hidden.shape[2]))

        tap_set = set(self._tap_indices) if capture_hidden else set()
        taps_out: dict[int, torch.Tensor] = {}
        visit_idx = 0

        # Pre-loop layers (0 .. loop_start - 1)
        for lid in range(0, loop_start):
            lyr = m.layers[lid]
            new_h = lyr(
                hidden,
                block_states,
                messages=None,
                start_pos=start_pos,
                k_cache=self._k_caches[visit_idx],
                v_cache=self._v_caches[visit_idx],
                convs=self._convs[visit_idx],
                update_cache=update_cache,
            )
            if lyr.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h
            if visit_idx in tap_set:
                taps_out[visit_idx] = hidden.detach()
            visit_idx += 1

        pre_loop_hidden = hidden
        pre_loop_blocks = block_states
        num_pre_loop_blocks = int(pre_loop_blocks.shape[-2])

        # Pass 0 over loop layers (loop_start .. loop_end - 1)
        for lid in range(loop_start, loop_end):
            lyr = m.layers[lid]
            new_h = lyr(
                hidden,
                block_states,
                messages=None,
                start_pos=start_pos,
                k_cache=self._k_caches[visit_idx],
                v_cache=self._v_caches[visit_idx],
                convs=self._convs[visit_idx],
                update_cache=update_cache,
            )
            if lyr.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h
            if visit_idx in tap_set:
                taps_out[visit_idx] = hidden.detach()
            visit_idx += 1

        # Passes 1 .. loop_num_passes - 1 restart from pre-loop state with cross-pass messages
        for _loop_idx in range(1, cfg.loop_num_passes):
            prev_blocks = block_states[..., num_pre_loop_blocks + 1 :, :]
            prev_hidden = hidden
            hidden = pre_loop_hidden
            block_states = pre_loop_blocks
            for loop_layer_idx, lid in enumerate(range(loop_start, loop_end)):
                lyr = m.layers[lid]
                msg_q = m.message_queries[loop_layer_idx]  # [4, H]
                msgs = torch.stack(
                    _block_attn_res(msg_q, prev_blocks, prev_hidden, eps=eps), dim=-2
                )
                new_h = lyr(
                    hidden,
                    block_states,
                    messages=msgs,
                    start_pos=start_pos,
                    k_cache=self._k_caches[visit_idx],
                    v_cache=self._v_caches[visit_idx],
                    convs=self._convs[visit_idx],
                    update_cache=update_cache,
                )
                if lyr.is_block_boundary:
                    block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_h
                if visit_idx in tap_set:
                    taps_out[visit_idx] = hidden.detach()
                visit_idx += 1

        # Post-loop layers (loop_end .. num_hidden_layers - 1)
        for lid in range(loop_end, cfg.num_hidden_layers):
            lyr = m.layers[lid]
            new_h = lyr(
                hidden,
                block_states,
                messages=None,
                start_pos=start_pos,
                k_cache=self._k_caches[visit_idx],
                v_cache=self._v_caches[visit_idx],
                convs=self._convs[visit_idx],
                update_cache=update_cache,
            )
            if lyr.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h
            if visit_idx in tap_set:
                taps_out[visit_idx] = hidden.detach()
            visit_idx += 1

        h_final = _block_attn_res(m.final_res_query, block_states, hidden, eps=eps)[0]
        h_norm = _weighted_rms_norm(h_final, m.final_norm_w, eps).to(self.dtype)
        h_norm = self._norm(h_norm)

        if capture_hidden:
            self._last_hidden_tap = h_norm.detach()
            self._last_layer_taps = taps_out if taps_out else None
        if update_cache:
            self._seq_len = start_pos + int(token_ids.shape[1])

        return m.project_logits(h_norm)

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 512,
        capture_hidden: bool = False,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        self.reset()
        seq_len = int(input_ids.shape[1])
        all_logits: list[torch.Tensor] = []
        last_logits: torch.Tensor | None = None
        all_h: list[torch.Tensor] = []
        all_taps: dict[int, list[torch.Tensor]] = {t: [] for t in self._tap_indices}

        for s0 in range(0, seq_len, int(chunk_size)):
            s1 = min(s0 + int(chunk_size), seq_len)
            chunk = input_ids[:, s0:s1]
            lg = self._forward_chunk(chunk, s0, capture_hidden=capture_hidden, update_cache=True)
            if return_all_logits:
                all_logits.append(lg)
            last_logits = lg[:, -1, :]
            if capture_hidden:
                if self._last_hidden_tap is not None:
                    all_h.append(self._last_hidden_tap)
                if self._last_layer_taps:
                    for tid, tv in self._last_layer_taps.items():
                        all_taps[tid].append(tv)

        if capture_hidden:
            self._last_hidden_tap = torch.cat(all_h, dim=1) if all_h else None
            self._last_layer_taps = (
                {tid: torch.cat(vs, dim=1) for tid, vs in all_taps.items() if vs}
                if self._tap_indices
                else None
            )

        if return_all_logits:
            return torch.cat(all_logits, dim=1)
        assert last_logits is not None
        return last_logits

    @torch.inference_mode()
    def decode_one(self, token_id: int | torch.Tensor, pos: int) -> torch.Tensor:
        if isinstance(token_id, torch.Tensor):
            t = token_id.to(device=self.device, dtype=torch.long).reshape(1, 1)
        else:
            t = torch.tensor([[int(token_id)]], device=self.device, dtype=torch.long)
        lg = self._forward_chunk(t, int(pos), capture_hidden=False, update_cache=True)
        return lg[:, 0, :]

    @torch.inference_mode()
    def verify_tokens(
        self,
        token_ids: torch.Tensor,
        *,
        start_pos: int,
        capture_hidden: bool = False,
    ) -> torch.Tensor:
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        return self._forward_chunk(
            token_ids.to(device=self.device, dtype=torch.long),
            int(start_pos),
            capture_hidden=capture_hidden,
            update_cache=True,
        )


def merge_inkling_message_queries(
    queries: torch.Tensor,
    kv_queries: torch.Tensor,
) -> torch.Tensor:
    """Merge checkpoint (2*L, H) query/mlp and key/value queries into (L, 4, H) [q, k, v, mlp]."""
    q_pair = queries.float().unflatten(0, (-1, 2))
    kv_pair = kv_queries.float().unflatten(0, (-1, 2))
    return torch.cat([q_pair[:, :1], kv_pair, q_pair[:, 1:]], dim=1).contiguous()
