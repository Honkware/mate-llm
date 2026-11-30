"""Exact Inkling-2-Mini looped transformer forward, KV/conv cache, and rollback runner.

Implements the exact Inkling2LoopForCausalLM text architecture (24 physical layers,
layers 6..17 looped 3x for 48 visits) with zero-copy NVFP4/MXFP8 or CPTC trellis
linear/MoE layers, rollbackable per-visit KV and 4-tap short-convolution caches,
and visit-level hidden tap capture for Inkling MTP speculative decoding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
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


DEFAULT_LOOPQUANT_PASS0_SENSITIVITY: float = 5.0


@dataclass
class LoopQuantLayerScales:
    """Per-loop conditioned svh and clipping scales for a single shared physical loop layer.

    Keeps one shared quantized weight matrix in HBM and attaches tiny FP32 per-pass
    scale vectors (LCTC) and per-pass symmetric activation clip thresholds (ILPA).
    """

    num_loops: int = 3
    svh_by_loop: dict[str, torch.Tensor] = field(default_factory=dict)
    q_clip_scale_by_loop: torch.Tensor | None = None
    rel_clip_scale_by_loop: torch.Tensor | None = None
    act_clip_by_loop: dict[str, torch.Tensor] = field(default_factory=dict)

    def get_svh_table(self, proj_name: str) -> torch.Tensor | None:
        return self.svh_by_loop.get(proj_name)

    def get_svh(self, proj_name: str, loop_pass: int) -> torch.Tensor | None:
        tbl = self.svh_by_loop.get(proj_name)
        if tbl is None:
            return None
        lp = int(loop_pass)
        if lp < 0 or lp >= int(tbl.shape[0]):
            raise IndexError(f"loop_pass={lp} out of range for svh table with {int(tbl.shape[0])} loops")
        return tbl[lp]

    def get_act_clip_table(self, proj_name: str) -> torch.Tensor | None:
        return self.act_clip_by_loop.get(proj_name)

    def get_act_clip(self, proj_name: str, loop_pass: int) -> float:
        tbl = self.act_clip_by_loop.get(proj_name)
        if tbl is None:
            return 0.0
        lp = int(loop_pass)
        if lp < 0 or lp >= int(tbl.shape[0]):
            raise IndexError(f"loop_pass={lp} out of range for clip table with {int(tbl.shape[0])} loops")
        return float(tbl[lp].item())

    def resolve_q_clip_scale(self, base_scale: torch.Tensor, loop_pass: int) -> torch.Tensor:
        if self.q_clip_scale_by_loop is None:
            return base_scale
        lp = int(loop_pass)
        return self.q_clip_scale_by_loop[lp]

    def resolve_rel_clip_scale(self, base_scale: torch.Tensor, loop_pass: int) -> torch.Tensor:
        if self.rel_clip_scale_by_loop is None:
            return base_scale
        lp = int(loop_pass)
        return self.rel_clip_scale_by_loop[lp]

    def scale_bytes(self) -> int:
        total = 0
        for t in self.svh_by_loop.values():
            total += int(t.numel()) * int(t.element_size())
        for t in self.act_clip_by_loop.values():
            total += int(t.numel()) * int(t.element_size())
        if self.q_clip_scale_by_loop is not None:
            total += int(self.q_clip_scale_by_loop.numel()) * int(self.q_clip_scale_by_loop.element_size())
        if self.rel_clip_scale_by_loop is not None:
            total += int(self.rel_clip_scale_by_loop.numel()) * int(self.rel_clip_scale_by_loop.element_size())
        return total

    def to(self, device: str | torch.device) -> LoopQuantLayerScales:
        dev = torch.device(device)
        return LoopQuantLayerScales(
            num_loops=self.num_loops,
            svh_by_loop={
                k: v.detach().to(device=dev, dtype=torch.float32).contiguous()
                for k, v in self.svh_by_loop.items()
            },
            q_clip_scale_by_loop=(
                self.q_clip_scale_by_loop.detach().to(device=dev, dtype=torch.float32).contiguous()
                if self.q_clip_scale_by_loop is not None
                else None
            ),
            rel_clip_scale_by_loop=(
                self.rel_clip_scale_by_loop.detach().to(device=dev, dtype=torch.float32).contiguous()
                if self.rel_clip_scale_by_loop is not None
                else None
            ),
            act_clip_by_loop={
                k: v.detach().to(device=dev, dtype=torch.float32).contiguous()
                for k, v in self.act_clip_by_loop.items()
            },
        )


class LoopQuantScaleTable:
    """Layer-indexed container of per-loop LoopQuant scales for Inkling runners."""

    def __init__(
        self,
        layers: dict[int, LoopQuantLayerScales] | None = None,
        *,
        num_loops: int = 3,
        pass0_sensitivity: float = DEFAULT_LOOPQUANT_PASS0_SENSITIVITY,
    ) -> None:
        self.layers: dict[int, LoopQuantLayerScales] = dict(layers) if layers is not None else {}
        self.num_loops = int(num_loops)
        self.pass0_sensitivity = float(pass0_sensitivity)

    def get_layer(self, layer_idx: int) -> LoopQuantLayerScales | None:
        return self.layers.get(int(layer_idx))

    def total_scale_bytes(self) -> int:
        return sum(ls.scale_bytes() for ls in self.layers.values())

    def to(self, device: str | torch.device) -> LoopQuantScaleTable:
        dev = torch.device(device)
        return LoopQuantScaleTable(
            layers={lid: ls.to(dev) for lid, ls in self.layers.items()},
            num_loops=self.num_loops,
            pass0_sensitivity=self.pass0_sensitivity,
        )


def apply_loopquant_svh_clip(
    x: torch.Tensor,
    svh_table: torch.Tensor,
    loop_pass: int,
    clip_table: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply per-loop svh scaling and optional ILPA symmetric clipping."""
    from .cuda_ext._ops_inkling import inkling_loopquant_svh_clip

    return inkling_loopquant_svh_clip(
        x,
        svh_table,
        int(loop_pass),
        clip_thresh_table=clip_table,
    )


def calibrate_loopquant_svh(
    y_ref_by_loop: Sequence[torch.Tensor],
    y_q_by_loop: Sequence[torch.Tensor],
    *,
    pass0_sensitivity: float = DEFAULT_LOOPQUANT_PASS0_SENSITIVITY,
    sensitivity_weights: Sequence[float] | None = None,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Calibrate per-loop LCTC FP32 svh vectors for 1 shared quantized weight matrix.

    Solves closed-form channelwise least squares per loop pass and evaluates ILPA
    sensitivity-weighted MSE with pass 0 weighted by ``pass0_sensitivity`` (default 5.0).
    """
    num_loops = len(y_ref_by_loop)
    if num_loops == 0 or len(y_q_by_loop) != num_loops:
        raise ValueError(
            f"y_ref_by_loop ({num_loops}) and y_q_by_loop ({len(y_q_by_loop)}) must be non-empty and equal length"
        )

    if sensitivity_weights is not None:
        if len(sensitivity_weights) != num_loops:
            raise ValueError(
                f"sensitivity_weights length {len(sensitivity_weights)} != num_loops {num_loops}"
            )
        weights = [float(w) for w in sensitivity_weights]
    else:
        weights = [float(pass0_sensitivity)] + [1.0] * (num_loops - 1)

    out_features = int(y_ref_by_loop[0].shape[-1])
    dev = y_ref_by_loop[0].device
    svh_rows: list[torch.Tensor] = []
    mse_before_by_loop: list[float] = []
    mse_after_by_loop: list[float] = []

    for lp in range(num_loops):
        yr = y_ref_by_loop[lp].detach().to(device=dev, dtype=torch.float32).reshape(-1, out_features)
        yq = y_q_by_loop[lp].detach().to(device=dev, dtype=torch.float32).reshape(-1, out_features)
        if yr.shape != yq.shape:
            raise ValueError(f"loop {lp}: y_ref shape {tuple(yr.shape)} != y_q shape {tuple(yq.shape)}")

        num = (yr * yq).sum(dim=0)
        den = (yq * yq).sum(dim=0)
        svh_lp = torch.where(den > eps, num / (den + eps), torch.ones_like(den))
        svh_lp = svh_lp.clamp(min=float(clamp_min), max=float(clamp_max))
        svh_rows.append(svh_lp)

        mse_b = float(((yr - yq) ** 2).mean().item())
        mse_a = float(((yr - yq * svh_lp.unsqueeze(0)) ** 2).mean().item())
        mse_before_by_loop.append(mse_b)
        mse_after_by_loop.append(mse_a)

    svh_table = torch.stack(svh_rows, dim=0).contiguous()
    w_sum = max(sum(weights), 1e-12)
    weighted_before = sum(w * m for w, m in zip(weights, mse_before_by_loop)) / w_sum
    weighted_after = sum(w * m for w, m in zip(weights, mse_after_by_loop)) / w_sum
    metrics: dict[str, Any] = {
        "mse_before_by_loop": mse_before_by_loop,
        "mse_after_by_loop": mse_after_by_loop,
        "weighted_mse_before": weighted_before,
        "weighted_mse_after": weighted_after,
        "sensitivity_weights": weights,
        "pass0_sensitivity_weight": weights[0],
        "scale_bytes": int(svh_table.numel()) * int(svh_table.element_size()),
    }
    return svh_table, metrics


def calibrate_loopquant_act_clips(
    x_by_loop: Sequence[torch.Tensor],
    *,
    pass0_protect: bool = True,
    pass0_quantile: float = 1.0,
    later_quantile: float = 0.995,
) -> torch.Tensor:
    """Calibrate ILPA per-loop symmetric activation clipping thresholds ``[num_loops]`` FP32.

    When ``pass0_protect=True`` and ``pass0_quantile >= 1.0``, pass 0 is left unclipped
    (threshold ``0.0``) to protect loop 1's 5x quantization sensitivity, while later
    passes use ``quantile(|x_lp|, later_quantile)``.
    """
    num_loops = len(x_by_loop)
    if num_loops == 0:
        raise ValueError("x_by_loop must be non-empty")
    dev = x_by_loop[0].device
    thresholds: list[float] = []
    for lp, x_t in enumerate(x_by_loop):
        abs_x = x_t.detach().to(torch.float32).abs().reshape(-1)
        if abs_x.numel() == 0:
            thresholds.append(0.0)
            continue
        if lp == 0 and pass0_protect:
            if float(pass0_quantile) >= 1.0:
                thresholds.append(0.0)
            else:
                thresholds.append(float(torch.quantile(abs_x, float(pass0_quantile)).item()))
        else:
            q = min(1.0, max(0.0, float(later_quantile)))
            thresholds.append(float(torch.quantile(abs_x, q).item()))
    return torch.tensor(thresholds, device=dev, dtype=torch.float32)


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
        forget_gate = torch.tanh(F.linear(down.to(self.forget_w.dtype), self.forget_w).float())
        msg_gate = torch.tanh(F.linear(down.to(self.gain_w.dtype), self.gain_w).float())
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
        loop_pass: int = 0,
        loop_scales: LoopQuantLayerScales | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = q_hidden.shape
        dev = q_hidden.device
        dtype = q_hidden.dtype
        pos_ids = torch.arange(start_pos, start_pos + seq_len, device=dev, dtype=torch.long).unsqueeze(0)
        use_log = not self.is_sliding

        # Query projection + scaled L2 clip (+ log scale on full layers)
        q_lin = self.q_proj(q_hidden)
        if loop_scales is not None:
            svh_q = loop_scales.get_svh_table("q_proj")
            if svh_q is not None:
                q_lin = apply_loopquant_svh_clip(
                    q_lin, svh_q, loop_pass, loop_scales.get_act_clip_table("q_proj")
                )
        q = q_lin.view(bsz, seq_len, self.num_heads, self.head_dim)
        eff_q_clip_scale = (
            loop_scales.resolve_q_clip_scale(self.q_clip_scale, loop_pass)
            if loop_scales is not None
            else self.q_clip_scale
        )
        q = _scaled_l2_clip(
            q,
            eff_q_clip_scale,
            self.cfg.qk_l2_clip_threshold,
            pos_ids,
            log_scaling=use_log,
            log_n_floor=self.cfg.log_scaling_n_floor,
            log_alpha=self.cfg.log_scaling_alpha,
        ).transpose(1, 2)  # [1, H, T, D]

        # Key projection + short conv + L2 clip
        k_lin = self.k_proj(k_hidden)
        if loop_scales is not None:
            svh_k = loop_scales.get_svh_table("k_proj")
            if svh_k is not None:
                k_lin = apply_loopquant_svh_clip(
                    k_lin, svh_k, loop_pass, loop_scales.get_act_clip_table("k_proj")
                )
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
        if loop_scales is not None:
            svh_v = loop_scales.get_svh_table("v_proj")
            if svh_v is not None:
                v_lin = apply_loopquant_svh_clip(
                    v_lin, svh_v, loop_pass, loop_scales.get_act_clip_table("v_proj")
                )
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
        rel_lin = self.rel_proj_linear(q_hidden)
        if loop_scales is not None:
            svh_rel = loop_scales.get_svh_table("rel_proj")
            if svh_rel is not None:
                rel_lin = apply_loopquant_svh_clip(
                    rel_lin, svh_rel, loop_pass, loop_scales.get_act_clip_table("rel_proj")
                )
        rel_states = rel_lin.view(bsz, seq_len, self.num_heads, self.d_rel)
        eff_rel_clip_scale = (
            loop_scales.resolve_rel_clip_scale(self.rel_clip_scale, loop_pass)
            if loop_scales is not None
            else self.rel_clip_scale
        )
        rel_states = _scaled_l2_clip(
            rel_states,
            eff_rel_clip_scale,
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
        sink_lin = self.sink_proj(q_hidden)
        if loop_scales is not None:
            svh_sink = loop_scales.get_svh_table("sink_proj")
            if svh_sink is not None:
                sink_lin = apply_loopquant_svh_clip(
                    sink_lin, svh_sink, loop_pass, loop_scales.get_act_clip_table("sink_proj")
                )
        sinks = sink_lin.float().transpose(1, 2).unsqueeze(-1)  # [1, H, T, 1]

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

        gate_lin = self.gate_proj(q_hidden)
        if loop_scales is not None:
            svh_gate = loop_scales.get_svh_table("gate_proj")
            if svh_gate is not None:
                gate_lin = apply_loopquant_svh_clip(
                    gate_lin, svh_gate, loop_pass, loop_scales.get_act_clip_table("gate_proj")
                )
        gate = torch.sigmoid(gate_lin.float())
        gated = (attn_out.float() * gate).to(dtype)
        out = self.o_proj(gated)
        if loop_scales is not None:
            svh_o = loop_scales.get_svh_table("o_proj")
            if svh_o is not None:
                out = apply_loopquant_svh_clip(
                    out, svh_o, loop_pass, loop_scales.get_act_clip_table("o_proj")
                )
        return out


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
        loop_pass: int = 0,
        loop_scales: LoopQuantLayerScales | None = None,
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
            loop_pass=loop_pass,
            loop_scales=loop_scales,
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
        if loop_scales is not None:
            svh_mlp = loop_scales.get_svh_table("mlp_out")
            if svh_mlp is not None:
                mlp_out = apply_loopquant_svh_clip(
                    mlp_out, svh_mlp, loop_pass, loop_scales.get_act_clip_table("mlp_out")
                )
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


def _validate_loopcd_config(
    loopcd_mode: str,
    loopcd_alpha: float,
    loopcd_early_pass: int,
    loopcd_plausibility_beta: float,
    loop_num_passes: int,
) -> tuple[str, float, int, float]:
    """Validate opt-in LoopCD (arXiv:2610.02185) parameters."""
    mode = str(loopcd_mode).strip().lower()
    if mode not in ("none", "hidden", "logits"):
        raise ValueError(f"loopcd_mode must be 'none', 'hidden', or 'logits', got {loopcd_mode!r}")
    alpha = float(loopcd_alpha)
    early_pass = int(loopcd_early_pass)
    beta = float(loopcd_plausibility_beta)
    if beta < 0.0 or beta > 1.0:
        raise ValueError(f"loopcd_plausibility_beta must be in [0.0, 1.0], got {beta}")
    if mode != "none":
        max_early = max(0, int(loop_num_passes) - 2)
        if early_pass < 0 or early_pass > max_early:
            raise ValueError(
                f"loopcd_early_pass must be in [0, {max_early}] for loop_num_passes={loop_num_passes}, "
                f"got {early_pass}"
            )
    return mode, alpha, early_pass, beta


def apply_loopcd_hidden(
    h_final: torch.Tensor,
    h_early: torch.Tensor,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Apply LoopCD-Hidden contrastive steering: h_final + alpha * (h_final - h_early)."""
    a = float(alpha)
    if a == 0.0:
        return h_final
    hf = h_final.float()
    he = h_early.float()
    return (hf + a * (hf - he)).to(dtype=h_final.dtype)


def apply_loopcd_logits(
    logits_final: torch.Tensor,
    logits_early: torch.Tensor,
    alpha: float = 0.25,
    plausibility_beta: float = 0.1,
) -> torch.Tensor:
    """Apply LoopCD-Logits contrastive decoding with adaptive plausibility threshold."""
    a = float(alpha)
    if a == 0.0:
        return logits_final
    lf = logits_final.float()
    le = logits_early.float()
    contrast = lf + a * (lf - le)
    beta = float(plausibility_beta)
    if beta > 0.0:
        beta = min(1.0, beta)
        probs = torch.softmax(lf, dim=-1)
        thresh = beta * probs.max(dim=-1, keepdim=True).values
        plausible = probs >= thresh
        contrast = torch.where(plausible, contrast, torch.full_like(contrast, float("-inf")))
    return contrast.to(dtype=logits_final.dtype)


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
        loop_quant_scales: LoopQuantScaleTable | None = None,
        loopcd_mode: str = "none",
        loopcd_alpha: float = 0.25,
        loopcd_early_pass: int = 0,
        loopcd_plausibility_beta: float = 0.1,
    ) -> None:
        self.model = model
        self.cfg = model.cfg
        self.device = device or next(model.parameters()).device
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)
        self.loop_quant_scales: LoopQuantScaleTable | None = (
            loop_quant_scales.to(self.device) if loop_quant_scales is not None else None
        )
        (
            self.loopcd_mode,
            self.loopcd_alpha,
            self.loopcd_early_pass,
            self.loopcd_plausibility_beta,
        ) = _validate_loopcd_config(
            loopcd_mode,
            loopcd_alpha,
            loopcd_early_pass,
            loopcd_plausibility_beta,
            self.cfg.loop_num_passes,
        )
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
        early_hidden: torch.Tensor | None = None
        early_blocks: torch.Tensor | None = None
        want_loopcd = self.loopcd_mode != "none"

        for lid in range(loop_start, loop_end):
            lyr = m.layers[lid]
            ls = self.loop_quant_scales.get_layer(lid) if self.loop_quant_scales is not None else None
            new_h = lyr(
                hidden,
                block_states,
                messages=None,
                start_pos=start_pos,
                k_cache=self._k_caches[visit_idx],
                v_cache=self._v_caches[visit_idx],
                convs=self._convs[visit_idx],
                update_cache=update_cache,
                loop_pass=0,
                loop_scales=ls,
            )
            if lyr.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h
            if visit_idx in tap_set:
                taps_out[visit_idx] = hidden.detach()
            visit_idx += 1

        if want_loopcd and self.loopcd_early_pass == 0:
            early_hidden = hidden
            early_blocks = block_states

        # Passes 1 .. loop_num_passes - 1 restart from pre-loop state with cross-pass messages
        for _loop_idx in range(1, cfg.loop_num_passes):
            prev_blocks = block_states[..., num_pre_loop_blocks + 1 :, :]
            prev_hidden = hidden
            hidden = pre_loop_hidden
            block_states = pre_loop_blocks
            for loop_layer_idx, lid in enumerate(range(loop_start, loop_end)):
                lyr = m.layers[lid]
                ls = self.loop_quant_scales.get_layer(lid) if self.loop_quant_scales is not None else None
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
                    loop_pass=_loop_idx,
                    loop_scales=ls,
                )
                if lyr.is_block_boundary:
                    block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_h
                if visit_idx in tap_set:
                    taps_out[visit_idx] = hidden.detach()
                visit_idx += 1
            if want_loopcd and _loop_idx == self.loopcd_early_pass:
                early_hidden = hidden
                early_blocks = block_states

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

        if want_loopcd and early_hidden is not None and early_blocks is not None:
            h_early_res = _block_attn_res(m.final_res_query, early_blocks, early_hidden, eps=eps)[0]
            h_early_norm = _weighted_rms_norm(h_early_res, m.final_norm_w, eps).to(self.dtype)
            h_early_norm = self._norm(h_early_norm)
            if self.loopcd_mode == "hidden":
                h_norm = apply_loopcd_hidden(h_norm, h_early_norm, alpha=self.loopcd_alpha)
                if capture_hidden:
                    self._last_hidden_tap = h_norm.detach()
                    self._last_layer_taps = taps_out if taps_out else None
                if update_cache:
                    self._seq_len = start_pos + int(token_ids.shape[1])
                return m.project_logits(h_norm)
            if capture_hidden:
                self._last_hidden_tap = h_norm.detach()
                self._last_layer_taps = taps_out if taps_out else None
            if update_cache:
                self._seq_len = start_pos + int(token_ids.shape[1])
            return apply_loopcd_logits(
                m.project_logits(h_norm),
                m.project_logits(h_early_norm),
                alpha=self.loopcd_alpha,
                plausibility_beta=self.loopcd_plausibility_beta,
            )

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


KV_MODE_R4K_R2V: int = 3
KV_MODE_LOOPVQ: int = 4


def _parse_kv_mode(mode: str) -> int:
    from .cuda_ext._ops_inkling import (
        KV_MODE_FP8_E4M3,
        KV_MODE_R4KV_4BIT,
        KV_MODE_UNCOMPRESSED,
    )

    key = str(mode).strip().lower()
    if key in ("bf16", "fp16", "uncompressed", "none"):
        return KV_MODE_UNCOMPRESSED
    if key in ("fp8", "fp8_e4m3", "e4m3"):
        return KV_MODE_FP8_E4M3
    if key in ("r4kv", "r4", "4bit", "int4"):
        return KV_MODE_R4KV_4BIT
    if key in ("r4k_r2v", "r4r2", "r4k2v", "r4_r2"):
        return KV_MODE_R4K_R2V
    if key in ("loopvq", "loopvq_025", "loopvq_050"):
        return KV_MODE_LOOPVQ
    raise ValueError(
        f"unsupported kv_mode {mode!r}; expected 'bf16', 'fp8', 'r4kv', 'r4k_r2v', or 'loopvq'"
    )


def _r2_pack_vec(x_f32: torch.Tensor, scale_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float32 [..., D] into 2-bit symmetric mid-riser codes (4 per byte) + block-32 scales."""
    d = int(x_f32.shape[-1])
    n_groups = d // 32
    xg = x_f32.reshape(*x_f32.shape[:-1], n_groups, 32)
    amax = xg.abs().amax(dim=-1)
    valid = amax > 1e-8
    scale = torch.where(valid, amax / 1.5, torch.zeros_like(amax))
    inv_scale = torch.where(valid, 1.5 / amax.clamp(min=1e-8), torch.zeros_like(amax))
    code = torch.floor(xg * inv_scale.unsqueeze(-1) + 2.0).clamp(0.0, 3.0).to(torch.int32)
    code = code.reshape(*x_f32.shape[:-1], d)
    c0 = code[..., 0::4] & 0x03
    c1 = code[..., 1::4] & 0x03
    c2 = code[..., 2::4] & 0x03
    c3 = code[..., 3::4] & 0x03
    packed = (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)).to(torch.uint8)
    return packed, scale.to(scale_dtype)


def _r2_unpack_vec(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Unpack 2-bit mid-riser uint8 [..., D//4] + block-32 scales [..., D//32] to float32 [..., D]."""
    c0 = (packed & 0x03).to(torch.float32) - 1.5
    c1 = ((packed >> 2) & 0x03).to(torch.float32) - 1.5
    c2 = ((packed >> 4) & 0x03).to(torch.float32) - 1.5
    c3 = ((packed >> 6) & 0x03).to(torch.float32) - 1.5
    q = torch.stack([c0, c1, c2, c3], dim=-1).reshape(*packed.shape[:-1], -1)
    n_groups = int(scales.shape[-1])
    return (q.reshape(*packed.shape[:-1], n_groups, 32) * scales.float().unsqueeze(-1)).reshape(
        *packed.shape[:-1], -1
    )


def _r4k_r2v_qkv_sconv_clip_write_ref(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    q_clip_scale: torch.Tensor,
    rel_clip_scale: torch.Tensor,
    k_sconv_w_lag: torch.Tensor,
    v_sconv_w_lag: torch.Tensor,
    k_conv_buf: torch.Tensor,
    v_conv_buf: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    k_dyn_w: torch.Tensor | None = None,
    v_dyn_w: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    is_sliding: bool = False,
    is_ring_cache: bool = False,
    update_cache: bool = True,
    use_r4_fwht: bool = True,
    qk_clip_threshold: float = 22.627416997969522,
    rel_clip_threshold: float = 8.0,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
    rms_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference for KV_MODE_R4K_R2V (4-bit R4 K + 2-bit R2 V) QKV sconv/clip/write."""
    from .cuda_ext._ops_inkling import (
        _fwht_last_dim,
        _r4_pack_vec,
        _sconv_batch_ref,
        _unweighted_rms_norm_f32,
    )

    bsz_m = int(q_raw.shape[0])
    h_q = int(q_clip_scale.shape[0])
    d_head = int(q_clip_scale.shape[1])
    d_rel = int(rel_clip_scale.shape[1])
    h_kv = int(k_cache.shape[1])
    cache_len = int(k_cache.shape[2])

    q_3d = q_raw.reshape(bsz_m, h_q, d_head)
    rel_3d = rel_raw.reshape(bsz_m, h_q, d_rel)
    k_2d = k_raw.reshape(bsz_m, h_kv * d_head)
    v_2d = v_raw.reshape(bsz_m, h_kv * d_head)

    qf = q_3d.float() * q_clip_scale.float().unsqueeze(0)
    q_norm = torch.linalg.vector_norm(qf, dim=-1, keepdim=True)
    q_clipped = (qf * (float(qk_clip_threshold) / (q_norm + 1e-6)).clamp(max=1.0)).to(q_raw.dtype)

    rf = rel_3d.float() * rel_clip_scale.float().unsqueeze(0)
    r_norm = torch.linalg.vector_norm(rf, dim=-1, keepdim=True)
    r_clipped = (rf * (float(rel_clip_threshold) / (r_norm + 1e-6)).clamp(max=1.0)).to(rel_raw.dtype)

    if not is_sliding:
        tau = 1.0 + float(log_alpha) * torch.log(
            ((pos_ids.float() + 1.0) / float(log_n_floor)).clamp(min=1.0)
        )
        q_res = (q_clipped.float() * tau[:, None, None]).to(q_raw.dtype)
        rel_res = (r_clipped.float() * tau[:, None, None]).to(rel_raw.dtype)
    else:
        q_res = q_clipped
        rel_res = r_clipped

    k_conv = _sconv_batch_ref(
        k_2d,
        k_sconv_w_lag,
        k_conv_buf,
        slot_ids,
        pos_ids,
        dyn_w=k_dyn_w,
        num_kv_heads=h_kv,
        update_cache=update_cache,
    ).reshape(bsz_m, h_kv, d_head)
    kf = k_conv.float()
    k_norm = torch.linalg.vector_norm(kf, dim=-1, keepdim=True)
    k_ready = (kf * (float(qk_clip_threshold) / (k_norm + 1e-6)).clamp(max=1.0)).to(k_raw.dtype)

    v_conv = _sconv_batch_ref(
        v_2d,
        v_sconv_w_lag,
        v_conv_buf,
        slot_ids,
        pos_ids,
        dyn_w=v_dyn_w,
        num_kv_heads=h_kv,
        update_cache=update_cache,
    ).reshape(bsz_m, h_kv, d_head)
    v_ready = _unweighted_rms_norm_f32(v_conv, rms_norm_eps).to(v_raw.dtype)

    if update_cache:
        assert k_scales is not None and v_scales is not None
        slots = [int(s) for s in slot_ids.detach().cpu().tolist()]
        poss = [int(p) for p in pos_ids.detach().cpu().tolist()]
        for m in range(bsz_m):
            pm = poss[m]
            if pm < 0:
                continue
            sm = slots[m]
            wpos = (pm % cache_len) if is_ring_cache else pm
            km = k_ready[m].float()
            vm = v_ready[m].float()
            if use_r4_fwht:
                km = _fwht_last_dim(km)
                vm = _fwht_last_dim(vm)
            kp, ksc = _r4_pack_vec(km, k_scales.dtype)
            vp, vsc = _r2_pack_vec(vm, v_scales.dtype)
            k_cache[sm, :, wpos, :].copy_(kp)
            v_cache[sm, :, wpos, :].copy_(vp)
            k_scales[sm, :, wpos, :].copy_(ksc)
            v_scales[sm, :, wpos, :].copy_(vsc)

    return q_res, rel_res


def _r4k_r2v_splitk_attn_gate_ref(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_table: torch.Tensor,
    sinks: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    gate_attn: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    sliding_window: int = 0,
    is_ring_cache: bool = False,
    rel_table_transposed: bool = True,
    use_r4_fwht: bool = True,
    attn_scale: float = -1.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for KV_MODE_R4K_R2V split-K attention with rel bias, sink, and sigmoid gate."""
    from .cuda_ext._ops_inkling import _fwht_last_dim, _r4_unpack_vec

    assert k_scales is not None and v_scales is not None
    bsz_m, h_q, d_head = q.shape
    h_kv = int(k_cache.shape[1])
    cache_len = int(k_cache.shape[2])
    num_kv_groups = h_q // h_kv
    eff_scale = float(attn_scale) if attn_scale > 0.0 else (d_head ** -0.5)
    eff_dtype = out_dtype if out_dtype is not None else q.dtype

    rtab = rel_table.float().transpose(0, 1).contiguous() if rel_table_transposed else rel_table.float()
    rel_extent = int(rtab.shape[1])

    slots = [int(s) for s in slot_ids.detach().cpu().tolist()]
    poss = [int(p) for p in pos_ids.detach().cpu().tolist()]
    qf = _fwht_last_dim(q.float()) if use_r4_fwht else q.float()
    rel_f = rel_states.float()
    sinks_f = sinks.float()

    res = torch.zeros((bsz_m, h_q, d_head), device=q.device, dtype=torch.float32)
    for m in range(bsz_m):
        sm = slots[m]
        q_pos = poss[m]
        p_start = max(0, q_pos - int(sliding_window) + 1) if sliding_window > 0 else 0
        p_end = q_pos + 1 if q_pos >= 0 else 0
        if p_end <= p_start:
            continue
        p_positions = list(range(p_start, p_end))
        cache_indices = [(p % cache_len) if is_ring_cache else p for p in p_positions]
        idx_t = torch.tensor(cache_indices, device=k_cache.device, dtype=torch.long)
        dists = [q_pos - p for p in p_positions]
        dist_t = torch.tensor(dists, device=q.device, dtype=torch.long)
        valid_rel = (dist_t >= 0) & (dist_t < rel_extent)
        clamped_dist = dist_t.clamp(0, rel_extent - 1)

        k_by_kv: list[torch.Tensor] = []
        v_by_kv: list[torch.Tensor] = []
        for hkv in range(h_kv):
            k_by_kv.append(_r4_unpack_vec(k_cache[sm, hkv, idx_t, :], k_scales[sm, hkv, idx_t, :]))
            v_by_kv.append(_r2_unpack_vec(v_cache[sm, hkv, idx_t, :], v_scales[sm, hkv, idx_t, :]))

        for h in range(h_q):
            hkv = h // num_kv_groups
            scores = torch.matmul(k_by_kv[hkv], qf[m, h]) * eff_scale
            rel_bias = torch.matmul(rel_f[m, h], rtab[:, clamped_dist])
            rel_bias = rel_bias.masked_fill(~valid_rel, 0.0)
            scores = scores + rel_bias
            combined = torch.cat([scores, sinks_f[m, h].reshape(1)], dim=0)
            probs = F.softmax(combined, dim=-1)[:-1]
            res[m, h] = torch.matmul(probs, v_by_kv[hkv])

    if use_r4_fwht:
        res = _fwht_last_dim(res)
    if gate_attn is not None:
        res = res * torch.sigmoid(gate_attn.float().reshape(bsz_m, h_q, d_head))
    return res.reshape(bsz_m, h_q * d_head).to(eff_dtype)


def _loopvq_qkv_sconv_clip_write_ref(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    rel_raw: torch.Tensor,
    q_clip_scale: torch.Tensor,
    rel_clip_scale: torch.Tensor,
    k_sconv_w_lag: torch.Tensor,
    v_sconv_w_lag: torch.Tensor,
    k_conv_buf: torch.Tensor,
    v_conv_buf: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_codebook: torch.Tensor,
    v_codebook: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    codebook_bits: int = 8,
    k_dyn_w: torch.Tensor | None = None,
    v_dyn_w: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    is_sliding: bool = False,
    is_ring_cache: bool = False,
    update_cache: bool = True,
    qk_clip_threshold: float = 22.627416997969522,
    rel_clip_threshold: float = 8.0,
    log_n_floor: int = 8192,
    log_alpha: float = 0.1,
    rms_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """QKV sconv/clip/write helper for KV_MODE_LOOPVQ using inkling_loopvq_encode."""
    from .cuda_ext._ops_inkling import (
        _sconv_batch_ref,
        _unweighted_rms_norm_f32,
        inkling_loopvq_encode,
    )

    bsz_m = int(q_raw.shape[0])
    h_q = int(q_clip_scale.shape[0])
    d_head = int(q_clip_scale.shape[1])
    d_rel = int(rel_clip_scale.shape[1])
    h_kv = int(k_cache.shape[1])
    cache_len = int(k_cache.shape[2])

    q_3d = q_raw.reshape(bsz_m, h_q, d_head)
    rel_3d = rel_raw.reshape(bsz_m, h_q, d_rel)
    k_2d = k_raw.reshape(bsz_m, h_kv * d_head)
    v_2d = v_raw.reshape(bsz_m, h_kv * d_head)

    qf = q_3d.float() * q_clip_scale.float().unsqueeze(0)
    q_norm = torch.linalg.vector_norm(qf, dim=-1, keepdim=True)
    q_clipped = (qf * (float(qk_clip_threshold) / (q_norm + 1e-6)).clamp(max=1.0)).to(q_raw.dtype)

    rf = rel_3d.float() * rel_clip_scale.float().unsqueeze(0)
    r_norm = torch.linalg.vector_norm(rf, dim=-1, keepdim=True)
    r_clipped = (rf * (float(rel_clip_threshold) / (r_norm + 1e-6)).clamp(max=1.0)).to(rel_raw.dtype)

    if not is_sliding:
        tau = 1.0 + float(log_alpha) * torch.log(
            ((pos_ids.float() + 1.0) / float(log_n_floor)).clamp(min=1.0)
        )
        q_res = (q_clipped.float() * tau[:, None, None]).to(q_raw.dtype)
        rel_res = (r_clipped.float() * tau[:, None, None]).to(rel_raw.dtype)
    else:
        q_res = q_clipped
        rel_res = r_clipped

    k_conv = _sconv_batch_ref(
        k_2d,
        k_sconv_w_lag,
        k_conv_buf,
        slot_ids,
        pos_ids,
        dyn_w=k_dyn_w,
        num_kv_heads=h_kv,
        update_cache=update_cache,
    ).reshape(bsz_m, h_kv, d_head)
    kf = k_conv.float()
    k_norm = torch.linalg.vector_norm(kf, dim=-1, keepdim=True)
    k_ready = (kf * (float(qk_clip_threshold) / (k_norm + 1e-6)).clamp(max=1.0)).to(k_raw.dtype)

    v_conv = _sconv_batch_ref(
        v_2d,
        v_sconv_w_lag,
        v_conv_buf,
        slot_ids,
        pos_ids,
        dyn_w=v_dyn_w,
        num_kv_heads=h_kv,
        update_cache=update_cache,
    ).reshape(bsz_m, h_kv, d_head)
    v_ready = _unweighted_rms_norm_f32(v_conv, rms_norm_eps).to(v_raw.dtype)

    if update_cache:
        assert k_scales is not None and v_scales is not None
        slots = [int(s) for s in slot_ids.detach().cpu().tolist()]
        poss = [int(p) for p in pos_ids.detach().cpu().tolist()]
        for m in range(bsz_m):
            pm = poss[m]
            if pm < 0:
                continue
            sm = slots[m]
            wpos = (pm % cache_len) if is_ring_cache else pm
            kc, ks = inkling_loopvq_encode(k_ready[m], k_codebook, codebook_bits=codebook_bits)
            vc, vs = inkling_loopvq_encode(v_ready[m], v_codebook, codebook_bits=codebook_bits)
            k_cache[sm, :, wpos, :].copy_(kc)
            v_cache[sm, :, wpos, :].copy_(vc)
            k_scales[sm, :, wpos].copy_(ks)
            v_scales[sm, :, wpos].copy_(vs)

    return q_res, rel_res


def _loopvq_splitk_attn_gate_ref(
    q: torch.Tensor,
    rel_states: torch.Tensor,
    rel_table: torch.Tensor,
    sinks: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_codebook: torch.Tensor,
    v_codebook: torch.Tensor,
    slot_ids: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    codebook_bits: int = 8,
    gate_attn: torch.Tensor | None = None,
    k_scales: torch.Tensor | None = None,
    v_scales: torch.Tensor | None = None,
    sliding_window: int = 0,
    is_ring_cache: bool = False,
    rel_table_transposed: bool = True,
    attn_scale: float = -1.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Split-K attention with rel bias, sink, and sigmoid gate for KV_MODE_LOOPVQ."""
    from .cuda_ext._ops_inkling import inkling_loopvq_decode

    assert k_scales is not None and v_scales is not None
    bsz_m, h_q, d_head = q.shape
    h_kv = int(k_cache.shape[1])
    cache_len = int(k_cache.shape[2])
    num_kv_groups = h_q // h_kv
    eff_scale = float(attn_scale) if attn_scale > 0.0 else (d_head ** -0.5)
    eff_dtype = out_dtype if out_dtype is not None else q.dtype

    rtab = rel_table.float().transpose(0, 1).contiguous() if rel_table_transposed else rel_table.float()
    rel_extent = int(rtab.shape[1])

    slots = [int(s) for s in slot_ids.detach().cpu().tolist()]
    poss = [int(p) for p in pos_ids.detach().cpu().tolist()]
    qf = q.float()
    rel_f = rel_states.float()
    sinks_f = sinks.float()

    res = torch.zeros((bsz_m, h_q, d_head), device=q.device, dtype=torch.float32)
    for m in range(bsz_m):
        sm = slots[m]
        q_pos = poss[m]
        p_start = max(0, q_pos - int(sliding_window) + 1) if sliding_window > 0 else 0
        p_end = q_pos + 1 if q_pos >= 0 else 0
        if p_end <= p_start:
            continue
        p_positions = list(range(p_start, p_end))
        cache_indices = [(p % cache_len) if is_ring_cache else p for p in p_positions]
        idx_t = torch.tensor(cache_indices, device=k_cache.device, dtype=torch.long)
        dists = [q_pos - p for p in p_positions]
        dist_t = torch.tensor(dists, device=q.device, dtype=torch.long)
        valid_rel = (dist_t >= 0) & (dist_t < rel_extent)
        clamped_dist = dist_t.clamp(0, rel_extent - 1)

        k_by_kv: list[torch.Tensor] = []
        v_by_kv: list[torch.Tensor] = []
        for hkv in range(h_kv):
            k_by_kv.append(
                inkling_loopvq_decode(
                    k_cache[sm, hkv, idx_t, :],
                    k_scales[sm, hkv, idx_t],
                    k_codebook,
                    codebook_bits=codebook_bits,
                )
            )
            v_by_kv.append(
                inkling_loopvq_decode(
                    v_cache[sm, hkv, idx_t, :],
                    v_scales[sm, hkv, idx_t],
                    v_codebook,
                    codebook_bits=codebook_bits,
                )
            )

        for h in range(h_q):
            hkv = h // num_kv_groups
            scores = torch.matmul(k_by_kv[hkv], qf[m, h]) * eff_scale
            rel_bias = torch.matmul(rel_f[m, h], rtab[:, clamped_dist])
            rel_bias = rel_bias.masked_fill(~valid_rel, 0.0)
            scores = scores + rel_bias
            combined = torch.cat([scores, sinks_f[m, h].reshape(1)], dim=0)
            probs = F.softmax(combined, dim=-1)[:-1]
            res[m, h] = torch.matmul(probs, v_by_kv[hkv])

    if gate_attn is not None:
        res = res * torch.sigmoid(gate_attn.float().reshape(bsz_m, h_q, d_head))
    return res.reshape(bsz_m, h_q * d_head).to(eff_dtype)


def _is_fused_bf16_linear(mod: nn.Module) -> bool:
    return (
        isinstance(mod, nn.Linear)
        and mod.bias is None
        and mod.weight.dtype == torch.bfloat16
    )


def _quantize_rowwise_fp8(
    weight: torch.Tensor,
    *,
    pad_rows_to_16: bool = False,
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D [N, K] weight matrix to per-row float8_e4m3fn + float32 scale."""
    w_src = weight.detach()
    n_rows = int(w_src.shape[0])
    k_cols = int(w_src.shape[1])
    pad = ((16 - (n_rows % 16)) % 16) if pad_rows_to_16 else 0
    out_rows = n_rows + pad
    w_fp8 = torch.empty((out_rows, k_cols), device=w_src.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((out_rows,), device=w_src.device, dtype=torch.float32)

    step = max(1, int(chunk_rows))
    for r0 in range(0, n_rows, step):
        r1 = min(r0 + step, n_rows)
        wf = w_src[r0:r1].float()
        amax = wf.abs().amax(dim=-1)
        valid = amax > 1e-8
        sc = torch.where(valid, amax / 448.0, torch.ones_like(amax)).to(torch.float32)
        inv_sc = torch.where(valid, 448.0 / amax.clamp(min=1e-8), torch.zeros_like(amax))
        w_fp8[r0:r1].copy_((wf * inv_sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
        scale[r0:r1].copy_(sc)

    if pad > 0:
        w_fp8[n_rows:].zero_()
        scale[n_rows:].fill_(1.0)
    return w_fp8, scale


class Inkling2FusedRunner:
    """Fused C++/CUDA Graph 48-visit Inkling-2-Mini runner with sliding ring + R4KV/FP8 global KV.

    Supports M=1 decode (d=128..254K), M=2..8 speculative verify with static visit-tap capture,
    and B=8..64 batched decode/verify with zero host synchronization in the hot path.
    """

    def __init__(
        self,
        model: Inkling2ExactModel,
        *,
        max_seq_len: int = 8192,
        max_batch_size: int = 1,
        global_kv_mode: str = "r4kv",
        sliding_kv_mode: str | None = None,
        use_r4_fwht: bool = True,
        sliding_ring_pad: int = 64,
        conv_history_cap: int = 16,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        use_cuda_graph: bool = True,
        dense_fp8: bool = False,
        release_bf16_dense: bool = False,
        embed_offload_cpu: bool = False,
        loop_quant_scales: LoopQuantScaleTable | None = None,
        loop_vq_subvec_dim: int = 16,
        loop_vq_codebook_bits: int = 8,
        loopcd_mode: str = "none",
        loopcd_alpha: float = 0.25,
        loopcd_early_pass: int = 0,
        loopcd_plausibility_beta: float = 0.1,
    ) -> None:
        from .cuda_ext._ops_inkling import (
            KV_MODE_FP8_E4M3,
            KV_MODE_R4KV_4BIT,
            KV_MODE_UNCOMPRESSED,
        )

        self.model = model
        self.cfg = model.cfg
        self.device = device or next(model.parameters()).device
        self.dtype = dtype
        self.max_seq_len = int(max_seq_len)
        self.max_batch_size = max(1, int(max_batch_size))
        self.use_r4_fwht = bool(use_r4_fwht)
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self.dense_fp8 = bool(dense_fp8)
        self.release_bf16_dense = bool(release_bf16_dense)
        self.embed_offload_cpu = bool(embed_offload_cpu)
        self.loop_quant_scales: LoopQuantScaleTable | None = (
            loop_quant_scales.to(self.device) if loop_quant_scales is not None else None
        )
        self.loop_vq_subvec_dim = int(loop_vq_subvec_dim)
        self.loop_vq_codebook_bits = int(loop_vq_codebook_bits)
        (
            self.loopcd_mode,
            self.loopcd_alpha,
            self.loopcd_early_pass,
            self.loopcd_plausibility_beta,
        ) = _validate_loopcd_config(
            loopcd_mode,
            loopcd_alpha,
            loopcd_early_pass,
            loopcd_plausibility_beta,
            self.cfg.loop_num_passes,
        )
        self.conv_cap = max(int(conv_history_cap), self.cfg.conv_kernel_size + 8)
        full_ring_cap = int(self.cfg.sliding_window_size) + max(8, int(sliding_ring_pad))
        self._sliding_uses_ring = self.max_seq_len > int(self.cfg.sliding_window_size)
        self.sliding_ring_cap = full_ring_cap if self._sliding_uses_ring else max(1, self.max_seq_len)

        eff_sliding_str = (
            sliding_kv_mode
            if sliding_kv_mode is not None
            else ("fp8" if self.max_batch_size > 8 else "bf16")
        )
        self.global_kv_mode_str = str(global_kv_mode).strip().lower()
        self.sliding_kv_mode_str = str(eff_sliding_str).strip().lower()
        self.global_kv_mode = _parse_kv_mode(self.global_kv_mode_str)
        self.sliding_kv_mode = _parse_kv_mode(self.sliding_kv_mode_str)
        if self.global_kv_mode_str == "loopvq_025" or self.sliding_kv_mode_str == "loopvq_025":
            self.loop_vq_subvec_dim = 32 if self.loop_vq_codebook_bits == 8 else 16
        elif self.global_kv_mode_str == "loopvq_050" or self.sliding_kv_mode_str == "loopvq_050":
            self.loop_vq_subvec_dim = 16 if self.loop_vq_codebook_bits == 8 else 8

        self._seq_len = 0
        self._tap_indices: tuple[int, ...] = ()
        self._last_hidden_tap: torch.Tensor | None = None
        self._last_layer_taps: dict[int, torch.Tensor] | None = None
        self._last_stacked_taps: torch.Tensor | None = None
        self._norm = nn.Identity()

        from .fused_proj import cat_or_reuse_contiguous, stack_or_reuse_contiguous

        def _release_linear_weight(mod: nn.Module) -> None:
            if isinstance(mod, nn.Linear) and isinstance(mod.weight, torch.Tensor):
                mod.weight.data = torch.empty((0,), device=mod.weight.device, dtype=mod.weight.dtype)

        def _release_buffer(mod: nn.Module, attr: str) -> None:
            t = getattr(mod, attr, None)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                setattr(mod, attr, torch.empty((0,), device=t.device, dtype=t.dtype))

        def _rebind_linear_views(mods: Sequence[nn.Module], packed: torch.Tensor) -> None:
            off = 0
            for mod in mods:
                rows = int(mod.weight.shape[0])
                mod.weight.data = packed[off : off + rows]
                off += rows

        # Pre-pack static per-layer fused weights and transposed rel_tables once.
        self._layer_cache: list[dict[str, Any]] = []
        for lid in range(self.cfg.num_hidden_layers):
            lyr = model.layers[lid]
            attn = lyr.self_attn
            can_fuse_all = (
                _is_fused_bf16_linear(attn.q_proj)
                and _is_fused_bf16_linear(attn.k_proj)
                and _is_fused_bf16_linear(attn.v_proj)
                and _is_fused_bf16_linear(attn.rel_proj_linear)
                and _is_fused_bf16_linear(attn.gate_proj)
                and _is_fused_bf16_linear(attn.sink_proj)
            )
            fused_all_w = None
            fused_q_w = None
            k_proj_w = None
            v_proj_w = None
            all_mods = (
                attn.q_proj,
                attn.k_proj,
                attn.v_proj,
                attn.rel_proj_linear,
                attn.gate_proj,
                attn.sink_proj,
            )
            q_mods = (
                attn.q_proj,
                attn.rel_proj_linear,
                attn.gate_proj,
                attn.sink_proj,
            )
            if can_fuse_all:
                skip_dup_all = (self.dense_fp8 or self.release_bf16_dense) and self.cfg.is_loop_layer(lid)
                if lyr.is_sliding and not skip_dup_all:
                    fused_all_w = cat_or_reuse_contiguous([m.weight for m in all_mods])
                if (not lyr.is_sliding) or self.cfg.is_loop_layer(lid):
                    fused_q_w = cat_or_reuse_contiguous([m.weight for m in q_mods])
                    k_proj_w = attn.k_proj.weight.detach().contiguous()
                    v_proj_w = attn.v_proj.weight.detach().contiguous()

            o_proj_w = attn.o_proj.weight.detach().contiguous() if _is_fused_bf16_linear(attn.o_proj) else None
            rel_table_t = attn.rel_table.detach().transpose(0, 1).contiguous()
            if isinstance(attn.k_sconv, Inkling2ExactDynamicShortConv):
                k_w_lag = attn.k_sconv.static_w.reshape(
                    self.cfg.num_key_value_heads * self.cfg.head_dim, self.cfg.conv_kernel_size
                ).contiguous()
                v_w_lag = attn.v_sconv.static_w.reshape(
                    self.cfg.num_key_value_heads * self.cfg.head_dim, self.cfg.conv_kernel_size
                ).contiguous()
                k_dyn_proj_w = (
                    attn.k_sconv.weight_proj.weight.detach().contiguous()
                    if _is_fused_bf16_linear(attn.k_sconv.weight_proj)
                    else None
                )
                v_dyn_proj_w = (
                    attn.v_sconv.weight_proj.weight.detach().contiguous()
                    if _is_fused_bf16_linear(attn.v_sconv.weight_proj)
                    else None
                )
            else:
                k_w_lag = attn.k_sconv.w_lag.detach().contiguous()
                v_w_lag = attn.v_sconv.w_lag.detach().contiguous()
                k_dyn_proj_w = None
                v_dyn_proj_w = None

            k_proj_w_fused = None
            if not self.dense_fp8 and k_proj_w is not None and k_dyn_proj_w is not None:
                k_rows = int(k_proj_w.shape[0])
                k_proj_w_fused = cat_or_reuse_contiguous([k_proj_w, k_dyn_proj_w])
                k_proj_w = k_proj_w_fused[:k_rows]
                k_dyn_proj_w = k_proj_w_fused[k_rows:]
            v_proj_w_fused = None
            if not self.dense_fp8 and v_proj_w is not None and v_dyn_proj_w is not None:
                v_rows = int(v_proj_w.shape[0])
                v_proj_w_fused = cat_or_reuse_contiguous([v_proj_w, v_dyn_proj_w])
                v_proj_w = v_proj_w_fused[:v_rows]
                v_dyn_proj_w = v_proj_w_fused[v_rows:]

            fused_all_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
            fused_q_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
            k_proj_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
            v_proj_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
            o_proj_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
            if self.dense_fp8:
                if fused_all_w is not None:
                    fused_all_fp8 = _quantize_rowwise_fp8(fused_all_w, pad_rows_to_16=True)
                    fused_all_w = None
                if fused_q_w is not None:
                    fused_q_fp8 = _quantize_rowwise_fp8(fused_q_w, pad_rows_to_16=True)
                    fused_q_w = None
                if k_proj_w is not None:
                    k_proj_fp8 = _quantize_rowwise_fp8(k_proj_w, pad_rows_to_16=True)
                    k_proj_w = None
                if v_proj_w is not None:
                    v_proj_fp8 = _quantize_rowwise_fp8(v_proj_w, pad_rows_to_16=True)
                    v_proj_w = None
                if o_proj_w is not None:
                    o_proj_fp8 = _quantize_rowwise_fp8(o_proj_w, pad_rows_to_16=True)
                    o_proj_w = None
                if self.release_bf16_dense:
                    if can_fuse_all and (
                        fused_all_fp8 is not None
                        or (fused_q_fp8 is not None and k_proj_fp8 is not None and v_proj_fp8 is not None)
                    ):
                        for m in all_mods:
                            _release_linear_weight(m)
                    if o_proj_fp8 is not None:
                        _release_linear_weight(attn.o_proj)
            elif self.release_bf16_dense:
                # Rebind module weights as zero-copy slice views into packed BF16 storage so
                # duplicate tensors are freed without breaking model.forward() or a 2nd runner.
                if can_fuse_all:
                    if fused_all_w is not None:
                        _rebind_linear_views(all_mods, fused_all_w)
                    elif fused_q_w is not None:
                        _rebind_linear_views(q_mods, fused_q_w)
                        if k_proj_w_fused is not None and isinstance(attn.k_sconv, Inkling2ExactDynamicShortConv):
                            _rebind_linear_views((attn.k_proj, attn.k_sconv.weight_proj), k_proj_w_fused)
                        elif k_proj_w is not None:
                            attn.k_proj.weight.data = k_proj_w
                        if v_proj_w_fused is not None and isinstance(attn.v_sconv, Inkling2ExactDynamicShortConv):
                            _rebind_linear_views((attn.v_proj, attn.v_sconv.weight_proj), v_proj_w_fused)
                        elif v_proj_w is not None:
                            attn.v_proj.weight.data = v_proj_w
                if o_proj_w is not None:
                    attn.o_proj.weight.data = o_proj_w

            msg_down_3 = None
            msg_forget_3 = None
            msg_gain_3 = None
            if lyr.q_msg_gate is not None and lyr.k_msg_gate is not None and lyr.v_msg_gate is not None:
                msg_gates = (lyr.q_msg_gate, lyr.k_msg_gate, lyr.v_msg_gate)
                msg_down_3 = stack_or_reuse_contiguous([mg.down_w for mg in msg_gates], dtype=self.dtype)
                msg_forget_3 = stack_or_reuse_contiguous([mg.forget_w for mg in msg_gates], dtype=self.dtype)
                msg_gain_3 = stack_or_reuse_contiguous([mg.gain_w for mg in msg_gates], dtype=self.dtype)
                if self.release_bf16_dense:
                    if self.dense_fp8:
                        for mg in msg_gates:
                            _release_buffer(mg, "down_w")
                            _release_buffer(mg, "forget_w")
                            _release_buffer(mg, "gain_w")
                    else:
                        for m_idx, mg in enumerate(msg_gates):
                            mg.down_w = msg_down_3[m_idx]
                            mg.forget_w = msg_forget_3[m_idx]
                            mg.gain_w = msg_gain_3[m_idx]

            mlp_msg_down_w = None
            mlp_msg_forget_w = None
            mlp_msg_gain_w = None
            if lyr.mlp_msg_gate is not None:
                mlp_msg_down_w = lyr.mlp_msg_gate.down_w.detach().to(dtype=self.dtype).contiguous()
                mlp_msg_forget_w = lyr.mlp_msg_gate.forget_w.detach().to(dtype=self.dtype).contiguous()
                mlp_msg_gain_w = lyr.mlp_msg_gate.gain_w.detach().to(dtype=self.dtype).contiguous()
                if self.release_bf16_dense:
                    if self.dense_fp8:
                        _release_buffer(lyr.mlp_msg_gate, "down_w")
                        _release_buffer(lyr.mlp_msg_gate, "forget_w")
                        _release_buffer(lyr.mlp_msg_gate, "gain_w")
                    else:
                        lyr.mlp_msg_gate.down_w = mlp_msg_down_w
                        lyr.mlp_msg_gate.forget_w = mlp_msg_forget_w
                        lyr.mlp_msg_gate.gain_w = mlp_msg_gain_w

            o_proj_fp8_scales_by_loop: list[torch.Tensor] | None = None
            k_proj_fp8_scales_by_loop: list[torch.Tensor] | None = None
            v_proj_fp8_scales_by_loop: list[torch.Tensor] | None = None
            if self.dense_fp8 and self.loop_quant_scales is not None:
                ls_init = self.loop_quant_scales.get_layer(len(self._layer_cache))
                if ls_init is not None:
                    n_lp = self.cfg.loop_num_passes
                    svh_o = ls_init.get_svh_table("o_proj")
                    if o_proj_fp8 is not None and svh_o is not None and int(svh_o.shape[0]) >= n_lp:
                        base_s = o_proj_fp8[1]
                        svh_w = int(svh_o.shape[1])
                        o_proj_fp8_scales_by_loop = []
                        for lp_i in range(n_lp):
                            eff_s = base_s.clone()
                            eff_s[:svh_w].mul_(svh_o[lp_i].to(device=base_s.device, dtype=torch.float32))
                            o_proj_fp8_scales_by_loop.append(eff_s.contiguous())
                    svh_k = ls_init.get_svh_table("k_proj")
                    if k_proj_fp8 is not None and svh_k is not None and int(svh_k.shape[0]) >= n_lp:
                        base_s = k_proj_fp8[1]
                        svh_w = int(svh_k.shape[1])
                        k_proj_fp8_scales_by_loop = []
                        for lp_i in range(n_lp):
                            eff_s = base_s.clone()
                            eff_s[:svh_w].mul_(svh_k[lp_i].to(device=base_s.device, dtype=torch.float32))
                            k_proj_fp8_scales_by_loop.append(eff_s.contiguous())
                    svh_v = ls_init.get_svh_table("v_proj")
                    if v_proj_fp8 is not None and svh_v is not None and int(svh_v.shape[0]) >= n_lp:
                        base_s = v_proj_fp8[1]
                        svh_w = int(svh_v.shape[1])
                        v_proj_fp8_scales_by_loop = []
                        for lp_i in range(n_lp):
                            eff_s = base_s.clone()
                            eff_s[:svh_w].mul_(svh_v[lp_i].to(device=base_s.device, dtype=torch.float32))
                            v_proj_fp8_scales_by_loop.append(eff_s.contiguous())

            self._layer_cache.append(
                {
                    "fused_all_w": fused_all_w,
                    "fused_q_w": fused_q_w,
                    "k_proj_w": k_proj_w,
                    "v_proj_w": v_proj_w,
                    "k_proj_w_fused": k_proj_w_fused,
                    "v_proj_w_fused": v_proj_w_fused,
                    "o_proj_w": o_proj_w,
                    "fused_all_fp8": fused_all_fp8,
                    "fused_q_fp8": fused_q_fp8,
                    "k_proj_fp8": k_proj_fp8,
                    "v_proj_fp8": v_proj_fp8,
                    "o_proj_fp8": o_proj_fp8,
                    "o_proj_fp8_scales_by_loop": o_proj_fp8_scales_by_loop,
                    "k_proj_fp8_scales_by_loop": k_proj_fp8_scales_by_loop,
                    "v_proj_fp8_scales_by_loop": v_proj_fp8_scales_by_loop,
                    "rel_table_t": rel_table_t,
                    "k_w_lag": k_w_lag,
                    "v_w_lag": v_w_lag,
                    "k_dyn_proj_w": k_dyn_proj_w,
                    "v_dyn_proj_w": v_dyn_proj_w,
                    "msg_down_3": msg_down_3,
                    "msg_forget_3": msg_forget_3,
                    "msg_gain_3": msg_gain_3,
                    "mlp_msg_down_w": mlp_msg_down_w,
                    "mlp_msg_forget_w": mlp_msg_forget_w,
                    "mlp_msg_gain_w": mlp_msg_gain_w,
                }
            )

        self._lm_head_bf16_w: torch.Tensor | None = (
            model.lm_head.weight.detach().contiguous()
            if (not self.dense_fp8 and _is_fused_bf16_linear(model.lm_head))
            else None
        )
        if self._lm_head_bf16_w is not None and self.release_bf16_dense:
            model.lm_head.weight.data = self._lm_head_bf16_w
        self._lm_head_fp8_w_pad: torch.Tensor | None = None
        self._lm_head_fp8_scale_pad: torch.Tensor | None = None
        self._lm_head_vocab_n: int = 0
        self.lm_head_fp8_w: torch.Tensor | None = None
        self.lm_head_fp8_scale: torch.Tensor | None = None
        if self.dense_fp8 and _is_fused_bf16_linear(model.lm_head):
            self._lm_head_vocab_n = int(model.lm_head.weight.shape[0])
            self._lm_head_fp8_w_pad, self._lm_head_fp8_scale_pad = _quantize_rowwise_fp8(
                model.lm_head.weight.detach(), pad_rows_to_16=True
            )
            self.lm_head_fp8_w = self._lm_head_fp8_w_pad[: self._lm_head_vocab_n]
            self.lm_head_fp8_scale = self._lm_head_fp8_scale_pad[: self._lm_head_vocab_n]
            if self.release_bf16_dense:
                _release_linear_weight(model.lm_head)

        self._embed_weight_cpu: torch.Tensor | None = None
        self._embed_pin_buf: torch.Tensor | None = None
        if (
            self.embed_offload_cpu
            and isinstance(model.embed_tokens, nn.Embedding)
            and isinstance(model.embed_tokens.weight, torch.Tensor)
            and model.embed_tokens.weight.numel() > 0
        ):
            w_emb = model.embed_tokens.weight
            emb_cpu = w_emb.detach().to(device="cpu", dtype=w_emb.dtype).contiguous()
            if self.device.type == "cuda":
                emb_cpu = emb_cpu.pin_memory()
                self._embed_pin_buf = torch.empty(
                    (64, self.cfg.hidden_size), device="cpu", dtype=w_emb.dtype
                ).pin_memory()
            self._embed_weight_cpu = emb_cpu
            w_emb.data = torch.empty((0,), device=w_emb.device, dtype=w_emb.dtype)

        if (self.release_bf16_dense or self.embed_offload_cpu) and self.device.type == "cuda":
            torch.cuda.empty_cache()

        # Build visit schedule: (visit_idx, layer_idx, loop_pass, loop_layer_idx)
        self._visit_schedule: list[tuple[int, int, int, int]] = []
        v_i = 0
        for lid in range(0, self.cfg.loop_start):
            self._visit_schedule.append((v_i, lid, 0, -1))
            v_i += 1
        for lp in range(self.cfg.loop_num_passes):
            for ll_idx, lid in enumerate(range(self.cfg.loop_start, self.cfg.loop_end)):
                self._visit_schedule.append((v_i, lid, lp, ll_idx))
                v_i += 1
        for lid in range(self.cfg.loop_end, self.cfg.num_hidden_layers):
            self._visit_schedule.append((v_i, lid, 0, -1))
            v_i += 1

        # Allocate per-visit KV caches (40 sliding ring + 8 global R4K_R2V/R4KV/FP8/BF16) and conv rings.
        h_kv = self.cfg.num_key_value_heads
        d_head = self.cfg.head_dim
        h_dim = self.cfg.hidden_size
        n_groups = d_head // 32
        max_b = self.max_batch_size

        self._k_caches: list[torch.Tensor] = []
        self._v_caches: list[torch.Tensor] = []
        self._k_scales: list[torch.Tensor | None] = []
        self._v_scales: list[torch.Tensor | None] = []
        self._visit_kv_modes: list[int] = []
        self._visit_is_sliding: list[bool] = []
        self._k_convs: list[torch.Tensor] = []
        self._v_convs: list[torch.Tensor] = []
        self._attn_convs: list[torch.Tensor] = []
        self._mlp_convs: list[torch.Tensor] = []
        self._loopvq_k_codebooks: dict[int, torch.Tensor] = {}
        self._loopvq_v_codebooks: dict[int, torch.Tensor] = {}

        for _, lid, _, _ in self._visit_schedule:
            is_sl = self.cfg.is_sliding(lid)
            kv_mode = self.sliding_kv_mode if is_sl else self.global_kv_mode
            cap = self.sliding_ring_cap if is_sl else self.max_seq_len
            self._visit_is_sliding.append(is_sl)
            self._visit_kv_modes.append(kv_mode)

            if kv_mode == KV_MODE_UNCOMPRESSED:
                self._k_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head), device=self.device, dtype=self.dtype)
                )
                self._v_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head), device=self.device, dtype=self.dtype)
                )
                self._k_scales.append(None)
                self._v_scales.append(None)
            elif kv_mode == KV_MODE_FP8_E4M3:
                self._k_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head), device=self.device, dtype=torch.uint8)
                )
                self._v_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head), device=self.device, dtype=torch.uint8)
                )
                self._k_scales.append(None)
                self._v_scales.append(None)
            elif kv_mode == KV_MODE_R4KV_4BIT:
                self._k_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head // 2), device=self.device, dtype=torch.uint8)
                )
                self._v_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head // 2), device=self.device, dtype=torch.uint8)
                )
                self._k_scales.append(
                    torch.ones((max_b, h_kv, cap, n_groups), device=self.device, dtype=torch.float16)
                )
                self._v_scales.append(
                    torch.ones((max_b, h_kv, cap, n_groups), device=self.device, dtype=torch.float16)
                )
            elif kv_mode == KV_MODE_R4K_R2V:
                self._k_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head // 2), device=self.device, dtype=torch.uint8)
                )
                self._v_caches.append(
                    torch.zeros((max_b, h_kv, cap, d_head // 4), device=self.device, dtype=torch.uint8)
                )
                self._k_scales.append(
                    torch.ones((max_b, h_kv, cap, n_groups), device=self.device, dtype=torch.float16)
                )
                self._v_scales.append(
                    torch.ones((max_b, h_kv, cap, n_groups), device=self.device, dtype=torch.float16)
                )
            elif kv_mode == KV_MODE_LOOPVQ:
                from .static_kv import loopvq_init_codebook

                d_sub = self.loop_vq_subvec_dim
                cb_bits = self.loop_vq_codebook_bits
                if d_head % d_sub != 0:
                    raise ValueError(f"head_dim={d_head} must be divisible by loop_vq_subvec_dim={d_sub}")
                n_subvecs = d_head // d_sub
                if cb_bits == 4 and (n_subvecs % 2) != 0:
                    raise ValueError(f"n_subvecs={n_subvecs} must be even for 4-bit LoopVQ")
                bytes_per_vec = n_subvecs if cb_bits == 8 else (n_subvecs // 2)
                self._k_caches.append(
                    torch.zeros((max_b, h_kv, cap, bytes_per_vec), device=self.device, dtype=torch.uint8)
                )
                self._v_caches.append(
                    torch.zeros((max_b, h_kv, cap, bytes_per_vec), device=self.device, dtype=torch.uint8)
                )
                self._k_scales.append(
                    torch.ones((max_b, h_kv, cap), device=self.device, dtype=torch.float16)
                )
                self._v_scales.append(
                    torch.ones((max_b, h_kv, cap), device=self.device, dtype=torch.float16)
                )
                if lid not in self._loopvq_k_codebooks:
                    num_codes = 1 << cb_bits
                    self._loopvq_k_codebooks[lid] = loopvq_init_codebook(
                        num_codes, d_sub, seed=2026 + 2 * lid, device=self.device, dtype=torch.float32
                    )
                    self._loopvq_v_codebooks[lid] = loopvq_init_codebook(
                        num_codes, d_sub, seed=2026 + 2 * lid + 1, device=self.device, dtype=torch.float32
                    )

            self._k_convs.append(
                torch.zeros((max_b, self.conv_cap, h_kv * d_head), device=self.device, dtype=self.dtype)
            )
            self._v_convs.append(
                torch.zeros((max_b, self.conv_cap, h_kv * d_head), device=self.device, dtype=self.dtype)
            )
            self._attn_convs.append(
                torch.zeros((max_b, self.conv_cap, h_dim), device=self.device, dtype=self.dtype)
            )
            self._mlp_convs.append(
                torch.zeros((max_b, self.conv_cap, h_dim), device=self.device, dtype=self.dtype)
            )

        # Graph cache keyed by (m, capture_hidden, raw_logits, global_splits, sliding_splits, slots_grouped, inline_conv)
        self._graphs: dict[tuple[int, bool, bool, int, int, bool, bool], dict[str, Any]] = {}
        self._capture_stream: torch.cuda.Stream | None = None
        self._splitk_scratch: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._slot0_t = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._pos1_t = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._tok1_t = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._tok1_cpu = torch.zeros((1,), device="cpu", dtype=torch.long)

    def _lookup_embed_raw_cpu(self, token_ids: torch.Tensor) -> torch.Tensor:
        assert self._embed_weight_cpu is not None
        ids_cpu = (
            token_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
            if token_ids.device.type != "cpu" or token_ids.dtype != torch.long
            else token_ids.reshape(-1)
        )
        m_i = int(ids_cpu.shape[0])
        if self._embed_pin_buf is not None and m_i <= int(self._embed_pin_buf.shape[0]):
            out_cpu = self._embed_pin_buf[:m_i]
            torch.index_select(self._embed_weight_cpu, 0, ids_cpu, out=out_cpu)
            return out_cpu
        return torch.index_select(self._embed_weight_cpu, 0, ids_cpu)

    def _lookup_embed_raw_gpu(self, token_ids: torch.Tensor) -> torch.Tensor:
        raw_cpu = self._lookup_embed_raw_cpu(token_ids)
        if self.device.type == "cuda":
            return raw_cpu.to(device=self.device, non_blocking=raw_cpu.is_pinned())
        return raw_cpu

    def _copy_embed_raw_into(self, token_ids: torch.Tensor, dst_gpu: torch.Tensor) -> None:
        raw_cpu = self._lookup_embed_raw_cpu(token_ids)
        dst_gpu.copy_(raw_cpu, non_blocking=(self.device.type == "cuda" and raw_cpu.is_pinned()))

    @property
    def seq_len(self) -> int:
        return self._seq_len

    def set_tap_layers(self, tap_ids: Sequence[int] | None) -> None:
        if not tap_ids:
            self._tap_indices = ()
            return
        n_visits = self.cfg.total_visits
        raw = [int(t) for t in tap_ids]
        if max(raw) == n_visits and min(raw) >= 1:
            resolved = [t - 1 for t in raw]
        else:
            resolved = raw
        new_taps = tuple(resolved)
        if new_taps != self._tap_indices:
            self._tap_indices = new_taps
            # Drop graphs captured with capture_hidden=True because tap slots changed.
            for k in [key for key in self._graphs if key[1]]:
                del self._graphs[k]

    def reset(self) -> None:
        self._seq_len = 0
        self._last_hidden_tap = None
        self._last_layer_taps = None
        self._last_stacked_taps = None
        for buf in self._k_convs:
            buf.zero_()
        for buf in self._v_convs:
            buf.zero_()
        for buf in self._attn_convs:
            buf.zero_()
        for buf in self._mlp_convs:
            buf.zero_()

    def crop(self, seq_len: int) -> None:
        self._seq_len = max(0, int(seq_len))

    def _choose_sliding_splits(self, m: int, kv_len_hint: int = -1) -> int:
        eff_len = (
            min(self.max_seq_len, self.cfg.sliding_window_size)
            if kv_len_hint <= 0
            else min(int(kv_len_hint), self.cfg.sliding_window_size)
        )
        if m <= 8:
            if eff_len <= 64:
                return 1
            if eff_len <= 256:
                return 4
            return 8
        if m >= 16:
            if eff_len <= 64:
                return 1
            if eff_len < 256:
                return 2
            return 4
        return 1

    def _choose_global_splits(self, m: int, kv_len_hint: int = -1) -> int:
        eff_len = self.max_seq_len if kv_len_hint <= 0 else int(kv_len_hint)
        if m <= 8:
            if eff_len <= 64:
                return 1
            if eff_len > 262144:
                return 256
            if eff_len > 65536:
                return 128
            if eff_len > 16384:
                return 64
            if eff_len > 4096:
                return 32
            if eff_len > 1024:
                return 16
            if eff_len > 256:
                return 8
            return 4
        if m >= 16:
            if eff_len <= 64:
                return 1
            if eff_len < 256:
                return 2
            return 4
        if eff_len <= 512:
            return 1
        if eff_len > 4096:
            return 4
        return 2

    def _get_splitk_scratch(
        self, m: int, num_splits: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if num_splits <= 1:
            return None, None, None
        key = (int(m), int(num_splits))
        cached = self._splitk_scratch.get(key)
        if cached is not None:
            return cached
        h_q = self.cfg.num_attention_heads
        d_head = self.cfg.head_dim
        p_out = torch.empty((m, h_q, num_splits, d_head), device=self.device, dtype=torch.float32)
        p_m = torch.empty((m, h_q, num_splits), device=self.device, dtype=torch.float32)
        p_l = torch.empty((m, h_q, num_splits), device=self.device, dtype=torch.float32)
        self._splitk_scratch[key] = (p_out, p_m, p_l)
        return p_out, p_m, p_l

    def _run_visit_fused(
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
        global_num_splits: int = 1,
        sliding_num_splits: int = 1,
        p_out: torch.Tensor | None = None,
        p_m: torch.Tensor | None = None,
        p_l: torch.Tensor | None = None,
        update_cache: bool = True,
        slots_grouped: bool = True,
        max_tokens_per_slot: int = 0,
        loop_pass: int = 0,
    ) -> tuple[torch.Tensor, int]:
        from .cuda_ext._build import _use_direct_ext
        from .cuda_ext._ops_inkling import (
            KV_MODE_R4KV_4BIT,
            has_inkling_engine_ops,
            inkling_bf16_gemv_fused,
            inkling_bf16_gemv_qkv3,
            inkling_fp8_gemv_fused,
            inkling_fp8_gemv_qkv3,
            inkling_post_attn_mlp_pre,
            inkling_post_mlp_res,
            inkling_pre_attn_fused,
            inkling_qkv_sconv_clip_write,
            inkling_splitk_attn_gate,
        )

        cfg = self.cfg
        lyr = self.model.layers[lid]
        attn = lyr.self_attn
        lc = self._layer_cache[lid]
        ls = self.loop_quant_scales.get_layer(lid) if self.loop_quant_scales is not None else None
        is_sl = lyr.is_sliding
        kv_mode = self._visit_kv_modes[visit_idx]
        use_fwht = (kv_mode in (KV_MODE_R4KV_4BIT, KV_MODE_R4K_R2V)) and self.use_r4_fwht

        # 1. Fused BlockAttnRes + MessageAttnRes + MessageGate + Weighted RMSNorm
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
            msg_down_w=lc["msg_down_3"] if msg_query is not None else None,
            msg_forget_w=lc["msg_forget_3"] if msg_query is not None else None,
            msg_gain_w=lc["msg_gain_3"] if msg_query is not None else None,
            rms_norm_eps=cfg.rms_norm_eps,
            out_dtype=self.dtype,
        )

        # 2. Fused QKV + Rel + Gate + Sink GEMV/GEMM
        n_q = cfg.num_attention_heads * cfg.head_dim
        n_kv = cfg.num_key_value_heads * cfg.head_dim
        n_rel = cfg.num_attention_heads * cfg.d_rel
        n_h = cfg.num_attention_heads
        has_dyn = isinstance(attn.k_sconv, Inkling2ExactDynamicShortConv)
        k_dyn_w: torch.Tensor | None = None
        v_dyn_w: torch.Tensor | None = None

        if k_in is None:
            k_in = q_in
            v_in = q_in
            if lc["fused_all_fp8"] is not None:
                fw, fs = lc["fused_all_fp8"]
                fused_out = inkling_fp8_gemv_fused(q_in, fw, fs)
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
            elif lc["fused_q_fp8"] is not None and lc["k_proj_fp8"] is not None and lc["v_proj_fp8"] is not None:
                wq_f, sq_f = lc["fused_q_fp8"]
                wk_f, sk_f = lc["k_proj_fp8"]
                wv_f, sv_f = lc["v_proj_fp8"]
                fq, fk, fv = inkling_fp8_gemv_qkv3(q_in, wq_f, sq_f, k_in, wk_f, sk_f, v_in, wv_f, sv_f)
                q_raw = fq[:, :n_q]
                rel_raw = fq[:, n_q : n_q + n_rel]
                gate_raw = fq[:, n_q + n_rel : n_q + n_rel + n_q]
                sinks = fq[:, n_q + n_rel + n_q : n_q + n_rel + n_q + n_h]
                k_raw = fk[:, :n_kv] if int(fk.shape[-1]) > n_kv else fk
                v_raw = fv[:, :n_kv] if int(fv.shape[-1]) > n_kv else fv
            elif lc["fused_all_w"] is not None:
                fused_out = inkling_bf16_gemv_fused(q_in, lc["fused_all_w"])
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
            elif lc["fused_q_w"] is not None:
                wk = lc["k_proj_w_fused"] if lc["k_proj_w_fused"] is not None else lc["k_proj_w"]
                wv = lc["v_proj_w_fused"] if lc["v_proj_w_fused"] is not None else lc["v_proj_w"]
                fq, fk, fv = inkling_bf16_gemv_qkv3(q_in, lc["fused_q_w"], k_in, wk, v_in, wv)
                q_raw = fq[:, :n_q]
                rel_raw = fq[:, n_q : n_q + n_rel]
                gate_raw = fq[:, n_q + n_rel : n_q + n_rel + n_q]
                sinks = fq[:, n_q + n_rel + n_q : n_q + n_rel + n_q + n_h]
                if lc["k_proj_w_fused"] is not None:
                    k_raw = fk[:, :n_kv]
                    k_dyn_w = fk[:, n_kv:]
                else:
                    k_raw = fk
                if lc["v_proj_w_fused"] is not None:
                    v_raw = fv[:, :n_kv]
                    v_dyn_w = fv[:, n_kv:]
                else:
                    v_raw = fv
            else:
                q_raw = attn.q_proj(q_in)
                k_raw = attn.k_proj(q_in)
                v_raw = attn.v_proj(q_in)
                rel_raw = attn.rel_proj_linear(q_in)
                gate_raw = attn.gate_proj(q_in)
                sinks = attn.sink_proj(q_in)
        else:
            assert v_in is not None
            if lc["fused_q_fp8"] is not None and lc["k_proj_fp8"] is not None and lc["v_proj_fp8"] is not None:
                wq_f, sq_f = lc["fused_q_fp8"]
                wk_f, sk_f = lc["k_proj_fp8"]
                wv_f, sv_f = lc["v_proj_fp8"]
                fq, fk, fv = inkling_fp8_gemv_qkv3(q_in, wq_f, sq_f, k_in, wk_f, sk_f, v_in, wv_f, sv_f)
                q_raw = fq[:, :n_q]
                rel_raw = fq[:, n_q : n_q + n_rel]
                gate_raw = fq[:, n_q + n_rel : n_q + n_rel + n_q]
                sinks = fq[:, n_q + n_rel + n_q : n_q + n_rel + n_q + n_h]
                k_raw = fk[:, :n_kv] if int(fk.shape[-1]) > n_kv else fk
                v_raw = fv[:, :n_kv] if int(fv.shape[-1]) > n_kv else fv
            elif lc["fused_q_w"] is not None:
                wk = lc["k_proj_w_fused"] if lc["k_proj_w_fused"] is not None else lc["k_proj_w"]
                wv = lc["v_proj_w_fused"] if lc["v_proj_w_fused"] is not None else lc["v_proj_w"]
                fq, fk, fv = inkling_bf16_gemv_qkv3(q_in, lc["fused_q_w"], k_in, wk, v_in, wv)
                q_raw = fq[:, :n_q]
                rel_raw = fq[:, n_q : n_q + n_rel]
                gate_raw = fq[:, n_q + n_rel : n_q + n_rel + n_q]
                sinks = fq[:, n_q + n_rel + n_q : n_q + n_rel + n_q + n_h]
                if lc["k_proj_w_fused"] is not None:
                    k_raw = fk[:, :n_kv]
                    k_dyn_w = fk[:, n_kv:]
                else:
                    k_raw = fk
                if lc["v_proj_w_fused"] is not None:
                    v_raw = fv[:, :n_kv]
                    v_dyn_w = fv[:, n_kv:]
                else:
                    v_raw = fv
            else:
                q_raw = attn.q_proj(q_in)
                rel_raw = attn.rel_proj_linear(q_in)
                gate_raw = attn.gate_proj(q_in)
                sinks = attn.sink_proj(q_in)
                k_raw = attn.k_proj(k_in)
                v_raw = attn.v_proj(v_in)

        if has_dyn and k_dyn_w is None:
            k_dyn_w = (
                inkling_bf16_gemv_fused(k_in, lc["k_dyn_proj_w"])
                if lc["k_dyn_proj_w"] is not None
                else attn.k_sconv.weight_proj(k_in)
            )
            v_dyn_w = (
                inkling_bf16_gemv_fused(v_in, lc["v_dyn_proj_w"])
                if lc["v_dyn_proj_w"] is not None
                else attn.v_sconv.weight_proj(v_in)
            )

        if ls is not None:
            svh_q = ls.get_svh_table("q_proj")
            if svh_q is not None:
                q_raw = apply_loopquant_svh_clip(
                    q_raw, svh_q, loop_pass, ls.get_act_clip_table("q_proj")
                )
            svh_k = ls.get_svh_table("k_proj")
            if svh_k is not None:
                k_raw = apply_loopquant_svh_clip(
                    k_raw, svh_k, loop_pass, ls.get_act_clip_table("k_proj")
                )
            svh_v = ls.get_svh_table("v_proj")
            if svh_v is not None:
                v_raw = apply_loopquant_svh_clip(
                    v_raw, svh_v, loop_pass, ls.get_act_clip_table("v_proj")
                )
            svh_rel = ls.get_svh_table("rel_proj")
            if svh_rel is not None:
                rel_raw = apply_loopquant_svh_clip(
                    rel_raw, svh_rel, loop_pass, ls.get_act_clip_table("rel_proj")
                )
            svh_gate = ls.get_svh_table("gate_proj")
            if svh_gate is not None:
                gate_raw = apply_loopquant_svh_clip(
                    gate_raw, svh_gate, loop_pass, ls.get_act_clip_table("gate_proj")
                )
            svh_sink = ls.get_svh_table("sink_proj")
            if svh_sink is not None:
                sinks = apply_loopquant_svh_clip(
                    sinks, svh_sink, loop_pass, ls.get_act_clip_table("sink_proj")
                )

        eff_q_clip_scale = (
            ls.resolve_q_clip_scale(attn.q_clip_scale, loop_pass)
            if ls is not None
            else attn.q_clip_scale
        )
        eff_rel_clip_scale = (
            ls.resolve_rel_clip_scale(attn.rel_clip_scale, loop_pass)
            if ls is not None
            else attn.rel_clip_scale
        )

        # Fused Q/Rel ScaledL2Clip + LogScale + K/V ShortConv + Clip/Norm + KV Pack/Write
        use_r4k_r2v_cpu_ref = kv_mode == KV_MODE_R4K_R2V and not (
            q_raw.is_cuda and _use_direct_ext() and has_inkling_engine_ops()
        )
        is_ring = bool(is_sl and self._sliding_uses_ring)
        if kv_mode == KV_MODE_LOOPVQ:
            q_ready, rel_ready = _loopvq_qkv_sconv_clip_write_ref(
                q_raw,
                k_raw,
                v_raw,
                rel_raw,
                eff_q_clip_scale,
                eff_rel_clip_scale,
                lc["k_w_lag"],
                lc["v_w_lag"],
                self._k_convs[visit_idx],
                self._v_convs[visit_idx],
                self._k_caches[visit_idx],
                self._v_caches[visit_idx],
                self._loopvq_k_codebooks[lid],
                self._loopvq_v_codebooks[lid],
                slot_ids,
                pos_ids,
                codebook_bits=self.loop_vq_codebook_bits,
                k_dyn_w=k_dyn_w,
                v_dyn_w=v_dyn_w,
                k_scales=self._k_scales[visit_idx],
                v_scales=self._v_scales[visit_idx],
                is_sliding=is_sl,
                is_ring_cache=is_ring,
                update_cache=update_cache,
                qk_clip_threshold=cfg.qk_l2_clip_threshold,
                rel_clip_threshold=cfg.rel_l2_clip_threshold,
                log_n_floor=cfg.log_scaling_n_floor,
                log_alpha=cfg.log_scaling_alpha,
                rms_norm_eps=cfg.rms_norm_eps,
            )
        elif use_r4k_r2v_cpu_ref:
            q_ready, rel_ready = _r4k_r2v_qkv_sconv_clip_write_ref(
                q_raw,
                k_raw,
                v_raw,
                rel_raw,
                eff_q_clip_scale,
                eff_rel_clip_scale,
                lc["k_w_lag"],
                lc["v_w_lag"],
                self._k_convs[visit_idx],
                self._v_convs[visit_idx],
                self._k_caches[visit_idx],
                self._v_caches[visit_idx],
                slot_ids,
                pos_ids,
                k_dyn_w=k_dyn_w,
                v_dyn_w=v_dyn_w,
                k_scales=self._k_scales[visit_idx],
                v_scales=self._v_scales[visit_idx],
                is_sliding=is_sl,
                is_ring_cache=is_ring,
                update_cache=update_cache,
                use_r4_fwht=use_fwht,
                qk_clip_threshold=cfg.qk_l2_clip_threshold,
                rel_clip_threshold=cfg.rel_l2_clip_threshold,
                log_n_floor=cfg.log_scaling_n_floor,
                log_alpha=cfg.log_scaling_alpha,
                rms_norm_eps=cfg.rms_norm_eps,
            )
        else:
            q_ready, rel_ready = inkling_qkv_sconv_clip_write(
                q_raw,
                k_raw,
                v_raw,
                rel_raw,
                eff_q_clip_scale,
                eff_rel_clip_scale,
                lc["k_w_lag"],
                lc["v_w_lag"],
                self._k_convs[visit_idx],
                self._v_convs[visit_idx],
                self._k_caches[visit_idx],
                self._v_caches[visit_idx],
                slot_ids,
                pos_ids,
                k_dyn_w=k_dyn_w,
                v_dyn_w=v_dyn_w,
                k_scales=self._k_scales[visit_idx],
                v_scales=self._v_scales[visit_idx],
                kv_mode=kv_mode,
                is_sliding=is_sl,
                is_ring_cache=is_ring,
                update_cache=update_cache,
                use_r4_fwht=use_fwht,
                qk_clip_threshold=cfg.qk_l2_clip_threshold,
                rel_clip_threshold=cfg.rel_l2_clip_threshold,
                log_n_floor=cfg.log_scaling_n_floor,
                log_alpha=cfg.log_scaling_alpha,
                rms_norm_eps=cfg.rms_norm_eps,
                slots_grouped=slots_grouped,
                max_tokens_per_slot=max_tokens_per_slot,
            )

        # Fused Split-K Attention + On-the-fly Rel Bias + Sink + Sigmoid Gate
        n_sp = sliding_num_splits if is_sl else global_num_splits
        if kv_mode == KV_MODE_LOOPVQ:
            gated_attn = _loopvq_splitk_attn_gate_ref(
                q_ready,
                rel_ready,
                lc["rel_table_t"],
                sinks,
                self._k_caches[visit_idx],
                self._v_caches[visit_idx],
                self._loopvq_k_codebooks[lid],
                self._loopvq_v_codebooks[lid],
                slot_ids,
                pos_ids,
                codebook_bits=self.loop_vq_codebook_bits,
                gate_attn=gate_raw,
                k_scales=self._k_scales[visit_idx],
                v_scales=self._v_scales[visit_idx],
                sliding_window=cfg.sliding_window_size if is_sl else 0,
                is_ring_cache=is_ring,
                rel_table_transposed=True,
                out_dtype=self.dtype,
            )
        elif use_r4k_r2v_cpu_ref:
            gated_attn = _r4k_r2v_splitk_attn_gate_ref(
                q_ready,
                rel_ready,
                lc["rel_table_t"],
                sinks,
                self._k_caches[visit_idx],
                self._v_caches[visit_idx],
                slot_ids,
                pos_ids,
                gate_attn=gate_raw,
                k_scales=self._k_scales[visit_idx],
                v_scales=self._v_scales[visit_idx],
                sliding_window=cfg.sliding_window_size if is_sl else 0,
                is_ring_cache=is_ring,
                rel_table_transposed=True,
                use_r4_fwht=use_fwht,
                out_dtype=self.dtype,
            )
        else:
            gated_attn = inkling_splitk_attn_gate(
                q_ready,
                rel_ready,
                lc["rel_table_t"],
                sinks,
                self._k_caches[visit_idx],
                self._v_caches[visit_idx],
                slot_ids,
                pos_ids,
                gate_attn=gate_raw,
                k_scales=self._k_scales[visit_idx],
                v_scales=self._v_scales[visit_idx],
                kv_mode=kv_mode,
                sliding_window=cfg.sliding_window_size if is_sl else 0,
                is_ring_cache=is_ring,
                rel_table_transposed=True,
                use_r4_fwht=use_fwht,
                num_splits=n_sp,
                max_splits=max(256, n_sp),
                out_dtype=self.dtype,
                partial_out=None if n_sp <= 1 else p_out,
                partial_m=None if n_sp <= 1 else p_m,
                partial_l=None if n_sp <= 1 else p_l,
                slots_grouped=slots_grouped,
                max_tokens_per_slot=max_tokens_per_slot,
            )
        o_svh_folded = False
        if lc["o_proj_fp8"] is not None:
            ow_f, os_f = lc["o_proj_fp8"]
            o_lp_scales = lc.get("o_proj_fp8_scales_by_loop")
            if o_lp_scales is not None and loop_pass < len(o_lp_scales):
                os_f = o_lp_scales[loop_pass]
                o_svh_folded = True
            attn_out = inkling_fp8_gemv_fused(gated_attn, ow_f, os_f)
            if int(attn_out.shape[-1]) > cfg.hidden_size:
                attn_out = attn_out[:, : cfg.hidden_size].contiguous()
        elif lc["o_proj_w"] is not None:
            attn_out = inkling_bf16_gemv_fused(gated_attn, lc["o_proj_w"])
        else:
            attn_out = attn.o_proj(gated_attn)
        if ls is not None and not o_svh_folded:
            svh_o = ls.get_svh_table("o_proj")
            if svh_o is not None:
                attn_out = apply_loopquant_svh_clip(
                    attn_out, svh_o, loop_pass, ls.get_act_clip_table("o_proj")
                )
        elif ls is not None and o_svh_folded:
            clip_o = ls.get_act_clip_table("o_proj")
            if clip_o is not None:
                ones_svh = torch.ones(
                    (int(clip_o.shape[0]), int(attn_out.shape[-1])),
                    device=attn_out.device,
                    dtype=torch.float32,
                )
                attn_out = apply_loopquant_svh_clip(attn_out, ones_svh, loop_pass, clip_o)

        # 5. Fused Post-Attn SConv + Block Boundary + MLP BlockAttnRes + MsgGate + RMSNorm
        mlp_in, residual = inkling_post_attn_mlp_pre(
            attn_out,
            hidden,
            block_states,
            lyr.post_attn_sconv.w_lag,
            self._attn_convs[visit_idx],
            slot_ids,
            pos_ids,
            lyr.mlp_res_query,
            lyr.post_attn_norm_w,
            n_blocks=n_blocks,
            is_block_boundary=lyr.is_block_boundary,
            update_cache=update_cache,
            mlp_msg=mlp_msg,
            mlp_msg_down_w=lc["mlp_msg_down_w"] if mlp_msg is not None else None,
            mlp_msg_forget_w=lc["mlp_msg_forget_w"] if mlp_msg is not None else None,
            mlp_msg_gain_w=lc["mlp_msg_gain_w"] if mlp_msg is not None else None,
            rms_norm_eps=cfg.rms_norm_eps,
            out_dtype=self.dtype,
            slots_grouped=slots_grouped,
            max_tokens_per_slot=max_tokens_per_slot,
        )
        new_n_blocks = n_blocks + (1 if lyr.is_block_boundary else 0)

        # Native NVFP4 / MXFP8 / CPTC MoE FFN
        mlp_out = lyr.mlp(mlp_in)
        if ls is not None:
            svh_mlp = ls.get_svh_table("mlp_out")
            if svh_mlp is not None:
                mlp_out = apply_loopquant_svh_clip(
                    mlp_out, svh_mlp, loop_pass, ls.get_act_clip_table("mlp_out")
                )

        # 6. Fused Post-MLP SConv + Residual
        new_h = inkling_post_mlp_res(
            mlp_out,
            residual,
            lyr.post_mlp_sconv.w_lag,
            self._mlp_convs[visit_idx],
            slot_ids,
            pos_ids,
            update_cache=update_cache,
            out_dtype=self.dtype,
            slots_grouped=slots_grouped,
            max_tokens_per_slot=max_tokens_per_slot,
        )
        return new_h, new_n_blocks

    def _forward_tokens_body(
        self,
        token_ids: torch.Tensor,
        slot_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        capture_hidden: bool = False,
        raw_logits: bool = False,
        global_num_splits: int = 1,
        sliding_num_splits: int = 1,
        update_cache: bool = True,
        taps_out_buf: torch.Tensor | None = None,
        slots_grouped: bool = True,
        max_tokens_per_slot: int = 0,
        embed_raw_in: torch.Tensor | None = None,
        skip_lm_head: bool = False,
        lm_head_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Graph-safe zero-host-sync 48-visit forward for M tokens across arbitrary slots."""
        from .cuda_ext._ops_inkling import (
            inkling_bf16_gemv_fused,
            inkling_fp8_gemv_fused,
            inkling_pre_attn_fused,
        )

        cfg = self.cfg
        m_mod = self.model
        bsz_m = int(token_ids.shape[0])
        if embed_raw_in is not None:
            hidden = _weighted_rms_norm(embed_raw_in, m_mod.embed_norm_w, cfg.rms_norm_eps).to(self.dtype)
        elif self._embed_weight_cpu is not None:
            raw_emb = self._lookup_embed_raw_gpu(token_ids)
            hidden = _weighted_rms_norm(raw_emb, m_mod.embed_norm_w, cfg.rms_norm_eps).to(self.dtype)
        else:
            hidden = m_mod.embed(token_ids).to(self.dtype)
        max_blocks = max(8, (cfg.num_hidden_layers // max(1, cfg.n_layers_per_attn_res_block)) + 4)
        block_states = hidden.new_zeros((bsz_m, max_blocks, cfg.hidden_size))
        n_blocks = 0

        p_out, p_m, p_l = self._get_splitk_scratch(bsz_m, max(global_num_splits, sliding_num_splits))

        tap_pos_map: dict[int, int] = (
            {tid: idx for idx, tid in enumerate(self._tap_indices)} if capture_hidden else {}
        )
        if capture_hidden and self._tap_indices:
            if taps_out_buf is None:
                taps_out_buf = torch.empty(
                    (bsz_m, len(self._tap_indices), cfg.hidden_size),
                    device=hidden.device,
                    dtype=self.dtype,
                )

        visit_idx = 0
        for lid in range(0, cfg.loop_start):
            hidden, n_blocks = self._run_visit_fused(
                visit_idx,
                lid,
                hidden,
                block_states,
                n_blocks,
                slot_ids,
                pos_ids,
                global_num_splits=global_num_splits,
                sliding_num_splits=sliding_num_splits,
                p_out=p_out,
                p_m=p_m,
                p_l=p_l,
                update_cache=update_cache,
                slots_grouped=slots_grouped,
                max_tokens_per_slot=max_tokens_per_slot,
            )
            if visit_idx in tap_pos_map and taps_out_buf is not None:
                taps_out_buf[:, tap_pos_map[visit_idx], :].copy_(hidden)
            visit_idx += 1

        pre_loop_hidden = hidden
        pre_loop_n_blocks = n_blocks
        pre_loop_blocks = block_states[:, :pre_loop_n_blocks, :].clone()

        early_hidden: torch.Tensor | None = None
        early_blocks: torch.Tensor | None = None
        early_n_blocks: int = 0
        want_loopcd = self.loopcd_mode != "none"

        for lid in range(cfg.loop_start, cfg.loop_end):
            hidden, n_blocks = self._run_visit_fused(
                visit_idx,
                lid,
                hidden,
                block_states,
                n_blocks,
                slot_ids,
                pos_ids,
                global_num_splits=global_num_splits,
                sliding_num_splits=sliding_num_splits,
                p_out=p_out,
                p_m=p_m,
                p_l=p_l,
                update_cache=update_cache,
                slots_grouped=slots_grouped,
                max_tokens_per_slot=max_tokens_per_slot,
                loop_pass=0,
            )
            if visit_idx in tap_pos_map and taps_out_buf is not None:
                taps_out_buf[:, tap_pos_map[visit_idx], :].copy_(hidden)
            visit_idx += 1

        if want_loopcd and self.loopcd_early_pass == 0:
            early_hidden = hidden.clone()
            early_blocks = block_states[:, :n_blocks, :].clone()
            early_n_blocks = n_blocks

        for loop_iter in range(1, cfg.loop_num_passes):
            prev_blocks = block_states[:, pre_loop_n_blocks + 1 : n_blocks, :].clone()
            prev_hidden = hidden
            hidden = pre_loop_hidden if loop_iter == cfg.loop_num_passes - 1 else pre_loop_hidden.clone()
            block_states[:, :pre_loop_n_blocks, :].copy_(pre_loop_blocks)
            n_blocks = pre_loop_n_blocks
            for loop_layer_idx, lid in enumerate(range(cfg.loop_start, cfg.loop_end)):
                hidden, n_blocks = self._run_visit_fused(
                    visit_idx,
                    lid,
                    hidden,
                    block_states,
                    n_blocks,
                    slot_ids,
                    pos_ids,
                    prev_blocks=prev_blocks,
                    prev_hidden=prev_hidden,
                    msg_query=m_mod.message_queries[loop_layer_idx],
                    global_num_splits=global_num_splits,
                    sliding_num_splits=sliding_num_splits,
                    p_out=p_out,
                    p_m=p_m,
                    p_l=p_l,
                    update_cache=update_cache,
                    slots_grouped=slots_grouped,
                    max_tokens_per_slot=max_tokens_per_slot,
                    loop_pass=loop_iter,
                )
                if visit_idx in tap_pos_map and taps_out_buf is not None:
                    taps_out_buf[:, tap_pos_map[visit_idx], :].copy_(hidden)
                visit_idx += 1
            if want_loopcd and loop_iter == self.loopcd_early_pass:
                early_hidden = hidden.clone()
                early_blocks = block_states[:, :n_blocks, :].clone()
                early_n_blocks = n_blocks

        for lid in range(cfg.loop_end, cfg.num_hidden_layers):
            hidden, n_blocks = self._run_visit_fused(
                visit_idx,
                lid,
                hidden,
                block_states,
                n_blocks,
                slot_ids,
                pos_ids,
                global_num_splits=global_num_splits,
                sliding_num_splits=sliding_num_splits,
                p_out=p_out,
                p_m=p_m,
                p_l=p_l,
                update_cache=update_cache,
                slots_grouped=slots_grouped,
                max_tokens_per_slot=max_tokens_per_slot,
            )
            if visit_idx in tap_pos_map and visit_idx != (cfg.total_visits - 1) and taps_out_buf is not None:
                taps_out_buf[:, tap_pos_map[visit_idx], :].copy_(hidden)
            visit_idx += 1

        h_norm, _, _, _ = inkling_pre_attn_fused(
            hidden,
            block_states,
            n_blocks=n_blocks,
            attn_res_query=m_mod.final_res_query,
            q_norm_w=m_mod.final_norm_w,
            is_sliding=True,
            rms_norm_eps=cfg.rms_norm_eps,
            out_dtype=self.dtype,
        )
        h_norm = self._norm(h_norm)

        h_early_norm: torch.Tensor | None = None
        if want_loopcd and early_hidden is not None and early_blocks is not None:
            h_early_norm, _, _, _ = inkling_pre_attn_fused(
                early_hidden,
                early_blocks,
                n_blocks=early_n_blocks,
                attn_res_query=m_mod.final_res_query,
                q_norm_w=m_mod.final_norm_w,
                is_sliding=True,
                rms_norm_eps=cfg.rms_norm_eps,
                out_dtype=self.dtype,
            )
            h_early_norm = self._norm(h_early_norm)
            if self.loopcd_mode == "hidden":
                h_norm = apply_loopcd_hidden(h_norm, h_early_norm, alpha=self.loopcd_alpha)

        last_visit_idx = cfg.total_visits - 1
        if last_visit_idx in tap_pos_map and taps_out_buf is not None:
            taps_out_buf[:, tap_pos_map[last_visit_idx], :].copy_(h_norm)

        def _project_fused_lm(h_in: torch.Tensor) -> torch.Tensor:
            if self._lm_head_fp8_w_pad is not None and self._lm_head_fp8_scale_pad is not None:
                logits_raw = inkling_fp8_gemv_fused(h_in, self._lm_head_fp8_w_pad, self._lm_head_fp8_scale_pad)
                eff_vocab = min(self._lm_head_vocab_n, int(cfg.unpadded_vocab_size))
                if int(logits_raw.shape[-1]) > eff_vocab:
                    logits_raw = logits_raw[..., :eff_vocab]
                if raw_logits:
                    return logits_raw.contiguous()
                return _softcap(logits_raw.float(), cfg.final_logit_softcapping)
            if self._lm_head_bf16_w is not None:
                logits_raw = inkling_bf16_gemv_fused(h_in, self._lm_head_bf16_w)
                if int(logits_raw.shape[-1]) > cfg.unpadded_vocab_size:
                    logits_raw = logits_raw[..., : cfg.unpadded_vocab_size]
                if raw_logits:
                    return logits_raw.contiguous()
                return _softcap(logits_raw.float(), cfg.final_logit_softcapping)
            return m_mod.project_logits(h_in)

        if skip_lm_head:
            logits = torch.empty((0, int(cfg.unpadded_vocab_size)), device=self.device, dtype=torch.float32)
        else:
            h_lm = h_norm.index_select(0, lm_head_rows) if lm_head_rows is not None else h_norm
            logits = _project_fused_lm(h_lm)
            if want_loopcd and self.loopcd_mode == "logits" and h_early_norm is not None:
                h_early_lm = (
                    h_early_norm.index_select(0, lm_head_rows) if lm_head_rows is not None else h_early_norm
                )
                logits_early = _project_fused_lm(h_early_lm)
                logits = apply_loopcd_logits(
                    logits,
                    logits_early,
                    alpha=self.loopcd_alpha,
                    plausibility_beta=self.loopcd_plausibility_beta,
                )

        return logits, (h_norm if capture_hidden else None), taps_out_buf

    def capture_graph(
        self,
        m: int,
        *,
        capture_hidden: bool = False,
        raw_logits: bool = False,
        kv_len_hint: int = -1,
        slots_grouped: bool = True,
        max_tokens_per_slot: int = 0,
    ) -> dict[str, Any] | None:
        """Capture a static CUDA Graph for M tokens (single-stream M=1, verify M=2..8, or batch M=8..320)."""
        if not self.use_cuda_graph:
            return None
        m_i = int(m)
        n_splits = self._choose_global_splits(m_i, kv_len_hint=kv_len_hint)
        s_splits = self._choose_sliding_splits(m_i, kv_len_hint=kv_len_hint)
        eff_per_slot = int(max_tokens_per_slot) if int(max_tokens_per_slot) > 0 else m_i
        inline_conv = eff_per_slot <= (self.conv_cap - self.cfg.conv_kernel_size)
        key = (m_i, bool(capture_hidden), bool(raw_logits), n_splits, s_splits, bool(slots_grouped), inline_conv)
        if key in self._graphs:
            return self._graphs[key]

        # Snapshot slot-0 pos-0 conv and KV entries around capture so capture never clobbers BOS/pos-0 state.
        saved_k_convs = [b[0, 0, :].clone() for b in self._k_convs]
        saved_v_convs = [b[0, 0, :].clone() for b in self._v_convs]
        saved_a_convs = [b[0, 0, :].clone() for b in self._attn_convs]
        saved_m_convs = [b[0, 0, :].clone() for b in self._mlp_convs]
        saved_k_pos0 = [b[0, :, 0, :].clone() for b in self._k_caches]
        saved_v_pos0 = [b[0, :, 0, :].clone() for b in self._v_caches]
        saved_k_sc0 = [sc[0, :, 0].clone() if sc is not None else None for sc in self._k_scales]
        saved_v_sc0 = [sc[0, :, 0].clone() if sc is not None else None for sc in self._v_scales]

        tok_in = torch.zeros((m_i,), device=self.device, dtype=torch.long)
        slot_in = torch.zeros((m_i,), device=self.device, dtype=torch.int32)
        pos_in = torch.zeros((m_i,), device=self.device, dtype=torch.int32)
        embed_in = (
            torch.zeros((m_i, self.cfg.hidden_size), device=self.device, dtype=self._embed_weight_cpu.dtype)
            if self._embed_weight_cpu is not None
            else None
        )
        taps_buf = (
            torch.empty((m_i, len(self._tap_indices), self.cfg.hidden_size), device=self.device, dtype=self.dtype)
            if (capture_hidden and self._tap_indices)
            else None
        )

        # Warmup and capture on a single persistent side stream to avoid stream-keyed workspace leaks.
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        s = self._capture_stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            with torch.inference_mode():
                for _ in range(2):
                    self._forward_tokens_body(
                        tok_in,
                        slot_in,
                        pos_in,
                        capture_hidden=capture_hidden,
                        raw_logits=raw_logits,
                        global_num_splits=n_splits,
                        sliding_num_splits=s_splits,
                        update_cache=True,
                        taps_out_buf=taps_buf,
                        slots_grouped=slots_grouped,
                        max_tokens_per_slot=max_tokens_per_slot,
                        embed_raw_in=embed_in,
                    )
        torch.cuda.current_stream(self.device).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            with torch.inference_mode():
                logits_out, h_out, _ = self._forward_tokens_body(
                    tok_in,
                    slot_in,
                    pos_in,
                    capture_hidden=capture_hidden,
                    raw_logits=raw_logits,
                    global_num_splits=n_splits,
                    sliding_num_splits=s_splits,
                    update_cache=True,
                    taps_out_buf=taps_buf,
                    slots_grouped=slots_grouped,
                    max_tokens_per_slot=max_tokens_per_slot,
                    embed_raw_in=embed_in,
                )
        torch.cuda.synchronize(self.device)

        for dst, src in zip(self._k_convs, saved_k_convs):
            dst[0, 0, :].copy_(src)
        for dst, src in zip(self._v_convs, saved_v_convs):
            dst[0, 0, :].copy_(src)
        for dst, src in zip(self._attn_convs, saved_a_convs):
            dst[0, 0, :].copy_(src)
        for dst, src in zip(self._mlp_convs, saved_m_convs):
            dst[0, 0, :].copy_(src)
        for dst, src in zip(self._k_caches, saved_k_pos0):
            dst[0, :, 0, :].copy_(src)
        for dst, src in zip(self._v_caches, saved_v_pos0):
            dst[0, :, 0, :].copy_(src)
        for dst, src in zip(self._k_scales, saved_k_sc0):
            if dst is not None and src is not None:
                dst[0, :, 0].copy_(src)
        for dst, src in zip(self._v_scales, saved_v_sc0):
            if dst is not None and src is not None:
                dst[0, :, 0].copy_(src)

        entry = {
            "graph": g,
            "tok_in": tok_in,
            "embed_in": embed_in,
            "slot_in": slot_in,
            "pos_in": pos_in,
            "logits_out": logits_out,
            "h_out": h_out,
            "taps_out": taps_buf,
            "num_splits": n_splits,
            "sliding_num_splits": s_splits,
        }
        self._graphs[key] = entry
        return entry

    def capture_cuda_graphs(
        self,
        widths: Sequence[int] = (1,),
        *,
        capture_hidden: bool = False,
        raw_logits: bool = False,
        kv_len_hint: int = -1,
        slots_grouped: bool = True,
        max_tokens_per_slot: int = 0,
    ) -> list[int]:
        if not self.use_cuda_graph:
            return []
        out: list[int] = []
        for w in widths:
            if self.capture_graph(
                int(w),
                capture_hidden=capture_hidden,
                raw_logits=raw_logits,
                kv_len_hint=kv_len_hint,
                slots_grouped=slots_grouped,
                max_tokens_per_slot=max_tokens_per_slot,
            ) is not None:
                out.append(int(w))
        return out

    @torch.inference_mode()
    def forward_tokens_gpu(
        self,
        token_ids: torch.Tensor,
        slot_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        capture_hidden: bool = False,
        raw_logits: bool = False,
        kv_len_hint: int = -1,
        update_cache: bool = True,
        slots_grouped: bool = True,
        max_tokens_per_slot: int = 0,
        skip_lm_head: bool = False,
        lm_head_rows: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Zero-host-sync GPU forward for M tokens across arbitrary slots; uses CUDA Graph when captured."""
        m_i = int(token_ids.shape[0])
        n_splits = self._choose_global_splits(m_i, kv_len_hint=kv_len_hint)
        s_splits = self._choose_sliding_splits(m_i, kv_len_hint=kv_len_hint)
        eff_per_slot = int(max_tokens_per_slot) if int(max_tokens_per_slot) > 0 else m_i
        inline_conv = eff_per_slot <= (self.conv_cap - self.cfg.conv_kernel_size)
        key = (m_i, bool(capture_hidden), bool(raw_logits), n_splits, s_splits, bool(slots_grouped), inline_conv)
        entry = None if (skip_lm_head or lm_head_rows is not None) else self._graphs.get(key)
        if entry is not None and update_cache:
            if entry.get("embed_in") is not None:
                self._copy_embed_raw_into(token_ids, entry["embed_in"])
            else:
                entry["tok_in"].copy_(token_ids)
            entry["slot_in"].copy_(slot_ids)
            entry["pos_in"].copy_(pos_ids)
            entry["graph"].replay()
            if capture_hidden:
                self._last_hidden_tap = entry["h_out"]
                self._last_stacked_taps = entry["taps_out"]
            return entry["logits_out"], entry["taps_out"]

        logits, h_out, taps_buf = self._forward_tokens_body(
            token_ids,
            slot_ids,
            pos_ids,
            capture_hidden=capture_hidden,
            raw_logits=raw_logits,
            global_num_splits=n_splits,
            sliding_num_splits=s_splits,
            update_cache=update_cache,
            slots_grouped=slots_grouped,
            max_tokens_per_slot=max_tokens_per_slot,
            skip_lm_head=skip_lm_head,
            lm_head_rows=lm_head_rows,
        )
        if capture_hidden:
            self._last_hidden_tap = h_out
            self._last_stacked_taps = taps_buf
        return logits, taps_buf

    def _populate_layer_taps_dict(self, taps_buf: torch.Tensor | None, seq_len: int) -> None:
        if taps_buf is None or not self._tap_indices:
            self._last_layer_taps = None
            return
        self._last_layer_taps = {
            tid: taps_buf[:, idx, :].unsqueeze(0).contiguous()
            for idx, tid in enumerate(self._tap_indices)
        }
        if self._last_hidden_tap is not None and self._last_hidden_tap.ndim == 2:
            self._last_hidden_tap = self._last_hidden_tap.unsqueeze(0)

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
        tok_dev = torch.device("cpu") if self._embed_weight_cpu is not None else self.device
        ids = input_ids.to(device=tok_dev, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        seq_len = int(ids.shape[1])
        all_logits: list[torch.Tensor] = []
        last_logits: torch.Tensor | None = None
        all_h: list[torch.Tensor] = []
        all_taps: dict[int, list[torch.Tensor]] = {t: [] for t in self._tap_indices}

        # Cap chunk_size to sliding_ring_pad so in-batch sliding ring writes never clobber unread slots.
        ring_pad = (
            (self.sliding_ring_cap - self.cfg.sliding_window_size)
            if self._sliding_uses_ring
            else int(chunk_size)
        )
        safe_chunk = max(1, min(int(chunk_size), ring_pad))
        for s0 in range(0, seq_len, safe_chunk):
            s1 = min(s0 + safe_chunk, seq_len)
            m_c = s1 - s0
            tok_1d = ids[0, s0:s1].contiguous()
            slot_1d = torch.zeros((m_c,), device=self.device, dtype=torch.int32)
            pos_1d = torch.arange(s0, s1, device=self.device, dtype=torch.int32)
            lg, taps_buf = self.forward_tokens_gpu(
                tok_1d,
                slot_1d,
                pos_1d,
                capture_hidden=capture_hidden,
                raw_logits=False,
                kv_len_hint=s1,
                update_cache=True,
                slots_grouped=True,
                max_tokens_per_slot=m_c,
            )
            lg3 = lg.unsqueeze(0)
            if return_all_logits:
                all_logits.append(lg3)
            last_logits = lg3[:, -1, :]
            if capture_hidden:
                if self._last_hidden_tap is not None:
                    h_c = self._last_hidden_tap
                    all_h.append(h_c.unsqueeze(0) if h_c.ndim == 2 else h_c)
                if taps_buf is not None:
                    for idx, tid in enumerate(self._tap_indices):
                        all_taps[tid].append(taps_buf[:, idx, :].unsqueeze(0).clone())

        self._seq_len = seq_len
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
    def decode_one(self, token_id: int | torch.Tensor, pos: int, *, raw_logits: bool = False) -> torch.Tensor:
        if self._embed_weight_cpu is not None and not isinstance(token_id, torch.Tensor):
            self._tok1_cpu[0] = int(token_id)
            tok_arg = self._tok1_cpu
        else:
            if isinstance(token_id, torch.Tensor):
                self._tok1_t.copy_(token_id.to(device=self.device, dtype=torch.long).reshape(1))
            else:
                self._tok1_t.fill_(int(token_id))
            tok_arg = self._tok1_t
        self._pos1_t.fill_(int(pos))
        lg, _ = self.forward_tokens_gpu(
            tok_arg,
            self._slot0_t,
            self._pos1_t,
            capture_hidden=False,
            raw_logits=raw_logits,
            kv_len_hint=int(pos) + 1,
            update_cache=True,
            slots_grouped=True,
            max_tokens_per_slot=1,
        )
        self._seq_len = int(pos) + 1
        return lg

    @torch.inference_mode()
    def verify_tokens(
        self,
        token_ids: torch.Tensor,
        *,
        start_pos: int,
        capture_hidden: bool = False,
        raw_logits: bool = False,
    ) -> torch.Tensor:
        tok_dev = torch.device("cpu") if self._embed_weight_cpu is not None else self.device
        ids = token_ids.to(device=tok_dev, dtype=torch.long).reshape(-1)
        m_i = int(ids.shape[0])
        slot_1d = torch.zeros((m_i,), device=self.device, dtype=torch.int32)
        pos_1d = torch.arange(int(start_pos), int(start_pos) + m_i, device=self.device, dtype=torch.int32)
        lg, taps_buf = self.forward_tokens_gpu(
            ids,
            slot_1d,
            pos_1d,
            capture_hidden=capture_hidden,
            raw_logits=raw_logits,
            kv_len_hint=int(start_pos) + m_i,
            update_cache=True,
            slots_grouped=True,
            max_tokens_per_slot=m_i,
        )
        self._seq_len = int(start_pos) + m_i
        if capture_hidden:
            self._populate_layer_taps_dict(taps_buf, m_i)
        return lg.unsqueeze(0)


@torch.inference_mode()
def run_inkling_fused_m1_gpu(
    runner: Inkling2FusedRunner,
    first_tok: int,
    start_pos: int,
    n_new_tokens: int,
) -> tuple[list[int], float]:
    """Run zero-host-sync M=1 greedy decode for n_new_tokens using Inkling2FusedRunner CUDA Graph."""
    import time

    dev = runner.device
    n_steps = max(0, int(n_new_tokens) - 1)
    runner.capture_cuda_graphs(
        (1,),
        capture_hidden=False,
        raw_logits=True,
        kv_len_hint=start_pos + n_steps + 2,
        slots_grouped=True,
        max_tokens_per_slot=1,
    )

    tok_buf = torch.empty((int(n_new_tokens),), device=dev, dtype=torch.long)
    tok_buf[0] = int(first_tok)
    cur_tok_t = torch.tensor([int(first_tok)], device=dev, dtype=torch.long)
    slot_t = torch.zeros((1,), device=dev, dtype=torch.int32)
    pos_t = torch.tensor([int(start_pos)], device=dev, dtype=torch.int32)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for step_i in range(n_steps):
        lg, _ = runner.forward_tokens_gpu(
            cur_tok_t,
            slot_t,
            pos_t,
            capture_hidden=False,
            raw_logits=True,
            kv_len_hint=start_pos + n_steps + 2,
            update_cache=True,
            slots_grouped=True,
            max_tokens_per_slot=1,
        )
        nxt = torch.argmax(lg[0], dim=-1)
        tok_buf[step_i + 1] = nxt
        cur_tok_t[0] = nxt
        pos_t.add_(1)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = max(1e-9, time.perf_counter() - t0)
    runner._seq_len = int(start_pos) + n_steps
    return [int(v) for v in tok_buf.cpu().tolist()], elapsed_s


@torch.inference_mode()
def run_inkling_fused_dspark_gpu(
    runner: Inkling2FusedRunner,
    drafter: Any,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    block_len: int = 8,
    seed: int = 0,
    prefill_chunk: int = 64,
) -> dict[str, Any]:
    """Zero-host-sync single-stream (B=1) DSpark decode using Engine 1 + Engine 2 + Engine 4."""
    import time

    from .cuda_ext._ops_spec import (
        gpu_sample_top_p_min_p,
        spec_verify_greedy,
        spec_verify_stochastic,
    )

    dev = runner.device
    w_len = max(2, int(block_len))
    k_draft = w_len - 1
    p_len = len(prompt_ids)
    total_cap = p_len + int(max_new_tokens) + w_len + 8
    raw_lg = float(temperature) <= 0.0

    # Resolve 1-based tap indices from drafter config (e.g. (5, 23, 41, 48) -> (4, 22, 40, 47)).
    tap_ids = getattr(getattr(drafter, "config", None), "target_layer_ids", (5, 23, 41, 48))
    runner.set_tap_layers(tap_ids)
    runner.reset()
    if hasattr(drafter, "reset_gpu"):
        drafter.reset_gpu()
    else:
        drafter.reset()

    if hasattr(drafter, "capture_draft_graph"):
        drafter.capture_draft_graph(
            batch_size=1,
            block_len=w_len,
            max_ctx_len=max(256, total_cap),
            num_draft_tokens=k_draft,
            include_tap_ingest=False,
        )
    runner.capture_graph(
        w_len,
        capture_hidden=True,
        raw_logits=raw_lg,
        kv_len_hint=total_cap,
        slots_grouped=True,
        max_tokens_per_slot=w_len,
    )

    p_tensor = torch.tensor([list(prompt_ids)], device=dev, dtype=torch.long)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_pre0 = time.perf_counter()
    first_lg = runner.prefill(p_tensor, chunk_size=prefill_chunk, capture_hidden=True)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    ttft_ms = (time.perf_counter() - t_pre0) * 1000.0

    # Feed prefill visit taps [1, p_len, 4, H] into drafter context KV.
    taps_dict = runner._last_layer_taps or {}
    taps_seq = [taps_dict[tid] for tid in runner._tap_indices if tid in taps_dict]
    if taps_seq:
        taps_4d = torch.stack(taps_seq, dim=2)  # [1, p_len, 4, H]
        if hasattr(drafter, "append_context_gpu"):
            drafter.append_context_gpu(taps_4d, expected_batch=1)
        else:
            drafter.append_context(taps_4d)

    step_counter = torch.zeros((1,), device=dev, dtype=torch.int64)
    if raw_lg:
        anchor_t = torch.argmax(first_lg[0], dim=-1).reshape(1).to(dtype=torch.int64)
    else:
        anchor_t = gpu_sample_top_p_min_p(
            first_lg, temperature=float(temperature), top_p=1.0, min_p=0.0, seed=int(seed), step_counter=step_counter
        ).reshape(1).to(dtype=torch.int64)

    seq_lens = torch.tensor([p_len], device=dev, dtype=torch.int32)
    slot_w = torch.zeros((w_len,), device=dev, dtype=torch.int32)
    off_w = torch.arange(w_len, device=dev, dtype=torch.int32)
    out_tokens = torch.empty((1, w_len), device=dev, dtype=torch.int64)
    out_n_acc = torch.empty((1,), device=dev, dtype=torch.int32)
    out_next = torch.empty((1,), device=dev, dtype=torch.int64)
    n_taps = len(runner._tap_indices)
    h_dim = int(runner.cfg.hidden_size)

    # Record emitted tokens in a GPU ring so we only copy once at the end.
    max_steps = int(max_new_tokens) + 2
    emitted_steps_toks = torch.empty((max_steps, w_len), device=dev, dtype=torch.int64)
    emitted_steps_n = torch.empty((max_steps,), device=dev, dtype=torch.int32)
    first_tok_val = int(anchor_t[0].item())

    verify_steps = 0
    total_drafted = 0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_dec0 = time.perf_counter()

    # Check completion infrequently to keep GPU pipeline saturated with minimal host syncs.
    target_seq_end = p_len + int(max_new_tokens) - 1
    max_pos_cap = max(0, min(total_cap, runner.max_seq_len) - w_len - 1)
    while verify_steps < max_steps:
        old_pos = seq_lens.clamp(max=max_pos_cap)
        draft_ids, draft_logits = drafter.draft_block_gpu(
            anchor_t,
            pos_t=old_pos,
            num_draft_tokens=k_draft,
            block_len=w_len,
            temperature=float(temperature),
        )
        v_toks = torch.cat([anchor_t.unsqueeze(1), draft_ids], dim=1)  # [1, W]
        v_pos = old_pos.unsqueeze(1) + off_w.unsqueeze(0)  # [1, W]

        v_lg, v_taps = runner.forward_tokens_gpu(
            v_toks.reshape(-1),
            slot_w,
            v_pos.reshape(-1),
            capture_hidden=True,
            raw_logits=raw_lg,
            kv_len_hint=total_cap,
            update_cache=True,
            slots_grouped=True,
            max_tokens_per_slot=w_len,
        )
        v_lg_3d = v_lg.view(1, w_len, -1)
        v_eff = int(v_lg_3d.shape[-1])
        if raw_lg:
            spec_verify_greedy(v_lg_3d, draft_ids, seq_lens, out_tokens, out_n_acc, out_next)
        else:
            d_lg = draft_logits[:, :, :v_eff] if int(draft_logits.shape[-1]) > v_eff else draft_logits
            spec_verify_stochastic(
                v_lg_3d,
                d_lg,
                draft_ids,
                seq_lens,
                temperature=float(temperature),
                seed=int(seed),
                step_counter=step_counter,
                out_tokens=out_tokens,
                out_n_accepted=out_n_acc,
                out_next_token=out_next,
            )

        if v_taps is not None and n_taps > 0:
            drafter.append_context_gpu(v_taps.view(1, w_len, n_taps, h_dim), positions_gpu=v_pos, expected_batch=1)
            drafter.crop_gpu(seq_lens.clamp(max=max_pos_cap))

        emitted_steps_toks[verify_steps].copy_(out_tokens[0])
        emitted_steps_n[verify_steps].copy_(out_n_acc[0])
        anchor_t.copy_(out_next)
        verify_steps += 1
        total_drafted += k_draft

        # Check completion on a lightweight cadence (after expected min steps, then every 2 steps).
        if verify_steps >= max(1, (int(max_new_tokens) - 1) // w_len) and (
            verify_steps % 2 == 0 or verify_steps >= max_steps - 1
        ):
            if int(seq_lens[0].item()) >= target_seq_end:
                break

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dec_s = max(1e-9, time.perf_counter() - t_dec0)

    # Reconstruct exact emitted token list from GPU record (1 D2H copy).
    toks_cpu = emitted_steps_toks[:verify_steps].cpu().tolist()
    n_cpu = emitted_steps_n[:verify_steps].cpu().tolist()
    generated: list[int] = [first_tok_val]
    total_acc = 0
    for s_i in range(verify_steps):
        n_a = int(n_cpu[s_i])
        total_acc += n_a
        for j in range(n_a + 1):
            if len(generated) >= int(max_new_tokens):
                break
            generated.append(int(toks_cpu[s_i][j]))
        if len(generated) >= int(max_new_tokens):
            break

    total_emitted_after_first = max(1, int(seq_lens[0].item()) - p_len)
    runner._seq_len = int(seq_lens[0].item())
    return {
        "token_ids": generated[: int(max_new_tokens)],
        "decode_tok_s": float(total_emitted_after_first) / dec_s,
        "ttft_ms": ttft_ms,
        "itl_ms": (dec_s / float(total_emitted_after_first)) * 1000.0,
        "acceptance_len": float(total_emitted_after_first) / float(max(1, verify_steps)),
        "verify_steps": verify_steps,
        "total_accepted": total_acc,
        "total_drafted": total_drafted,
    }


@torch.inference_mode()
def run_inkling_fused_batch_gpu(
    runner: Inkling2FusedRunner,
    prompts_tok: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    drafter: Any | None = None,
    spec_k: int = 4,
    seed: int = 0,
    prefill_chunk: int = 64,
    track_step_peak: bool = False,
) -> dict[str, Any]:
    """Zero-host-sync batched B=8..64 decode or batched DSpark using Engine 1 + 2 + 3 + 4."""
    import time

    from .cuda_ext._ops_spec import (
        gpu_sample_top_p_min_p,
        spec_verify_greedy,
        spec_verify_stochastic,
    )

    dev = runner.device
    bsz = len(prompts_tok)
    if bsz <= 0 or bsz > runner.max_batch_size:
        raise ValueError(f"batch size {bsz} out of range [1, {runner.max_batch_size}]")

    raw_lg = float(temperature) <= 0.0
    use_dspark = drafter is not None and int(spec_k) >= 1
    w_len = (int(spec_k) + 1) if use_dspark else 1
    k_draft = int(spec_k) if use_dspark else 0
    max_p_len = max(len(p) for p in prompts_tok)
    total_cap = max_p_len + int(max_new_tokens) + w_len + 8

    if use_dspark:
        tap_ids = getattr(getattr(drafter, "config", None), "target_layer_ids", (5, 23, 41, 48))
        runner.set_tap_layers(tap_ids)
    runner.reset()
    if use_dspark:
        if hasattr(drafter, "reset_gpu"):
            drafter.reset_gpu()
        else:
            drafter.reset()

    # Batched prefill across all B slots with streaming chunk tap ingest (avoids [B, max_p_len, 4, H] peak VRAM).
    n_taps = len(runner._tap_indices) if use_dspark else 0
    h_dim = int(runner.cfg.hidden_size)
    first_logits_b = torch.empty((bsz, int(runner.cfg.unpadded_vocab_size)), device=dev, dtype=torch.float32)

    if use_dspark and n_taps > 0 and hasattr(drafter, "capture_draft_graph"):
        drafter.capture_draft_graph(
            batch_size=bsz,
            block_len=w_len,
            max_ctx_len=max(256, total_cap),
            num_draft_tokens=k_draft,
            include_tap_ingest=False,
        )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_pre0 = time.perf_counter()

    # Process prompts in position-aligned chunks; skip lm_head on non-terminal tokens to save ~6 GB and speed up prefill.
    ring_pad = (
        (runner.sliding_ring_cap - runner.cfg.sliding_window_size)
        if getattr(runner, "_sliding_uses_ring", True)
        else int(prefill_chunk)
    )
    max_chunk_by_vram = max(1, 2048 // max(1, bsz))
    safe_chunk = max(1, min(int(prefill_chunk), ring_pad, max_chunk_by_vram))
    p_lens_list = [len(p) for p in prompts_tok]
    for s0 in range(0, max_p_len, safe_chunk):
        s1 = min(s0 + safe_chunk, max_p_len)
        chunk_len = s1 - s0
        toks_flat: list[int] = []
        slots_flat: list[int] = []
        pos_flat: list[int] = []
        last_pos_map: list[tuple[int, int]] = []
        for b_i, p in enumerate(prompts_tok):
            pl = p_lens_list[b_i]
            if s0 >= pl:
                continue
            e_i = min(s1, pl)
            for pos_j in range(s0, e_i):
                toks_flat.append(int(p[pos_j]))
                slots_flat.append(b_i)
                pos_flat.append(pos_j)
            if e_i == pl:
                last_pos_map.append((b_i, len(toks_flat) - 1))
        if not toks_flat:
            continue
        lm_rows_t = (
            torch.tensor([row_idx for _, row_idx in last_pos_map], device=dev, dtype=torch.long)
            if last_pos_map
            else None
        )
        lg_c, taps_c = runner.forward_tokens_gpu(
            torch.tensor(toks_flat, device=dev, dtype=torch.long),
            torch.tensor(slots_flat, device=dev, dtype=torch.int32),
            torch.tensor(pos_flat, device=dev, dtype=torch.int32),
            capture_hidden=use_dspark,
            raw_logits=False,
            kv_len_hint=s1,
            update_cache=True,
            slots_grouped=True,
            max_tokens_per_slot=chunk_len,
            skip_lm_head=(not last_pos_map),
            lm_head_rows=lm_rows_t,
        )
        for out_i, (b_i, _) in enumerate(last_pos_map):
            first_logits_b[b_i].copy_(lg_c[out_i].float())
        if use_dspark and taps_c is not None and n_taps > 0:
            chunk_pos_2d = torch.arange(s0, s1, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, chunk_len)
            if len(toks_flat) == bsz * chunk_len:
                taps_chunk = taps_c.view(bsz, chunk_len, n_taps, h_dim)
            else:
                taps_chunk = torch.zeros((bsz, chunk_len, n_taps, h_dim), device=dev, dtype=runner.dtype)
                slot_idx_t = torch.tensor(slots_flat, device=dev, dtype=torch.long)
                off_idx_t = torch.tensor([p - s0 for p in pos_flat], device=dev, dtype=torch.long)
                taps_chunk[slot_idx_t, off_idx_t] = taps_c
            drafter.append_context_gpu(taps_chunk, positions_gpu=chunk_pos_2d, expected_batch=bsz)

    if use_dspark and n_taps > 0:
        drafter.crop_gpu(torch.tensor(p_lens_list, device=dev, dtype=torch.int32))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    prefill_s = max(1e-9, time.perf_counter() - t_pre0)

    # Capture static CUDA Graph for steady-state batched decode/verify (M = B * W).
    runner.capture_graph(
        bsz * w_len,
        capture_hidden=use_dspark,
        raw_logits=raw_lg,
        kv_len_hint=total_cap,
        slots_grouped=True,
        max_tokens_per_slot=w_len,
    )

    step_counter = torch.zeros((1,), device=dev, dtype=torch.int64)
    if raw_lg:
        anchor_b = torch.argmax(first_logits_b, dim=-1).to(dtype=torch.int64)
    else:
        anchor_b = gpu_sample_top_p_min_p(
            first_logits_b,
            temperature=float(temperature),
            top_p=1.0,
            min_p=0.0,
            seed=int(seed),
            step_counter=step_counter,
        ).to(dtype=torch.int64)

    init_lens = torch.tensor(p_lens_list, device=dev, dtype=torch.int32)
    seq_lens = init_lens.clone()
    slots_b = torch.arange(bsz, device=dev, dtype=torch.int32)

    max_steps = (int(max_new_tokens) + 2) if use_dspark else max(1, int(max_new_tokens) - 1)
    track_peak = bool(track_step_peak)
    ev_starts: list[Any] | None = None
    ev_ends: list[Any] | None = None
    step_emitted_gpu: torch.Tensor | None = None
    cpu_step_tok_s: list[float] | None = None
    if track_peak:
        if dev.type == "cuda":
            ev_starts = [torch.cuda.Event(enable_timing=True) for _ in range(max_steps)]
            ev_ends = [torch.cuda.Event(enable_timing=True) for _ in range(max_steps)]
            if use_dspark:
                step_emitted_gpu = torch.empty((max_steps,), device=dev, dtype=torch.int64)
        else:
            cpu_step_tok_s = []

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_dec0 = time.perf_counter()

    steps = 0
    if not use_dspark:
        n_dec_steps = max_steps
        for _ in range(n_dec_steps):
            if track_peak:
                if ev_starts is not None:
                    ev_starts[steps].record()
                else:
                    t_step0 = time.perf_counter()
            lg, _ = runner.forward_tokens_gpu(
                anchor_b,
                slots_b,
                seq_lens,
                capture_hidden=False,
                raw_logits=raw_lg,
                kv_len_hint=total_cap,
                update_cache=True,
                slots_grouped=True,
                max_tokens_per_slot=1,
            )
            if raw_lg:
                anchor_b = torch.argmax(lg, dim=-1).to(dtype=torch.int64)
            else:
                anchor_b = gpu_sample_top_p_min_p(
                    lg,
                    temperature=float(temperature),
                    top_p=1.0,
                    min_p=0.0,
                    seed=int(seed),
                    step_counter=step_counter,
                ).to(dtype=torch.int64)
            seq_lens.add_(1)
            if track_peak:
                if ev_ends is not None:
                    ev_ends[steps].record()
                elif cpu_step_tok_s is not None:
                    cpu_step_tok_s.append(float(bsz) / max(1e-9, time.perf_counter() - t_step0))
            steps += 1
    else:
        v_slots = slots_b.unsqueeze(1).expand(bsz, w_len).reshape(-1).contiguous()
        off_w = torch.arange(w_len, device=dev, dtype=torch.int32).unsqueeze(0)
        out_tokens = torch.empty((bsz, w_len), device=dev, dtype=torch.int64)
        out_n_acc = torch.empty((bsz,), device=dev, dtype=torch.int32)
        out_next = torch.empty((bsz,), device=dev, dtype=torch.int64)
        target_gen = int(max_new_tokens) - 1
        max_pos_cap = max(0, min(total_cap, runner.max_seq_len) - w_len - 1)
        while steps < max_steps:
            if track_peak:
                if ev_starts is not None:
                    ev_starts[steps].record()
                else:
                    t_step0 = time.perf_counter()
            old_pos = seq_lens.clamp(max=max_pos_cap)
            draft_ids, draft_logits = drafter.draft_block_gpu(
                anchor_b,
                pos_t=old_pos,
                num_draft_tokens=k_draft,
                block_len=w_len,
                temperature=float(temperature),
            )
            v_toks = torch.cat([anchor_b.unsqueeze(1), draft_ids], dim=1)  # [B, W]
            v_pos = old_pos.unsqueeze(1) + off_w  # [B, W]
            v_lg, v_taps = runner.forward_tokens_gpu(
                v_toks.reshape(-1),
                v_slots,
                v_pos.reshape(-1),
                capture_hidden=True,
                raw_logits=raw_lg,
                kv_len_hint=total_cap,
                update_cache=True,
                slots_grouped=True,
                max_tokens_per_slot=w_len,
            )
            v_lg_3d = v_lg.view(bsz, w_len, -1)
            v_eff = int(v_lg_3d.shape[-1])
            if raw_lg:
                spec_verify_greedy(v_lg_3d, draft_ids, seq_lens, out_tokens, out_n_acc, out_next)
            else:
                d_lg = draft_logits[:, :, :v_eff] if int(draft_logits.shape[-1]) > v_eff else draft_logits
                spec_verify_stochastic(
                    v_lg_3d,
                    d_lg,
                    draft_ids,
                    seq_lens,
                    temperature=float(temperature),
                    seed=int(seed),
                    step_counter=step_counter,
                    out_tokens=out_tokens,
                    out_n_accepted=out_n_acc,
                    out_next_token=out_next,
                )
            if v_taps is not None and n_taps > 0:
                drafter.append_context_gpu(
                    v_taps.view(bsz, w_len, n_taps, h_dim), positions_gpu=v_pos, expected_batch=bsz
                )
                drafter.crop_gpu(seq_lens.clamp(max=max_pos_cap))
            anchor_b.copy_(out_next)
            if track_peak:
                if step_emitted_gpu is not None:
                    slot_slice = step_emitted_gpu[steps : steps + 1]
                    torch.sum(out_n_acc, dim=0, keepdim=True, dtype=torch.int64, out=slot_slice)
                    slot_slice.add_(bsz)
                if ev_ends is not None:
                    ev_ends[steps].record()
                elif cpu_step_tok_s is not None:
                    step_emitted_i = int(out_n_acc.sum().item()) + bsz
                    cpu_step_tok_s.append(float(step_emitted_i) / max(1e-9, time.perf_counter() - t_step0))
            steps += 1
            if steps >= max(1, target_gen // w_len) and (steps % 4 == 0 or steps >= max_steps - 1):
                min_emitted = int((seq_lens - init_lens).min().item())
                if min_emitted >= target_gen:
                    break

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dec_s = max(1e-9, time.perf_counter() - t_dec0)

    emitted_per_slot = (seq_lens - init_lens).clamp(min=1).cpu().tolist()
    total_emitted = int(sum(emitted_per_slot))
    wall_tok_s = float(total_emitted) / dec_s
    e2e_wall_tok_s = float(total_emitted) / max(1e-9, prefill_s + dec_s)
    mean_acc_len = float(total_emitted) / float(max(1, steps * bsz))
    res: dict[str, Any] = {
        "batch_size": bsz,
        "total_emitted_tokens": total_emitted,
        "decode_s": dec_s,
        "prefill_s": prefill_s,
        "wall_clock_tok_s": wall_tok_s,
        "e2e_wall_tok_s": e2e_wall_tok_s,
        "summed_stream_tok_s": wall_tok_s,
        "per_stream_tok_s": wall_tok_s / float(bsz),
        "steps": steps,
        "mean_acceptance_len": mean_acc_len,
        "used_dspark": use_dspark,
    }
    if track_peak:
        if ev_starts is not None and ev_ends is not None:
            emitted_steps = (
                [int(v) for v in step_emitted_gpu[:steps].cpu().tolist()]
                if step_emitted_gpu is not None
                else [bsz] * steps
            )
            step_tok_s = [
                float(emitted_steps[i]) / max(1e-9, float(ev_starts[i].elapsed_time(ev_ends[i])) / 1000.0)
                for i in range(steps)
            ]
        else:
            step_tok_s = cpu_step_tok_s or []
        if step_tok_s:
            s_sorted = sorted(step_tok_s)
            n_st = len(s_sorted)
            peak_step = float(s_sorted[-1])
            if n_st == 1:
                p95_step = peak_step
                med_step = peak_step
            else:
                p95_pos = 0.95 * float(n_st - 1)
                lo95 = int(math.floor(p95_pos))
                hi95 = min(n_st - 1, lo95 + 1)
                frac95 = p95_pos - float(lo95)
                p95_step = float(s_sorted[lo95] * (1.0 - frac95) + s_sorted[hi95] * frac95)
                mid = n_st // 2
                med_step = (
                    float(s_sorted[mid])
                    if (n_st % 2 == 1)
                    else float(0.5 * (s_sorted[mid - 1] + s_sorted[mid]))
                )
        else:
            peak_step = 0.0
            p95_step = 0.0
            med_step = 0.0
        res["peak_step_tok_s"] = peak_step
        res["p95_step_tok_s"] = p95_step
        res["median_step_tok_s"] = med_step
    return res


