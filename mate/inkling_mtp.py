"""Pretrained DFlare + Markov Head (DSpark) speculative drafter for Inkling-2-Mini.

Implements the exact architecture stored in ``thinkingmachines/Inkling-2-Mini/mtp.safetensors``:
- DFlare layer-wise adaptive fusion (``fuse_weight`` [4, 4] -> softmax weights across 4 tapped
  target layer visits [5, 23, 41, 48] into 4 streams: 3 draft layers + recurrent Markov head).
- 3-layer dense transformer with bidirectional block attention over incremental context K/V
  (``k_proj_ctx``/``v_proj_ctx`` + ``k_norm_ctx`` + NeoX RoPE) concatenated with draft block
  self-attention K/V (``k_proj``/``v_proj`` + ``k_norm`` + NeoX RoPE), sliding-window masking
  on local layers ``(0, 2)`` (window 1024) and global attention on layer ``1``.
- Recurrent (``rnn_hidden``) Markov head with ``markov_w1``, ``rnn_proj``, and ``hidden_out``
  folded into the target ``lm_head`` in float64, plus final logit softcapping (30.0).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

DEFAULT_TARGET_TAP_INDICES: tuple[int, int, int, int] = (5, 23, 41, 48)
INKLING_MTP_DEFAULT_NUM_LAYERS: int = 3
INKLING_MTP_EXPECTED_KEY_COUNT: int = 54


def expected_inkling_mtp_keys(num_layers: int = INKLING_MTP_DEFAULT_NUM_LAYERS) -> tuple[str, ...]:
    """Return the exact sorted tensor keys expected in an Inkling-2-Mini mtp.safetensors file."""
    keys: list[str] = [
        "fuse_weight",
        "mask_embed",
        "norm.weight",
        "markov_head.dflare_norm.weight",
        "markov_head.markov_w1.weight",
        "markov_head.rnn_proj.weight",
        "markov_head.rnn_proj.bias",
        "markov_head.hidden_out.weight",
        "markov_head.hidden_out.bias",
    ]
    for i in range(int(num_layers)):
        p = f"layers.{i}"
        keys.extend(
            [
                f"{p}.dflare_norm.weight",
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight",
                f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.k_proj_ctx.weight",
                f"{p}.self_attn.v_proj_ctx.weight",
                f"{p}.self_attn.q_norm.weight",
                f"{p}.self_attn.k_norm.weight",
                f"{p}.self_attn.k_norm_ctx.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            ]
        )
    return tuple(sorted(keys))


@dataclass(slots=True)
class InklingMtpConfig:
    """Configuration for the Inkling-2-Mini DFlare + Markov Head speculative drafter."""

    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    target_layer_ids: tuple[int, ...] = DEFAULT_TARGET_TAP_INDICES
    padded_vocab_size: int = 201024
    vocab_size: int = 200058
    final_logit_softcapping: float = 30.0

    def __post_init__(self) -> None:
        self.local_layer_ids = tuple(int(i) for i in self.local_layer_ids)
        self.target_layer_ids = tuple(int(i) for i in self.target_layer_ids)
        if self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers must be positive, got {self.num_hidden_layers}")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or (self.head_dim % 2) != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {self.head_dim}")
        if self.block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {self.block_size}")
        if self.markov_rank <= 0:
            raise ValueError(f"markov_rank must be positive, got {self.markov_rank}")
        if self.vocab_size <= 0 or self.vocab_size > self.padded_vocab_size:
            self.vocab_size = self.padded_vocab_size

    @property
    def num_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def default_num_draft_tokens(self) -> int:
        return self.block_size - 1


def infer_config_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 1000000.0,
    local_layer_ids: Sequence[int] | None = None,
    sliding_window_size: int = 1024,
    block_size: int = 8,
    target_layer_ids: Sequence[int] | None = None,
    vocab_size: int | None = None,
    final_logit_softcapping: float = 30.0,
    max_position_embeddings: int = 1048576,
) -> InklingMtpConfig:
    """Validate an mtp.safetensors state dict and infer exact structural dimensions."""
    if "fuse_weight" not in state_dict:
        raise KeyError("Missing required key 'fuse_weight' in mtp state dict")
    fuse_w = state_dict["fuse_weight"]
    if fuse_w.ndim != 2:
        raise ValueError(f"fuse_weight must be 2D, got shape {tuple(fuse_w.shape)}")
    num_streams, num_taps = int(fuse_w.shape[0]), int(fuse_w.shape[1])
    num_layers = num_streams - 1
    if num_layers <= 0:
        raise ValueError(f"fuse_weight first dim must be >= 2, got {num_streams}")

    required = expected_inkling_mtp_keys(num_layers)
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise KeyError(f"Missing {len(missing)} required mtp keys, starting with: {missing[:5]}")

    hidden_size = int(state_dict["mask_embed"].shape[0])
    head_dim = int(state_dict["layers.0.self_attn.q_norm.weight"].shape[0])
    q_out = int(state_dict["layers.0.self_attn.q_proj.weight"].shape[0])
    kv_out = int(state_dict["layers.0.self_attn.k_proj.weight"].shape[0])
    if q_out % head_dim != 0 or kv_out % head_dim != 0:
        raise ValueError(
            f"Projection dims q_out={q_out}, kv_out={kv_out} not divisible by head_dim={head_dim}"
        )
    num_heads = q_out // head_dim
    num_kv_heads = kv_out // head_dim
    intermediate_size = int(state_dict["layers.0.mlp.gate_proj.weight"].shape[0])
    padded_vocab_size = int(state_dict["markov_head.markov_w1.weight"].shape[0])
    markov_rank = int(state_dict["markov_head.markov_w1.weight"].shape[1])

    rnn_w = state_dict["markov_head.rnn_proj.weight"]
    expected_rnn_in = 2 * markov_rank + 2 * hidden_size
    expected_rnn_out = 3 * markov_rank
    if tuple(rnn_w.shape) != (expected_rnn_out, expected_rnn_in):
        raise ValueError(
            f"markov_head.rnn_proj.weight expected shape {(expected_rnn_out, expected_rnn_in)}, "
            f"got {tuple(rnn_w.shape)}"
        )

    hidden_out_w = state_dict["markov_head.hidden_out.weight"]
    if tuple(hidden_out_w.shape) != (hidden_size, markov_rank):
        raise ValueError(
            f"markov_head.hidden_out.weight expected shape {(hidden_size, markov_rank)}, "
            f"got {tuple(hidden_out_w.shape)}"
        )

    for i in range(num_layers):
        p = f"layers.{i}"
        checks = {
            f"{p}.dflare_norm.weight": (hidden_size,),
            f"{p}.input_layernorm.weight": (hidden_size,),
            f"{p}.post_attention_layernorm.weight": (hidden_size,),
            f"{p}.self_attn.q_proj.weight": (q_out, hidden_size),
            f"{p}.self_attn.k_proj.weight": (kv_out, hidden_size),
            f"{p}.self_attn.v_proj.weight": (kv_out, hidden_size),
            f"{p}.self_attn.k_proj_ctx.weight": (kv_out, hidden_size),
            f"{p}.self_attn.v_proj_ctx.weight": (kv_out, hidden_size),
            f"{p}.self_attn.q_norm.weight": (head_dim,),
            f"{p}.self_attn.k_norm.weight": (head_dim,),
            f"{p}.self_attn.k_norm_ctx.weight": (head_dim,),
            f"{p}.self_attn.o_proj.weight": (hidden_size, q_out),
            f"{p}.mlp.gate_proj.weight": (intermediate_size, hidden_size),
            f"{p}.mlp.up_proj.weight": (intermediate_size, hidden_size),
            f"{p}.mlp.down_proj.weight": (hidden_size, intermediate_size),
        }
        for key, exp_shape in checks.items():
            got = tuple(state_dict[key].shape)
            if got != exp_shape:
                raise ValueError(f"{key}: expected shape {exp_shape}, got {got}")

    if target_layer_ids is not None:
        resolved_taps = tuple(int(t) for t in target_layer_ids)
        if len(resolved_taps) != num_taps:
            raise ValueError(
                f"target_layer_ids length ({len(resolved_taps)}) != fuse_weight taps ({num_taps})"
            )
    elif num_taps == len(DEFAULT_TARGET_TAP_INDICES):
        resolved_taps = DEFAULT_TARGET_TAP_INDICES
    else:
        resolved_taps = tuple(range(num_taps))

    if local_layer_ids is None:
        resolved_local = tuple(i for i in (0, 2) if i < num_layers)
    else:
        resolved_local = tuple(int(i) for i in local_layer_ids if 0 <= int(i) < num_layers)

    if vocab_size is None:
        resolved_vocab = 200058 if padded_vocab_size == 201024 else padded_vocab_size
    else:
        resolved_vocab = min(int(vocab_size), padded_vocab_size)

    return InklingMtpConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        max_position_embeddings=int(max_position_embeddings),
        rms_norm_eps=float(rms_norm_eps),
        rope_theta=float(rope_theta),
        local_layer_ids=resolved_local,
        sliding_window_size=int(sliding_window_size),
        block_size=int(block_size),
        markov_rank=markov_rank,
        target_layer_ids=resolved_taps,
        padded_vocab_size=padded_vocab_size,
        vocab_size=resolved_vocab,
        final_logit_softcapping=float(final_logit_softcapping),
    )


def _rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = x_f * inv_rms
    if weight is not None:
        y = y * weight.float()
    return y.to(dtype=x.dtype)


def _mix_rmsnorm(
    targets: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """RMSNorm of the alpha-weighted sum over tapped target hidden states (fp32 math)."""
    mixed = torch.einsum("...th,t->...h", targets.float(), alpha.float())
    inv_rms = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    out = mixed * inv_rms * weight.float()
    return out.to(dtype=targets.dtype)


def _add_softcap(
    base_logits: torch.Tensor,
    bias: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    """Compute softcap * tanh((base_logits + bias) / softcap) matching Inkling2 DSpark."""
    summed = (base_logits + bias).to(dtype=base_logits.dtype)
    if softcap <= 0.0:
        return summed
    cap = float(softcap)
    return (cap * torch.tanh(summed.float() / cap)).to(dtype=base_logits.dtype)


def _markov_gate(
    raw: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrent Markov head gating: returns (gate * state + (1 - gate) * tanh(cand), tanh(out))."""
    raw_d = raw.to(dtype=state.dtype)
    gate_raw, cand_raw, out_raw = raw_d.chunk(3, dim=-1)
    gate = torch.sigmoid(gate_raw.float()).to(dtype=state.dtype)
    cand = torch.tanh(cand_raw.float()).to(dtype=state.dtype)
    new_state = (gate.float() * state.float() + (1.0 - gate.float()) * cand.float()).to(
        dtype=state.dtype
    )
    latent = torch.tanh(out_raw.float()).to(dtype=state.dtype)
    return new_state, latent


class _NeoXRoPECache(nn.Module):
    """Lazily grown float32 NeoX (split-half) RoPE cos/sin table."""

    def __init__(self, head_dim: int, rope_theta: float = 1000000.0) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def _ensure_len(self, needed: int, device: torch.device) -> None:
        if (
            self._cos is not None
            and self._sin is not None
            and self._cos.device == device
            and int(self._cos.shape[0]) >= needed
        ):
            return
        cur = 0 if (self._cos is None or self._cos.device != device) else int(self._cos.shape[0])
        cap = max(256, needed)
        if cur > 0:
            cap = max(cap, cur * 2)
        t = torch.arange(cap, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        self._cos = torch.cos(freqs)
        self._sin = torch.sin(freqs)

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply NeoX split-half RoPE to x of shape [B, S, H, D]."""
        max_pos = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        self._ensure_len(max_pos, x.device)
        assert self._cos is not None and self._sin is not None
        pos_l = positions.to(device=x.device, dtype=torch.long)
        cos = self._cos.index_select(0, pos_l.reshape(-1)).view(*pos_l.shape, -1)
        sin = self._sin.index_select(0, pos_l.reshape(-1)).view(*pos_l.shape, -1)
        if cos.ndim == 2:
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        else:
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        half = self.head_dim // 2
        x_f = x.float()
        x1 = x_f[..., :half]
        x2 = x_f[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        return torch.cat((out1, out2), dim=-1).to(dtype=x.dtype)


class _DenseOrInt4Linear(nn.Module):
    """Linear layer supporting dense BF16/FP16/FP32 or optional symmetric per-row 4-bit weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.quantized_4bit = False
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=dtype, device=device),
            requires_grad=False,
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.out_features,), dtype=dtype, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)
        self.register_buffer("_qweight", None, persistent=False)
        self.register_buffer("_qscale", None, persistent=False)

    @torch.no_grad()
    def quantize_to_int4_(self) -> None:
        """Pack dense weight into symmetric per-row signed 4-bit nibbles ([-7, 7])."""
        w = self.weight.detach().float()
        max_abs = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 7.0
        q = torch.round(w / scale).clamp(-7.0, 7.0).to(torch.int8)
        if self.in_features % 2 != 0:
            q = F.pad(q, (0, 1), value=0)
        u = (q + 8).to(torch.uint8)
        packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
        self._qweight = packed.contiguous()
        self._qscale = scale.to(dtype=self.weight.dtype).contiguous()
        self.quantized_4bit = True
        self.weight = nn.Parameter(
            torch.empty((0,), dtype=self.weight.dtype, device=self.weight.device),
            requires_grad=False,
        )

    def _dequant_weight(self, dtype: torch.dtype) -> torch.Tensor:
        assert self._qweight is not None and self._qscale is not None
        packed = self._qweight
        lo = (packed & 0x0F).to(torch.int8) - 8
        hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).reshape(self.out_features, -1)
        if unpacked.shape[1] != self.in_features:
            unpacked = unpacked[:, : self.in_features]
        return (unpacked.to(dtype=dtype) * self._qscale.to(dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequant_weight(x.dtype) if self.quantized_4bit else self.weight.to(dtype=x.dtype)
        b = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, w, b)


class InklingMtpAttention(nn.Module):
    """Bidirectional block attention over context K/V (DFlare target features) + draft block K/V."""

    def __init__(
        self,
        config: InklingMtpConfig,
        *,
        is_local: bool,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.eps = config.rms_norm_eps
        self.is_local = bool(is_local)
        self.sliding_window_size = int(config.sliding_window_size)
        self.scale = self.head_dim ** -0.5

        q_out = self.num_heads * self.head_dim
        kv_out = self.num_kv_heads * self.head_dim

        self.q_proj = _DenseOrInt4Linear(self.hidden_size, q_out, dtype=dtype, device=device)
        self.k_proj = _DenseOrInt4Linear(self.hidden_size, kv_out, dtype=dtype, device=device)
        self.v_proj = _DenseOrInt4Linear(self.hidden_size, kv_out, dtype=dtype, device=device)
        self.k_proj_ctx = _DenseOrInt4Linear(self.hidden_size, kv_out, dtype=dtype, device=device)
        self.v_proj_ctx = _DenseOrInt4Linear(self.hidden_size, kv_out, dtype=dtype, device=device)
        self.o_proj = _DenseOrInt4Linear(q_out, self.hidden_size, dtype=dtype, device=device)

        self.q_norm_weight = nn.Parameter(
            torch.ones((self.head_dim,), dtype=dtype, device=device), requires_grad=False
        )
        self.k_norm_weight = nn.Parameter(
            torch.ones((self.head_dim,), dtype=dtype, device=device), requires_grad=False
        )
        self.k_norm_ctx_weight = nn.Parameter(
            torch.ones((self.head_dim,), dtype=dtype, device=device), requires_grad=False
        )

    def project_context_kv(
        self,
        context_hidden: torch.Tensor,
        positions: torch.Tensor,
        rope: _NeoXRoPECache,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project DFlare-mixed context states [B, T, H] into RoPE'd [B, H_kv, T, D] K/V."""
        bsz, seq_len, _ = context_hidden.shape
        k_ctx = self.k_proj_ctx(context_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v_ctx = self.v_proj_ctx(context_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        k_ctx = _rms_norm(k_ctx, self.k_norm_ctx_weight, self.eps)
        k_ctx = rope.apply(k_ctx, positions)
        return k_ctx.transpose(1, 2).contiguous(), v_ctx.transpose(1, 2).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        draft_positions: torch.Tensor,
        k_ctx: torch.Tensor | None,
        v_ctx: torch.Tensor | None,
        rope: _NeoXRoPECache,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run bidirectional draft block attention over [K_ctx_visible, K_draft]."""
        bsz, block_len, _ = x.shape
        q = self.q_proj(x).view(bsz, block_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, block_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, block_len, self.num_kv_heads, self.head_dim)

        q = _rms_norm(q, self.q_norm_weight, self.eps)
        k = _rms_norm(k, self.k_norm_weight, self.eps)
        q = rope.apply(q, draft_positions)
        k = rope.apply(k, draft_positions)

        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        if k_ctx is not None and v_ctx is not None and int(k_ctx.shape[2]) > 0:
            if self.is_local and int(k_ctx.shape[2]) > self.sliding_window_size:
                k_vis = k_ctx[:, :, -self.sliding_window_size :, :]
                v_vis = v_ctx[:, :, -self.sliding_window_size :, :]
            else:
                k_vis = k_ctx
                v_vis = v_ctx
            k_all = torch.cat((k_vis, k_t), dim=2)
            v_all = torch.cat((v_vis, v_t), dim=2)
        else:
            k_all = k_t
            v_all = v_t

        if self.num_kv_groups > 1:
            k_rep = k_all.repeat_interleave(self.num_kv_groups, dim=1)
            v_rep = v_all.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_rep = k_all
            v_rep = v_all

        out = F.scaled_dot_product_attention(
            q_t,
            k_rep,
            v_rep,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, block_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class InklingMtpMLP(nn.Module):
    """Bias-free SwiGLU MLP matching Inkling2DraftMLP (fp32 silu(gate) * up)."""

    def __init__(
        self,
        config: InklingMtpConfig,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = _DenseOrInt4Linear(
            config.hidden_size, config.intermediate_size, dtype=dtype, device=device
        )
        self.up_proj = _DenseOrInt4Linear(
            config.hidden_size, config.intermediate_size, dtype=dtype, device=device
        )
        self.down_proj = _DenseOrInt4Linear(
            config.intermediate_size, config.hidden_size, dtype=dtype, device=device
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        act = (F.silu(gate.float()) * up.float()).to(dtype=x.dtype)
        return self.down_proj(act)


class InklingMtpLayer(nn.Module):
    """Single Inkling-2-Mini DSpark draft transformer layer."""

    def __init__(
        self,
        config: InklingMtpConfig,
        layer_idx: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.eps = config.rms_norm_eps
        self.is_local = self.layer_idx in config.local_layer_ids
        self.dflare_norm_weight = nn.Parameter(
            torch.ones((config.hidden_size,), dtype=dtype, device=device), requires_grad=False
        )
        self.input_layernorm_weight = nn.Parameter(
            torch.ones((config.hidden_size,), dtype=dtype, device=device), requires_grad=False
        )
        self.post_attention_layernorm_weight = nn.Parameter(
            torch.ones((config.hidden_size,), dtype=dtype, device=device), requires_grad=False
        )
        self.self_attn = InklingMtpAttention(
            config, is_local=self.is_local, dtype=dtype, device=device
        )
        self.mlp = InklingMtpMLP(config, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        draft_positions: torch.Tensor,
        k_ctx: torch.Tensor | None,
        v_ctx: torch.Tensor | None,
        rope: _NeoXRoPECache,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = _rms_norm(x, self.input_layernorm_weight, self.eps)
        x = x + self.self_attn(h, draft_positions, k_ctx, v_ctx, rope, attn_mask=attn_mask)
        h = _rms_norm(x, self.post_attention_layernorm_weight, self.eps)
        x = x + self.mlp(h)
        return x


class InklingMtpMarkovHead(nn.Module):
    """Recurrent (rnn_hidden) Markov correction head for Inkling-2-Mini DSpark."""

    def __init__(
        self,
        config: InklingMtpConfig,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.markov_rank = config.markov_rank
        self.padded_vocab_size = config.padded_vocab_size
        self.eps = config.rms_norm_eps

        self.dflare_norm_weight = nn.Parameter(
            torch.ones((self.hidden_size,), dtype=dtype, device=device), requires_grad=False
        )
        self.markov_w1 = nn.Embedding(
            self.padded_vocab_size,
            self.markov_rank,
            _weight=torch.empty((self.padded_vocab_size, self.markov_rank), dtype=dtype, device=device),
            _freeze=True,
        )
        self.rnn_proj_weight = nn.Parameter(
            torch.empty(
                (3 * self.markov_rank, 2 * self.markov_rank + 2 * self.hidden_size),
                dtype=dtype,
                device=device,
            ),
            requires_grad=False,
        )
        self.rnn_proj_bias = nn.Parameter(
            torch.zeros((3 * self.markov_rank,), dtype=dtype, device=device), requires_grad=False
        )
        self.hidden_out_weight = nn.Parameter(
            torch.empty((self.hidden_size, self.markov_rank), dtype=dtype, device=device),
            requires_grad=False,
        )
        self.hidden_out_bias = nn.Parameter(
            torch.zeros((self.hidden_size,), dtype=dtype, device=device), requires_grad=False
        )

        self.register_buffer("_rnn_bias_fp32", None, persistent=False)
        self.register_buffer("_fold_weight", None, persistent=False)
        self.register_buffer("_fold_bias", None, persistent=False)

    @torch.no_grad()
    def fold_lm_head(self, lm_head_weight: torch.Tensor) -> None:
        """Fold hidden_out into lm_head_weight in fp64 (chunked by 4096 rows) for fast [B, r] GEMV."""
        dev = self.hidden_out_weight.device
        out_dtype = lm_head_weight.dtype
        proj64 = self.hidden_out_weight.to(device=dev, dtype=torch.float64)
        bias64 = self.hidden_out_bias.to(device=dev, dtype=torch.float64)
        num_rows = int(lm_head_weight.shape[0])

        fold_w = torch.empty((num_rows, self.markov_rank), dtype=out_dtype, device=dev)
        fold_b = torch.empty((num_rows,), dtype=out_dtype, device=dev)
        for start in range(0, num_rows, 4096):
            end = min(num_rows, start + 4096)
            head64 = lm_head_weight[start:end].to(device=dev, dtype=torch.float64)
            fold_w[start:end].copy_((head64 @ proj64).to(dtype=out_dtype))
            fold_b[start:end].copy_((head64 @ bias64).to(dtype=out_dtype))

        self._fold_weight = fold_w
        self._fold_bias = fold_b
        self._rnn_bias_fp32 = self.rnn_proj_bias.detach().to(device=dev, dtype=torch.float32)

    def refresh_rnn_bias(self) -> None:
        self._rnn_bias_fp32 = self.rnn_proj_bias.detach().to(dtype=torch.float32)

    def compute_static_context(
        self,
        draft_hidden: torch.Tensor,
        f_rnn: torch.Tensor,
    ) -> torch.Tensor:
        """Precompute fp32 rnn_proj bias + [hidden, f_rnn] term for all K draft steps.

        Args:
            draft_hidden: [B, K, H]
            f_rnn: [B, H]
        Returns:
            static_ctx: [B, K, 3 * r] in float32
        """
        bsz, steps, width = draft_hidden.shape
        if self._rnn_bias_fp32 is None or self._rnn_bias_fp32.device != draft_hidden.device:
            self.refresh_rnn_bias()
        assert self._rnn_bias_fp32 is not None
        f_exp = f_rnn.unsqueeze(1).expand(bsz, steps, width)
        inputs = torch.cat((draft_hidden, f_exp), dim=-1).reshape(bsz * steps, 2 * width)
        w_ctx = self.rnn_proj_weight[:, 2 * self.markov_rank :]
        out = torch.addmm(
            self._rnn_bias_fp32,
            inputs.float(),
            w_ctx.float().T,
        )
        return out.view(bsz, steps, 3 * self.markov_rank)

    def step(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        static_ctx: torch.Tensor,
        *,
        lm_head_fallback: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance recurrent state by one draft step and return (new_state, vocab_bias)."""
        prev_emb = self.markov_w1(prev_tokens.long())
        dyn_in = torch.cat((state, prev_emb), dim=-1)
        w_dyn = self.rnn_proj_weight[:, : 2 * self.markov_rank]
        raw = torch.addmm(static_ctx, dyn_in.float(), w_dyn.float().T)
        new_state, latent = _markov_gate(raw, state)

        if self._fold_weight is not None and self._fold_bias is not None:
            lat = latent.to(dtype=self._fold_weight.dtype)
            bias = torch.addmm(self._fold_bias, lat, self._fold_weight.T)
            return new_state, bias

        if lm_head_fallback is None:
            raise RuntimeError("Markov head has no folded LM head and no lm_head_fallback provided")
        h_delta = F.linear(
            latent.to(dtype=self.hidden_out_weight.dtype),
            self.hidden_out_weight,
            self.hidden_out_bias,
        )
        bias = _apply_lm_head(lm_head_fallback, h_delta)
        return new_state, bias


def _extract_weight_tensor(mod_or_tensor: Any) -> torch.Tensor | None:
    if isinstance(mod_or_tensor, torch.Tensor):
        return mod_or_tensor
    w = getattr(mod_or_tensor, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_floating_point():
        return w
    return None


def _apply_lm_head(lm_head: Any, hidden: torch.Tensor) -> torch.Tensor:
    if isinstance(lm_head, torch.Tensor):
        h = hidden.to(device=lm_head.device, dtype=lm_head.dtype)
        return F.linear(h, lm_head)
    if isinstance(lm_head, nn.Linear):
        w = lm_head.weight
        b = lm_head.bias
        h = hidden.to(device=w.device, dtype=w.dtype)
        return F.linear(h, w, b)
    return lm_head(hidden)


def _sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample next token IDs and exact float32 probabilities from [B, V] logits."""
    logits_f = logits.float()
    logits_f = torch.where(
        torch.isnan(logits_f),
        torch.full_like(logits_f, float("-inf")),
        logits_f,
    )
    if temperature <= 0.0:
        probs = torch.softmax(logits_f, dim=-1)
        tokens = torch.argmax(logits_f, dim=-1)
        return tokens, probs

    scaled = logits_f / float(temperature)
    if 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < float(top_p)
        keep[:, 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = torch.zeros_like(scaled)
        probs.scatter_(-1, sorted_idx, filtered)
    else:
        probs = torch.softmax(scaled, dim=-1)

    if rng is not None and probs.device.type != rng.device.type:
        sampled_cpu = torch.multinomial(probs.detach().cpu(), num_samples=1, generator=rng)
        tokens = sampled_cpu.squeeze(-1).to(device=probs.device)
    else:
        tokens = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
    return tokens, probs


class InklingMtpDrafter(nn.Module):
    """Pretrained DFlare + Markov Head (DSpark) drafter for thinkingmachines/Inkling-2-Mini."""

    def __init__(
        self,
        config: InklingMtpConfig,
        *,
        embed_weight: torch.Tensor | nn.Embedding,
        lm_head: torch.Tensor | nn.Module,
        embed_norm: nn.Module | torch.Tensor | bool | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        resolved_device = (
            torch.device(device)
            if device is not None
            else (
                embed_weight.device
                if isinstance(embed_weight, torch.Tensor)
                else embed_weight.weight.device
            )
        )
        resolved_dtype = (
            dtype
            if dtype is not None
            else (
                embed_weight.dtype
                if isinstance(embed_weight, torch.Tensor)
                else embed_weight.weight.dtype
            )
        )
        self._device = resolved_device
        self._dtype = resolved_dtype

        # Store shared target embeddings / lm_head without duplicating them as owned parameters.
        object.__setattr__(self, "_shared_embed", embed_weight)
        object.__setattr__(self, "_shared_lm_head", lm_head)
        object.__setattr__(self, "_shared_embed_norm", embed_norm)

        self.fuse_weight = nn.Parameter(
            torch.zeros(
                (config.num_hidden_layers + 1, config.num_taps),
                dtype=resolved_dtype,
                device=resolved_device,
            ),
            requires_grad=False,
        )
        self.register_buffer(
            "fuse_alpha",
            torch.full(
                (config.num_hidden_layers + 1, config.num_taps),
                1.0 / float(config.num_taps),
                dtype=torch.float32,
                device=resolved_device,
            ),
            persistent=False,
        )
        self.mask_embed = nn.Parameter(
            torch.zeros((config.hidden_size,), dtype=resolved_dtype, device=resolved_device),
            requires_grad=False,
        )
        self.layers = nn.ModuleList(
            [
                InklingMtpLayer(config, i, dtype=resolved_dtype, device=resolved_device)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm_weight = nn.Parameter(
            torch.ones((config.hidden_size,), dtype=resolved_dtype, device=resolved_device),
            requires_grad=False,
        )
        self.markov_head = InklingMtpMarkovHead(
            config, dtype=resolved_dtype, device=resolved_device
        )
        self.rope = _NeoXRoPECache(config.head_dim, rope_theta=config.rope_theta)

        # Rolling incremental context KV cache and f_rnn history for O(1) append/crop.
        self._ctx_k_bufs: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self._ctx_v_bufs: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self._f_rnn_buf: torch.Tensor | None = None
        self._ctx_len: int = 0
        self._ctx_batch_size: int = 0

    @property
    def target_tap_indices(self) -> tuple[int, ...]:
        """Exact target layer visit indices that feed fuse_weight."""
        return self.config.target_layer_ids

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        """Alias for target_tap_indices used by HybridFastDecodeRunner."""
        return self.config.target_layer_ids

    @property
    def context_len(self) -> int:
        return self._ctx_len

    @property
    def default_num_draft_tokens(self) -> int:
        return self.config.default_num_draft_tokens

    @property
    def device(self) -> torch.device:
        return self.mask_embed.device

    @property
    def dtype(self) -> torch.dtype:
        return self.mask_embed.dtype

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        """Recompute softmax fuse_alpha and fold markov_head.hidden_out into lm_head."""
        self.fuse_alpha.copy_(torch.softmax(self.fuse_weight.float(), dim=-1))
        self.markov_head.refresh_rnn_bias()
        lm_w = _extract_weight_tensor(self._shared_lm_head)
        if lm_w is not None:
            self.markov_head.fold_lm_head(lm_w)

    @torch.no_grad()
    def load_mtp_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Load the 54 pretrained mtp.safetensors tensors into this module."""
        dev = self.device
        dt = self.dtype

        def _get(name: str) -> torch.Tensor:
            if name not in state_dict:
                raise KeyError(f"Missing key {name!r} in mtp state dict")
            return state_dict[name].to(device=dev, dtype=dt)

        self.fuse_weight.copy_(_get("fuse_weight"))
        self.mask_embed.copy_(_get("mask_embed"))
        self.norm_weight.copy_(_get("norm.weight"))

        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            p = f"layers.{i}"
            layer.dflare_norm_weight.copy_(_get(f"{p}.dflare_norm.weight"))
            layer.input_layernorm_weight.copy_(_get(f"{p}.input_layernorm.weight"))
            layer.post_attention_layernorm_weight.copy_(_get(f"{p}.post_attention_layernorm.weight"))

            attn = layer.self_attn
            attn.q_proj.weight.copy_(_get(f"{p}.self_attn.q_proj.weight"))
            attn.k_proj.weight.copy_(_get(f"{p}.self_attn.k_proj.weight"))
            attn.v_proj.weight.copy_(_get(f"{p}.self_attn.v_proj.weight"))
            attn.k_proj_ctx.weight.copy_(_get(f"{p}.self_attn.k_proj_ctx.weight"))
            attn.v_proj_ctx.weight.copy_(_get(f"{p}.self_attn.v_proj_ctx.weight"))
            attn.q_norm_weight.copy_(_get(f"{p}.self_attn.q_norm.weight"))
            attn.k_norm_weight.copy_(_get(f"{p}.self_attn.k_norm.weight"))
            attn.k_norm_ctx_weight.copy_(_get(f"{p}.self_attn.k_norm_ctx.weight"))
            attn.o_proj.weight.copy_(_get(f"{p}.self_attn.o_proj.weight"))

            mlp = layer.mlp
            mlp.gate_proj.weight.copy_(_get(f"{p}.mlp.gate_proj.weight"))
            mlp.up_proj.weight.copy_(_get(f"{p}.mlp.up_proj.weight"))
            mlp.down_proj.weight.copy_(_get(f"{p}.mlp.down_proj.weight"))

        mh = self.markov_head
        mh.dflare_norm_weight.copy_(_get("markov_head.dflare_norm.weight"))
        mh.markov_w1.weight.copy_(_get("markov_head.markov_w1.weight"))
        mh.rnn_proj_weight.copy_(_get("markov_head.rnn_proj.weight"))
        mh.rnn_proj_bias.copy_(_get("markov_head.rnn_proj.bias"))
        mh.hidden_out_weight.copy_(_get("markov_head.hidden_out.weight"))
        mh.hidden_out_bias.copy_(_get("markov_head.hidden_out.bias"))

        self.refresh_derived_weights()

    @torch.no_grad()
    def quantize_backbone_4bit_(self) -> None:
        """Optionally quantize the 3-layer attention and MLP linear weights to packed INT4."""
        for layer in self.layers:
            assert isinstance(layer, InklingMtpLayer)
            for mod in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.k_proj_ctx,
                layer.self_attn.v_proj_ctx,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                mod.quantize_to_int4_()

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        *,
        embed_weight: torch.Tensor | nn.Embedding,
        lm_head: torch.Tensor | nn.Module,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        rms_norm_eps: float = 1e-6,
        final_logit_softcapping: float = 30.0,
        embed_norm: nn.Module | torch.Tensor | bool | None = None,
        vocab_size: int | None = None,
        rope_theta: float = 1000000.0,
        local_layer_ids: Sequence[int] | None = None,
        sliding_window_size: int = 1024,
        block_size: int = 8,
        target_layer_ids: Sequence[int] | None = None,
        quantize_4bit: bool = False,
    ) -> InklingMtpDrafter:
        """Load pretrained Inkling-2-Mini mtp.safetensors (file path or checkpoint directory)."""
        p = Path(path)
        cfg_json_path: Path | None = None
        if p.is_dir():
            weights_path = p / "mtp.safetensors"
            cand_cfg = p / "config.json"
            if cand_cfg.is_file():
                cfg_json_path = cand_cfg
        else:
            weights_path = p
            cand_cfg = p.parent / "config.json"
            if cand_cfg.is_file():
                cfg_json_path = cand_cfg

        if not weights_path.is_file():
            raise FileNotFoundError(f"mtp.safetensors not found at {weights_path}")

        mtp_meta: dict[str, Any] = {}
        text_meta: dict[str, Any] = {}
        if cfg_json_path is not None:
            try:
                raw_cfg = json.loads(cfg_json_path.read_text(encoding="utf-8"))
                if isinstance(raw_cfg.get("mtp_config"), dict):
                    mtp_meta = raw_cfg["mtp_config"]
                if isinstance(raw_cfg.get("text_config"), dict):
                    text_meta = raw_cfg["text_config"]
            except (OSError, ValueError):
                pass

        state_dict = safetensors_load_file(str(weights_path), device="cpu")
        cfg = infer_config_from_state_dict(
            state_dict,
            rms_norm_eps=float(mtp_meta.get("rms_norm_eps", rms_norm_eps)),
            rope_theta=float(mtp_meta.get("rope_theta", rope_theta)),
            local_layer_ids=(
                local_layer_ids
                if local_layer_ids is not None
                else mtp_meta.get("local_layer_ids")
            ),
            sliding_window_size=int(mtp_meta.get("sliding_window_size", sliding_window_size)),
            block_size=int(mtp_meta.get("block_size", block_size)),
            target_layer_ids=(
                target_layer_ids
                if target_layer_ids is not None
                else mtp_meta.get("target_layer_ids")
            ),
            vocab_size=(
                vocab_size
                if vocab_size is not None
                else text_meta.get("unpadded_vocab_size")
            ),
            final_logit_softcapping=float(
                text_meta.get("final_logit_softcapping", final_logit_softcapping)
            ),
            max_position_embeddings=int(mtp_meta.get("max_position_embeddings", 1048576)),
        )

        if dtype is None:
            dtype = state_dict["mask_embed"].dtype
        drafter = cls(
            cfg,
            embed_weight=embed_weight,
            lm_head=lm_head,
            embed_norm=embed_norm,
            device=device,
            dtype=dtype,
        )
        drafter.load_mtp_state_dict(state_dict)
        if quantize_4bit:
            drafter.quantize_backbone_4bit_()
        drafter.eval()
        return drafter

    def reset(self) -> None:
        """Clear incremental context KV caches and recurrent context history."""
        self._ctx_k_bufs = [None] * self.config.num_hidden_layers
        self._ctx_v_bufs = [None] * self.config.num_hidden_layers
        self._f_rnn_buf = None
        self._ctx_len = 0
        self._ctx_batch_size = 0

    def crop(self, seq_len: int) -> None:
        """Roll back the incremental context KV cache and f_rnn history to seq_len in O(1)."""
        target = max(0, int(seq_len))
        if target < self._ctx_len:
            self._ctx_len = target

    def _normalize_tapped_hiddens(
        self,
        tapped_hiddens: Any,
        *,
        expected_batch: int | None = None,
    ) -> torch.Tensor:
        """Normalize tapped target hidden states into [B, T, num_taps, H]."""
        n_taps = self.config.num_taps
        hidden = self.config.hidden_size
        dev = self.device
        dt = self.dtype

        if isinstance(tapped_hiddens, Mapping):
            ordered: list[torch.Tensor] = []
            for lid in self.config.target_layer_ids:
                if lid not in tapped_hiddens:
                    raise KeyError(f"Missing target tap layer {lid} in tapped_hiddens mapping")
                ordered.append(tapped_hiddens[lid])
            tapped_hiddens = ordered

        if isinstance(tapped_hiddens, (list, tuple)):
            if len(tapped_hiddens) != n_taps:
                raise ValueError(
                    f"Expected {n_taps} tapped hidden tensors, got {len(tapped_hiddens)}"
                )
            normed: list[torch.Tensor] = []
            for t in tapped_hiddens:
                if not isinstance(t, torch.Tensor):
                    raise TypeError(f"Expected Tensor in tapped_hiddens, got {type(t).__name__}")
                if t.ndim == 1:
                    t = t.view(1, 1, hidden)
                elif t.ndim == 2:
                    if expected_batch is not None and int(t.shape[0]) == expected_batch:
                        t = t.unsqueeze(1)
                    else:
                        t = t.unsqueeze(0)
                elif t.ndim != 3:
                    raise ValueError(f"Tap tensor must be 1D, 2D, or 3D, got shape {tuple(t.shape)}")
                normed.append(t.to(device=dev, dtype=dt))
            return torch.stack(normed, dim=2)

        if not isinstance(tapped_hiddens, torch.Tensor):
            raise TypeError(f"Unsupported tapped_hiddens type: {type(tapped_hiddens).__name__}")

        x = tapped_hiddens.to(device=dev, dtype=dt)
        if x.ndim == 4:
            if int(x.shape[2]) == n_taps and int(x.shape[3]) == hidden:
                return x
            if int(x.shape[0]) == n_taps and int(x.shape[3]) == hidden:
                return x.permute(1, 2, 0, 3).contiguous()
            raise ValueError(
                f"Expected 4D tapped_hiddens [B, T, {n_taps}, {hidden}], got {tuple(x.shape)}"
            )
        if x.ndim == 3:
            if int(x.shape[1]) == n_taps and int(x.shape[2]) == hidden:
                if expected_batch is not None and int(x.shape[0]) == expected_batch:
                    return x.unsqueeze(1)
                return x.unsqueeze(0)
            if int(x.shape[2]) == n_taps * hidden:
                return x.view(int(x.shape[0]), int(x.shape[1]), n_taps, hidden)
            raise ValueError(
                f"Expected 3D tapped_hiddens [T, {n_taps}, {hidden}] or [B, T, {n_taps * hidden}], "
                f"got {tuple(x.shape)}"
            )
        if x.ndim == 2:
            if int(x.shape[0]) == n_taps and int(x.shape[1]) == hidden:
                return x.view(1, 1, n_taps, hidden)
            if int(x.shape[1]) == n_taps * hidden:
                return x.view(int(x.shape[0]), 1, n_taps, hidden)
        raise ValueError(f"Unsupported tapped_hiddens shape {tuple(x.shape)}")

    def _ensure_ctx_capacity(self, batch_size: int, needed_len: int) -> None:
        if self._ctx_batch_size != batch_size:
            self.reset()
            self._ctx_batch_size = batch_size

        cur_cap = 0 if self._f_rnn_buf is None else int(self._f_rnn_buf.shape[1])
        if cur_cap >= needed_len:
            return

        new_cap = max(256, 1 << (needed_len - 1).bit_length())
        dev = self.device
        dt = self.dtype
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim
        h = self.config.hidden_size

        new_f_rnn = torch.empty((batch_size, new_cap, h), dtype=dt, device=dev)
        if self._f_rnn_buf is not None and self._ctx_len > 0:
            new_f_rnn[:, : self._ctx_len, :].copy_(self._f_rnn_buf[:, : self._ctx_len, :])
        self._f_rnn_buf = new_f_rnn

        for i in range(self.config.num_hidden_layers):
            new_k = torch.empty((batch_size, n_kv, new_cap, hd), dtype=dt, device=dev)
            new_v = torch.empty((batch_size, n_kv, new_cap, hd), dtype=dt, device=dev)
            old_k = self._ctx_k_bufs[i]
            old_v = self._ctx_v_bufs[i]
            if old_k is not None and old_v is not None and self._ctx_len > 0:
                new_k[:, :, : self._ctx_len, :].copy_(old_k[:, :, : self._ctx_len, :])
                new_v[:, :, : self._ctx_len, :].copy_(old_v[:, :, : self._ctx_len, :])
            self._ctx_k_bufs[i] = new_k
            self._ctx_v_bufs[i] = new_v

    @torch.no_grad()
    def append_context(
        self,
        tapped_hiddens: Any,
        *,
        positions: torch.Tensor | None = None,
        expected_batch: int | None = None,
    ) -> int:
        """Incrementally project and append new committed target features to context KV cache."""
        targets = self._normalize_tapped_hiddens(tapped_hiddens, expected_batch=expected_batch)
        bsz, t_new, _, _ = targets.shape
        if t_new == 0:
            return self._ctx_len

        if self._ctx_batch_size != bsz:
            self.reset()
            self._ctx_batch_size = bsz

        start_pos = self._ctx_len
        end_pos = start_pos + t_new
        self._ensure_ctx_capacity(bsz, end_pos)

        if positions is None:
            pos_t = torch.arange(start_pos, end_pos, device=self.device, dtype=torch.long)
        else:
            pos_t = positions.to(device=self.device, dtype=torch.long)

        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            ctx_i = _mix_rmsnorm(targets, self.fuse_alpha[i], layer.dflare_norm_weight, layer.eps)
            k_new, v_new = layer.self_attn.project_context_kv(ctx_i, pos_t, self.rope)
            k_buf = self._ctx_k_bufs[i]
            v_buf = self._ctx_v_bufs[i]
            assert k_buf is not None and v_buf is not None
            k_buf[:, :, start_pos:end_pos, :].copy_(k_new)
            v_buf[:, :, start_pos:end_pos, :].copy_(v_new)

        f_rnn_new = _mix_rmsnorm(
            targets,
            self.fuse_alpha[-1],
            self.markov_head.dflare_norm_weight,
            self.markov_head.eps,
        )
        assert self._f_rnn_buf is not None
        self._f_rnn_buf[:, start_pos:end_pos, :].copy_(f_rnn_new)
        self._ctx_len = end_pos
        return self._ctx_len

    def _embed_anchor(self, anchor_ids: torch.Tensor) -> torch.Tensor:
        emb_src = self._shared_embed
        ids_l = anchor_ids.to(device=self.device, dtype=torch.long)
        if isinstance(emb_src, torch.Tensor):
            emb = F.embedding(ids_l, emb_src.to(device=self.device, dtype=self.dtype))
        elif isinstance(emb_src, nn.Embedding):
            emb = emb_src(ids_l.to(device=emb_src.weight.device)).to(
                device=self.device, dtype=self.dtype
            )
        else:
            emb = emb_src(ids_l).to(device=self.device, dtype=self.dtype)

        norm_src = self._shared_embed_norm
        if norm_src is False:
            return emb
        if norm_src is None:
            return _rms_norm(emb, None, self.config.rms_norm_eps)
        if isinstance(norm_src, torch.Tensor):
            return _rms_norm(emb, norm_src.to(device=self.device, dtype=self.dtype), self.config.rms_norm_eps)
        return norm_src(emb).to(device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def _run_draft_block(
        self,
        anchor_token_ids: torch.Tensor,
        *,
        num_draft_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_draft_tokens <= 0:
            bsz = int(anchor_token_ids.shape[0])
            empty_ids = torch.empty((bsz, 0), dtype=torch.long, device=self.device)
            empty_probs = torch.empty((bsz, 0, self.config.vocab_size), dtype=torch.float32, device=self.device)
            return empty_ids, empty_probs

        if self._ctx_len <= 0 or self._f_rnn_buf is None:
            raise RuntimeError(
                "InklingMtpDrafter context KV cache is empty; pass tapped_hiddens or call append_context() first"
            )

        anchor_ids = anchor_token_ids.to(device=self.device, dtype=torch.long)
        bsz = int(anchor_ids.shape[0])
        if bsz != self._ctx_batch_size:
            raise ValueError(
                f"Batch size mismatch: anchor_token_ids has B={bsz}, context cache has B={self._ctx_batch_size}"
            )

        block_len = max(self.config.block_size, 1 + int(num_draft_tokens))
        x = self.mask_embed.view(1, 1, -1).expand(bsz, block_len, -1).clone()
        x[:, 0, :] = self._embed_anchor(anchor_ids)

        draft_positions = torch.arange(
            self._ctx_len, self._ctx_len + block_len, device=self.device, dtype=torch.long
        )

        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            k_buf = self._ctx_k_bufs[i]
            v_buf = self._ctx_v_bufs[i]
            k_ctx = None if k_buf is None else k_buf[:, :, : self._ctx_len, :]
            v_ctx = None if v_buf is None else v_buf[:, :, : self._ctx_len, :]
            x = layer(x, draft_positions, k_ctx, v_ctx, self.rope)

        x = _rms_norm(x, self.norm_weight, self.config.rms_norm_eps)
        # Fill-in layout (sample_from_anchor=False): positions 1..K predict the K draft tokens.
        draft_hidden = x[:, 1 : 1 + int(num_draft_tokens), :]
        base_logits = _apply_lm_head(self._shared_lm_head, draft_hidden).to(
            device=self.device, dtype=self.dtype
        )

        f_rnn = self._f_rnn_buf[:, self._ctx_len - 1, :]
        static_ctx = self.markov_head.compute_static_context(draft_hidden, f_rnn)

        state = torch.zeros(
            (bsz, self.config.markov_rank), dtype=self.dtype, device=self.device
        )
        prev_tokens = anchor_ids
        draft_ids_list: list[torch.Tensor] = []
        draft_probs_list: list[torch.Tensor] = []

        valid_v = self.config.vocab_size
        softcap = self.config.final_logit_softcapping

        for k in range(int(num_draft_tokens)):
            state, bias = self.markov_head.step(
                state,
                prev_tokens,
                static_ctx[:, k, :],
                lm_head_fallback=self._shared_lm_head,
            )
            step_logits = _add_softcap(base_logits[:, k, :], bias, softcap)
            if valid_v < int(step_logits.shape[-1]):
                step_logits = step_logits[:, :valid_v]
            tok_k, prob_k = _sample_from_logits(
                step_logits,
                temperature=float(temperature),
                top_p=float(top_p),
                rng=rng,
            )
            draft_ids_list.append(tok_k)
            draft_probs_list.append(prob_k)
            prev_tokens = tok_k

        draft_ids = torch.stack(draft_ids_list, dim=1)
        draft_probs = torch.stack(draft_probs_list, dim=1)
        return draft_ids, draft_probs

    @torch.no_grad()
    def draft_step(
        self,
        anchor_token_id: int | torch.Tensor,
        tapped_hiddens: Any = None,
        *,
        num_draft_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Single-request drafting step.

        If ``tapped_hiddens`` is provided, appends it incrementally to the context KV cache before
        drafting. Returns ``(draft_ids, draft_probs)`` where ``draft_ids`` is a ``list[int]`` of
        length ``K`` and ``draft_probs`` has shape ``[K, V]`` (float32).
        """
        if tapped_hiddens is not None:
            self.append_context(tapped_hiddens, expected_batch=1)

        if isinstance(anchor_token_id, torch.Tensor):
            anchor_t = anchor_token_id.reshape(1).to(device=self.device, dtype=torch.long)
        else:
            anchor_t = torch.tensor([int(anchor_token_id)], dtype=torch.long, device=self.device)

        k = self.default_num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        ids_b, probs_b = self._run_draft_block(
            anchor_t,
            num_draft_tokens=k,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )
        return [int(t) for t in ids_b[0].detach().cpu().tolist()], probs_b[0]

    @torch.no_grad()
    def draft_batch(
        self,
        anchor_token_ids: torch.Tensor | Sequence[int],
        tapped_hiddens: Any = None,
        *,
        num_draft_tokens: int = 4,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched drafting for B concurrent requests.

        Returns ``(draft_ids [B, K], draft_probs [B, K, V])``.
        """
        if isinstance(anchor_token_ids, torch.Tensor):
            anchor_t = anchor_token_ids.reshape(-1).to(device=self.device, dtype=torch.long)
        else:
            anchor_t = torch.tensor(
                [int(t) for t in anchor_token_ids], dtype=torch.long, device=self.device
            )
        bsz = int(anchor_t.shape[0])

        if tapped_hiddens is not None:
            self.append_context(tapped_hiddens, expected_batch=bsz)

        return self._run_draft_block(
            anchor_t,
            num_draft_tokens=int(num_draft_tokens),
            temperature=temperature,
            top_p=top_p,
            rng=rng,
        )


@dataclass(slots=True)
class _AdapterConfig:
    max_verify_len: int
    valid_vocab_size: int
    use_block_verify: bool = True
    verifier_mode: str = "auto"


class InklingMtpSpeculatorAdapter:
    """Thin speculator adapter plugging InklingMtpDrafter into HybridFastDecodeRunner."""

    needs_hidden_tap: bool = True
    needs_hidden_states: bool = True

    def __init__(
        self,
        drafter: InklingMtpDrafter,
        *,
        max_draft_tokens: int | None = None,
        use_block_verify: bool = True,
    ) -> None:
        self.drafter = drafter
        k_default = (
            drafter.default_num_draft_tokens
            if max_draft_tokens is None
            else max(1, int(max_draft_tokens))
        )
        self.max_draft_tokens = k_default
        self.config = _AdapterConfig(
            max_verify_len=k_default + 1,
            valid_vocab_size=drafter.config.vocab_size,
            use_block_verify=bool(use_block_verify),
        )
        self._last_k: int = 0
        self.total_drafted: int = 0
        self.total_accepted: int = 0
        self.steps: int = 0

    @property
    def target_tap_indices(self) -> tuple[int, ...]:
        return self.drafter.target_tap_indices

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.drafter.target_layer_ids

    def reset(self) -> None:
        self.drafter.reset()
        self._last_k = 0
        self.total_drafted = 0
        self.total_accepted = 0
        self.steps = 0

    def _extract_taps_with_final_norm(
        self,
        *,
        hidden: torch.Tensor | None = None,
        target_features: Any = None,
        target_visits: Any = None,
    ) -> Any:
        taps = target_visits if target_visits is not None else target_features
        if taps is None:
            return None
        n_taps = self.drafter.config.num_taps
        if isinstance(taps, (list, tuple)):
            taps_list = list(taps)
            if len(taps_list) == n_taps - 1 and hidden is not None:
                taps_list.append(hidden)
            elif len(taps_list) == n_taps and hidden is not None:
                last_tap = taps_list[-1]
                if hidden.ndim == 3 and last_tap.ndim == 3:
                    if hidden.shape == last_tap.shape:
                        taps_list[-1] = hidden
                    elif int(hidden.shape[1]) == 1 and int(last_tap.shape[1]) > 1:
                        merged = last_tap.clone()
                        merged[:, -1:, :] = hidden.to(device=merged.device, dtype=merged.dtype)
                        taps_list[-1] = merged
            return tuple(taps_list)
        return taps

    def observe_tokens(
        self,
        token_ids: Sequence[int],
        *,
        hidden: torch.Tensor | None = None,
        target_features: Any = None,
        target_visits: Any = None,
    ) -> None:
        del token_ids
        taps = self._extract_taps_with_final_norm(
            hidden=hidden,
            target_features=target_features,
            target_visits=target_visits,
        )
        if taps is not None:
            self.drafter.append_context(taps, expected_batch=1)

    def observe_accepted(
        self,
        accepted_count: int,
        *,
        new_seq_len: int | None = None,
        accepted_tapped_hiddens: Any = None,
        hidden: torch.Tensor | None = None,
    ) -> None:
        """Record accepted draft count, roll back cache if needed, and ingest accepted features."""
        n_acc = max(0, int(accepted_count))
        self.total_drafted += self._last_k
        self.total_accepted += n_acc
        self.steps += 1
        self._last_k = 0
        if new_seq_len is not None and int(new_seq_len) < self.drafter.context_len:
            self.drafter.crop(int(new_seq_len))
        if accepted_tapped_hiddens is not None:
            taps = self._extract_taps_with_final_norm(
                hidden=hidden,
                target_features=accepted_tapped_hiddens,
            )
            if taps is not None:
                self.drafter.append_context(taps, expected_batch=1)

    def on_verify(self, accepted_count: int, new_seq_len: int) -> None:
        self.observe_accepted(accepted_count, new_seq_len=new_seq_len)

    def propose_route(
        self,
        last_token: int,
        *,
        max_k: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        hidden: torch.Tensor | None = None,
        target_features: Any = None,
        target_visits: Any = None,
        rng: torch.Generator | None = None,
        **kwargs: Any,
    ) -> Any:
        """Produce a RoutedProposal compatible with HybridFastDecodeRunner."""
        del kwargs
        from .speculative import RoutedProposal, _DraftDistribution

        taps = self._extract_taps_with_final_norm(
            hidden=hidden,
            target_features=target_features,
            target_visits=target_visits,
        )
        if taps is not None:
            self.drafter.append_context(taps, expected_batch=1)

        k = self.max_draft_tokens if max_k is None else min(self.max_draft_tokens, int(max_k))
        if k <= 0 or self.drafter.context_len <= 0:
            self._last_k = 0
            return RoutedProposal(
                tier=0,
                source="inkling_mtp",
                draft_tokens=[],
                draft_dists=[],
                confidences=[],
                verify_m=1,
                verifier_mode=self.config.verifier_mode,
            )

        draft_ids, draft_probs = self.drafter.draft_step(
            int(last_token),
            None,
            num_draft_tokens=k,
            temperature=float(temperature),
            top_p=float(top_p),
            rng=rng,
        )
        is_greedy = float(temperature) <= 0.0
        dists: list[_DraftDistribution] = []
        confs: list[float] = []
        for idx, tid in enumerate(draft_ids):
            p_tok = float(draft_probs[idx, tid].item()) if 0 <= tid < int(draft_probs.shape[-1]) else 0.0
            confs.append(p_tok)
            if is_greedy:
                dists.append(_DraftDistribution(token_id=tid, prob_of_token=1.0, is_point_mass=True))
            else:
                dists.append(
                    _DraftDistribution(
                        token_id=tid,
                        prob_of_token=p_tok,
                        full_probs=draft_probs[idx],
                        is_point_mass=False,
                    )
                )

        self._last_k = len(draft_ids)
        return RoutedProposal(
            tier=3,
            source="inkling_mtp",
            draft_tokens=draft_ids,
            draft_dists=dists,
            confidences=confs,
            verify_m=len(draft_ids) + 1,
            verifier_mode=self.config.verifier_mode,
        )

    def propose(
        self,
        last_token: int,
        max_k: int,
        hidden: torch.Tensor | None = None,
        dice_seed: int | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """SpeculatorProtocol-compliant propose() entry point."""
        rng = torch.Generator().manual_seed(int(dice_seed)) if dice_seed is not None else None
        prop = self.propose_route(last_token=last_token, max_k=max_k, hidden=hidden, rng=rng)
        return prop.draft_tokens, {
            "tier": prop.tier,
            "source": prop.source,
            "verify_m": prop.verify_m,
            "confidences": prop.confidences,
            "dists": prop.draft_dists,
        }

    def verify_and_update(
        self,
        proposal: Any,
        target_logits: torch.Tensor,
        *,
        target_kv_len_before: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
        **kwargs: Any,
    ) -> Any:
        """Verify draft chain losslessly and update acceptance statistics."""
        del kwargs
        from .speculative import lossless_verify_chain

        ver = lossless_verify_chain(
            target_logits,
            proposal.draft_tokens,
            proposal.draft_dists,
            temperature=float(temperature),
            top_p=float(top_p),
            valid_vocab_size=self.config.valid_vocab_size,
            rng=rng,
            use_block_verify=self.config.use_block_verify,
        )
        accepted_steps = len(ver.accepted_path_indices) if ver.accepted_path_indices else (1 + ver.n_accepted)
        new_kv_len = int(target_kv_len_before) + accepted_steps
        self.observe_accepted(ver.n_accepted, new_seq_len=new_kv_len)
        return ver

    def stats(self) -> dict[str, Any]:
        mean_acc = (self.total_accepted / self.steps) if self.steps > 0 else 0.0
        return {
            "steps": self.steps,
            "total_drafted": self.total_drafted,
            "total_accepted": self.total_accepted,
            "mean_accepted_length": mean_acc,
            "context_len": self.drafter.context_len,
        }


__all__ = [
    "DEFAULT_TARGET_TAP_INDICES",
    "INKLING_MTP_DEFAULT_NUM_LAYERS",
    "INKLING_MTP_EXPECTED_KEY_COUNT",
    "InklingMtpAttention",
    "InklingMtpConfig",
    "InklingMtpDrafter",
    "InklingMtpLayer",
    "InklingMtpMLP",
    "InklingMtpMarkovHead",
    "InklingMtpSpeculatorAdapter",
    "expected_inkling_mtp_keys",
    "infer_config_from_state_dict",
]
