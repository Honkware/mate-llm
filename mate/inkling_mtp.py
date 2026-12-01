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
    markov_shortlist_k: int = 0

    def __post_init__(self) -> None:
        self.local_layer_ids = tuple(int(i) for i in self.local_layer_ids)
        self.target_layer_ids = tuple(int(i) for i in self.target_layer_ids)
        self.markov_shortlist_k = int(self.markov_shortlist_k)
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
    markov_shortlist_k: int = 0,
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
        markov_shortlist_k=int(markov_shortlist_k),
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


def _apply_softcap(
    summed: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    """Compute softcap * tanh(summed / softcap) in float32, returning summed.dtype."""
    if softcap <= 0.0:
        return summed
    cap = float(softcap)
    return (cap * torch.tanh(summed.float() / cap)).to(dtype=summed.dtype)


def _add_softcap(
    base_logits: torch.Tensor,
    bias: torch.Tensor,
    softcap: float,
) -> torch.Tensor:
    """Compute softcap * tanh((base_logits + bias) / softcap) matching Inkling2 DSpark."""
    summed = (base_logits + bias).to(dtype=base_logits.dtype)
    return _apply_softcap(summed, softcap)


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

    def ensure_capacity(self, needed: int, device: torch.device) -> None:
        """Pre-allocate cos/sin tables up to needed length on device."""
        self._ensure_len(max(1, int(needed)), device)

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply NeoX split-half RoPE to x of shape [B, S, H, D]."""
        max_pos = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        self._ensure_len(max_pos, x.device)
        return self.apply_static(x, positions)

    def apply_static(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply NeoX split-half RoPE to x [B, S, H, D] using pre-allocated tables with zero host sync."""
        assert self._cos is not None and self._sin is not None
        table_len = int(self._cos.shape[0])
        pos_l = positions.to(device=x.device, dtype=torch.long).clamp(0, table_len - 1)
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

    def project_context_kv_static(
        self,
        context_hidden: torch.Tensor,
        positions: torch.Tensor,
        rope: _NeoXRoPECache,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project DFlare-mixed context states [B, T, H] into [B, H_kv, T, D] K/V with zero host sync."""
        bsz, seq_len, _ = context_hidden.shape
        k_ctx = self.k_proj_ctx(context_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v_ctx = self.v_proj_ctx(context_hidden).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        k_ctx = _rms_norm(k_ctx, self.k_norm_ctx_weight, self.eps)
        k_ctx = rope.apply_static(k_ctx, positions)
        return k_ctx.transpose(1, 2), v_ctx.transpose(1, 2)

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

    def forward_static(
        self,
        x: torch.Tensor,
        draft_positions: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        ctx_capacity: int,
        rope: _NeoXRoPECache,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-Graph-safe static-buffer attention writing draft K/V into k_pool/v_pool tail."""
        bsz, block_len, _ = x.shape
        q = self.q_proj(x).view(bsz, block_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, block_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, block_len, self.num_kv_heads, self.head_dim)

        q = _rms_norm(q, self.q_norm_weight, self.eps)
        k = _rms_norm(k, self.k_norm_weight, self.eps)
        q = rope.apply_static(q, draft_positions)
        k = rope.apply_static(k, draft_positions)

        q_t = q.transpose(1, 2)
        k_pool[:, :, ctx_capacity : ctx_capacity + block_len, :].copy_(k.transpose(1, 2))
        v_pool[:, :, ctx_capacity : ctx_capacity + block_len, :].copy_(v.transpose(1, 2))

        out = F.scaled_dot_product_attention(
            q_t,
            k_pool,
            v_pool,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
            enable_gqa=(self.num_kv_groups > 1),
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

    def forward_static(
        self,
        x: torch.Tensor,
        draft_positions: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        ctx_capacity: int,
        rope: _NeoXRoPECache,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-Graph-safe static-buffer transformer layer forward."""
        h = _rms_norm(x, self.input_layernorm_weight, self.eps)
        x = x + self.self_attn.forward_static(
            h, draft_positions, k_pool, v_pool, ctx_capacity, rope, attn_mask
        )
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
        self.register_buffer("_w_dyn_fp32_t", None, persistent=False)
        self.register_buffer("_w_ctx_fp32_t", None, persistent=False)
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
        self.refresh_rnn_bias()

    @torch.no_grad()
    def fold_lm_head_fp8(
        self,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> None:
        """Fold hidden_out into a per-row FP8 lm_head in fp64 (chunked by 4096 rows)."""
        dev = self.hidden_out_weight.device
        dt = self.hidden_out_weight.dtype if out_dtype is None else out_dtype
        proj64 = self.hidden_out_weight.to(device=dev, dtype=torch.float64)
        bias64 = self.hidden_out_bias.to(device=dev, dtype=torch.float64)
        num_rows = int(w_fp8.shape[0])
        scale_1d = w_scale.reshape(-1)

        fold_w = torch.empty((num_rows, self.markov_rank), dtype=dt, device=dev)
        fold_b = torch.empty((num_rows,), dtype=dt, device=dev)
        for start in range(0, num_rows, 4096):
            end = min(num_rows, start + 4096)
            chunk = w_fp8[start:end]
            if chunk.dtype == torch.uint8:
                chunk = chunk.view(torch.float8_e4m3fn)
            sc64 = scale_1d[start:end].to(device=dev, dtype=torch.float64).unsqueeze(-1)
            head64 = chunk.to(device=dev, dtype=torch.float32).to(dtype=torch.float64) * sc64
            fold_w[start:end].copy_((head64 @ proj64).to(dtype=dt))
            fold_b[start:end].copy_((head64 @ bias64).to(dtype=dt))

        self._fold_weight = fold_w
        self._fold_bias = fold_b
        self.refresh_rnn_bias()

    def refresh_rnn_bias(self) -> None:
        self._rnn_bias_fp32 = self.rnn_proj_bias.detach().to(dtype=torch.float32)
        r2 = 2 * self.markov_rank
        self._w_dyn_fp32_t = self.rnn_proj_weight[:, :r2].detach().float().t().contiguous()
        self._w_ctx_fp32_t = self.rnn_proj_weight[:, r2:].detach().float().t().contiguous()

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
        if (
            self._rnn_bias_fp32 is None
            or self._w_ctx_fp32_t is None
            or self._rnn_bias_fp32.device != draft_hidden.device
        ):
            self.refresh_rnn_bias()
        assert self._rnn_bias_fp32 is not None and self._w_ctx_fp32_t is not None
        f_exp = f_rnn.unsqueeze(1).expand(bsz, steps, width)
        inputs = torch.cat((draft_hidden, f_exp), dim=-1).reshape(bsz * steps, 2 * width)
        out = torch.addmm(
            self._rnn_bias_fp32,
            inputs.float(),
            self._w_ctx_fp32_t,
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
        return self.step_static(
            state,
            prev_tokens,
            static_ctx,
            valid_vocab_size=None,
            lm_head_fallback=lm_head_fallback,
        )

    def step_static(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        static_ctx: torch.Tensor,
        *,
        valid_vocab_size: int | None = None,
        lm_head_fallback: Any = None,
        base_logits_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe recurrent Markov step with optional valid_vocab_size slice."""
        if self._w_dyn_fp32_t is None or self._w_dyn_fp32_t.device != state.device:
            self.refresh_rnn_bias()
        assert self._w_dyn_fp32_t is not None
        prev_emb = self.markov_w1(prev_tokens.long())
        dyn_in = torch.cat((state, prev_emb), dim=-1)
        raw = torch.addmm(static_ctx, dyn_in.float(), self._w_dyn_fp32_t)
        new_state, latent = _markov_gate(raw, state)

        if self._fold_weight is not None and self._fold_bias is not None:
            lat = latent.to(dtype=self._fold_weight.dtype)
            if valid_vocab_size is not None and valid_vocab_size < int(self._fold_weight.shape[0]):
                fw = self._fold_weight[:valid_vocab_size]
                fb = self._fold_bias[:valid_vocab_size]
            else:
                fw = self._fold_weight
                fb = self._fold_bias
            if (
                lat.is_cuda
                and fw.is_cuda
                and lat.dtype == torch.bfloat16
                and fw.dtype == torch.bfloat16
                and 1 <= int(lat.shape[0]) <= 8
                and int(fw.shape[0]) >= 16384
            ):
                bias = _bf16_linear_fast(lat, fw, fb)
            else:
                bias = torch.addmm(fb, lat, fw.T)
            if base_logits_out is not None:
                base_logits_out.add_(bias)
                return new_state, base_logits_out
            return new_state, bias

        if lm_head_fallback is None:
            raise RuntimeError("Markov head has no folded LM head and no lm_head_fallback provided")
        h_delta = F.linear(
            latent.to(dtype=self.hidden_out_weight.dtype),
            self.hidden_out_weight,
            self.hidden_out_bias,
        )
        bias = _apply_lm_head_valid(
            lm_head_fallback,
            h_delta,
            valid_vocab_size=valid_vocab_size,
            out_dtype=state.dtype,
        )
        if base_logits_out is not None:
            base_logits_out.add_(bias)
            return new_state, base_logits_out
        return new_state, bias

    def step_static_shortlist(
        self,
        state: torch.Tensor,
        prev_tokens: torch.Tensor,
        static_ctx: torch.Tensor,
        top_vals: torch.Tensor,
        top_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe recurrent Markov step evaluated only over top-S base logit candidates.

        Avoids scanning the full [V, r] folded weight table during greedy drafting by gathering
        only the S candidate rows indicated by ``top_idx`` [B, S] and returning (new_state, tok_ids).
        """
        if self._w_dyn_fp32_t is None or self._w_dyn_fp32_t.device != state.device:
            self.refresh_rnn_bias()
        assert self._w_dyn_fp32_t is not None
        assert self._fold_weight is not None and self._fold_bias is not None
        prev_emb = self.markov_w1(prev_tokens.long())
        dyn_in = torch.cat((state, prev_emb), dim=-1)
        raw = torch.addmm(static_ctx, dyn_in.float(), self._w_dyn_fp32_t)
        new_state, latent = _markov_gate(raw, state)

        fw = self._fold_weight
        fb = self._fold_bias
        lat = latent.to(dtype=fw.dtype)
        bsz = int(lat.shape[0])
        if bsz == 1:
            idx_1d = top_idx[0]
            fw_sub = F.embedding(idx_1d, fw)
            fb_sub = fb.index_select(0, idx_1d)
            base_plus_fb = top_vals[0].to(dtype=fw.dtype) + fb_sub
            scores = torch.addmm(base_plus_fb.unsqueeze(0), lat, fw_sub.T)
        else:
            fw_sub = F.embedding(top_idx, fw)
            fb_sub = fb.index_select(0, top_idx.reshape(-1)).view_as(top_idx)
            base_plus_fb = top_vals.to(dtype=fw.dtype) + fb_sub
            scores = torch.baddbmm(
                base_plus_fb.unsqueeze(-1), fw_sub, lat.unsqueeze(-1)
            ).squeeze(-1)

        best_pos = torch.argmax(scores, dim=-1, keepdim=True)
        tok_ids = top_idx.gather(-1, best_pos).squeeze(-1)
        return new_state, tok_ids


def _extract_weight_tensor(mod_or_tensor: Any) -> torch.Tensor | None:
    if isinstance(mod_or_tensor, torch.Tensor):
        return mod_or_tensor
    w = getattr(mod_or_tensor, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_floating_point():
        return w
    return None


def _extract_fp8_lm_head(
    lm_head: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Return (w_fp8, w_scale, bias) if lm_head carries per-row FP8 weights, else None."""
    if (
        isinstance(lm_head, tuple)
        and len(lm_head) == 2
        and isinstance(lm_head[0], torch.Tensor)
        and isinstance(lm_head[1], torch.Tensor)
        and lm_head[0].ndim == 2
        and lm_head[1].ndim in (1, 2)
        and lm_head[0].dtype in (torch.float8_e4m3fn, torch.uint8)
    ):
        return lm_head[0], lm_head[1], None

    w_fp8 = getattr(lm_head, "fp8_weight", None)
    w_scale = getattr(lm_head, "fp8_scale", None)
    if (
        isinstance(w_fp8, torch.Tensor)
        and isinstance(w_scale, torch.Tensor)
        and w_fp8.ndim == 2
        and w_scale.ndim in (1, 2)
    ):
        bias = getattr(lm_head, "bias", None)
        return w_fp8, w_scale, bias if isinstance(bias, torch.Tensor) else None

    w_fp8 = getattr(lm_head, "w_fp8", None)
    w_scale = getattr(lm_head, "w_scale", None)
    if (
        isinstance(w_fp8, torch.Tensor)
        and isinstance(w_scale, torch.Tensor)
        and w_fp8.ndim == 2
        and w_scale.ndim in (1, 2)
    ):
        bias = getattr(lm_head, "bias", None)
        return w_fp8, w_scale, bias if isinstance(bias, torch.Tensor) else None

    return None


def _apply_lm_head(lm_head: Any, hidden: torch.Tensor) -> torch.Tensor:
    if _extract_fp8_lm_head(lm_head) is not None:
        return _apply_lm_head_valid(lm_head, hidden)
    if isinstance(lm_head, torch.Tensor):
        h = hidden.to(device=lm_head.device, dtype=lm_head.dtype)
        return F.linear(h, lm_head)
    if isinstance(lm_head, nn.Linear):
        w = lm_head.weight
        b = lm_head.bias
        h = hidden.to(device=w.device, dtype=w.dtype)
        return F.linear(h, w, b)
    return lm_head(hidden)


def _bf16_linear_fast(
    h: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use fused CUDA BF16 GEMV for small M (1..8); fall back to F.linear otherwise."""
    if (
        h.is_cuda
        and w.is_cuda
        and h.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and h.ndim in (2, 3)
    ):
        m_rows = int(h.shape[0]) if h.ndim == 2 else int(h.shape[0] * h.shape[1])
        if 1 <= m_rows <= 8:
            try:
                from .cuda_ext._ops_inkling import (
                    has_inkling_engine_ops,
                    inkling_bf16_gemv_fused,
                )
            except Exception:
                has_inkling_engine_ops = None
                inkling_bf16_gemv_fused = None
            if (
                has_inkling_engine_ops is not None
                and inkling_bf16_gemv_fused is not None
                and has_inkling_engine_ops()
            ):
                h_2d = h.reshape(m_rows, int(h.shape[-1]))
                out_2d = inkling_bf16_gemv_fused(h_2d, w, bias=b)
                return out_2d.view(*h.shape[:-1], int(w.shape[0]))
    return F.linear(h, w, b)


def _fp8_linear_fast(
    h: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    b: torch.Tensor | None = None,
    *,
    dense_fallback_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply per-row FP8 linear via inkling_fp8_gemv_fused with graceful fallback."""
    h_dev = h if h.device == w_fp8.device else h.to(device=w_fp8.device)
    scale_1d = w_scale.reshape(-1)
    if scale_1d.device != h_dev.device:
        scale_1d = scale_1d.to(device=h_dev.device)

    try:
        from .cuda_ext import _ops_inkling as _ops_mod

        fp8_gemv_fn = getattr(_ops_mod, "inkling_fp8_gemv_fused", None)
        has_ops_fn = getattr(_ops_mod, "has_inkling_engine_ops", None)
    except Exception:
        fp8_gemv_fn = None
        has_ops_fn = None

    if callable(fp8_gemv_fn):
        allow_call = (
            (not h_dev.is_cuda)
            or (dense_fallback_w is None)
            or (not callable(has_ops_fn))
            or bool(has_ops_fn())
        )
        if allow_call:
            h_2d = h_dev.reshape(-1, int(h_dev.shape[-1]))
            try:
                if b is not None:
                    out_2d = fp8_gemv_fn(h_2d, w_fp8, scale_1d, bias=b)
                else:
                    out_2d = fp8_gemv_fn(h_2d, w_fp8, scale_1d)
                return out_2d.view(*h_dev.shape[:-1], int(w_fp8.shape[0]))
            except TypeError:
                try:
                    out_2d = fp8_gemv_fn(h_2d, w_fp8, scale_1d)
                    out = out_2d.view(*h_dev.shape[:-1], int(w_fp8.shape[0]))
                    if b is not None:
                        out = out + b.to(device=out.device, dtype=out.dtype)
                    return out
                except Exception:
                    pass
            except Exception:
                pass

    if dense_fallback_w is not None and h_dev.is_cuda and dense_fallback_w.is_cuda:
        h_dense = (
            h_dev
            if h_dev.dtype == dense_fallback_w.dtype
            else h_dev.to(dtype=dense_fallback_w.dtype)
        )
        return _bf16_linear_fast(h_dense, dense_fallback_w, b)

    w_raw = w_fp8.view(torch.float8_e4m3fn) if w_fp8.dtype == torch.uint8 else w_fp8
    w_f = w_raw.to(dtype=h_dev.dtype)
    out = F.linear(h_dev, w_f).float() * scale_1d.float()
    if b is not None:
        out = out + b.to(device=h_dev.device, dtype=torch.float32)
    return out.to(dtype=h_dev.dtype)


def _apply_lm_head_valid(
    lm_head: Any,
    hidden: torch.Tensor,
    *,
    valid_vocab_size: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply shared LM head with zero-copy leading vocab slice when valid_vocab_size < padded."""
    fp8_info = _extract_fp8_lm_head(lm_head)
    if fp8_info is not None:
        w_fp8_full, w_scale_full, b_full = fp8_info
        dense_w_full = _extract_weight_tensor(lm_head)
        n_full = int(w_fp8_full.shape[0])
        slice_after = False
        if valid_vocab_size is not None and valid_vocab_size < n_full:
            pad_v = ((int(valid_vocab_size) + 15) // 16) * 16
            if pad_v <= n_full and (b_full is None or int(b_full.shape[0]) >= pad_v):
                w_fp8 = w_fp8_full[:pad_v]
                w_scale = w_scale_full[:pad_v]
                b = None if b_full is None else b_full[:pad_v]
                dense_w = None if dense_w_full is None else dense_w_full[:pad_v]
                slice_after = pad_v != int(valid_vocab_size)
            else:
                w_fp8 = w_fp8_full[:valid_vocab_size]
                w_scale = w_scale_full[:valid_vocab_size]
                b = None if b_full is None else b_full[:valid_vocab_size]
                dense_w = None if dense_w_full is None else dense_w_full[:valid_vocab_size]
        else:
            w_fp8 = w_fp8_full
            w_scale = w_scale_full
            b = b_full
            dense_w = dense_w_full
        out = _fp8_linear_fast(hidden, w_fp8, w_scale, b, dense_fallback_w=dense_w)
        if slice_after and valid_vocab_size is not None:
            out = out[..., :valid_vocab_size]
    elif isinstance(lm_head, torch.Tensor):
        w = (
            lm_head[:valid_vocab_size]
            if (valid_vocab_size is not None and valid_vocab_size < int(lm_head.shape[0]))
            else lm_head
        )
        h = hidden if (hidden.device == w.device and hidden.dtype == w.dtype) else hidden.to(device=w.device, dtype=w.dtype)
        out = _bf16_linear_fast(h, w)
    elif isinstance(lm_head, nn.Linear):
        w_full = lm_head.weight
        b_full = lm_head.bias
        if valid_vocab_size is not None and valid_vocab_size < int(w_full.shape[0]):
            w = w_full[:valid_vocab_size]
            b = None if b_full is None else b_full[:valid_vocab_size]
        else:
            w = w_full
            b = b_full
        h = hidden if (hidden.device == w.device and hidden.dtype == w.dtype) else hidden.to(device=w.device, dtype=w.dtype)
        out = _bf16_linear_fast(h, w, b)
    else:
        out = lm_head(hidden)
        if valid_vocab_size is not None and valid_vocab_size < int(out.shape[-1]):
            out = out[..., :valid_vocab_size]
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(dtype=out_dtype)
    return out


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
        if rng is not None and probs.device.type != rng.device.type:
            sampled_cpu = torch.multinomial(probs.detach().cpu(), num_samples=1, generator=rng)
            tokens = sampled_cpu.squeeze(-1).to(device=probs.device)
        else:
            tokens = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
        return tokens, probs

    probs = torch.softmax(scaled, dim=-1)
    if rng is not None and scaled.device.type != rng.device.type:
        exp_noise = (
            torch.empty(scaled.shape, dtype=torch.float32, device=rng.device)
            .exponential_(1.0, generator=rng)
            .to(device=scaled.device)
        )
    else:
        exp_noise = torch.empty_like(scaled).exponential_(1.0, generator=rng)
    exp_noise.clamp_min_(1e-12).log_()
    tokens = torch.argmax(scaled - exp_noise, dim=-1)
    return tokens, probs


def _sample_from_logits_gpu(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: torch.Generator | None = None,
    return_probs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Zero-host-sync device-resident sampling from [B, V] logits.

    Uses exact Gumbel-max sampling when ``top_p >= 1.0`` (mathematically identical to
    multinomial(softmax(logits / T)) without slow multinomial over V=200k or fallback
    allocations) and skips softmax entirely when ``return_probs=False``.
    """
    logits_f = logits.to(dtype=torch.float32, copy=True)
    logits_f.nan_to_num_(nan=0.0, posinf=30.0, neginf=-30.0)
    if temperature <= 0.0:
        tokens = torch.argmax(logits_f, dim=-1)
        probs = torch.softmax(logits_f, dim=-1) if return_probs else None
        return tokens, probs

    if rng is not None and logits_f.device.type != rng.device.type:
        raise ValueError(
            f"rng device ({rng.device}) must match drafter device ({logits_f.device}) "
            "for zero-host-sync draft_block_gpu"
        )

    temp = float(temperature)
    if temp != 1.0:
        logits_f.div_(temp)

    if 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits_f, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < float(top_p)
        keep[:, 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probs = torch.zeros_like(logits_f)
        probs.scatter_(-1, sorted_idx, filtered)
        probs.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        probs.clamp_min_(0.0)
        row_sum = probs.sum(dim=-1, keepdim=True)
        valid_row = row_sum.squeeze(-1) > 0.0
        probs.div_(row_sum.clamp_min(1e-12))
        probs[:, 0] = torch.where(valid_row, probs[:, 0], torch.ones_like(probs[:, 0]))
        tokens = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
        return tokens, (probs if return_probs else None)

    probs_out: torch.Tensor | None = None
    if return_probs:
        probs_out = torch.softmax(logits_f, dim=-1)
        probs_out.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        probs_out.clamp_min_(0.0)
        row_sum = probs_out.sum(dim=-1, keepdim=True)
        valid_row = row_sum.squeeze(-1) > 0.0
        probs_out.div_(row_sum.clamp_min(1e-12))
        probs_out[:, 0] = torch.where(
            valid_row, probs_out[:, 0], torch.ones_like(probs_out[:, 0])
        )

    exp_noise = torch.empty_like(logits_f).exponential_(1.0, generator=rng)
    exp_noise.clamp_min_(1e-12).log_()
    logits_f.sub_(exp_noise)
    tokens = torch.argmax(logits_f, dim=-1)
    return tokens, probs_out


def _get_softcap_gumbel_sample_op() -> Any | None:
    """Return the compiled CUDA mate_cuda_softcap_gumbel_sample op if available."""
    try:
        from .cuda_ext._build import _use_direct_ext, get_cuda_ext, is_available

        if not (_use_direct_ext() and is_available()):
            return None
        ext = get_cuda_ext()
        fn = getattr(ext, "mate_cuda_softcap_gumbel_sample", None)
        return fn if callable(fn) else None
    except Exception:
        return None


def _softcap_gumbel_sample(
    logits_in: torch.Tensor,
    *,
    softcap: float,
    temperature: float,
    seed: int,
    step_counter: torch.Tensor,
    out_tokens: torch.Tensor,
    out_softcapped_logits: torch.Tensor,
    inv_temp_gpu: torch.Tensor | None = None,
) -> bool:
    """Fused 1-pass softcap + Gumbel-max sampler with clean PyTorch fallback.

    Writes softcapped logits into ``out_softcapped_logits`` and sampled token IDs into
    ``out_tokens`` in place, advancing ``step_counter`` by 1. Returns True when the
    zero-allocation CUDA kernel was invoked and False on the PyTorch fallback path.
    """
    if logits_in.is_cuda and out_softcapped_logits.is_cuda and out_tokens.is_cuda:
        fn = _get_softcap_gumbel_sample_op()
        if fn is not None:
            fn(
                logits_in,
                float(softcap),
                float(temperature),
                int(seed),
                step_counter,
                out_tokens,
                out_softcapped_logits,
                inv_temp_gpu,
            )
            return True

    if softcap > 0.0:
        cap = float(softcap)
        step_f = logits_in.to(dtype=torch.float32, copy=True)
        step_f.nan_to_num_(nan=0.0)
        step_f.div_(cap).tanh_().mul_(cap)
        out_softcapped_logits.copy_(step_f)
    else:
        out_softcapped_logits.copy_(logits_in)

    scaled = out_softcapped_logits.to(dtype=torch.float32, copy=True)
    scaled.nan_to_num_(nan=-1e30, posinf=1e30, neginf=-1e30)
    if inv_temp_gpu is not None:
        scaled.mul_(inv_temp_gpu.to(device=scaled.device, dtype=torch.float32).reshape(1, 1))
    else:
        temp = float(temperature)
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if temp != 1.0:
            scaled.div_(temp)

    gen: torch.Generator | None = None
    if not scaled.is_cuda:
        step_val = int(step_counter.reshape(-1)[0].item())
        gen = torch.Generator(device=scaled.device)
        mixed = (
            int(seed) * 0x9E3779B97F4A7C15 + step_val * 0xBF58476D1CE4E5B9
        ) & 0x7FFFFFFFFFFFFFFF
        gen.manual_seed(mixed)
    exp_noise = torch.empty_like(scaled).exponential_(1.0, generator=gen)
    exp_noise.clamp_min_(1e-12).log_()
    scaled.sub_(exp_noise)
    out_tokens.copy_(torch.argmax(scaled, dim=-1))
    step_counter.add_(1)
    return False


DEFAULT_DRAFT_GRAPH_BATCH_SIZES: tuple[int, ...] = (1, 8, 32, 48, 64)


@dataclass
class _StaticDraftBuffers:
    """Pre-allocated static device buffers and optional CUDA Graphs for block drafting."""

    batch_size: int
    block_len: int
    num_draft_tokens: int
    max_ctx_len: int
    pool_block_len: int
    in_taps: torch.Tensor
    in_anchor_ids: torch.Tensor
    in_pos_t: torch.Tensor
    in_inv_temp: torch.Tensor
    in_step_counter: torch.Tensor
    work_pos_t: torch.Tensor
    draft_offsets: torch.Tensor
    ctx_slot_idx: torch.Tensor
    mask_global: torch.Tensor
    mask_local: torch.Tensor
    mask_local_lo: torch.Tensor
    block_x: torch.Tensor
    draft_pos_2d: torch.Tensor
    markov_state: torch.Tensor
    prev_tokens: torch.Tensor
    buf_base_logits: torch.Tensor
    buf_static_ctx: torch.Tensor
    out_draft_ids: torch.Tensor
    out_draft_logits: torch.Tensor
    in_block_taps: torch.Tensor | None = None
    in_block_pos: torch.Tensor | None = None
    in_crop_seq_lens: torch.Tensor | None = None
    graph_greedy: Any = None
    graph_greedy_with_tap: Any = None
    graph_greedy_with_block_tap: Any = None
    graph_backbone: Any = None
    graph_backbone_with_tap: Any = None
    graph_backbone_with_block_tap: Any = None
    graph_stochastic: Any = None
    graph_stochastic_with_tap: Any = None
    graph_stochastic_with_block_tap: Any = None
    captured_on_cuda: bool = False
    include_tap_ingest: bool = False
    include_block_tap_ingest: bool = False
    greedy_materialize_logits: bool = True
    markov_shortlist_k: int = 0


class InklingMtpDrafter(nn.Module):
    """Pretrained DFlare + Markov Head (DSpark) drafter for thinkingmachines/Inkling-2-Mini."""

    def __init__(
        self,
        config: InklingMtpConfig,
        *,
        embed_weight: torch.Tensor | nn.Embedding,
        lm_head: torch.Tensor | nn.Module | tuple[torch.Tensor, torch.Tensor],
        embed_norm: nn.Module | torch.Tensor | bool | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        markov_shortlist_k: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.markov_shortlist_k: int = int(
            config.markov_shortlist_k if markov_shortlist_k is None else markov_shortlist_k
        )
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
        self._gpu_seq_lens: torch.Tensor | None = None
        self._ctx_len_dirty: bool = False

        # Shared static KV pool and captured CUDA Graphs per (B, block_len, K).
        self._static_k_pool: list[torch.Tensor] = []
        self._static_v_pool: list[torch.Tensor] = []
        self._static_f_rnn_pool: torch.Tensor | None = None
        self._static_seq_lens_pool: torch.Tensor | None = None
        self._static_arange_pool: torch.Tensor | None = None
        self._static_crop_scratch: torch.Tensor | None = None
        self._static_pool_max_batch: int = 0
        self._static_pool_max_ctx: int = 0
        self._static_pool_max_block: int = 0
        self._draft_graphs: dict[tuple[int, int, int], _StaticDraftBuffers] = {}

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
        if self._ctx_len_dirty and self._gpu_seq_lens is not None:
            self._ctx_len = int(self._gpu_seq_lens[0].item())
            self._ctx_len_dirty = False
        return self._ctx_len

    @property
    def seq_lens_gpu(self) -> torch.Tensor | None:
        """Return device-resident [B] sequence lengths tensor without host sync."""
        return self._gpu_seq_lens

    @property
    def default_num_draft_tokens(self) -> int:
        return self.config.default_num_draft_tokens

    @property
    def device(self) -> torch.device:
        return self.mask_embed.device

    @property
    def dtype(self) -> torch.dtype:
        return self.mask_embed.dtype

    def _resolve_markov_shortlist_k(
        self,
        batch_size: int,
        *,
        write_logits: bool,
        explicit_k: int | None = None,
    ) -> int:
        """Resolve effective top-S Markov shortlist size (0 disables shortlist)."""
        if write_logits:
            return 0
        valid_v = self.config.vocab_size
        cfg_k = int(self.markov_shortlist_k if explicit_k is None else explicit_k)
        if cfg_k < 0:
            return 0
        if cfg_k > 0:
            return cfg_k if cfg_k < valid_v else 0
        if self.device.type == "cuda" and valid_v > 16384:
            auto_k = 4096 if batch_size <= 8 else 2048
            return auto_k if auto_k < valid_v else 0
        return 0

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_shared_lm_head":
            old = self.__dict__.get("_shared_lm_head", None)
            object.__setattr__(self, "_shared_lm_head", value)
            if old is not value and "_draft_graphs" in self.__dict__:
                self._draft_graphs.clear()
            return
        super().__setattr__(name, value)

    @torch.no_grad()
    def _fold_shared_lm_head(self) -> None:
        if "_draft_graphs" in self.__dict__ and self._draft_graphs:
            self._draft_graphs.clear()
        lm_w = _extract_weight_tensor(self._shared_lm_head)
        if lm_w is not None:
            self.markov_head.fold_lm_head(lm_w)
            return
        fp8_info = _extract_fp8_lm_head(self._shared_lm_head)
        if fp8_info is not None:
            w_fp8, w_scale, _ = fp8_info
            self.markov_head.fold_lm_head_fp8(w_fp8, w_scale, out_dtype=self.dtype)

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        """Recompute softmax fuse_alpha and fold markov_head.hidden_out into lm_head."""
        if "_draft_graphs" in self.__dict__:
            self._draft_graphs.clear()
        self.fuse_alpha.copy_(torch.softmax(self.fuse_weight.float(), dim=-1))
        self.markov_head.refresh_rnn_bias()
        self._fold_shared_lm_head()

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
        lm_head: torch.Tensor | nn.Module | tuple[torch.Tensor, torch.Tensor],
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
        markov_shortlist_k: int = 0,
    ) -> InklingMtpDrafter:
        """Load pretrained Inkling-2-Mini mtp_drafter.safetensors or mtp.safetensors (file or directory)."""
        p = Path(path)
        cfg_json_path: Path | None = None
        if p.is_dir():
            cand_drafter = p / "mtp_drafter.safetensors"
            cand_mtp = p / "mtp.safetensors"
            if cand_drafter.is_file():
                weights_path = cand_drafter
            elif cand_mtp.is_file():
                weights_path = cand_mtp
            else:
                weights_path = cand_mtp
            cand_cfg = p / "config.json"
            if cand_cfg.is_file():
                cfg_json_path = cand_cfg
        else:
            weights_path = p
            cand_cfg = p.parent / "config.json"
            if cand_cfg.is_file():
                cfg_json_path = cand_cfg

        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Neither mtp_drafter.safetensors nor mtp.safetensors found at {p}"
            )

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
            markov_shortlist_k=int(markov_shortlist_k),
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
            markov_shortlist_k=int(markov_shortlist_k),
        )
        drafter.load_mtp_state_dict(state_dict)
        if quantize_4bit:
            drafter.quantize_backbone_4bit_()
        drafter.eval()
        return drafter

    from_pretrained = from_safetensors

    def reset(self) -> None:
        """Clear incremental context KV caches and recurrent context history.

        Preserves any pre-allocated static KV pool and captured CUDA Graphs so they remain
        valid across requests without re-capture.
        """
        self._ctx_k_bufs = [None] * self.config.num_hidden_layers
        self._ctx_v_bufs = [None] * self.config.num_hidden_layers
        self._f_rnn_buf = None
        self._gpu_seq_lens = None
        self._ctx_len = 0
        self._ctx_len_dirty = False
        self._ctx_batch_size = 0
        if self._static_seq_lens_pool is not None:
            self._static_seq_lens_pool.zero_()

    @torch.no_grad()
    def reset_gpu(self) -> None:
        """Zero-host-sync O(1) reset of GPU-resident context sequence lengths."""
        if self._static_seq_lens_pool is not None:
            self._static_seq_lens_pool.zero_()
        if self._gpu_seq_lens is not None:
            self._gpu_seq_lens.zero_()
        for st in self._draft_graphs.values():
            st.in_step_counter.zero_()
        self._ctx_len = 0
        self._ctx_len_dirty = False

    def crop(self, seq_len: int) -> None:
        """Roll back the incremental context KV cache and f_rnn history to seq_len in O(1)."""
        target = max(0, int(seq_len))
        if self._gpu_seq_lens is not None:
            self._gpu_seq_lens.clamp_(max=target)
        if self._ctx_len_dirty:
            self._ctx_len = target
            self._ctx_len_dirty = False
        elif target < self._ctx_len:
            self._ctx_len = target

    @torch.no_grad()
    def crop_gpu(self, new_seq_lens_gpu: torch.Tensor) -> torch.Tensor:
        """GPU-resident O(1) KV cache rollback accepting [B] (or scalar) seq_lens with zero host sync."""
        if not isinstance(new_seq_lens_gpu, torch.Tensor):
            raise TypeError(
                f"crop_gpu expects a torch.Tensor, got {type(new_seq_lens_gpu).__name__}"
            )
        seq_t = new_seq_lens_gpu.detach()
        if seq_t.device != self.device:
            seq_t = seq_t.to(device=self.device, non_blocking=True)

        if self._gpu_seq_lens is not None:
            bsz = int(self._gpu_seq_lens.shape[0])
        elif self._ctx_batch_size > 0:
            bsz = self._ctx_batch_size
            if self._static_seq_lens_pool is not None and self._static_pool_max_batch >= bsz:
                self._gpu_seq_lens = self._static_seq_lens_pool[:bsz]
                self._gpu_seq_lens.fill_(self._ctx_len)
            else:
                self._gpu_seq_lens = torch.full(
                    (bsz,), self._ctx_len, dtype=torch.long, device=self.device
                )
        else:
            bsz = 1 if seq_t.ndim == 0 else int(seq_t.shape[0])
            if self._static_seq_lens_pool is not None and self._static_pool_max_batch >= bsz:
                self._gpu_seq_lens = self._static_seq_lens_pool[:bsz]
                self._gpu_seq_lens.zero_()
            else:
                self._gpu_seq_lens = torch.zeros((bsz,), dtype=torch.long, device=self.device)
            self._ctx_batch_size = bsz

        if seq_t.ndim == 0:
            seq_b = seq_t.expand(bsz)
        elif seq_t.ndim == 1 and int(seq_t.shape[0]) == 1 and bsz > 1:
            seq_b = seq_t.expand(bsz)
        elif seq_t.ndim == 1 and int(seq_t.shape[0]) == bsz:
            seq_b = seq_t
        else:
            raise ValueError(
                f"crop_gpu expected shape ({bsz},), (1,), or (), got {tuple(seq_t.shape)}"
            )

        if self._static_crop_scratch is not None and int(self._static_crop_scratch.shape[0]) >= bsz:
            scratch = self._static_crop_scratch[:bsz]
            scratch.copy_(seq_b)
            scratch.clamp_(min=0)
            torch.minimum(self._gpu_seq_lens, scratch, out=self._gpu_seq_lens)
        else:
            seq_l = seq_b.to(dtype=torch.long).clamp(min=0)
            torch.minimum(self._gpu_seq_lens, seq_l, out=self._gpu_seq_lens)

        self._ctx_len_dirty = True
        return self._gpu_seq_lens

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
                normed.append(t if (t.device == dev and t.dtype == dt) else t.to(device=dev, dtype=dt))
            return torch.stack(normed, dim=2)

        if not isinstance(tapped_hiddens, torch.Tensor):
            raise TypeError(f"Unsupported tapped_hiddens type: {type(tapped_hiddens).__name__}")

        x = (
            tapped_hiddens
            if (tapped_hiddens.device == dev and tapped_hiddens.dtype == dt)
            else tapped_hiddens.to(device=dev, dtype=dt)
        )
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

    def _bind_ctx_views_to_static_pool(self, batch_size: int, *, zero_seq_lens: bool = False) -> None:
        """Bind _ctx_k_bufs/_ctx_v_bufs/_f_rnn_buf/_gpu_seq_lens to views of the shared static pool."""
        assert self._static_f_rnn_pool is not None
        assert self._static_seq_lens_pool is not None
        max_ctx = self._static_pool_max_ctx
        for i in range(self.config.num_hidden_layers):
            self._ctx_k_bufs[i] = self._static_k_pool[i][:batch_size, :, :max_ctx, :]
            self._ctx_v_bufs[i] = self._static_v_pool[i][:batch_size, :, :max_ctx, :]
        self._f_rnn_buf = self._static_f_rnn_pool[:batch_size]
        self._gpu_seq_lens = self._static_seq_lens_pool[:batch_size]
        if zero_seq_lens:
            self._gpu_seq_lens.zero_()
        self._ctx_batch_size = batch_size

    def _ensure_static_pool(
        self,
        batch_size: int,
        max_ctx_len: int,
        block_len: int,
    ) -> bool:
        """Ensure shared static KV/f_rnn pools cover (batch_size, max_ctx_len, block_len).

        Returns True if the pool was newly allocated or grown (requiring graph rebind).
        """
        req_b = max(1, int(batch_size))
        req_ctx = max(1, int(max_ctx_len))
        req_blk = max(self.config.block_size, int(block_len))

        if (
            self._static_pool_max_batch >= req_b
            and self._static_pool_max_ctx >= req_ctx
            and self._static_pool_max_block >= req_blk
            and self._static_f_rnn_pool is not None
            and self._static_f_rnn_pool.device == self.device
            and self._static_f_rnn_pool.dtype == self.dtype
        ):
            self.rope.ensure_capacity(
                self._static_pool_max_ctx + self._static_pool_max_block + 16, self.device
            )
            return False

        new_b = max(req_b, self._static_pool_max_batch)
        new_ctx = max(req_ctx, self._static_pool_max_ctx)
        new_blk = max(req_blk, self._static_pool_max_block)

        dev = self.device
        dt = self.dtype
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim
        h = self.config.hidden_size
        n_layers = self.config.num_hidden_layers

        new_k_pool = [
            torch.zeros((new_b, n_kv, new_ctx + new_blk, hd), dtype=dt, device=dev)
            for _ in range(n_layers)
        ]
        new_v_pool = [
            torch.zeros((new_b, n_kv, new_ctx + new_blk, hd), dtype=dt, device=dev)
            for _ in range(n_layers)
        ]
        new_f_rnn = torch.zeros((new_b, new_ctx, h), dtype=dt, device=dev)
        new_seq_lens = torch.zeros((new_b,), dtype=torch.long, device=dev)
        new_arange = torch.arange(new_ctx, dtype=torch.long, device=dev)
        new_crop_scratch = torch.zeros((new_b,), dtype=torch.long, device=dev)

        # Preserve any existing context from either the previous static pool or eager buffers.
        if self._ctx_batch_size > 0 and self._f_rnn_buf is not None:
            copy_b = min(self._ctx_batch_size, new_b)
            old_cap = int(self._f_rnn_buf.shape[1])
            copy_len = min(old_cap, new_ctx)
            if copy_len > 0:
                new_f_rnn[:copy_b, :copy_len, :].copy_(self._f_rnn_buf[:copy_b, :copy_len, :])
                for i in range(n_layers):
                    old_k = self._ctx_k_bufs[i]
                    old_v = self._ctx_v_bufs[i]
                    if old_k is not None and old_v is not None:
                        new_k_pool[i][:copy_b, :, :copy_len, :].copy_(
                            old_k[:copy_b, :, :copy_len, :]
                        )
                        new_v_pool[i][:copy_b, :, :copy_len, :].copy_(
                            old_v[:copy_b, :, :copy_len, :]
                        )
            if self._gpu_seq_lens is not None:
                new_seq_lens[:copy_b].copy_(self._gpu_seq_lens[:copy_b])
            elif self._ctx_len > 0:
                new_seq_lens[:copy_b].fill_(self._ctx_len)

        self._static_k_pool = new_k_pool
        self._static_v_pool = new_v_pool
        self._static_f_rnn_pool = new_f_rnn
        self._static_seq_lens_pool = new_seq_lens
        self._static_arange_pool = new_arange
        self._static_crop_scratch = new_crop_scratch
        self._static_pool_max_batch = new_b
        self._static_pool_max_ctx = new_ctx
        self._static_pool_max_block = new_blk

        self.rope.ensure_capacity(new_ctx + new_blk + 16, dev)

        if self._ctx_batch_size > 0 and self._ctx_batch_size <= new_b:
            self._bind_ctx_views_to_static_pool(self._ctx_batch_size, zero_seq_lens=False)

        return True

    def _ensure_ctx_capacity(self, batch_size: int, needed_len: int) -> None:
        if self._ctx_batch_size != batch_size:
            self.reset()
            self._ctx_batch_size = batch_size

        # Reuse shared static KV pool whenever it covers (batch_size, needed_len).
        if (
            self._static_pool_max_batch >= batch_size
            and self._static_pool_max_ctx >= needed_len
            and self._static_f_rnn_pool is not None
        ):
            if self._f_rnn_buf is None or self._f_rnn_buf.data_ptr() != self._static_f_rnn_pool.data_ptr():
                self._bind_ctx_views_to_static_pool(batch_size, zero_seq_lens=(self._ctx_len == 0))
            return

        cur_cap = 0 if self._f_rnn_buf is None else int(self._f_rnn_buf.shape[1])
        if cur_cap >= needed_len:
            return

        new_cap = max(256, 1 << (needed_len - 1).bit_length())
        dev = self.device
        dt = self.dtype
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim
        h = self.config.hidden_size

        new_f_rnn = torch.zeros((batch_size, new_cap, h), dtype=dt, device=dev)
        if self._f_rnn_buf is not None and self._ctx_len > 0:
            new_f_rnn[:, : self._ctx_len, :].copy_(self._f_rnn_buf[:, : self._ctx_len, :])
        self._f_rnn_buf = new_f_rnn

        for i in range(self.config.num_hidden_layers):
            new_k = torch.zeros((batch_size, n_kv, new_cap, hd), dtype=dt, device=dev)
            new_v = torch.zeros((batch_size, n_kv, new_cap, hd), dtype=dt, device=dev)
            old_k = self._ctx_k_bufs[i]
            old_v = self._ctx_v_bufs[i]
            if old_k is not None and old_v is not None and self._ctx_len > 0:
                new_k[:, :, : self._ctx_len, :].copy_(old_k[:, :, : self._ctx_len, :])
                new_v[:, :, : self._ctx_len, :].copy_(old_v[:, :, : self._ctx_len, :])
            self._ctx_k_bufs[i] = new_k
            self._ctx_v_bufs[i] = new_v

        if self._gpu_seq_lens is None or int(self._gpu_seq_lens.shape[0]) != batch_size:
            self._gpu_seq_lens = torch.full(
                (batch_size,), self._ctx_len, dtype=torch.long, device=dev
            )

    @torch.no_grad()
    def append_context(
        self,
        tapped_hiddens: Any,
        *,
        positions: torch.Tensor | None = None,
        expected_batch: int | None = None,
    ) -> int:
        """Incrementally project and append new committed target features to context KV cache."""
        if self._ctx_len_dirty and self._gpu_seq_lens is not None:
            self.append_context_gpu(
                tapped_hiddens,
                positions_gpu=positions,
                expected_batch=expected_batch,
            )
            return self.context_len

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
        if self._gpu_seq_lens is None or int(self._gpu_seq_lens.shape[0]) != bsz:
            self._gpu_seq_lens = torch.full(
                (bsz,), end_pos, dtype=torch.long, device=self.device
            )
        else:
            self._gpu_seq_lens.fill_(end_pos)
        self._ctx_len_dirty = False
        return self._ctx_len

    @torch.no_grad()
    def append_context_gpu(
        self,
        tapped_hiddens: Any,
        *,
        positions_gpu: torch.Tensor | None = None,
        expected_batch: int | None = None,
    ) -> torch.Tensor:
        """Zero-host-sync context KV append supporting heterogeneous per-batch seq_lens [B]."""
        targets = self._normalize_tapped_hiddens(tapped_hiddens, expected_batch=expected_batch)
        bsz, t_new, _, _ = targets.shape

        need_ctx = max(256, t_new * 2, self._static_pool_max_ctx)
        if self._static_pool_max_batch < bsz or self._static_pool_max_ctx < t_new:
            reallocated = self._ensure_static_pool(
                bsz, need_ctx, max(self.config.block_size, self._static_pool_max_block)
            )
            if reallocated and self._draft_graphs:
                self._recapture_registered_graphs()

        if self._ctx_batch_size != bsz or self._f_rnn_buf is None or self._gpu_seq_lens is None:
            zero_lens = self._ctx_batch_size != bsz
            self._bind_ctx_views_to_static_pool(bsz, zero_seq_lens=zero_lens)
            if zero_lens:
                self._ctx_len = 0
                self._ctx_len_dirty = False

        assert self._gpu_seq_lens is not None
        assert self._static_arange_pool is not None
        assert self._static_f_rnn_pool is not None
        if t_new == 0:
            return self._gpu_seq_lens

        max_ctx = self._static_pool_max_ctx
        if positions_gpu is None:
            offsets = self._static_arange_pool[:t_new]
            pos_2d = self._gpu_seq_lens.unsqueeze(1) + offsets.unsqueeze(0)
        else:
            p = positions_gpu.detach()
            if p.device != self.device:
                p = p.to(device=self.device, non_blocking=True)
            p = p.to(dtype=torch.long)
            if p.ndim == 1:
                pos_2d = p.unsqueeze(0).expand(bsz, t_new)
            elif p.ndim == 2:
                pos_2d = p
            else:
                raise ValueError(f"positions_gpu must be 1D or 2D, got shape {tuple(p.shape)}")

        pos_clamped = pos_2d.clamp(0, max_ctx - 1)
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim
        hidden = self.config.hidden_size
        chunk_t = max(1, 8192 // max(1, bsz)) if (bsz * t_new > 8192) else t_new

        for t0 in range(0, t_new, chunk_t):
            t1 = min(t_new, t0 + chunk_t)
            tg_c = targets[:, t0:t1]
            pc_c = pos_clamped[:, t0:t1]
            tc = t1 - t0
            idx_kv = pc_c.unsqueeze(1).unsqueeze(-1).expand(bsz, n_kv, tc, hd)

            for i, layer in enumerate(self.layers):
                assert isinstance(layer, InklingMtpLayer)
                ctx_i = _mix_rmsnorm(tg_c, self.fuse_alpha[i], layer.dflare_norm_weight, layer.eps)
                k_new, v_new = layer.self_attn.project_context_kv_static(ctx_i, pc_c, self.rope)
                self._static_k_pool[i][:bsz].scatter_(2, idx_kv, k_new)
                self._static_v_pool[i][:bsz].scatter_(2, idx_kv, v_new)

            f_rnn_new = _mix_rmsnorm(
                tg_c,
                self.fuse_alpha[-1],
                self.markov_head.dflare_norm_weight,
                self.markov_head.eps,
            )
            idx_h = pc_c.unsqueeze(-1).expand(bsz, tc, hidden)
            self._static_f_rnn_pool[:bsz].scatter_(1, idx_h, f_rnn_new)

        if positions_gpu is None:
            self._gpu_seq_lens.add_(t_new)
            if not self._ctx_len_dirty:
                self._ctx_len += t_new
        else:
            end_pos = pos_2d[:, -1] + 1
            torch.maximum(self._gpu_seq_lens, end_pos, out=self._gpu_seq_lens)
            self._ctx_len_dirty = True

        return self._gpu_seq_lens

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

    def _embed_anchor_static(self, anchor_ids: torch.Tensor) -> torch.Tensor:
        """Zero-host-sync anchor embedding that indexes [B] rows before dtype/device cast."""
        emb_src = self._shared_embed
        if isinstance(emb_src, torch.Tensor):
            ids_l = (
                anchor_ids
                if anchor_ids.device == emb_src.device
                else anchor_ids.to(device=emb_src.device)
            )
            emb = F.embedding(ids_l, emb_src)
            if emb.device != self.device or emb.dtype != self.dtype:
                emb = emb.to(device=self.device, dtype=self.dtype)
        elif isinstance(emb_src, nn.Embedding):
            ids_l = (
                anchor_ids
                if anchor_ids.device == emb_src.weight.device
                else anchor_ids.to(device=emb_src.weight.device)
            )
            emb = emb_src(ids_l)
            if emb.device != self.device or emb.dtype != self.dtype:
                emb = emb.to(device=self.device, dtype=self.dtype)
        else:
            emb = emb_src(anchor_ids)
            if emb.device != self.device or emb.dtype != self.dtype:
                emb = emb.to(device=self.device, dtype=self.dtype)

        norm_src = self._shared_embed_norm
        if norm_src is False:
            return emb
        if norm_src is None:
            return _rms_norm(emb, None, self.config.rms_norm_eps)
        if isinstance(norm_src, torch.Tensor):
            nw = (
                norm_src
                if (norm_src.device == self.device and norm_src.dtype == self.dtype)
                else norm_src.to(device=self.device, dtype=self.dtype)
            )
            return _rms_norm(emb, nw, self.config.rms_norm_eps)
        out = norm_src(emb)
        if out.device != self.device or out.dtype != self.dtype:
            out = out.to(device=self.device, dtype=self.dtype)
        return out

    def _allocate_static_draft_buffers(
        self,
        *,
        batch_size: int,
        block_len: int,
        num_draft_tokens: int,
        include_tap_ingest: bool,
        include_block_tap_ingest: bool = False,
        greedy_materialize_logits: bool = True,
        markov_shortlist_k: int = 0,
    ) -> _StaticDraftBuffers:
        dev = self.device
        dt = self.dtype
        max_ctx = self._static_pool_max_ctx
        pool_blk = self._static_pool_max_block
        total_kv = max_ctx + pool_blk
        hidden = self.config.hidden_size
        valid_v = self.config.vocab_size
        r = self.config.markov_rank

        mask_global = torch.zeros((batch_size, 1, 1, total_kv), dtype=torch.bool, device=dev)
        mask_local = torch.zeros((batch_size, 1, 1, total_kv), dtype=torch.bool, device=dev)
        mask_global[:, :, :, max_ctx : max_ctx + block_len] = True
        mask_local[:, :, :, max_ctx : max_ctx + block_len] = True

        in_block_taps: torch.Tensor | None = None
        in_block_pos: torch.Tensor | None = None
        in_crop_seq_lens: torch.Tensor | None = None
        if include_block_tap_ingest:
            in_block_taps = torch.zeros(
                (batch_size, block_len, self.config.num_taps, hidden),
                dtype=dt,
                device=dev,
            )
            in_block_pos = torch.zeros((batch_size, block_len), dtype=torch.long, device=dev)
            in_crop_seq_lens = torch.zeros((batch_size,), dtype=torch.long, device=dev)

        return _StaticDraftBuffers(
            batch_size=batch_size,
            block_len=block_len,
            num_draft_tokens=num_draft_tokens,
            max_ctx_len=max_ctx,
            pool_block_len=pool_blk,
            in_taps=torch.zeros((batch_size, 1, self.config.num_taps, hidden), dtype=dt, device=dev),
            in_anchor_ids=torch.zeros((batch_size,), dtype=torch.long, device=dev),
            in_pos_t=torch.zeros((batch_size,), dtype=torch.long, device=dev),
            in_inv_temp=torch.ones((1,), dtype=torch.float32, device=dev),
            in_step_counter=torch.zeros((1,), dtype=torch.int64, device=dev),
            work_pos_t=torch.zeros((batch_size,), dtype=torch.long, device=dev),
            draft_offsets=torch.arange(block_len, dtype=torch.long, device=dev).unsqueeze(0),
            ctx_slot_idx=torch.arange(max_ctx, dtype=torch.long, device=dev).unsqueeze(0),
            mask_global=mask_global,
            mask_local=mask_local,
            mask_local_lo=torch.zeros((batch_size, max_ctx), dtype=torch.bool, device=dev),
            block_x=torch.zeros((batch_size, block_len, hidden), dtype=dt, device=dev),
            draft_pos_2d=torch.zeros((batch_size, block_len), dtype=torch.long, device=dev),
            markov_state=torch.zeros((batch_size, r), dtype=dt, device=dev),
            prev_tokens=torch.zeros((batch_size,), dtype=torch.long, device=dev),
            buf_base_logits=torch.zeros((num_draft_tokens, batch_size, valid_v), dtype=dt, device=dev),
            buf_static_ctx=torch.zeros((batch_size, num_draft_tokens, 3 * r), dtype=torch.float32, device=dev),
            out_draft_ids=torch.zeros((batch_size, num_draft_tokens), dtype=torch.long, device=dev),
            out_draft_logits=torch.zeros((batch_size, num_draft_tokens, valid_v), dtype=dt, device=dev),
            in_block_taps=in_block_taps,
            in_block_pos=in_block_pos,
            in_crop_seq_lens=in_crop_seq_lens,
            include_tap_ingest=bool(include_tap_ingest),
            include_block_tap_ingest=bool(include_block_tap_ingest),
            greedy_materialize_logits=bool(greedy_materialize_logits),
            markov_shortlist_k=int(markov_shortlist_k),
        )

    def _execute_static_tap_ingest(self, state: _StaticDraftBuffers) -> None:
        """Scatter 1-token state.in_taps into the static KV/f_rnn pools at state.in_pos_t."""
        bsz = state.batch_size
        max_ctx = state.max_ctx_len
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim
        hidden = self.config.hidden_size

        write_pos = state.in_pos_t.clamp(0, max_ctx - 1)
        pos_2d = write_pos.unsqueeze(1)
        idx_kv = write_pos.view(bsz, 1, 1, 1).expand(bsz, n_kv, 1, hd)

        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            ctx_i = _mix_rmsnorm(
                state.in_taps, self.fuse_alpha[i], layer.dflare_norm_weight, layer.eps
            )
            k_new, v_new = layer.self_attn.project_context_kv_static(ctx_i, pos_2d, self.rope)
            self._static_k_pool[i][:bsz].scatter_(2, idx_kv, k_new)
            self._static_v_pool[i][:bsz].scatter_(2, idx_kv, v_new)

        f_rnn_new = _mix_rmsnorm(
            state.in_taps,
            self.fuse_alpha[-1],
            self.markov_head.dflare_norm_weight,
            self.markov_head.eps,
        )
        idx_h = write_pos.view(bsz, 1, 1).expand(bsz, 1, hidden)
        assert self._static_f_rnn_pool is not None
        assert self._static_seq_lens_pool is not None
        self._static_f_rnn_pool[:bsz].scatter_(1, idx_h, f_rnn_new)
        torch.add(state.in_pos_t, 1, out=state.work_pos_t)
        self._static_seq_lens_pool[:bsz].copy_(state.work_pos_t)

    def _execute_static_block_tap_ingest(self, state: _StaticDraftBuffers) -> None:
        """Scatter block_len state.in_block_taps into static KV/f_rnn pools at state.in_block_pos."""
        assert state.in_block_taps is not None
        assert state.in_block_pos is not None
        assert state.in_crop_seq_lens is not None
        bsz = state.batch_size
        blk_len = state.block_len
        max_ctx = state.max_ctx_len
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim
        hidden = self.config.hidden_size

        pos_clamped = state.in_block_pos.clamp(0, max_ctx - 1)
        idx_kv = pos_clamped.unsqueeze(1).unsqueeze(-1).expand(bsz, n_kv, blk_len, hd)

        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            ctx_i = _mix_rmsnorm(
                state.in_block_taps, self.fuse_alpha[i], layer.dflare_norm_weight, layer.eps
            )
            k_new, v_new = layer.self_attn.project_context_kv_static(ctx_i, pos_clamped, self.rope)
            self._static_k_pool[i][:bsz].scatter_(2, idx_kv, k_new)
            self._static_v_pool[i][:bsz].scatter_(2, idx_kv, v_new)

        f_rnn_new = _mix_rmsnorm(
            state.in_block_taps,
            self.fuse_alpha[-1],
            self.markov_head.dflare_norm_weight,
            self.markov_head.eps,
        )
        idx_h = pos_clamped.unsqueeze(-1).expand(bsz, blk_len, hidden)
        assert self._static_f_rnn_pool is not None
        assert self._static_seq_lens_pool is not None
        self._static_f_rnn_pool[:bsz].scatter_(1, idx_h, f_rnn_new)
        torch.clamp(state.in_crop_seq_lens, 0, state.max_ctx_len, out=state.work_pos_t)
        self._static_seq_lens_pool[:bsz].copy_(state.work_pos_t)

    def _execute_static_backbone(
        self,
        state: _StaticDraftBuffers,
        *,
        with_tap_ingest: bool = False,
        with_block_tap_ingest: bool = False,
    ) -> None:
        """Run 3-layer parallel block forward + LM head + Markov static_ctx into static buffers."""
        if with_block_tap_ingest:
            self._execute_static_block_tap_ingest(state)
        elif with_tap_ingest:
            self._execute_static_tap_ingest(state)
        else:
            state.work_pos_t.copy_(state.in_pos_t)

        bsz = state.batch_size
        max_ctx = state.max_ctx_len
        k_steps = state.num_draft_tokens
        hidden = self.config.hidden_size
        valid_v = self.config.vocab_size

        pos_col = state.work_pos_t.unsqueeze(1)
        torch.lt(state.ctx_slot_idx, pos_col, out=state.mask_global[:, 0, 0, :max_ctx])
        torch.ge(
            state.ctx_slot_idx,
            pos_col - self.config.sliding_window_size,
            out=state.mask_local_lo,
        )
        torch.logical_and(
            state.mask_global[:, 0, 0, :max_ctx],
            state.mask_local_lo,
            out=state.mask_local[:, 0, 0, :max_ctx],
        )

        state.block_x.copy_(self.mask_embed.view(1, 1, -1))
        state.block_x[:, 0, :].copy_(self._embed_anchor_static(state.in_anchor_ids))
        torch.add(pos_col, state.draft_offsets, out=state.draft_pos_2d)

        x = state.block_x
        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            attn_mask = state.mask_local if layer.is_local else state.mask_global
            x = layer.forward_static(
                x,
                state.draft_pos_2d,
                self._static_k_pool[i][:bsz],
                self._static_v_pool[i][:bsz],
                max_ctx,
                self.rope,
                attn_mask,
            )

        x = _rms_norm(x, self.norm_weight, self.config.rms_norm_eps)
        draft_hidden = x[:, 1 : 1 + k_steps, :]
        # Store base logits as [K, B, V] so each step k has a contiguous [B, V] slice for in-place add.
        draft_hidden_kb = draft_hidden.transpose(0, 1).contiguous()
        base_logits = _apply_lm_head_valid(
            self._shared_lm_head,
            draft_hidden_kb,
            valid_vocab_size=valid_v,
            out_dtype=self.dtype,
        )
        state.buf_base_logits.copy_(base_logits)

        assert self._static_f_rnn_pool is not None
        last_pos = (state.work_pos_t - 1).clamp(0, max_ctx - 1)
        f_idx = last_pos.view(bsz, 1, 1).expand(bsz, 1, hidden)
        f_rnn = self._static_f_rnn_pool[:bsz].gather(1, f_idx).squeeze(1)

        static_ctx = self.markov_head.compute_static_context(draft_hidden, f_rnn)
        state.buf_static_ctx.copy_(static_ctx)

    def _execute_static_markov_greedy(
        self,
        state: _StaticDraftBuffers,
        *,
        materialize_logits: bool | None = None,
    ) -> None:
        """Run K-step recurrent folded Markov head + greedy argmax into static outputs."""
        state.markov_state.zero_()
        state.prev_tokens.copy_(state.in_anchor_ids)

        cur_state = state.markov_state
        prev_toks = state.prev_tokens
        valid_v = self.config.vocab_size
        softcap = self.config.final_logit_softcapping
        write_logits = (
            state.greedy_materialize_logits
            if materialize_logits is None
            else bool(materialize_logits)
        )
        shortlist_k = (
            0
            if write_logits
            else (
                state.markov_shortlist_k
                if state.markov_shortlist_k > 0
                else self._resolve_markov_shortlist_k(state.batch_size, write_logits=False)
            )
        )
        if (
            shortlist_k > 0
            and shortlist_k < valid_v
            and self.markov_head._fold_weight is not None
            and self.markov_head._fold_bias is not None
        ):
            top_vals_all, top_idx_all = torch.topk(
                state.buf_base_logits,
                k=shortlist_k,
                dim=-1,
                sorted=False,
            )
            for k in range(state.num_draft_tokens):
                cur_state, tok_k = self.markov_head.step_static_shortlist(
                    cur_state,
                    prev_toks,
                    state.buf_static_ctx[:, k, :],
                    top_vals_all[k],
                    top_idx_all[k],
                )
                state.out_draft_ids[:, k].copy_(tok_k)
                prev_toks = tok_k
            return

        for k in range(state.num_draft_tokens):
            cur_state, summed = self.markov_head.step_static(
                cur_state,
                prev_toks,
                state.buf_static_ctx[:, k, :],
                valid_vocab_size=valid_v,
                lm_head_fallback=self._shared_lm_head,
                base_logits_out=state.buf_base_logits[k],
            )
            if write_logits:
                step_logits = _apply_softcap(summed, softcap)
                state.out_draft_logits[:, k, :].copy_(step_logits)
                step_f = torch.nan_to_num(
                    step_logits.float(),
                    nan=float("-inf"),
                    posinf=float("inf"),
                    neginf=float("-inf"),
                )
                tok_k = torch.argmax(step_f, dim=-1)
            else:
                # tanh(x / cap) * cap is strictly monotonic, so argmax over raw summed logits matches.
                tok_k = torch.argmax(summed, dim=-1)
            state.out_draft_ids[:, k].copy_(tok_k)
            prev_toks = tok_k

    def _execute_static_greedy(
        self,
        state: _StaticDraftBuffers,
        *,
        with_tap_ingest: bool = False,
        with_block_tap_ingest: bool = False,
    ) -> None:
        """Full 3-layer parallel block forward + recurrent folded Markov head + greedy argmax."""
        self._execute_static_backbone(
            state,
            with_tap_ingest=with_tap_ingest,
            with_block_tap_ingest=with_block_tap_ingest,
        )
        self._execute_static_markov_greedy(state)

    def _execute_static_markov_stochastic_graphed(
        self,
        state: _StaticDraftBuffers,
        *,
        seed: int = 0,
    ) -> None:
        """Graph-safe K-step Markov head + fused 1-pass softcap/Gumbel-max sampling."""
        state.markov_state.zero_()
        state.prev_tokens.copy_(state.in_anchor_ids)

        cur_state = state.markov_state
        valid_v = self.config.vocab_size
        softcap = float(self.config.final_logit_softcapping)

        for k in range(state.num_draft_tokens):
            cur_state, summed = self.markov_head.step_static(
                cur_state,
                state.prev_tokens,
                state.buf_static_ctx[:, k, :],
                valid_vocab_size=valid_v,
                lm_head_fallback=self._shared_lm_head,
                base_logits_out=state.buf_base_logits[k],
            )
            _softcap_gumbel_sample(
                summed,
                softcap=softcap,
                temperature=1.0,
                seed=seed,
                step_counter=state.in_step_counter,
                out_tokens=state.prev_tokens,
                out_softcapped_logits=state.out_draft_logits[:, k, :],
                inv_temp_gpu=state.in_inv_temp,
            )
            state.out_draft_ids[:, k].copy_(state.prev_tokens)

    def _execute_static_stochastic(
        self,
        state: _StaticDraftBuffers,
        *,
        with_tap_ingest: bool = False,
        with_block_tap_ingest: bool = False,
        seed: int = 0,
    ) -> None:
        """Full 3-layer parallel block forward + recurrent Markov head + fused stochastic sample."""
        self._execute_static_backbone(
            state,
            with_tap_ingest=with_tap_ingest,
            with_block_tap_ingest=with_block_tap_ingest,
        )
        self._execute_static_markov_stochastic_graphed(state, seed=seed)

    def _execute_static_markov_stochastic(
        self,
        state: _StaticDraftBuffers,
        *,
        num_steps: int,
        temperature: float,
        top_p: float,
        rng: torch.Generator | None,
        return_probs: bool,
    ) -> torch.Tensor | None:
        """Run num_steps of recurrent folded Markov head with zero-host-sync stochastic sampling."""
        state.markov_state.zero_()
        state.prev_tokens.copy_(state.in_anchor_ids)

        cur_state = state.markov_state
        prev_toks = state.prev_tokens
        valid_v = self.config.vocab_size
        softcap = self.config.final_logit_softcapping
        probs_list: list[torch.Tensor] | None = [] if return_probs else None
        use_fused_gumbel = (
            float(top_p) >= 1.0
            and (not return_probs)
            and (rng is None)
            and state.out_draft_logits.is_cuda
            and (_get_softcap_gumbel_sample_op() is not None)
        )

        for k in range(num_steps):
            cur_state, summed = self.markov_head.step_static(
                cur_state,
                prev_toks,
                state.buf_static_ctx[:, k, :],
                valid_vocab_size=valid_v,
                lm_head_fallback=self._shared_lm_head,
                base_logits_out=state.buf_base_logits[k],
            )
            out_slot = state.out_draft_logits[:, k, :]
            if use_fused_gumbel:
                _softcap_gumbel_sample(
                    summed,
                    softcap=float(softcap),
                    temperature=float(temperature),
                    seed=0,
                    step_counter=state.in_step_counter,
                    out_tokens=state.prev_tokens,
                    out_softcapped_logits=out_slot,
                )
                state.out_draft_ids[:, k].copy_(state.prev_tokens)
                prev_toks = state.prev_tokens
                continue

            if softcap > 0.0:
                cap = float(softcap)
                step_f = summed.to(dtype=torch.float32, copy=True)
                step_f.div_(cap).tanh_().mul_(cap)
                out_slot.copy_(step_f)
            else:
                out_slot.copy_(summed)
            tok_k, prob_k = _sample_from_logits_gpu(
                out_slot,
                temperature=temperature,
                top_p=top_p,
                rng=rng,
                return_probs=return_probs,
            )
            state.out_draft_ids[:, k].copy_(tok_k)
            if probs_list is not None:
                assert prob_k is not None
                probs_list.append(prob_k)
            prev_toks = tok_k

        if probs_list is not None:
            return torch.stack(probs_list, dim=1)
        return None

    def _recapture_registered_graphs(self) -> None:
        """Re-bind all previously registered graphs after static KV pool growth."""
        specs = [
            (
                st.batch_size,
                st.block_len,
                st.num_draft_tokens,
                st.include_tap_ingest,
                st.include_block_tap_ingest,
                st.greedy_materialize_logits,
                st.markov_shortlist_k,
            )
            for st in self._draft_graphs.values()
        ]
        self._draft_graphs.clear()
        for bsz, blk_len, k_draft, inc_tap, inc_blk_tap, mat_lg, sl_k in specs:
            self.capture_draft_graph(
                batch_size=bsz,
                block_len=blk_len,
                max_ctx_len=self._static_pool_max_ctx,
                num_draft_tokens=k_draft,
                include_tap_ingest=inc_tap,
                include_block_tap_ingest=inc_blk_tap,
                greedy_materialize_logits=mat_lg,
                markov_shortlist_k=sl_k if sl_k > 0 else None,
            )

    @torch.no_grad()
    def capture_draft_graph(
        self,
        batch_size: int = 1,
        block_len: int = 8,
        *,
        max_ctx_len: int | None = None,
        num_draft_tokens: int | None = None,
        include_tap_ingest: bool = True,
        include_block_tap_ingest: bool = False,
        max_batch_size: int | None = None,
        greedy_materialize_logits: bool | None = None,
        markov_shortlist_k: int | None = None,
    ) -> _StaticDraftBuffers:
        """Pre-allocate static buffers and capture CUDA Graph(s) for parallel block drafting.

        On CUDA devices, captures:
        - ``graph_greedy``: 3-layer parallel block forward + folded Markov head + greedy argmax.
        - ``graph_backbone``: 3-layer parallel block forward + LM head + Markov static_ctx
          (used by top_p < 1.0 or explicit-rng stochastic drafting).
        - ``graph_stochastic``: full 3-layer backbone + recurrent Markov head + fused 1-pass
          softcap/Gumbel-max sampler (0 temp allocations for any T > 0, top_p = 1.0).
        - ``*_with_tap`` variants (when ``include_tap_ingest`` is True): fuses 1-token hidden
          tap scatter into the same single CUDA Graph.
        - ``*_with_block_tap`` variants (when ``include_block_tap_ingest`` is True): fuses
          ``block_len`` verify-block tap scatter + seq_len rollback into the same single CUDA Graph.

        On CPU, allocates the exact same static buffers and validates the static execution path
        so CPU parity tests exercise the identical tensor math.
        """
        bsz = max(1, int(batch_size))
        blk_len = max(self.config.block_size, int(block_len))
        k_draft = (blk_len - 1) if num_draft_tokens is None else max(1, int(num_draft_tokens))
        if k_draft >= blk_len:
            blk_len = k_draft + 1

        cur_cap = 0 if self._f_rnn_buf is None else int(self._f_rnn_buf.shape[1])
        resolved_max_ctx = (
            max(1, int(max_ctx_len))
            if max_ctx_len is not None
            else max(2048, cur_cap, self._static_pool_max_ctx)
        )
        pool_b = max(bsz, int(max_batch_size) if max_batch_size is not None else bsz)

        # Ensure derived Markov weights and folded LM head are ready before capture.
        if (
            self.markov_head._rnn_bias_fp32 is None
            or self.markov_head._w_dyn_fp32_t is None
            or self.markov_head._w_ctx_fp32_t is None
            or self.markov_head._rnn_bias_fp32.device != self.device
        ):
            self.markov_head.refresh_rnn_bias()
        if self.markov_head._fold_weight is None:
            self._fold_shared_lm_head()

        reallocated = self._ensure_static_pool(pool_b, resolved_max_ctx, blk_len)
        if reallocated and self._draft_graphs:
            # Capture existing graphs against the new pool before adding this key.
            self._recapture_registered_graphs()

        is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        resolved_greedy_logits = (
            (not is_cuda)
            if greedy_materialize_logits is None
            else bool(greedy_materialize_logits)
        )
        resolved_shortlist_k = self._resolve_markov_shortlist_k(
            bsz,
            write_logits=resolved_greedy_logits,
            explicit_k=markov_shortlist_k,
        )
        state = self._allocate_static_draft_buffers(
            batch_size=bsz,
            block_len=blk_len,
            num_draft_tokens=k_draft,
            include_tap_ingest=include_tap_ingest,
            include_block_tap_ingest=include_block_tap_ingest,
            greedy_materialize_logits=resolved_greedy_logits,
            markov_shortlist_k=resolved_shortlist_k,
        )

        # Preserve any existing context slots and seq_lens during warmup/capture.
        assert self._static_seq_lens_pool is not None
        assert self._static_f_rnn_pool is not None
        saved_seq_lens = self._static_seq_lens_pool[:bsz].clone()
        last_slot = state.max_ctx_len - 1
        save_start = max(0, state.max_ctx_len - blk_len) if include_block_tap_ingest else last_slot
        saved_k_tail = [
            self._static_k_pool[i][:bsz, :, save_start : state.max_ctx_len, :].clone()
            for i in range(self.config.num_hidden_layers)
        ]
        saved_v_tail = [
            self._static_v_pool[i][:bsz, :, save_start : state.max_ctx_len, :].clone()
            for i in range(self.config.num_hidden_layers)
        ]
        saved_f_tail = self._static_f_rnn_pool[:bsz, save_start : state.max_ctx_len, :].clone()

        try:
            state.in_anchor_ids.zero_()
            state.in_taps.zero_()
            state.in_pos_t.fill_(1)
            state.in_inv_temp.fill_(1.0)
            state.in_step_counter.zero_()
            if include_block_tap_ingest:
                assert state.in_block_taps is not None
                assert state.in_block_pos is not None
                assert state.in_crop_seq_lens is not None
                state.in_block_taps.zero_()
                blk_pos = (
                    torch.arange(blk_len, dtype=torch.long, device=self.device) + save_start
                ).clamp(0, last_slot)
                state.in_block_pos.copy_(blk_pos.unsqueeze(0).expand(bsz, blk_len))
                state.in_crop_seq_lens.fill_(1)

            if is_cuda:
                has_fused_stoch = _get_softcap_gumbel_sample_op() is not None
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    # Warmup greedy, backbone, and stochastic paths on capture stream.
                    for _ in range(2):
                        self._execute_static_greedy(state, with_tap_ingest=False)
                        self._execute_static_backbone(state, with_tap_ingest=False)
                        if has_fused_stoch:
                            self._execute_static_stochastic(state, with_tap_ingest=False)
                    if include_tap_ingest:
                        state.in_pos_t.fill_(last_slot)
                        for _ in range(2):
                            self._execute_static_greedy(state, with_tap_ingest=True)
                            self._execute_static_backbone(state, with_tap_ingest=True)
                            if has_fused_stoch:
                                self._execute_static_stochastic(state, with_tap_ingest=True)
                        state.in_pos_t.fill_(1)
                    if include_block_tap_ingest:
                        for _ in range(2):
                            self._execute_static_greedy(state, with_block_tap_ingest=True)
                            self._execute_static_backbone(state, with_block_tap_ingest=True)
                            if has_fused_stoch:
                                self._execute_static_stochastic(state, with_block_tap_ingest=True)

                    g_greedy = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_greedy, stream=capture_stream):
                        self._execute_static_greedy(state, with_tap_ingest=False)

                    g_backbone = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_backbone, stream=capture_stream):
                        self._execute_static_backbone(state, with_tap_ingest=False)

                    g_stochastic = None
                    if has_fused_stoch:
                        g_stochastic = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_stochastic, stream=capture_stream):
                            self._execute_static_stochastic(state, with_tap_ingest=False)

                    g_greedy_tap = None
                    g_backbone_tap = None
                    g_stochastic_tap = None
                    if include_tap_ingest:
                        state.in_pos_t.fill_(last_slot)
                        g_greedy_tap = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_greedy_tap, stream=capture_stream):
                            self._execute_static_greedy(state, with_tap_ingest=True)

                        g_backbone_tap = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_backbone_tap, stream=capture_stream):
                            self._execute_static_backbone(state, with_tap_ingest=True)

                        if has_fused_stoch:
                            g_stochastic_tap = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_stochastic_tap, stream=capture_stream):
                                self._execute_static_stochastic(state, with_tap_ingest=True)

                    g_greedy_blk = None
                    g_backbone_blk = None
                    g_stochastic_blk = None
                    if include_block_tap_ingest:
                        g_greedy_blk = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_greedy_blk, stream=capture_stream):
                            self._execute_static_greedy(state, with_block_tap_ingest=True)

                        g_backbone_blk = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_backbone_blk, stream=capture_stream):
                            self._execute_static_backbone(state, with_block_tap_ingest=True)

                        if has_fused_stoch:
                            g_stochastic_blk = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_stochastic_blk, stream=capture_stream):
                                self._execute_static_stochastic(state, with_block_tap_ingest=True)

                torch.cuda.current_stream(self.device).wait_stream(capture_stream)
                state.in_step_counter.zero_()
                state.graph_greedy = g_greedy
                state.graph_backbone = g_backbone
                state.graph_greedy_with_tap = g_greedy_tap
                state.graph_backbone_with_tap = g_backbone_tap
                state.graph_stochastic = g_stochastic
                state.graph_stochastic_with_tap = g_stochastic_tap
                state.graph_greedy_with_block_tap = g_greedy_blk
                state.graph_backbone_with_block_tap = g_backbone_blk
                state.graph_stochastic_with_block_tap = g_stochastic_blk
                state.captured_on_cuda = True
            else:
                # Dry-run static execution on CPU to validate all static buffer shapes.
                self._execute_static_greedy(state, with_tap_ingest=False)
                if include_block_tap_ingest:
                    self._execute_static_greedy(state, with_block_tap_ingest=True)
                state.captured_on_cuda = False
        finally:
            self._static_seq_lens_pool[:bsz].copy_(saved_seq_lens)
            for i in range(self.config.num_hidden_layers):
                self._static_k_pool[i][:bsz, :, save_start : state.max_ctx_len, :].copy_(saved_k_tail[i])
                self._static_v_pool[i][:bsz, :, save_start : state.max_ctx_len, :].copy_(saved_v_tail[i])
            self._static_f_rnn_pool[:bsz, save_start : state.max_ctx_len, :].copy_(saved_f_tail)

        self._draft_graphs[(bsz, blk_len, k_draft)] = state
        return state

    @torch.no_grad()
    def capture_dspark_7draft_graph(
        self,
        batch_size: int = 1,
        max_ctx_len: int = 2048,
        *,
        block_len: int = 8,
        num_draft_tokens: int = 7,
        include_tap_ingest: bool = True,
        include_block_tap_ingest: bool = True,
        max_batch_size: int | None = None,
        greedy_materialize_logits: bool | None = None,
        markov_shortlist_k: int | None = None,
    ) -> _StaticDraftBuffers:
        """Capture static buffers and CUDA Graphs for 7-draft DSpark block drafting.

        Defaults to ``block_len=8``, ``num_draft_tokens=7``, and ``include_block_tap_ingest=True``
        so verify-block tap scatter + seq_len rollback + 3-layer DFlare + 7-step Markov head
        execute inside a single CUDA Graph replay.
        """
        return self.capture_draft_graph(
            batch_size=batch_size,
            block_len=block_len,
            max_ctx_len=max_ctx_len,
            num_draft_tokens=num_draft_tokens,
            include_tap_ingest=include_tap_ingest,
            include_block_tap_ingest=include_block_tap_ingest,
            max_batch_size=max_batch_size,
            greedy_materialize_logits=greedy_materialize_logits,
            markov_shortlist_k=markov_shortlist_k,
        )

    @torch.no_grad()
    def capture_draft_graphs(
        self,
        batch_sizes: Sequence[int] = DEFAULT_DRAFT_GRAPH_BATCH_SIZES,
        block_len: int = 8,
        *,
        max_ctx_len: int | None = None,
        num_draft_tokens: int | None = None,
        include_tap_ingest: bool = True,
        include_block_tap_ingest: bool = False,
        greedy_materialize_logits: bool | None = None,
        markov_shortlist_k: int | None = None,
    ) -> dict[int, _StaticDraftBuffers]:
        """Pre-allocate one shared static KV pool and capture one CUDA Graph per batch size."""
        bsz_list = [max(1, int(b)) for b in batch_sizes]
        if not bsz_list:
            return {}
        max_b = max(bsz_list)
        out: dict[int, _StaticDraftBuffers] = {}
        for b in bsz_list:
            out[b] = self.capture_draft_graph(
                batch_size=b,
                block_len=block_len,
                max_ctx_len=max_ctx_len,
                num_draft_tokens=num_draft_tokens,
                include_tap_ingest=include_tap_ingest,
                include_block_tap_ingest=include_block_tap_ingest,
                max_batch_size=max_b,
                greedy_materialize_logits=greedy_materialize_logits,
                markov_shortlist_k=markov_shortlist_k,
            )
        return out

    def _find_static_state(
        self,
        batch_size: int,
        block_len: int,
        num_draft_tokens: int,
    ) -> _StaticDraftBuffers | None:
        exact = self._draft_graphs.get((batch_size, block_len, num_draft_tokens))
        if exact is not None:
            return exact
        # Reuse any captured graph with matching (batch_size, block_len) and K_cap >= num_draft_tokens.
        best: _StaticDraftBuffers | None = None
        for (b, blk, k_cap), st in self._draft_graphs.items():
            if b == batch_size and blk == block_len and k_cap >= num_draft_tokens:
                if best is None or k_cap < best.num_draft_tokens:
                    best = st
        return best

    @torch.no_grad()
    def draft_block_gpu(
        self,
        anchor_token_ids: torch.Tensor,
        tapped_hiddens: Any = None,
        *,
        pos_t: torch.Tensor | None = None,
        block_positions: torch.Tensor | None = None,
        crop_seq_lens: torch.Tensor | None = None,
        num_draft_tokens: int | None = None,
        block_len: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
        return_probs: bool = False,
        return_logits: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-host-sync static-buffer / CUDA-Graph parallel block drafting.

        Accepts device-resident ``anchor_token_ids [B]`` (or scalar/1D), optional ``tapped_hiddens``,
        optional GPU ``pos_t [B]`` (int32 or int64), optional ``block_positions [B, block_len]``,
        and optional ``crop_seq_lens [B]``. Executes with zero ``.item()``, zero ``.cpu()``,
        and zero ``.tolist()`` calls.

        Returns:
            ``(draft_ids [B, K], draft_logits [B, K, V])`` by default, or
            ``(draft_ids [B, K], draft_probs [B, K, V])`` when ``return_probs=True``.
            Note that returned tensors are views into static output buffers and will be
            overwritten on the next ``draft_block_gpu`` call for the same shape.
        """
        if not isinstance(anchor_token_ids, torch.Tensor):
            raise TypeError(
                f"draft_block_gpu expects tensor anchor_token_ids, got {type(anchor_token_ids).__name__}"
            )
        anchor_src = anchor_token_ids.detach()
        if anchor_src.ndim == 0:
            anchor_src = anchor_src.reshape(1)
        elif anchor_src.ndim > 1:
            anchor_src = anchor_src.reshape(-1)
        bsz = int(anchor_src.shape[0])

        k_draft = self.default_num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        if k_draft <= 0:
            empty_ids = torch.empty((bsz, 0), dtype=torch.long, device=self.device)
            empty_dt = torch.float32 if return_probs else self.dtype
            empty_vals = torch.empty(
                (bsz, 0, self.config.vocab_size), dtype=empty_dt, device=self.device
            )
            return empty_ids, empty_vals

        blk_len = (
            max(self.config.block_size, k_draft + 1)
            if block_len is None
            else max(self.config.block_size, int(block_len), k_draft + 1)
        )

        state = self._find_static_state(bsz, blk_len, k_draft)
        if state is None:
            # Lazily allocate static buffers without CUDA graph capture if caller skipped capture.
            cur_cap = 0 if self._f_rnn_buf is None else int(self._f_rnn_buf.shape[1])
            need_ctx = max(2048, cur_cap, self._static_pool_max_ctx)
            reallocated = self._ensure_static_pool(bsz, need_ctx, blk_len)
            if reallocated and self._draft_graphs:
                self._recapture_registered_graphs()
            if (
                self.markov_head._rnn_bias_fp32 is None
                or self.markov_head._w_dyn_fp32_t is None
                or self.markov_head._w_ctx_fp32_t is None
                or self.markov_head._rnn_bias_fp32.device != self.device
            ):
                self.markov_head.refresh_rnn_bias()
            if self.markov_head._fold_weight is None:
                self._fold_shared_lm_head()
            is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
            resolved_greedy_logits = not is_cuda
            resolved_shortlist_k = self._resolve_markov_shortlist_k(
                bsz,
                write_logits=resolved_greedy_logits,
            )
            state = self._allocate_static_draft_buffers(
                batch_size=bsz,
                block_len=blk_len,
                num_draft_tokens=max(k_draft, blk_len - 1),
                include_tap_ingest=True,
                greedy_materialize_logits=resolved_greedy_logits,
                markov_shortlist_k=resolved_shortlist_k,
            )
            self._draft_graphs[(bsz, blk_len, state.num_draft_tokens)] = state

        batch_changed = self._ctx_batch_size != bsz
        if batch_changed or self._gpu_seq_lens is None:
            should_zero = batch_changed and (pos_t is None) and (crop_seq_lens is None)
            self._bind_ctx_views_to_static_pool(bsz, zero_seq_lens=should_zero)
            if should_zero:
                self._ctx_len = 0
                self._ctx_len_dirty = False

        if anchor_src.device != self.device:
            anchor_src = anchor_src.to(device=self.device, non_blocking=True)
        state.in_anchor_ids.copy_(anchor_src)

        # Normalize optional pos_t into a [B] view on device without host sync.
        pos_b: torch.Tensor | None = None
        if pos_t is not None:
            if not isinstance(pos_t, torch.Tensor):
                raise TypeError(f"pos_t must be a torch.Tensor, got {type(pos_t).__name__}")
            p = pos_t.detach()
            if p.device != self.device:
                p = p.to(device=self.device, non_blocking=True)
            if p.ndim == 0:
                pos_b = p.expand(bsz)
            elif p.ndim == 1 and int(p.shape[0]) == 1 and bsz > 1:
                pos_b = p.expand(bsz)
            elif p.ndim == 1 and int(p.shape[0]) == bsz:
                pos_b = p
            else:
                raise ValueError(f"pos_t expected shape ({bsz},), (1,), or (), got {tuple(p.shape)}")

        crop_b: torch.Tensor | None = None
        if crop_seq_lens is not None:
            if not isinstance(crop_seq_lens, torch.Tensor):
                raise TypeError(
                    f"crop_seq_lens must be a torch.Tensor, got {type(crop_seq_lens).__name__}"
                )
            c = crop_seq_lens.detach()
            if c.device != self.device:
                c = c.to(device=self.device, non_blocking=True)
            if c.ndim == 0:
                crop_b = c.expand(bsz)
            elif c.ndim == 1 and int(c.shape[0]) == 1 and bsz > 1:
                crop_b = c.expand(bsz)
            elif c.ndim == 1 and int(c.shape[0]) == bsz:
                crop_b = c
            else:
                raise ValueError(
                    f"crop_seq_lens expected shape ({bsz},), (1,), or (), got {tuple(c.shape)}"
                )

        use_tap_ingest = False
        use_block_tap_ingest = False
        if tapped_hiddens is not None:
            targets = self._normalize_tapped_hiddens(tapped_hiddens, expected_batch=bsz)
            t_new = int(targets.shape[1])
            if t_new == 1 and state.include_tap_ingest and block_positions is None and crop_b is None:
                state.in_taps.copy_(targets)
                if pos_b is not None:
                    state.in_pos_t.copy_(pos_b)
                else:
                    assert self._gpu_seq_lens is not None
                    state.in_pos_t.copy_(self._gpu_seq_lens)
                use_tap_ingest = True
                self._ctx_len_dirty = True
            elif t_new == state.block_len and state.include_block_tap_ingest:
                assert state.in_block_taps is not None
                assert state.in_block_pos is not None
                assert state.in_crop_seq_lens is not None
                state.in_block_taps.copy_(targets)
                if block_positions is not None:
                    bp = block_positions.detach()
                    if bp.device != self.device:
                        bp = bp.to(device=self.device, non_blocking=True)
                    bp = bp.to(dtype=torch.long)
                    if bp.ndim == 1 and int(bp.shape[0]) == state.block_len:
                        state.in_block_pos.copy_(bp.unsqueeze(0).expand(bsz, state.block_len))
                    elif bp.ndim == 2 and tuple(bp.shape) == (bsz, state.block_len):
                        state.in_block_pos.copy_(bp)
                    else:
                        raise ValueError(
                            f"block_positions expected shape ({bsz}, {state.block_len}) or ({state.block_len},), got {tuple(bp.shape)}"
                        )
                    if crop_b is not None:
                        state.in_crop_seq_lens.copy_(crop_b)
                    elif pos_b is not None:
                        state.in_crop_seq_lens.copy_(pos_b)
                    else:
                        torch.add(state.in_block_pos[:, -1], 1, out=state.in_crop_seq_lens)
                else:
                    if pos_b is not None:
                        base_pos = pos_b.to(dtype=torch.long)
                    else:
                        assert self._gpu_seq_lens is not None
                        base_pos = self._gpu_seq_lens
                    torch.add(base_pos.unsqueeze(1), state.draft_offsets, out=state.in_block_pos)
                    if crop_b is not None:
                        state.in_crop_seq_lens.copy_(crop_b)
                    else:
                        torch.add(base_pos, t_new, out=state.in_crop_seq_lens)
                use_block_tap_ingest = True
                self._ctx_len_dirty = True
            elif t_new > 0:
                if block_positions is not None:
                    self.append_context_gpu(targets, positions_gpu=block_positions, expected_batch=bsz)
                    if crop_b is not None:
                        self.crop_gpu(crop_b)
                        state.in_pos_t.copy_(crop_b)
                    elif pos_b is not None:
                        self.crop_gpu(pos_b)
                        state.in_pos_t.copy_(pos_b)
                    else:
                        assert self._gpu_seq_lens is not None
                        state.in_pos_t.copy_(self._gpu_seq_lens)
                elif pos_b is not None:
                    assert self._static_arange_pool is not None
                    pos_2d = pos_b.to(dtype=torch.long).unsqueeze(1) + self._static_arange_pool[:t_new].unsqueeze(0)
                    self.append_context_gpu(targets, positions_gpu=pos_2d, expected_batch=bsz)
                    if crop_b is not None:
                        self.crop_gpu(crop_b)
                        state.in_pos_t.copy_(crop_b)
                    else:
                        state.in_pos_t.copy_(pos_b)
                        state.in_pos_t.add_(t_new)
                else:
                    self.append_context_gpu(targets, expected_batch=bsz)
                    if crop_b is not None:
                        self.crop_gpu(crop_b)
                        state.in_pos_t.copy_(crop_b)
                    else:
                        assert self._gpu_seq_lens is not None
                        state.in_pos_t.copy_(self._gpu_seq_lens)
            else:
                if crop_b is not None:
                    state.in_pos_t.copy_(crop_b)
                elif pos_b is not None:
                    state.in_pos_t.copy_(pos_b)
                else:
                    assert self._gpu_seq_lens is not None
                    state.in_pos_t.copy_(self._gpu_seq_lens)
        else:
            if crop_b is not None:
                state.in_pos_t.copy_(crop_b)
            elif pos_b is not None:
                state.in_pos_t.copy_(pos_b)
            else:
                assert self._gpu_seq_lens is not None
                state.in_pos_t.copy_(self._gpu_seq_lens)

        temp = float(temperature)
        if temp <= 0.0:
            need_logits = bool(return_probs) or (
                state.greedy_materialize_logits
                if return_logits is None
                else bool(return_logits)
            )
            if need_logits == state.greedy_materialize_logits:
                if use_block_tap_ingest:
                    if state.graph_greedy_with_block_tap is not None:
                        state.graph_greedy_with_block_tap.replay()
                    else:
                        self._execute_static_greedy(state, with_block_tap_ingest=True)
                elif use_tap_ingest:
                    if state.graph_greedy_with_tap is not None:
                        state.graph_greedy_with_tap.replay()
                    else:
                        self._execute_static_greedy(state, with_tap_ingest=True)
                else:
                    if state.graph_greedy is not None:
                        state.graph_greedy.replay()
                    else:
                        self._execute_static_greedy(state, with_tap_ingest=False)
            else:
                if use_block_tap_ingest:
                    if state.graph_backbone_with_block_tap is not None:
                        state.graph_backbone_with_block_tap.replay()
                    else:
                        self._execute_static_backbone(state, with_block_tap_ingest=True)
                elif use_tap_ingest:
                    if state.graph_backbone_with_tap is not None:
                        state.graph_backbone_with_tap.replay()
                    else:
                        self._execute_static_backbone(state, with_tap_ingest=True)
                else:
                    if state.graph_backbone is not None:
                        state.graph_backbone.replay()
                    else:
                        self._execute_static_backbone(state, with_tap_ingest=False)
                self._execute_static_markov_greedy(state, materialize_logits=need_logits)

            out_ids = state.out_draft_ids[:, :k_draft]
            out_logits = state.out_draft_logits[:, :k_draft, :]
            if return_probs:
                logits_f = torch.nan_to_num(
                    out_logits.float(),
                    nan=0.0,
                    posinf=30.0,
                    neginf=-30.0,
                )
                return out_ids, torch.softmax(logits_f, dim=-1)
            return out_ids, out_logits

        # Stochastic T > 0.0: replay single captured stochastic graph when top_p=1.0,
        # not return_probs, rng is None, and full captured width matches.
        if (
            float(top_p) >= 1.0
            and (not return_probs)
            and (rng is None)
            and (k_draft == state.num_draft_tokens)
        ):
            if use_block_tap_ingest:
                stoch_graph = state.graph_stochastic_with_block_tap
            elif use_tap_ingest:
                stoch_graph = state.graph_stochastic_with_tap
            else:
                stoch_graph = state.graph_stochastic
            if stoch_graph is not None:
                state.in_inv_temp.fill_(1.0 / temp)
                stoch_graph.replay()
                return state.out_draft_ids[:, :k_draft], state.out_draft_logits[:, :k_draft, :]

        # Fallback: replay captured 3-layer backbone graph + zero-sync Markov sampling.
        if use_block_tap_ingest:
            if state.graph_backbone_with_block_tap is not None:
                state.graph_backbone_with_block_tap.replay()
            else:
                self._execute_static_backbone(state, with_block_tap_ingest=True)
        elif use_tap_ingest:
            if state.graph_backbone_with_tap is not None:
                state.graph_backbone_with_tap.replay()
            else:
                self._execute_static_backbone(state, with_tap_ingest=True)
        else:
            if state.graph_backbone is not None:
                state.graph_backbone.replay()
            else:
                self._execute_static_backbone(state, with_tap_ingest=False)

        probs = self._execute_static_markov_stochastic(
            state,
            num_steps=k_draft,
            temperature=temp,
            top_p=float(top_p),
            rng=rng,
            return_probs=return_probs,
        )
        out_ids = state.out_draft_ids[:, :k_draft]
        if return_probs:
            assert probs is not None
            return out_ids, probs
        return out_ids, state.out_draft_logits[:, :k_draft, :]

    @torch.no_grad()
    def _run_draft_block_core(
        self,
        anchor_token_ids: torch.Tensor,
        *,
        num_draft_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if num_draft_tokens <= 0:
            bsz = int(anchor_token_ids.shape[0])
            empty_ids = torch.empty((bsz, 0), dtype=torch.long, device=self.device)
            empty_probs = torch.empty((bsz, 0, self.config.vocab_size), dtype=torch.float32, device=self.device)
            empty_logits = (
                torch.empty((bsz, 0, self.config.vocab_size), dtype=self.dtype, device=self.device)
                if return_logits
                else None
            )
            return empty_ids, empty_probs, empty_logits

        ctx_len = self.context_len
        if ctx_len <= 0 or self._f_rnn_buf is None:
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
            ctx_len, ctx_len + block_len, device=self.device, dtype=torch.long
        )

        for i, layer in enumerate(self.layers):
            assert isinstance(layer, InklingMtpLayer)
            k_buf = self._ctx_k_bufs[i]
            v_buf = self._ctx_v_bufs[i]
            k_ctx = None if k_buf is None else k_buf[:, :, :ctx_len, :]
            v_ctx = None if v_buf is None else v_buf[:, :, :ctx_len, :]
            x = layer(x, draft_positions, k_ctx, v_ctx, self.rope)

        x = _rms_norm(x, self.norm_weight, self.config.rms_norm_eps)
        # Fill-in layout (sample_from_anchor=False): positions 1..K predict the K draft tokens.
        draft_hidden = x[:, 1 : 1 + int(num_draft_tokens), :]
        base_logits = _apply_lm_head(self._shared_lm_head, draft_hidden).to(
            device=self.device, dtype=self.dtype
        )

        f_rnn = self._f_rnn_buf[:, ctx_len - 1, :]
        static_ctx = self.markov_head.compute_static_context(draft_hidden, f_rnn)

        state = torch.zeros(
            (bsz, self.config.markov_rank), dtype=self.dtype, device=self.device
        )
        prev_tokens = anchor_ids
        draft_ids_list: list[torch.Tensor] = []
        draft_probs_list: list[torch.Tensor] = []
        draft_logits_list: list[torch.Tensor] | None = [] if return_logits else None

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
            if draft_logits_list is not None:
                draft_logits_list.append(step_logits)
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
        draft_logits = torch.stack(draft_logits_list, dim=1) if draft_logits_list is not None else None
        return draft_ids, draft_probs, draft_logits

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
        draft_ids, draft_probs, _ = self._run_draft_block_core(
            anchor_token_ids,
            num_draft_tokens=num_draft_tokens,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            return_logits=False,
        )
        return draft_ids, draft_probs

    @torch.no_grad()
    def draft_block(
        self,
        anchor_token_ids: torch.Tensor | Sequence[int],
        tapped_hiddens: Any = None,
        *,
        num_draft_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rng: torch.Generator | None = None,
        return_probs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eager parallel block drafting returning (draft_ids [B, K], draft_logits [B, K, V])
        or (draft_ids [B, K], draft_probs [B, K, V]) when ``return_probs=True``.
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

        k_draft = self.default_num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        draft_ids, draft_probs, draft_logits = self._run_draft_block_core(
            anchor_t,
            num_draft_tokens=k_draft,
            temperature=temperature,
            top_p=top_p,
            rng=rng,
            return_logits=(not return_probs),
        )
        if return_probs:
            return draft_ids, draft_probs
        assert draft_logits is not None
        return draft_ids, draft_logits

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
        k = self.max_draft_tokens if max_k is None else min(self.max_draft_tokens, int(max_k))
        blk_len = (
            max(self.drafter.config.block_size, k + 1)
            if k > 0
            else self.drafter.config.block_size
        )
        graph_state = (
            self.drafter._find_static_state(1, blk_len, k)
            if (k > 0 and self.drafter._draft_graphs)
            else None
        )

        if graph_state is not None:
            targets: torch.Tensor | None = None
            t_new = 0
            if taps is not None:
                targets = self.drafter._normalize_tapped_hiddens(taps, expected_batch=1)
                t_new = int(targets.shape[1])
            if (self.drafter.context_len + t_new) <= 0:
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
            anchor_t = torch.tensor([int(last_token)], dtype=torch.long, device=self.drafter.device)
            ids_2d, probs_3d = self.drafter.draft_block_gpu(
                anchor_t,
                targets,
                num_draft_tokens=k,
                block_len=blk_len,
                temperature=float(temperature),
                top_p=float(top_p),
                rng=rng,
                return_probs=True,
            )
            draft_ids = [int(x) for x in ids_2d[0].detach().cpu().tolist()]
            draft_probs = probs_3d[0]
        else:
            if taps is not None:
                self.drafter.append_context(taps, expected_batch=1)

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

    def crop_gpu(self, new_seq_lens_gpu: torch.Tensor) -> torch.Tensor:
        """GPU-resident O(1) rollback delegating directly to the underlying InklingMtpDrafter."""
        return self.drafter.crop_gpu(new_seq_lens_gpu)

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
    "DEFAULT_DRAFT_GRAPH_BATCH_SIZES",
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
