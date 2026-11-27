"""Neural chat drafters (HF DFlash, HF EAGLE-3, and small sibling LMs) plus unified loader.

Implements bit-accurate inference for HuggingFace DFlash block-diffusion drafters,
EAGLE-3 autoregressive feature drafters, and quantized sibling FastDecodeRunner
drafters with O(1) KV rollback and lossless draft distributions.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._policy import RoleQuantPolicy
from ._sampling import _logits_to_probs, _sample_from_probs
from .fast_decode import FastDecodeRunner
from .hf import quantize_model
from .speculative import (
    UnifiedSpeculatorRouter,
    UnifiedSpeculatorRouterConfig,
    _DraftDistribution,
)


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Select target layer indices evenly across [1, num_target_layers - 3] for DFlash."""
    if num_draft_layers <= 0 or num_target_layers <= 0:
        return []
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start = 1 if num_target_layers > 2 else 0
    end = max(start, num_target_layers - 3)
    if end <= start:
        return [min(num_target_layers - 1, max(0, i)) for i in range(num_draft_layers)]
    span = end - start
    return [
        int(round(start + (i * span) / float(num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]


def default_eagle3_target_layer_ids(num_target_layers: int) -> tuple[int, int, int]:
    """Return the standard 3 EAGLE-3 tap layers (2, N // 2, N - 3) with small-model fallback."""
    n = int(num_target_layers)
    if n >= 7:
        return (2, n // 2, n - 3)
    if n >= 3:
        return (0, n // 2, n - 1)
    if n == 2:
        return (0, 0, 1)
    return (0, 0, 0)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(int(hidden_size)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (xf * inv_rms).to(dtype=x.dtype)
        return normed * self.weight.to(device=x.device, dtype=x.dtype)


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (_rotate_half(x) * sin)


def _build_rope_tables(
    head_dim: int,
    max_seq_len: int,
    rope_theta: float,
    device: torch.device,
    rope_scaling: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim))
    )
    scale_factor = 1.0
    if isinstance(rope_scaling, Mapping):
        rtype = str(rope_scaling.get("rope_type", rope_scaling.get("type", "default"))).lower()
        if rtype == "linear" and rope_scaling.get("factor"):
            scale_factor = float(rope_scaling["factor"])
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device) / scale_factor
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _extract_rope_theta(cfg: Mapping[str, Any], default: float = 1000000.0) -> float:
    if cfg.get("rope_theta") is not None:
        return float(cfg["rope_theta"])
    rope_params = cfg.get("rope_parameters")
    if isinstance(rope_params, Mapping) and rope_params.get("rope_theta") is not None:
        return float(rope_params["rope_theta"])
    return float(default)


def _resolve_target_embed_and_head(
    target_runner: Any,
) -> tuple[nn.Module | torch.Tensor | None, nn.Module | torch.Tensor | None]:
    if target_runner is None:
        return None, None
    embed = getattr(target_runner, "embed_tokens_module", None)
    if embed is None:
        embed = getattr(target_runner, "_embed_tokens", None)
    if embed is None:
        model = getattr(target_runner, "model", None)
        if model is not None:
            backbone = getattr(model, "model", None)
            embed = getattr(backbone, "embed_tokens", None) if backbone is not None else None
            if embed is None and hasattr(model, "get_input_embeddings"):
                embed = model.get_input_embeddings()

    lm_head = getattr(target_runner, "lm_head_module", None)
    if lm_head is None:
        lm_head = getattr(target_runner, "_lm_head", None)
    if lm_head is None:
        model = getattr(target_runner, "model", None)
        if model is not None:
            lm_head = getattr(model, "lm_head", None)
            if lm_head is None and hasattr(model, "get_output_embeddings"):
                lm_head = model.get_output_embeddings()
    return embed, lm_head


def _infer_runner_device_dtype(
    target_runner: Any,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
) -> tuple[torch.device, torch.dtype]:
    eff_dev: torch.device | None = torch.device(device) if device is not None else None
    eff_dtype: torch.dtype | None = dtype
    if target_runner is not None:
        if eff_dev is None and getattr(target_runner, "device", None) is not None:
            eff_dev = torch.device(target_runner.device)
        if eff_dtype is None and getattr(target_runner, "dtype", None) is not None:
            eff_dtype = target_runner.dtype
    if eff_dev is None:
        eff_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if eff_dtype is None:
        eff_dtype = torch.bfloat16 if eff_dev.type == "cuda" else torch.float32
    return eff_dev, eff_dtype


def _infer_target_num_layers(target_runner: Any) -> int | None:
    if target_runner is None:
        return None
    n = getattr(target_runner, "num_layers", None)
    if isinstance(n, int) and n > 0:
        return n
    model = getattr(target_runner, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        n_cfg = getattr(cfg, "num_hidden_layers", None)
        if isinstance(n_cfg, int) and n_cfg > 0:
            return n_cfg
    return None


def _infer_target_vocab_size(target_runner: Any) -> int | None:
    if target_runner is None:
        return None
    model = getattr(target_runner, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        v = getattr(cfg, "vocab_size", None)
        if isinstance(v, int) and v > 0:
            return v
    _, lm_head = _resolve_target_embed_and_head(target_runner)
    if lm_head is not None:
        out_f = getattr(lm_head, "out_features", None)
        if isinstance(out_f, int) and out_f > 0:
            return out_f
        w = getattr(lm_head, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return int(w.shape[0])
    return None


def _infer_target_hidden_size(target_runner: Any) -> int | None:
    if target_runner is None:
        return None
    model = getattr(target_runner, "model", None)
    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        h = getattr(cfg, "hidden_size", None)
        if isinstance(h, int) and h > 0:
            return h
    embed, _ = _resolve_target_embed_and_head(target_runner)
    if embed is not None:
        w = getattr(embed, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return int(w.shape[1])
    return None


def _module_device(mod: nn.Module | torch.Tensor) -> torch.device:
    if isinstance(mod, torch.Tensor):
        return mod.device
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


def _module_dtype(mod: nn.Module | torch.Tensor, fallback: torch.dtype) -> torch.dtype:
    if isinstance(mod, torch.Tensor):
        return mod.dtype
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.is_floating_point():
        return w.dtype
    for p in mod.parameters():
        if p.is_floating_point():
            return p.dtype
    return fallback


def _call_shared_embed(
    embed: nn.Module | torch.Tensor,
    token_ids: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if isinstance(embed, torch.Tensor):
        out = F.embedding(token_ids.to(device=embed.device, dtype=torch.long), embed)
    else:
        emb_dev = _module_device(embed)
        out = embed(token_ids.to(device=emb_dev, dtype=torch.long))
    return out.to(device=device, dtype=dtype)


def _call_shared_lm_head(
    lm_head: nn.Module | torch.Tensor,
    hidden: torch.Tensor,
    *,
    softcap: float | None = None,
) -> torch.Tensor:
    if isinstance(lm_head, torch.Tensor):
        w = lm_head
        inp = hidden.to(device=w.device, dtype=w.dtype)
        logits = F.linear(inp, w)
    else:
        head_dev = _module_device(lm_head)
        head_dtype = _module_dtype(lm_head, hidden.dtype)
        inp = hidden.to(device=head_dev, dtype=head_dtype)
        logits = lm_head(inp)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    return logits


def _concat_target_features(
    target_features: Any,
    layer_ids: Sequence[int],
    *,
    expected_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if target_features is None:
        return None
    if isinstance(target_features, torch.Tensor):
        t = target_features.detach()
        if t.ndim == 2:
            t = t.unsqueeze(0)
        if t.ndim != 3:
            raise ValueError(f"target_features tensor must be 2D or 3D, got shape {tuple(t.shape)}")
        if int(t.shape[-1]) != expected_dim:
            raise ValueError(
                f"target_features last dim ({int(t.shape[-1])}) != expected ({expected_dim})"
            )
        return t.to(device=device, dtype=dtype)

    if isinstance(target_features, Mapping):
        chunks = [target_features[int(lid)] for lid in layer_ids]
    elif isinstance(target_features, Sequence):
        chunks = list(target_features)
    else:
        raise TypeError(f"unsupported target_features container: {type(target_features).__name__}")

    if not chunks:
        return None
    normed: list[torch.Tensor] = []
    for ch in chunks:
        t = ch.detach()
        if t.ndim == 2:
            t = t.unsqueeze(0)
        if t.ndim != 3:
            raise ValueError(f"each target feature tensor must be 2D or 3D, got {tuple(t.shape)}")
        normed.append(t.to(device=device, dtype=dtype))
    cat = torch.cat(normed, dim=-1)
    if int(cat.shape[-1]) != expected_dim:
        raise ValueError(
            f"concatenated target_features dim ({int(cat.shape[-1])}) != expected ({expected_dim})"
        )
    return cat


def _sample_token_and_dist(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> tuple[int, _DraftDistribution, float]:
    vec = logits_1d.detach().to(dtype=torch.float32)
    if valid_vocab_size is not None and 0 < int(valid_vocab_size) < int(vec.shape[-1]):
        vec = vec.clone()
        vec[int(valid_vocab_size) :] = float("-inf")
    if temperature <= 0.0:
        tok = int(torch.argmax(vec).item())
        probs = torch.softmax(vec, dim=-1)
        conf = float(probs[tok].item())
        dist = _DraftDistribution(token_id=tok, prob_of_token=1.0, is_point_mass=True)
        return tok, dist, conf
    probs = _logits_to_probs(vec, temperature=temperature, top_p=top_p)
    tok = _sample_from_probs(probs, rng=rng)
    p_tok = float(probs[tok].item())
    dist = _DraftDistribution(
        token_id=tok,
        prob_of_token=p_tok,
        full_probs=probs,
        is_point_mass=False,
    )
    return tok, dist, p_tok


def _read_config_json(repo_or_path: str | Path) -> dict[str, Any]:
    p = Path(repo_or_path)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    if p.is_dir():
        cfg_file = p / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"config.json not found in {p}")
        return json.loads(cfg_file.read_text(encoding="utf-8"))
    from huggingface_hub import hf_hub_download

    cfg_path = hf_hub_download(repo_id=str(repo_or_path), filename="config.json")
    return json.loads(Path(cfg_path).read_text(encoding="utf-8"))


def _load_weights_dict(repo_or_path: str | Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file as st_load_file

    p = Path(repo_or_path)
    if p.is_dir():
        st_idx = p / "model.safetensors.index.json"
        if st_idx.is_file():
            idx_data = json.loads(st_idx.read_text(encoding="utf-8"))
            files = sorted(set(idx_data.get("weight_map", {}).values()))
            sd: dict[str, torch.Tensor] = {}
            for fn in files:
                sd.update(st_load_file(str(p / fn), device="cpu"))
            return sd
        st_single = p / "model.safetensors"
        if st_single.is_file():
            return dict(st_load_file(str(st_single), device="cpu"))
        st_glob = sorted(p.glob("*.safetensors"))
        if st_glob:
            sd = {}
            for fp in st_glob:
                sd.update(st_load_file(str(fp), device="cpu"))
            return sd
        bin_idx = p / "pytorch_model.bin.index.json"
        if bin_idx.is_file():
            idx_data = json.loads(bin_idx.read_text(encoding="utf-8"))
            files = sorted(set(idx_data.get("weight_map", {}).values()))
            sd = {}
            for fn in files:
                sd.update(torch.load(str(p / fn), map_location="cpu", weights_only=True))
            return sd
        bin_single = p / "pytorch_model.bin"
        if bin_single.is_file():
            return dict(torch.load(str(bin_single), map_location="cpu", weights_only=True))
        raise FileNotFoundError(f"no safetensors or pytorch_model.bin found in {p}")

    from huggingface_hub import hf_hub_download, list_repo_files

    repo_id = str(repo_or_path)
    files = set(list_repo_files(repo_id))
    if "model.safetensors.index.json" in files:
        idx_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json")
        idx_data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
        sd = {}
        for fn in shard_names:
            fp = hf_hub_download(repo_id=repo_id, filename=fn)
            sd.update(st_load_file(fp, device="cpu"))
        return sd
    if "model.safetensors" in files:
        fp = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        return dict(st_load_file(fp, device="cpu"))
    st_remote = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)
    if st_remote:
        sd = {}
        for fn in st_remote:
            fp = hf_hub_download(repo_id=repo_id, filename=fn)
            sd.update(st_load_file(fp, device="cpu"))
        return sd
    if "pytorch_model.bin.index.json" in files:
        idx_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin.index.json")
        idx_data = json.loads(Path(idx_path).read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_data.get("weight_map", {}).values()))
        sd = {}
        for fn in shard_names:
            fp = hf_hub_download(repo_id=repo_id, filename=fn)
            sd.update(torch.load(fp, map_location="cpu", weights_only=True))
        return sd
    if "pytorch_model.bin" in files:
        fp = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
        return dict(torch.load(fp, map_location="cpu", weights_only=True))
    raise FileNotFoundError(f"no supported weight files found in HF repo {repo_id!r}")


def _maybe_quantize_drafter(module: nn.Module, draft_bits: int | None) -> None:
    if draft_bits is None:
        return
    bits_i = int(draft_bits)
    if bits_i in (0, 16):
        return
    if bits_i not in (2, 3, 4):
        raise ValueError(f"draft_bits must be None, 2, 3, or 4, got {draft_bits}")
    policy = RoleQuantPolicy(dense_bits=bits_i, trellis_depth=10)
    quantize_model(module, policy=policy, mode="mse", skip_names=("lm_head", "embed_tokens"))


@dataclass(slots=True)
class DFlashHFConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    block_size: int = 16
    mask_token_id: int = 151669
    target_layer_ids: tuple[int, ...] = (1, 9, 17, 25, 33)
    target_hidden_size: int | None = None
    attention_bias: bool = False
    qk_norm: bool = True
    has_final_norm: bool = True
    vocab_size: int | None = None
    rope_scaling: dict[str, Any] | None = None

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        num_target_layers: int | None = None,
        target_hidden_size: int | None = None,
        vocab_size: int | None = None,
    ) -> DFlashHFConfig:
        base: dict[str, Any] = {}
        tlc = raw.get("transformer_layer_config")
        if isinstance(tlc, Mapping):
            base.update(tlc)
        base.update(raw)
        df_cfg = raw.get("dflash_config")
        if not isinstance(df_cfg, Mapping):
            df_cfg = {}

        hidden_size = int(base["hidden_size"])
        intermediate_size = int(base["intermediate_size"])
        num_hidden_layers = int(base.get("num_hidden_layers", 5))
        num_attention_heads = int(base["num_attention_heads"])
        num_key_value_heads = int(base.get("num_key_value_heads", num_attention_heads))
        head_dim = int(base.get("head_dim", hidden_size // num_attention_heads))
        rms_norm_eps = float(base.get("rms_norm_eps", 1e-6))
        rope_theta = _extract_rope_theta(base, default=1000000.0)
        max_pos = int(base.get("max_position_embeddings", 32768))
        block_size = int(df_cfg.get("block_size", base.get("block_size", 16)))
        mask_token_id = int(df_cfg.get("mask_token_id", base.get("mask_token_id", 151669)))

        raw_taps = df_cfg.get("target_layer_ids", base.get("target_layer_ids"))
        if raw_taps is None:
            spec_cfg = raw.get("speculators_config")
            if isinstance(spec_cfg, Mapping):
                ver_cfg = spec_cfg.get("verifier")
                if isinstance(ver_cfg, Mapping):
                    raw_taps = ver_cfg.get("target_layer_ids")
        if raw_taps is not None:
            taps = tuple(int(x) for x in raw_taps)
        else:
            n_tgt = num_target_layers
            if n_tgt is None:
                n_tgt = int(df_cfg.get("num_target_layers", base.get("num_target_layers", 36)))
            taps = tuple(build_target_layer_ids(int(n_tgt), num_hidden_layers))

        t_hidden = target_hidden_size
        if t_hidden is None and base.get("target_hidden_size") is not None:
            t_hidden = int(base["target_hidden_size"])
        if t_hidden is None:
            t_hidden = hidden_size

        eff_vocab = vocab_size
        if eff_vocab is None and base.get("vocab_size") is not None:
            eff_vocab = int(base["vocab_size"])

        raw_rs = base.get("rope_scaling")
        rope_scaling = dict(raw_rs) if isinstance(raw_rs, Mapping) else None

        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_pos,
            block_size=block_size,
            mask_token_id=mask_token_id,
            target_layer_ids=taps,
            target_hidden_size=t_hidden,
            attention_bias=bool(base.get("attention_bias", False)),
            qk_norm=bool(base.get("qk_norm", True)),
            has_final_norm=bool(base.get("has_final_norm", True)),
            vocab_size=eff_vocab,
            rope_scaling=rope_scaling,
        )


class Qwen3DFlashAttention(nn.Module):
    def __init__(self, config: DFlashHFConfig) -> None:
        super().__init__()
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))
        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )

    def forward(
        self,
        h_norm: torch.Tensor,
        target_ctx: torch.Tensor | None,
        *,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_len: int,
    ) -> torch.Tensor:
        block_len = int(h_norm.shape[1])
        ctx_len = int(target_ctx.shape[1]) if target_ctx is not None else 0
        total_new = ctx_len + block_len
        end_pos = cache_len + total_new

        q = self.q_proj(h_norm).view(1, block_len, self.num_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = q.transpose(1, 2)

        k_noise = self.k_proj(h_norm)
        v_noise = self.v_proj(h_norm)
        if target_ctx is not None and ctx_len > 0:
            k_ctx = self.k_proj(target_ctx)
            v_ctx = self.v_proj(target_ctx)
            k_cat = torch.cat((k_ctx, k_noise), dim=1)
            v_cat = torch.cat((v_ctx, v_noise), dim=1)
        else:
            k_cat = k_noise
            v_cat = v_noise

        k_cat = k_cat.view(1, total_new, self.num_kv_heads, self.head_dim)
        if self.k_norm is not None:
            k_cat = self.k_norm(k_cat)
        k_cat = k_cat.transpose(1, 2)
        v_cat = v_cat.view(1, total_new, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rotary(q, cos_q, sin_q)
        k_cat = _apply_rotary(k_cat, cos_k, sin_k)

        # Write committed context + temporary noise into static KV slots to avoid concat.
        # Caller advances _cache_len only by ctx_len so noise slots are overwritten next step.
        k_cache[:, :, cache_len:end_pos, :].copy_(k_cat.to(dtype=k_cache.dtype))
        v_cache[:, :, cache_len:end_pos, :].copy_(v_cat.to(dtype=v_cache.dtype))

        k_all = k_cache[:, :, :end_pos, :].to(dtype=q.dtype)
        v_all = v_cache[:, :, :end_pos, :].to(dtype=q.dtype)

        attn_out = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=None,
            is_causal=False,
            scale=self.scaling,
            enable_gqa=(self.num_heads != self.num_kv_heads),
        )
        attn_out = attn_out.transpose(1, 2).reshape(1, block_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Qwen3DFlashDecoderLayer(nn.Module):
    def __init__(self, config: DFlashHFConfig) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3DFlashAttention(config)
        self.mlp = _SwiGLUMLP(config.hidden_size, config.intermediate_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_ctx: torch.Tensor | None,
        *,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_len: int,
    ) -> torch.Tensor:
        residual = hidden_states
        h_norm = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(
            h_norm,
            target_ctx,
            cos_q=cos_q,
            sin_q=sin_q,
            cos_k=cos_k,
            sin_k=sin_k,
            k_cache=k_cache,
            v_cache=v_cache,
            cache_len=cache_len,
        )
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class HFDFlashDrafter(nn.Module):
    """HuggingFace DFlash block-diffusion drafter (z-lab and speculators checkpoints).

    Shares the target model's embed_tokens and lm_head without copying their weights,
    maintains a pre-allocated static KV cache per draft layer with O(1) rollback, and
    emits exact _DraftDistribution records for lossless greedy and stochastic verify.
    """

    def __init__(
        self,
        config: DFlashHFConfig,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor,
        max_seq_len: int = 4096,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        final_logit_softcapping: float | None = None,
        valid_vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)
        self.max_seq_len = int(max_seq_len)
        self._kv_capacity = self.max_seq_len + self.block_size
        self._final_logit_softcapping = final_logit_softcapping
        self.valid_vocab_size = valid_vocab_size if valid_vocab_size is not None else config.vocab_size

        # Store shared target modules outside _modules so state_dict stays lightweight.
        object.__setattr__(self, "_shared_embed_tokens", embed_tokens)
        object.__setattr__(self, "_shared_lm_head", lm_head)

        t_hidden = config.target_hidden_size if config.target_hidden_size is not None else config.hidden_size
        self._fc_in_dim = len(config.target_layer_ids) * int(t_hidden)
        self.fc = nn.Linear(self._fc_in_dim, config.hidden_size, bias=False)
        self.hidden_norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [Qwen3DFlashDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm: nn.Module = (
            _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.has_final_norm
            else nn.Identity()
        )

        eff_dev = torch.device(device) if device is not None else _module_device(embed_tokens)
        eff_dtype = dtype if dtype is not None else _module_dtype(embed_tokens, torch.float32)
        self._device = eff_dev
        self._dtype = eff_dtype

        self.to(device=eff_dev, dtype=eff_dtype)
        self._init_static_buffers(eff_dev, eff_dtype)

        self._cache_len: int = 0
        self._pending_target_hidden: list[torch.Tensor] = []
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0

    def _init_static_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
        cos_t, sin_t = _build_rope_tables(
            head_dim=self.config.head_dim,
            max_seq_len=self._kv_capacity,
            rope_theta=self.config.rope_theta,
            device=device,
            rope_scaling=self.config.rope_scaling,
        )
        self.register_buffer("_cos_cache", cos_t, persistent=False)
        self.register_buffer("_sin_cache", sin_t, persistent=False)
        self._k_cache: list[torch.Tensor] = [
            torch.empty(
                (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in range(self.config.num_hidden_layers)
        ]
        self._v_cache: list[torch.Tensor] = [
            torch.empty(
                (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in range(self.config.num_hidden_layers)
        ]

    def _ensure_kv_device_dtype(self) -> None:
        dev = _module_device(self.hidden_norm)
        dt = _module_dtype(self.hidden_norm, self._dtype)
        if dev != self._device or dt != self._dtype:
            self._device = dev
            self._dtype = dt
            self._init_static_buffers(dev, dt)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(self.config.target_layer_ids)

    @property
    def embed_tokens_module(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_embed_tokens")

    @property
    def lm_head_module(self) -> nn.Module | torch.Tensor:
        return object.__getattribute__(self, "_shared_lm_head")

    @property
    def cache_len(self) -> int:
        return self._cache_len

    @property
    def pending_len(self) -> int:
        return sum(int(t.shape[1]) for t in self._pending_target_hidden)

    @property
    def seq_len(self) -> int:
        return self._cache_len + self.pending_len

    def reset(self) -> None:
        self._cache_len = 0
        self._pending_target_hidden.clear()
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        if target <= self._cache_len:
            self._cache_len = target
            self._pending_target_hidden.clear()
            return
        keep_pending = target - self._cache_len
        if keep_pending >= self.pending_len:
            return
        trimmed: list[torch.Tensor] = []
        rem = keep_pending
        for ch in self._pending_target_hidden:
            if rem <= 0:
                break
            cl = int(ch.shape[1])
            if cl <= rem:
                trimmed.append(ch)
                rem -= cl
            else:
                trimmed.append(ch[:, :rem, :])
                rem = 0
        self._pending_target_hidden = trimmed

    def observe_target_features(self, layer_taps: Any) -> None:
        self._ensure_kv_device_dtype()
        cat = _concat_target_features(
            layer_taps,
            self.config.target_layer_ids,
            expected_dim=self._fc_in_dim,
            device=self._device,
            dtype=self._dtype,
        )
        if cat is not None and int(cat.shape[1]) > 0:
            self._pending_target_hidden.append(cat)

    def ingest_target_features(self, target_features: Any) -> None:
        self.observe_target_features(target_features)

    def observe_tokens(
        self,
        tokens: Sequence[int],
        target_features: Any = None,
    ) -> None:
        del tokens
        if target_features is not None:
            self.observe_target_features(target_features)

    def on_accept(self, n_accepted: int, *, new_seq_len: int | None = None) -> None:
        n_acc = max(0, int(n_accepted))
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if new_seq_len is not None:
            self.crop(new_seq_len)

    @torch.no_grad()
    def propose(
        self,
        last_token: int,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        self._ensure_kv_device_dtype()
        k_eff = min(self.block_size - 1, int(max_k))
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        if self._pending_target_hidden:
            raw_ctx = (
                self._pending_target_hidden[0]
                if len(self._pending_target_hidden) == 1
                else torch.cat(self._pending_target_hidden, dim=1)
            )
            ctx_len = int(raw_ctx.shape[1])
        else:
            raw_ctx = None
            ctx_len = 0

        cache_len = self._cache_len
        start = cache_len + ctx_len
        if start > self.max_seq_len:
            overflow = start - self.max_seq_len
            if raw_ctx is not None and ctx_len > overflow:
                raw_ctx = raw_ctx[:, : ctx_len - overflow, :]
                ctx_len = int(raw_ctx.shape[1])
                start = cache_len + ctx_len
            else:
                self._pending_target_hidden.clear()
                self._last_proposed_k = 0
                return [], [], []

        target_ctx: torch.Tensor | None = None
        if raw_ctx is not None and ctx_len > 0:
            target_ctx = self.hidden_norm(self.fc(raw_ctx))

        block_ids = [int(last_token)] + [self.mask_token_id] * (self.block_size - 1)
        block_t = torch.tensor([block_ids], dtype=torch.long, device=self._device)
        h = _call_shared_embed(
            self.embed_tokens_module,
            block_t,
            device=self._device,
            dtype=self._dtype,
        )

        end_pos = start + self.block_size
        cos_k = self._cos_cache[cache_len:end_pos].view(1, 1, ctx_len + self.block_size, self.config.head_dim).to(h.dtype)
        sin_k = self._sin_cache[cache_len:end_pos].view(1, 1, ctx_len + self.block_size, self.config.head_dim).to(h.dtype)
        cos_q = cos_k[:, :, ctx_len:, :]
        sin_q = sin_k[:, :, ctx_len:, :]

        for idx, layer in enumerate(self.layers):
            h = layer(
                h,
                target_ctx,
                cos_q=cos_q,
                sin_q=sin_q,
                cos_k=cos_k,
                sin_k=sin_k,
                k_cache=self._k_cache[idx],
                v_cache=self._v_cache[idx],
                cache_len=cache_len,
            )

        self._pending_target_hidden.clear()
        self._cache_len = start

        h_out = self.norm(h)[:, 1 : 1 + k_eff, :]
        draft_logits = _call_shared_lm_head(
            self.lm_head_module,
            h_out,
            softcap=self._final_logit_softcapping,
        )[0]

        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        confidences: list[float] = []
        for i in range(k_eff):
            tok, dist, conf = _sample_token_and_dist(
                draft_logits[i],
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=self.valid_vocab_size,
                rng=rng,
            )
            draft_tokens.append(tok)
            draft_dists.append(dist)
            confidences.append(conf)

        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        target_runner: Any,
        *,
        draft_bits: int | None = None,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> HFDFlashDrafter:
        raw_cfg = _read_config_json(repo_or_path)
        raw_sd = _load_weights_dict(repo_or_path)

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk = k
            for prefix in ("draft_model.", "model."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
                    break
            cleaned[nk] = v

        has_norm = "norm.weight" in cleaned
        has_qk_norm = any(k.endswith(".q_norm.weight") or k.endswith(".k_norm.weight") for k in cleaned)
        has_attn_bias = any(k.endswith(".q_proj.bias") for k in cleaned)

        cfg = DFlashHFConfig.from_dict(
            raw_cfg,
            num_target_layers=_infer_target_num_layers(target_runner),
            target_hidden_size=_infer_target_hidden_size(target_runner),
            vocab_size=_infer_target_vocab_size(target_runner),
        )
        cfg.has_final_norm = has_norm
        cfg.qk_norm = has_qk_norm
        cfg.attention_bias = has_attn_bias

        if "fc.weight" in cleaned and cleaned["fc.weight"].ndim == 2:
            in_dim = int(cleaned["fc.weight"].shape[1])
            t_h = cfg.target_hidden_size or cfg.hidden_size
            if in_dim != len(cfg.target_layer_ids) * t_h and t_h > 0 and in_dim % t_h == 0:
                n_taps = in_dim // t_h
                n_tgt = _infer_target_num_layers(target_runner) or 36
                cfg.target_layer_ids = tuple(build_target_layer_ids(n_tgt, n_taps))

        embed, lm_head = _resolve_target_embed_and_head(target_runner)
        if embed is None or lm_head is None:
            raise ValueError("HFDFlashDrafter requires target_runner with embed_tokens and lm_head")

        eff_dev, eff_dtype = _infer_runner_device_dtype(target_runner, device, dtype)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 4096))
        )
        softcap = getattr(target_runner, "_final_logit_softcapping", None)

        drafter = cls(
            cfg,
            embed_tokens=embed,
            lm_head=lm_head,
            max_seq_len=eff_max_seq,
            device=eff_dev,
            dtype=eff_dtype,
            final_logit_softcapping=softcap,
            valid_vocab_size=cfg.vocab_size,
        )
        load_sd = {k: v.to(device=eff_dev, dtype=eff_dtype) for k, v in cleaned.items()}
        drafter.load_state_dict(load_sd, strict=False)
        _maybe_quantize_drafter(drafter, draft_bits)
        return drafter.eval()


@dataclass(slots=True)
class Eagle3HFConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    target_vocab_size: int = 151936
    draft_vocab_size: int = 32000
    target_hidden_size: int | None = None
    norm_before_residual: bool = False
    target_layer_ids: tuple[int, ...] = (2, 18, 33)
    attention_bias: bool = False
    qk_norm: bool = False
    has_fc_norm: bool = False
    rope_scaling: dict[str, Any] | None = None

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        num_target_layers: int | None = None,
        target_hidden_size: int | None = None,
        target_vocab_size: int | None = None,
    ) -> Eagle3HFConfig:
        is_speculators = (
            "transformer_layer_config" in raw
            or str(raw.get("speculators_model_type", "")).lower() in ("eagle3", "eagle-3")
        )
        base: dict[str, Any] = {}
        tlc = raw.get("transformer_layer_config")
        if isinstance(tlc, Mapping):
            base.update(tlc)
        base.update(raw)
        eagle_sub = raw.get("eagle_config")
        if not isinstance(eagle_sub, Mapping):
            eagle_sub = {}

        hidden_size = int(base["hidden_size"])
        intermediate_size = int(base["intermediate_size"])
        num_attention_heads = int(base["num_attention_heads"])
        num_key_value_heads = int(base.get("num_key_value_heads", num_attention_heads))
        head_dim = int(base.get("head_dim", hidden_size // num_attention_heads))
        rms_norm_eps = float(base.get("rms_norm_eps", 1e-6))
        rope_theta = _extract_rope_theta(base, default=1000000.0)
        max_pos = int(base.get("max_position_embeddings", 32768))

        eff_t_vocab = target_vocab_size
        if eff_t_vocab is None:
            raw_v = base.get("target_vocab_size", base.get("vocab_size"))
            eff_t_vocab = int(raw_v) if raw_v is not None else 151936

        raw_d_vocab = eagle_sub.get("draft_vocab_size", base.get("draft_vocab_size", eff_t_vocab))
        draft_vocab_size = int(raw_d_vocab)

        eff_t_hidden = target_hidden_size
        if eff_t_hidden is None and base.get("target_hidden_size") is not None:
            eff_t_hidden = int(base["target_hidden_size"])
        if eff_t_hidden is None:
            eff_t_hidden = hidden_size

        if "norm_before_residual" in base:
            norm_before_residual = bool(base["norm_before_residual"])
        else:
            norm_before_residual = bool(is_speculators)

        raw_taps = (
            eagle_sub.get("eagle_aux_hidden_state_layer_ids")
            or base.get("eagle_aux_hidden_state_layer_ids")
            or base.get("aux_hidden_state_layer_ids")
            or base.get("target_layer_ids")
        )
        if raw_taps is None:
            spec_cfg = raw.get("speculators_config")
            if isinstance(spec_cfg, Mapping):
                ver_cfg = spec_cfg.get("verifier")
                if isinstance(ver_cfg, Mapping):
                    raw_taps = ver_cfg.get("target_layer_ids")
        if raw_taps is not None:
            taps = tuple(int(x) for x in raw_taps)
        else:
            n_tgt = num_target_layers if num_target_layers is not None else 36
            taps = default_eagle3_target_layer_ids(int(n_tgt))

        raw_rs = base.get("rope_scaling")
        rope_scaling = dict(raw_rs) if isinstance(raw_rs, Mapping) else None

        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            rope_theta=rope_theta,
            max_position_embeddings=max_pos,
            target_vocab_size=eff_t_vocab,
            draft_vocab_size=draft_vocab_size,
            target_hidden_size=eff_t_hidden,
            norm_before_residual=norm_before_residual,
            target_layer_ids=taps,
            attention_bias=bool(base.get("attention_bias", False)),
            qk_norm=bool(base.get("qk_norm", False)),
            has_fc_norm=bool(base.get("norm_before_fc", False)),
            rope_scaling=rope_scaling,
        )


class Eagle3Attention(nn.Module):
    def __init__(self, config: Eagle3HFConfig) -> None:
        super().__init__()
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.scaling = 1.0 / math.sqrt(float(self.head_dim))
        in_dim = 2 * int(config.hidden_size)
        self.q_proj = nn.Linear(in_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(in_dim, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )
        self.k_norm: _RMSNorm | None = (
            _RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        )

    def forward(
        self,
        cat_in: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        seq_len = int(cat_in.shape[1])
        end_pos = start_pos + seq_len

        q = self.q_proj(cat_in).view(1, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(cat_in).view(1, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(cat_in).view(1, seq_len, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = _apply_rotary(q.transpose(1, 2), cos, sin)
        k = _apply_rotary(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        k_cache[:, :, start_pos:end_pos, :].copy_(k.to(dtype=k_cache.dtype))
        v_cache[:, :, start_pos:end_pos, :].copy_(v.to(dtype=v_cache.dtype))

        k_all = k_cache[:, :, :end_pos, :].to(dtype=q.dtype)
        v_all = v_cache[:, :, :end_pos, :].to(dtype=q.dtype)

        if seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=None,
                is_causal=False,
                scale=self.scaling,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
        elif start_pos == 0:
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=None,
                is_causal=True,
                scale=self.scaling,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
        else:
            q_pos = torch.arange(start_pos, end_pos, device=q.device).unsqueeze(1)
            k_pos = torch.arange(end_pos, device=q.device).unsqueeze(0)
            causal_mask = (k_pos <= q_pos).view(1, 1, seq_len, end_pos)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                attn_mask=causal_mask,
                is_causal=False,
                scale=self.scaling,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )

        attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Eagle3DecoderLayer(nn.Module):
    def __init__(self, config: Eagle3HFConfig) -> None:
        super().__init__()
        self.norm_before_residual = bool(config.norm_before_residual)
        self.input_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Eagle3Attention(config)
        self.mlp = _SwiGLUMLP(config.hidden_size, config.intermediate_size, bias=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        if self.norm_before_residual:
            h_norm = self.hidden_norm(hidden_states)
            residual = h_norm
        else:
            residual = hidden_states
            h_norm = self.hidden_norm(hidden_states)

        emb_norm = self.input_layernorm(inputs_embeds)
        cat_in = torch.cat((emb_norm, h_norm), dim=-1)
        attn_out = self.self_attn(
            cat_in,
            cos=cos,
            sin=sin,
            k_cache=k_cache,
            v_cache=v_cache,
            start_pos=start_pos,
        )
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class HFEagle3Drafter(nn.Module):
    """HuggingFace EAGLE-3 single-layer autoregressive drafter with reduced draft vocabulary.

    Supports both speculators format (transformer_layer_config + norm_before_residual)
    and flat SGLang/EAGLE-3 checkpoints, mapping draft token IDs to target IDs via
    target_token_id = draft_token_id + d2t[draft_token_id].
    """

    d2t: torch.Tensor
    t2d: torch.Tensor

    def __init__(
        self,
        config: Eagle3HFConfig,
        *,
        shared_embed_tokens: nn.Module | torch.Tensor | None = None,
        own_embed_tokens: bool = True,
        max_seq_len: int = 4096,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.max_seq_len = int(max_seq_len)
        self._kv_capacity = self.max_seq_len + 32

        object.__setattr__(self, "_shared_embed_tokens", shared_embed_tokens)
        if own_embed_tokens or shared_embed_tokens is None:
            self.embed_tokens: nn.Embedding | None = nn.Embedding(
                config.target_vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = None

        t_hidden = config.target_hidden_size if config.target_hidden_size is not None else config.hidden_size
        self._fc_in_dim = len(config.target_layer_ids) * int(t_hidden)
        self.fc_norm: nn.Module | None = (
            _RMSNorm(self._fc_in_dim, eps=config.rms_norm_eps) if config.has_fc_norm else None
        )
        self.fc = nn.Linear(self._fc_in_dim, config.hidden_size, bias=False)
        self.layers = nn.ModuleList([Eagle3DecoderLayer(config)])
        self.norm = _RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)

        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long))
        t2d_init = torch.zeros(config.target_vocab_size, dtype=torch.bool)
        t2d_init[: min(config.draft_vocab_size, config.target_vocab_size)] = True
        self.register_buffer("t2d", t2d_init)

        eff_dev = (
            torch.device(device)
            if device is not None
            else (_module_device(shared_embed_tokens) if shared_embed_tokens is not None else torch.device("cpu"))
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (_module_dtype(shared_embed_tokens, torch.float32) if shared_embed_tokens is not None else torch.float32)
        )
        self._device = eff_dev
        self._dtype = eff_dtype

        self.to(device=eff_dev, dtype=eff_dtype)
        self.d2t = self.d2t.to(device=eff_dev, dtype=torch.long)
        self.t2d = self.t2d.to(device=eff_dev, dtype=torch.bool)
        self._init_static_buffers(eff_dev, eff_dtype)

        self._committed_len: int = 0
        self._pending_chunks: list[tuple[torch.Tensor, list[int], bool | None]] = []
        self._last_draft_hidden: torch.Tensor | None = None
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0

    def _init_static_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
        cos_t, sin_t = _build_rope_tables(
            head_dim=self.config.head_dim,
            max_seq_len=self._kv_capacity,
            rope_theta=self.config.rope_theta,
            device=device,
            rope_scaling=self.config.rope_scaling,
        )
        self.register_buffer("_cos_cache", cos_t, persistent=False)
        self.register_buffer("_sin_cache", sin_t, persistent=False)
        self._k_cache = torch.empty(
            (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
            device=device,
            dtype=dtype,
        )
        self._v_cache = torch.empty(
            (1, self.config.num_key_value_heads, self._kv_capacity, self.config.head_dim),
            device=device,
            dtype=dtype,
        )

    def _ensure_kv_device_dtype(self) -> None:
        dev = _module_device(self.norm)
        dt = _module_dtype(self.norm, self._dtype)
        if dev != self._device or dt != self._dtype:
            self._device = dev
            self._dtype = dt
            self._init_static_buffers(dev, dt)

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return tuple(self.config.target_layer_ids)

    @property
    def committed_len(self) -> int:
        return self._committed_len

    @property
    def pending_len(self) -> int:
        return sum(int(feat.shape[1]) for feat, _, _ in self._pending_chunks)

    @property
    def seq_len(self) -> int:
        return self._committed_len + self.pending_len

    def draft_to_target_ids(self, device: torch.device | None = None) -> torch.Tensor:
        dev = device if device is not None else self.d2t.device
        d2t_t = self.d2t.to(device=dev, dtype=torch.long)
        return torch.arange(int(d2t_t.shape[0]), device=dev, dtype=torch.long) + d2t_t

    def _embed(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids_t = torch.tensor([[int(t) for t in token_ids]], dtype=torch.long, device=self._device)
        if self.embed_tokens is not None:
            return self.embed_tokens(ids_t).to(device=self._device, dtype=self._dtype)
        shared = object.__getattribute__(self, "_shared_embed_tokens")
        if shared is None:
            raise RuntimeError("HFEagle3Drafter has neither own embed_tokens nor shared_embed_tokens")
        return _call_shared_embed(shared, ids_t, device=self._device, dtype=self._dtype)

    def reset(self) -> None:
        self._committed_len = 0
        self._pending_chunks.clear()
        self._last_draft_hidden = None
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        if target <= self._committed_len:
            self._committed_len = target
            self._pending_chunks.clear()
            if target == 0:
                self._last_draft_hidden = None
            return
        keep_pending = target - self._committed_len
        if keep_pending >= self.pending_len:
            return
        trimmed: list[tuple[torch.Tensor, list[int], bool | None]] = []
        rem = keep_pending
        for feat, toks, shifted in self._pending_chunks:
            if rem <= 0:
                break
            cl = int(feat.shape[1])
            if cl <= rem:
                trimmed.append((feat, toks, shifted))
                rem -= cl
            else:
                trimmed.append((feat[:, :rem, :], toks[:rem], shifted))
                rem = 0
        self._pending_chunks = trimmed

    def observe_tokens(
        self,
        tokens: Sequence[int],
        target_features: Any = None,
        *,
        shifted: bool | None = None,
    ) -> None:
        self._ensure_kv_device_dtype()
        if target_features is None:
            return
        cat = _concat_target_features(
            target_features,
            self.config.target_layer_ids,
            expected_dim=self._fc_in_dim,
            device=self._device,
            dtype=self._dtype,
        )
        if cat is None or int(cat.shape[1]) <= 0:
            return
        tok_list = [int(t) for t in tokens]
        feat_len = int(cat.shape[1])
        if shifted is True:
            aligned = tok_list[-feat_len:]
            self._pending_chunks.append((cat, aligned, True))
        elif shifted is False:
            self._pending_chunks.append((cat, tok_list[-feat_len:], False))
        else:
            # Prefill passes prompt + first_tok (len > feat_len), already aligned to the tail.
            if len(tok_list) > feat_len:
                self._pending_chunks.append((cat, tok_list[-feat_len:], True))
            else:
                self._pending_chunks.append((cat, tok_list, None))

    def on_accept(self, n_accepted: int, *, new_seq_len: int | None = None) -> None:
        n_acc = max(0, int(n_accepted))
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if new_seq_len is not None:
            self.crop(new_seq_len)

    def _resolve_pending_inputs(
        self, last_token: int
    ) -> tuple[torch.Tensor, list[int]] | None:
        if not self._pending_chunks:
            return None
        feats: list[torch.Tensor] = []
        toks_out: list[int] = []
        n_chunks = len(self._pending_chunks)
        for ci, (feat, raw_toks, shifted) in enumerate(self._pending_chunks):
            fl = int(feat.shape[1])
            is_last_chunk = ci == n_chunks - 1
            if shifted is True:
                aligned = list(raw_toks[-fl:])
            elif shifted is False:
                if is_last_chunk:
                    aligned = list(raw_toks[1:fl]) + [int(last_token)]
                else:
                    next_toks = self._pending_chunks[ci + 1][1]
                    nxt = int(next_toks[0]) if next_toks else int(last_token)
                    aligned = list(raw_toks[1:fl]) + [nxt]
            else:
                if fl == 1:
                    aligned = [int(last_token)] if is_last_chunk else [int(raw_toks[0])]
                elif self._committed_len == 0 and ci == 0 and len(raw_toks) == fl:
                    # Unshifted prompt tokens paired with prompt features: shift by +1 and append last_token.
                    aligned = list(raw_toks[1:fl]) + [int(last_token)]
                elif is_last_chunk and len(raw_toks) == fl and raw_toks[-1] != int(last_token):
                    aligned = list(raw_toks[1:fl]) + [int(last_token)]
                else:
                    aligned = list(raw_toks[-fl:])
            while len(aligned) < fl:
                aligned.append(int(last_token))
            feats.append(feat)
            toks_out.extend(aligned[:fl])

        self._pending_chunks.clear()
        cat_feat = feats[0] if len(feats) == 1 else torch.cat(feats, dim=1)
        return cat_feat, toks_out

    def _run_layer(
        self,
        emb: torch.Tensor,
        hidden: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        seq_len = int(emb.shape[1])
        end_pos = start_pos + seq_len
        cos = self._cos_cache[start_pos:end_pos].view(1, 1, seq_len, self.config.head_dim).to(emb.dtype)
        sin = self._sin_cache[start_pos:end_pos].view(1, 1, seq_len, self.config.head_dim).to(emb.dtype)
        layer = self.layers[0]
        return layer(
            emb,
            hidden,
            cos=cos,
            sin=sin,
            k_cache=self._k_cache,
            v_cache=self._v_cache,
            start_pos=start_pos,
        )

    @torch.no_grad()
    def propose(
        self,
        last_token: int,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        self._ensure_kv_device_dtype()
        if int(max_k) <= 0:
            self._last_proposed_k = 0
            return [], [], []

        resolved = self._resolve_pending_inputs(int(last_token))
        if resolved is not None:
            raw_feat, aligned_toks = resolved
            ctx_len = int(raw_feat.shape[1])
            if self._committed_len + ctx_len > self.max_seq_len:
                room = max(0, self.max_seq_len - self._committed_len)
                if room == 0:
                    self._last_proposed_k = 0
                    return [], [], []
                raw_feat = raw_feat[:, :room, :]
                aligned_toks = aligned_toks[:room]
                ctx_len = room

            feat_in = self.fc_norm(raw_feat) if self.fc_norm is not None else raw_feat
            h_proj = self.fc(feat_in)
            emb_in = self._embed(aligned_toks)
            h_out = self._run_layer(emb_in, h_proj, start_pos=self._committed_len)
            self._committed_len += ctx_len
            cur_hidden = h_out[:, -1:, :]
            self._last_draft_hidden = cur_hidden
        else:
            if self._last_draft_hidden is None:
                self._last_proposed_k = 0
                return [], [], []
            cur_hidden = self._last_draft_hidden

        saved_committed = self._committed_len
        k_eff = min(int(max_k), max(0, self._kv_capacity - saved_committed))
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        draft_to_target = self.draft_to_target_ids(device=self._device)
        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        confidences: list[float] = []

        spec_pos = saved_committed
        for step in range(k_eff):
            draft_logits = self.lm_head(self.norm(cur_hidden))[0, 0, :]
            vec = draft_logits.detach().to(dtype=torch.float32)
            if temperature <= 0.0:
                draft_id = int(torch.argmax(vec).item())
                target_id = int(draft_to_target[draft_id].item())
                conf = float(torch.softmax(vec, dim=-1)[draft_id].item())
                dist = _DraftDistribution(token_id=target_id, prob_of_token=1.0, is_point_mass=True)
            else:
                sub_probs = _logits_to_probs(vec, temperature=temperature, top_p=top_p)
                draft_id = _sample_from_probs(sub_probs, rng=rng)
                target_id = int(draft_to_target[draft_id].item())
                p_tok = float(sub_probs[draft_id].item())
                conf = p_tok
                dist = _DraftDistribution(
                    token_id=target_id,
                    prob_of_token=p_tok,
                    sub_probs=sub_probs,
                    top_token_ids=draft_to_target,
                    is_point_mass=False,
                )

            draft_tokens.append(target_id)
            draft_dists.append(dist)
            confidences.append(conf)

            if step + 1 < k_eff:
                emb_next = self._embed([target_id])
                cur_hidden = self._run_layer(emb_next, cur_hidden, start_pos=spec_pos)
                spec_pos += 1

        self.crop(saved_committed)
        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        target_runner: Any = None,
        *,
        draft_bits: int | None = None,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> HFEagle3Drafter:
        raw_cfg = _read_config_json(repo_or_path)
        raw_sd = _load_weights_dict(repo_or_path)

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk = k
            for prefix in ("draft_model.", "model."):
                if nk.startswith(prefix):
                    nk = nk[len(prefix) :]
                    break
            if nk.startswith("midlayer."):
                nk = "layers.0." + nk[len("midlayer.") :]
            elif nk == "draft_id_to_target_id":
                nk = "d2t"
            cleaned[nk] = v

        cfg = Eagle3HFConfig.from_dict(
            raw_cfg,
            num_target_layers=_infer_target_num_layers(target_runner),
            target_hidden_size=_infer_target_hidden_size(target_runner),
            target_vocab_size=_infer_target_vocab_size(target_runner),
        )
        cfg.qk_norm = any(k.endswith(".q_norm.weight") or k.endswith(".k_norm.weight") for k in cleaned)
        cfg.attention_bias = any(k.endswith(".q_proj.bias") for k in cleaned)
        cfg.has_fc_norm = "fc_norm.weight" in cleaned

        if "lm_head.weight" in cleaned and cleaned["lm_head.weight"].ndim == 2:
            cfg.draft_vocab_size = int(cleaned["lm_head.weight"].shape[0])
        if "embed_tokens.weight" in cleaned and cleaned["embed_tokens.weight"].ndim == 2:
            cfg.target_vocab_size = int(cleaned["embed_tokens.weight"].shape[0])
        elif "t2d" in cleaned and cleaned["t2d"].ndim == 1:
            cfg.target_vocab_size = int(cleaned["t2d"].shape[0])
        if "fc.weight" in cleaned and cleaned["fc.weight"].ndim == 2:
            in_dim = int(cleaned["fc.weight"].shape[1])
            t_h = cfg.target_hidden_size or cfg.hidden_size
            if in_dim != len(cfg.target_layer_ids) * t_h and t_h > 0 and in_dim % t_h == 0:
                n_taps = in_dim // t_h
                if n_taps == 3:
                    n_tgt = _infer_target_num_layers(target_runner) or 36
                    cfg.target_layer_ids = default_eagle3_target_layer_ids(n_tgt)
                else:
                    n_tgt = _infer_target_num_layers(target_runner) or 36
                    cfg.target_layer_ids = tuple(build_target_layer_ids(n_tgt, n_taps))

        shared_embed, _ = _resolve_target_embed_and_head(target_runner)
        has_own_embed = "embed_tokens.weight" in cleaned
        eff_dev, eff_dtype = _infer_runner_device_dtype(target_runner, device, dtype)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 4096))
        )

        drafter = cls(
            cfg,
            shared_embed_tokens=shared_embed,
            own_embed_tokens=has_own_embed,
            max_seq_len=eff_max_seq,
            device=eff_dev,
            dtype=eff_dtype,
        )

        load_sd: dict[str, torch.Tensor] = {}
        for k, v in cleaned.items():
            if k == "d2t":
                load_sd[k] = v.to(device=eff_dev, dtype=torch.long)
            elif k == "t2d":
                load_sd[k] = v.to(device=eff_dev, dtype=torch.bool)
            elif k == "embed_tokens.weight" and not has_own_embed:
                continue
            else:
                load_sd[k] = v.to(device=eff_dev, dtype=eff_dtype)
        drafter.load_state_dict(load_sd, strict=False)
        _maybe_quantize_drafter(drafter, draft_bits)
        return drafter.eval()


class SmallModelDrafter:
    """Universal sibling draft model wrapper backed by a MATE FastDecodeRunner."""

    def __init__(
        self,
        draft_runner: FastDecodeRunner,
        *,
        valid_vocab_size: int | None = None,
    ) -> None:
        self.draft_runner = draft_runner
        self.valid_vocab_size = (
            valid_vocab_size if valid_vocab_size is not None else _infer_target_vocab_size(draft_runner)
        )
        self._committed_tokens: list[int] = []
        self._kv_synced_len: int = 0
        self._last_synced_logits: torch.Tensor | None = None
        self._last_proposed_k: int = 0
        self.total_proposed: int = 0
        self.total_accepted: int = 0

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return ()

    @property
    def seq_len(self) -> int:
        return self._kv_synced_len

    def reset(self) -> None:
        self.draft_runner.reset()
        self._committed_tokens.clear()
        self._kv_synced_len = 0
        self._last_synced_logits = None
        self._last_proposed_k = 0

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        if target < self._kv_synced_len:
            self.draft_runner.crop(target)
            self._kv_synced_len = target
            self._last_synced_logits = None
        if target < len(self._committed_tokens):
            del self._committed_tokens[target:]

    def observe_tokens(
        self,
        tokens: Sequence[int],
        target_features: Any = None,
    ) -> None:
        del target_features
        if tokens:
            self._committed_tokens.extend(int(t) for t in tokens)

    def on_accept(self, n_accepted: int, *, new_seq_len: int | None = None) -> None:
        n_acc = max(0, int(n_accepted))
        self.total_accepted += n_acc
        self.total_proposed += max(self._last_proposed_k, n_acc)
        if new_seq_len is not None:
            self.crop(new_seq_len)

    def _sync_committed_prefix(self, last_token: int) -> torch.Tensor | None:
        tok_i = int(last_token)
        if self._kv_synced_len < len(self._committed_tokens):
            unsynced = list(self._committed_tokens[self._kv_synced_len :])
            if unsynced[-1] != tok_i:
                self._committed_tokens.append(tok_i)
                unsynced.append(tok_i)
        elif self._committed_tokens and self._committed_tokens[-1] == tok_i and self._last_synced_logits is not None:
            return self._last_synced_logits
        else:
            self._committed_tokens.append(tok_i)
            unsynced = [tok_i]

        if self._kv_synced_len + len(unsynced) > self.draft_runner.max_seq_len:
            room = max(0, self.draft_runner.max_seq_len - self._kv_synced_len)
            if room == 0:
                return None
            unsynced = unsynced[:room]

        if self._kv_synced_len == 0:
            logits_1v = self.draft_runner.prefill(unsynced)
            self._kv_synced_len = len(unsynced)
        elif len(unsynced) == 1:
            logits_1v, _ = self.draft_runner.decode_step_m1(unsynced[0], self._kv_synced_len)
            self._kv_synced_len += 1
        else:
            out = self.draft_runner.forward_tokens(unsynced, start_pos=self._kv_synced_len)
            logits_1v = out[:, -1, :]
            self._kv_synced_len += len(unsynced)

        self._last_synced_logits = logits_1v.detach().clone()
        return self._last_synced_logits

    @torch.no_grad()
    def propose(
        self,
        last_token: int,
        max_k: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        *,
        rng: torch.Generator | None = None,
    ) -> tuple[list[int], list[_DraftDistribution], list[float]]:
        if int(max_k) <= 0:
            self._last_proposed_k = 0
            return [], [], []

        logits_1v = self._sync_committed_prefix(int(last_token))
        if logits_1v is None:
            self._last_proposed_k = 0
            return [], [], []

        committed_kv_len = self._kv_synced_len
        room = max(0, self.draft_runner.max_seq_len - committed_kv_len)
        k_eff = min(int(max_k), room + 1)
        if k_eff <= 0:
            self._last_proposed_k = 0
            return [], [], []

        draft_tokens: list[int] = []
        draft_dists: list[_DraftDistribution] = []
        confidences: list[float] = []

        cur_logits = logits_1v[0]
        spec_pos = committed_kv_len
        for step in range(k_eff):
            tok, dist, conf = _sample_token_and_dist(
                cur_logits,
                temperature=temperature,
                top_p=top_p,
                valid_vocab_size=self.valid_vocab_size,
                rng=rng,
            )
            draft_tokens.append(tok)
            draft_dists.append(dist)
            confidences.append(conf)

            if step + 1 < k_eff:
                next_logits_1v, _ = self.draft_runner.decode_step_m1(tok, spec_pos)
                cur_logits = next_logits_1v[0]
                spec_pos += 1

        self.draft_runner.crop(committed_kv_len)
        self._last_proposed_k = len(draft_tokens)
        return draft_tokens, draft_dists, confidences

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path,
        target_runner: Any = None,
        *,
        draft_bits: int | None = 4,
        max_seq_len: int | None = None,
        kv_mode: str = "fp16",
        use_cuda_graph: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        trust_remote_code: bool = False,
    ) -> SmallModelDrafter:
        from transformers import AutoModelForCausalLM

        eff_dev, eff_dtype = _infer_runner_device_dtype(target_runner, device, dtype)
        eff_max_seq = (
            int(max_seq_len)
            if max_seq_len is not None
            else int(getattr(target_runner, "max_seq_len", 4096))
        )
        load_kw: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(repo_or_path), dtype=eff_dtype, **load_kw
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                str(repo_or_path), torch_dtype=eff_dtype, **load_kw
            )
        model = model.to(device=eff_dev, dtype=eff_dtype).eval()
        _maybe_quantize_drafter(model, draft_bits)

        draft_runner = FastDecodeRunner(
            model,
            max_seq_len=eff_max_seq,
            kv_mode=kv_mode,
            use_cuda_graph=use_cuda_graph,
        )
        t_vocab = _infer_target_vocab_size(target_runner)
        d_vocab = _infer_target_vocab_size(draft_runner)
        eff_valid_vocab = min(t_vocab, d_vocab) if (t_vocab is not None and d_vocab is not None) else d_vocab
        return cls(draft_runner, valid_vocab_size=eff_valid_vocab)


def detect_draft_model_kind(repo_or_path: str | Path) -> str:
    """Inspect local or HuggingFace config.json and return 'dflash', 'eagle3', or 'small_lm'."""
    cfg = _read_config_json(repo_or_path)

    spec_type = str(cfg.get("speculators_model_type", "")).strip().lower()
    model_type = str(cfg.get("model_type", "")).strip().lower()
    archs = [str(a).lower() for a in (cfg.get("architectures") or [])]

    if (
        isinstance(cfg.get("dflash_config"), Mapping)
        or spec_type in ("dflash", "dflash2")
        or "dflash" in model_type
        or any("dflash" in a for a in archs)
        or (
            cfg.get("block_size") is not None
            and (cfg.get("mask_token_id") is not None or cfg.get("target_layer_ids") is not None)
        )
    ):
        return "dflash"

    if (
        spec_type in ("eagle3", "eagle-3")
        or "eagle3" in model_type
        or "eagle_3" in model_type
        or any("eagle3" in a or "eagle" in a for a in archs)
        or isinstance(cfg.get("eagle_config"), Mapping)
        or "draft_vocab_size" in cfg
        or ("transformer_layer_config" in cfg and "norm_before_residual" in cfg)
    ):
        return "eagle3"

    return "small_lm"


def load_chat_drafter(
    draft_model: str | Path | HFDFlashDrafter | HFEagle3Drafter | SmallModelDrafter,
    target_runner: Any,
    *,
    draft_bits: int | None = None,
    max_seq_len: int | None = None,
    **kwargs: Any,
) -> HFDFlashDrafter | HFEagle3Drafter | SmallModelDrafter:
    """Auto-detect and load a DFlash, EAGLE-3, or sibling small-LM chat drafter."""
    if isinstance(draft_model, (HFDFlashDrafter, HFEagle3Drafter, SmallModelDrafter)):
        return draft_model

    kind = detect_draft_model_kind(draft_model)
    if kind == "dflash":
        return HFDFlashDrafter.from_pretrained(
            draft_model,
            target_runner,
            draft_bits=draft_bits,
            max_seq_len=max_seq_len,
            **kwargs,
        )
    if kind == "eagle3":
        return HFEagle3Drafter.from_pretrained(
            draft_model,
            target_runner,
            draft_bits=draft_bits,
            max_seq_len=max_seq_len,
            **kwargs,
        )
    eff_bits = 4 if draft_bits is None else draft_bits
    return SmallModelDrafter.from_pretrained(
        draft_model,
        target_runner,
        draft_bits=eff_bits,
        max_seq_len=max_seq_len,
        **kwargs,
    )


def wrap_drafter_in_router(
    drafter: HFDFlashDrafter | HFEagle3Drafter | SmallModelDrafter,
    target_runner: Any = None,
    *,
    config: UnifiedSpeculatorRouterConfig | None = None,
    max_verify_len: int | None = None,
    **router_kwargs: Any,
) -> UnifiedSpeculatorRouter:
    """Wire a chat drafter into UnifiedSpeculatorRouter and configure target layer taps."""
    taps = drafter.target_layer_ids
    if target_runner is not None and taps:
        set_taps = getattr(target_runner, "set_tap_layers", None)
        if callable(set_taps):
            set_taps(taps)

    if config is None:
        if max_verify_len is not None:
            eff_max_m = max(2, int(max_verify_len))
        elif isinstance(drafter, HFDFlashDrafter):
            eff_max_m = max(2, int(drafter.block_size))
        else:
            eff_max_m = 8
        valid_vocab = _infer_target_vocab_size(target_runner)
        config = UnifiedSpeculatorRouterConfig(
            max_verify_len=eff_max_m,
            use_token_recycling=False,
            use_tree_verify=False,
            enable_dloop=False,
            valid_vocab_size=valid_vocab,
        )

    if isinstance(drafter, HFDFlashDrafter):
        return UnifiedSpeculatorRouter(config=config, block_drafter=drafter, **router_kwargs)
    return UnifiedSpeculatorRouter(config=config, ar_drafter=drafter, **router_kwargs)


def load_draft_model_router(
    draft_model: Any,
    target_runner: Any,
    *,
    draft_bits: int | None = None,
    **kwargs: Any,
) -> UnifiedSpeculatorRouter:
    """Load an optional HF draft model or pass through an existing router."""
    if isinstance(draft_model, UnifiedSpeculatorRouter):
        return draft_model
    drafter = load_chat_drafter(draft_model, target_runner, draft_bits=draft_bits, **kwargs)
    return wrap_drafter_in_router(drafter, target_runner)


_load_draft_model_router = load_draft_model_router

from . import fast_decode as _fd  # noqa: E402

if hasattr(_fd, "register_draft_model_loader"):
    _fd.register_draft_model_loader(load_draft_model_router)


__all__ = [
    "DFlashHFConfig",
    "Eagle3Attention",
    "Eagle3DecoderLayer",
    "Eagle3HFConfig",
    "HFDFlashDrafter",
    "HFEagle3Drafter",
    "Qwen3DFlashAttention",
    "Qwen3DFlashDecoderLayer",
    "SmallModelDrafter",
    "build_target_layer_ids",
    "default_eagle3_target_layer_ids",
    "detect_draft_model_kind",
    "load_chat_drafter",
    "load_draft_model_router",
    "wrap_drafter_in_router",
]
