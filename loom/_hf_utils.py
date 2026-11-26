"""Shared Hugging Face model inspection, signature, RoPE, and norm/activation helpers."""
from __future__ import annotations

import inspect
import math
from typing import Any
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

_SIG_CACHE: weakref.WeakKeyDictionary[Any, tuple[frozenset[str], bool]] = weakref.WeakKeyDictionary()
_TRANSFORMERS_MAJOR: int | None = None


def _get_transformers_major() -> int:
    global _TRANSFORMERS_MAJOR
    if _TRANSFORMERS_MAJOR is not None:
        return _TRANSFORMERS_MAJOR
    try:
        import transformers

        _TRANSFORMERS_MAJOR = int(transformers.__version__.split(".", 1)[0])
    except (ImportError, AttributeError, ValueError):
        _TRANSFORMERS_MAJOR = 0
    return _TRANSFORMERS_MAJOR


def _infer_model_device(model: Any) -> torch.device:
    params = getattr(model, "parameters", None)
    if callable(params):
        first = next(params(), None)
        if first is not None:
            return first.device
    bufs = getattr(model, "buffers", None)
    if callable(bufs):
        first_buf = next(bufs(), None)
        if first_buf is not None:
            return first_buf.device
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str):
        return torch.device(dev)
    return torch.device("cpu")


def _get_callable_signature_info(fn: Any) -> tuple[frozenset[str], bool]:
    """Return cached (param_names, has_var_keyword) for callable fn."""
    fn_key = getattr(fn, "__func__", fn)
    try:
        cached = _SIG_CACHE.get(fn_key)
        if cached is not None:
            return cached
    except TypeError:
        fn_key = None

    try:
        params = inspect.signature(fn).parameters
        info = (
            frozenset(params.keys()),
            any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()),
        )
    except (TypeError, ValueError):
        info = (frozenset(), True)

    if fn_key is not None:
        try:
            _SIG_CACHE[fn_key] = info
        except TypeError:
            pass
    return info


def _resolve_cache_kwarg(param_names: frozenset[str], model: Any) -> str:
    if "past_key_values" in param_names and "cache" not in param_names:
        return "past_key_values"
    if "cache" in param_names:
        return "cache"
    if hasattr(model, "_prepare_cache_for_generation") and _get_transformers_major() >= 5:
        return "cache"
    return "past_key_values"


def _cache_kwarg_name(fn: Any, model: Any) -> str:
    param_names, _ = _get_callable_signature_info(fn)
    return _resolve_cache_kwarg(param_names, model)


def _extract_past_kv(output: Any) -> Any:
    if hasattr(output, "cache") and output.cache is not None:
        return output.cache
    if hasattr(output, "past_key_values") and output.past_key_values is not None:
        return output.past_key_values
    return None


def _unwrap_text_backbone(model: nn.Module) -> tuple[nn.Module, nn.Module, Any]:
    """Return (text_backbone, lm_head, text_config) for CausalLM or ConditionalGeneration."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        raise ValueError("model must expose lm_head")
    inner = getattr(model, "model", None)
    if inner is None:
        raise ValueError("model must expose .model")
    if hasattr(inner, "language_model"):
        backbone = inner.language_model
        cfg = getattr(backbone, "config", None) or getattr(
            getattr(model, "config", None), "text_config", getattr(model, "config", None)
        )
        return backbone, lm_head, cfg
    return inner, lm_head, getattr(model, "config", None)


def _extract_rmsnorm_params(norm: nn.Module | None) -> tuple[torch.Tensor, float, float] | None:
    """Detect standard RMSNorm modules and return (weight, eps, weight_offset) or None."""
    if norm is None:
        return None
    w = getattr(norm, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1:
        return None
    if getattr(norm, "bias", None) is not None:
        return None
    eps_raw = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
    if not isinstance(eps_raw, (int, float)):
        return None
    name = type(norm).__name__.lower()
    if "rmsnorm" not in name and "rms_norm" not in name:
        return None
    eps = float(eps_raw)
    # Probe a single constant vector once at init to detect (1 + w) offsets (Gemma / Qwen3.5).
    with torch.no_grad():
        probe = torch.ones((1, 1, w.shape[0]), dtype=w.dtype, device=w.device)
        out = norm(probe).to(torch.float32).reshape(-1)
        scale = 1.0 / math.sqrt(1.0 + eps)
        wf = w.detach().to(torch.float32)
        err0 = float((out - wf * scale).abs().max().item())
        err1 = float((out - (wf + 1.0) * scale).abs().max().item())
    if err0 <= 5e-2 and err0 <= err1:
        return (w, eps, 0.0)
    if err1 <= 5e-2:
        return (w, eps, 1.0)
    return None


def _is_silu_activation(act_fn: Any) -> bool:
    if act_fn is F.silu or isinstance(act_fn, nn.SiLU):
        return True
    return type(act_fn).__name__ in ("SiLU", "SiLUActivation")


def _is_gelu_tanh_activation(act_fn: Any) -> bool:
    if act_fn is None:
        return False
    name = type(act_fn).__name__.lower()
    if "gelutanh" in name or "newgelu" in name or "gelu_pytorch_tanh" in name:
        return True
    try:
        probe = torch.tensor([-1.5, -0.25, 0.5, 2.0], dtype=torch.float32)
        out = act_fn(probe)
        ref = F.gelu(probe, approximate="tanh")
        return bool(torch.allclose(out.to(torch.float32), ref, atol=1e-4, rtol=1e-4))
    except Exception:
        return False


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def _apply_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rot_dim = int(cos.shape[-1])
    if rot_dim == int(q.shape[-1]):
        return _apply_rope(q, k, cos, sin)
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_e, k_e = _apply_rope(q_rot, k_rot, cos, sin)
    return torch.cat((q_e, q_pass), dim=-1), torch.cat((k_e, k_pass), dim=-1)


def _apply_partial_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    rot_dim = int(cos.shape[-1])
    if rot_dim == int(x.shape[-1]):
        half = rot_dim // 2
        x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x * cos) + (x_rot * sin)
    x_r, x_p = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    x_rot = torch.cat((-x_r[..., half:], x_r[..., :half]), dim=-1)
    return torch.cat(((x_r * cos) + (x_rot * sin), x_p), dim=-1)


def _rotary_accepts_layer_type(rotary_emb: Any) -> bool:
    fn = rotary_emb.forward if hasattr(rotary_emb, "forward") else rotary_emb
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "layer_type" in params


def _precompute_rope_tables(
    rotary_emb: Any,
    max_seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dummy_x = torch.empty((1, 1, head_dim), dtype=dtype, device=device)
    pos_ids = torch.arange(max_seq_len, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        if layer_type is not None and _rotary_accepts_layer_type(rotary_emb):
            cos, sin = rotary_emb(dummy_x, pos_ids, layer_type=layer_type)
        else:
            cos, sin = rotary_emb(dummy_x, pos_ids)
    cos_cache = cos.squeeze(0).to(device=device, dtype=dtype).contiguous()
    sin_cache = sin.squeeze(0).to(device=device, dtype=dtype).contiguous()
    return cos_cache, sin_cache
