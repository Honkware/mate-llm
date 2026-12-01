"""Shared sampling, EOS detection, and incremental detokenization helpers."""
from __future__ import annotations

from typing import Any

import torch


class _IncrementalDetokenizer:
    """O(1) sliding-window incremental detokenizer preserving BPE/SentencePiece/UTF-8 parity."""

    __slots__ = (
        "_tokenizer",
        "_skip_special_tokens",
        "_window",
        "_max_window",
        "_ids",
        "_prefix_offset",
        "_read_offset",
        "_prefix_text",
        "_accepts_skip_kw",
    )

    def __init__(
        self,
        tokenizer: Any,
        skip_special_tokens: bool = True,
        window: int = 16,
    ) -> None:
        self._tokenizer = tokenizer
        self._skip_special_tokens = skip_special_tokens
        self._window = max(4, int(window))
        self._max_window = self._window * 2
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0
        self._prefix_text = ""
        self._accepts_skip_kw = True

    def _decode(self, ids: list[int]) -> str:
        if not ids:
            return ""
        if self._accepts_skip_kw:
            try:
                return self._tokenizer.decode(ids, skip_special_tokens=self._skip_special_tokens)
            except TypeError:
                self._accepts_skip_kw = False
        return self._tokenizer.decode(ids)

    def _maybe_slide(self) -> None:
        if self._read_offset - self._prefix_offset < self._max_window:
            return
        cand = self._read_offset - self._window
        for shift in range(4):
            pos = cand - shift
            if pos <= self._prefix_offset:
                return
            cand_text = self._decode(self._ids[pos : self._read_offset])
            if not cand_text:
                if not self._prefix_text:
                    self._prefix_offset = pos
                    self._prefix_text = ""
                return
            if not cand_text.startswith("\ufffd") and not cand_text.endswith("\ufffd"):
                self._prefix_offset = pos
                self._prefix_text = cand_text
                return

    def step(self, token_id: int) -> str:
        self._ids.append(int(token_id))
        cur_text = self._decode(self._ids[self._prefix_offset :])
        if cur_text.endswith("\ufffd") and (len(self._ids) - self._read_offset) < 4:
            return ""

        prefix_len = len(self._prefix_text)
        if cur_text.startswith(self._prefix_text) or len(cur_text) > prefix_len:
            delta = cur_text[prefix_len:]
        else:
            delta = ""

        self._read_offset = len(self._ids)
        self._prefix_text = cur_text
        self._maybe_slide()
        return delta

    def flush(self) -> str:
        if self._read_offset >= len(self._ids):
            return ""
        cur_text = self._decode(self._ids[self._prefix_offset :])
        prefix_len = len(self._prefix_text)
        if cur_text.startswith(self._prefix_text) or len(cur_text) > prefix_len:
            delta = cur_text[prefix_len:]
        else:
            delta = ""
        self._read_offset = len(self._ids)
        self._prefix_text = cur_text
        return delta


_GPU_SAMPLE_STEP: dict[int, torch.Tensor] = {}


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    min_p: float = 0.0,
) -> int:
    if logits.is_cuda and logits.ndim == 1:
        try:
            from mate.cuda_ext._ops_spec import gpu_sample_top_p_min_p, has_spec_gpu_ops

            if has_spec_gpu_ops():
                dev_idx = int(logits.device.index or 0)
                step_c = _GPU_SAMPLE_STEP.get(dev_idx)
                if step_c is None or step_c.device != logits.device:
                    step_c = torch.zeros((1,), dtype=torch.int64, device=logits.device)
                    _GPU_SAMPLE_STEP[dev_idx] = step_c
                tok = gpu_sample_top_p_min_p(
                    logits.detach().unsqueeze(0),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    min_p=float(min_p),
                    seed=0x5EED1234,
                    step_counter=step_c,
                )
                return int(tok[0].item())
        except Exception:
            pass

    vec = torch.nan_to_num(
        logits.detach().to(dtype=torch.float32), nan=-1e9, posinf=1e4, neginf=-1e9
    )
    if temperature <= 0.0:
        return int(torch.argmax(vec).item())

    scaled = torch.nan_to_num(
        vec / float(temperature), nan=-1e9, posinf=1e4, neginf=-1e9
    )
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        keep = (cumprobs - probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, probs, torch.zeros_like(probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        pick_t = _sample_idx_from_probs_tensor(filtered)
        return int(sorted_idx.gather(-1, pick_t).item())

    probs = torch.softmax(scaled, dim=-1)
    return _sample_from_probs(probs)


def _is_eos(token_id: int, eos_token_id: Any) -> bool:
    if eos_token_id is None:
        return False
    if isinstance(eos_token_id, (list, tuple, set)):
        return token_id in eos_token_id
    return token_id == int(eos_token_id)


_CHAT_STOP_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<end_of_turn>",
    "<turn|>",
    "<|turn>",
    "<|turn|>",
    "<|return|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<\uff5chy_EOT\uff5c>",
)


def _collect_eos_ids(tokenizer: Any, model: Any = None) -> set[int] | None:
    """Collect all EOS and chat turn-end token IDs from tokenizer, generation_config, and config."""
    ids: set[int] = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                    ids.add(int(item))
        elif isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            ids.add(int(val))

    if tokenizer is not None:
        _add(getattr(tokenizer, "eos_token_id", None))
    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            _add(getattr(gen_cfg, "eos_token_id", None))
        cfg = getattr(model, "config", None)
        if cfg is not None:
            _add(getattr(cfg, "eos_token_id", None))
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None:
                _add(getattr(text_cfg, "eos_token_id", None))

    added_enc = getattr(tokenizer, "added_tokens_encoder", None) if tokenizer is not None else None
    if isinstance(added_enc, dict):
        for tok_str in _CHAT_STOP_SPECIAL_TOKENS:
            tid = added_enc.get(tok_str)
            if isinstance(tid, int) and tid >= 0:
                ids.add(int(tid))

    return ids if ids else None


def _mask_padding_logits(logits: torch.Tensor, valid_vocab_size: int | None) -> torch.Tensor:
    if valid_vocab_size is None or valid_vocab_size >= logits.shape[-1]:
        return logits
    out = logits.clone()
    out[..., valid_vocab_size:] = float("-inf")
    return out


def _sanitize_probs(probs: torch.Tensor) -> torch.Tensor:
    """Branchless probability sanitization with uniform fallback and zero GPU->CPU sync."""
    p = torch.nan_to_num(probs.to(dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p = torch.clamp(p, min=0.0)
    total = p.sum(dim=-1, keepdim=True)
    valid = torch.isfinite(total) & (total > 0.0)
    safe_total = torch.where(valid, total, torch.ones_like(total))
    norm_p = p / safe_total
    uniform_val = 1.0 / max(1, int(p.shape[-1]) if p.ndim > 0 else int(p.numel()))
    return torch.where(valid, norm_p, torch.full_like(p, uniform_val))


def _sample_idx_from_probs_tensor(
    probs: torch.Tensor, rng: torch.Generator | None = None
) -> torch.Tensor:
    p = _sanitize_probs(probs)
    if rng is not None and p.device.type != "cpu":
        # Draw on CPU when caller supplies a CPU Generator so tests stay deterministic.
        return torch.multinomial(p.cpu(), 1, generator=rng).to(device=probs.device)
    return torch.multinomial(p, 1, generator=rng)


def _logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
) -> torch.Tensor:
    raw = torch.nan_to_num(
        logits.detach().to(dtype=torch.float32), nan=-1e9, posinf=1e4, neginf=-1e9
    )
    if temperature <= 0.0:
        vec = _mask_padding_logits(raw, valid_vocab_size)
        probs = torch.zeros_like(vec)
        idx = torch.argmax(vec, dim=-1, keepdim=True)
        probs.scatter_(-1, idx, 1.0)
        return probs

    scaled = torch.nan_to_num(
        raw / float(temperature), nan=-1e9, posinf=1e4, neginf=-1e9
    )
    scaled = _mask_padding_logits(scaled, valid_vocab_size)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        out = torch.zeros_like(scaled)
        out.scatter_(0, sorted_idx, filtered)
        return out

    return torch.softmax(scaled, dim=-1)


def _sample_from_probs(probs: torch.Tensor, rng: torch.Generator | None = None) -> int:
    p = _sanitize_probs(probs)
    if rng is not None and p.device.type != "cpu":
        # Draw on CPU when caller supplies a CPU Generator so tests stay deterministic.
        return int(torch.multinomial(p.cpu(), 1, generator=rng).item())
    return int(torch.multinomial(p, 1, generator=rng).item())


def _sample_with_generator(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        raw = torch.nan_to_num(
            logits.detach().to(dtype=torch.float32), nan=-1e9, posinf=1e4, neginf=-1e9
        )
        masked = _mask_padding_logits(raw, valid_vocab_size)
        return int(torch.argmax(masked).item())
    if rng is None and valid_vocab_size is None:
        return _sample_next_token(logits, temperature, top_p)
    probs = _logits_to_probs(logits, temperature, top_p, valid_vocab_size=valid_vocab_size)
    return _sample_from_probs(probs, rng=rng)
