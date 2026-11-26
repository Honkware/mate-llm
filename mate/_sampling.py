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


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    vec = logits.detach().to(dtype=torch.float32)
    if temperature <= 0.0:
        return int(torch.argmax(vec).item())

    scaled = vec / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        keep = (cumprobs - probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, probs, torch.zeros_like(probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(filtered, 1).item())
        return int(sorted_idx[pick].item())

    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, 1).item())


def _is_eos(token_id: int, eos_token_id: Any) -> bool:
    if eos_token_id is None:
        return False
    if isinstance(eos_token_id, (list, tuple, set)):
        return token_id in eos_token_id
    return token_id == int(eos_token_id)


def _mask_padding_logits(logits: torch.Tensor, valid_vocab_size: int | None) -> torch.Tensor:
    if valid_vocab_size is None or valid_vocab_size >= logits.shape[-1]:
        return logits
    out = logits.clone()
    out[..., valid_vocab_size:] = float("-inf")
    return out


def _logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
) -> torch.Tensor:
    vec = _mask_padding_logits(logits.detach().to(dtype=torch.float32), valid_vocab_size)
    if temperature <= 0.0:
        probs = torch.zeros_like(vec)
        probs[int(torch.argmax(vec).item())] = 1.0
        return probs

    scaled = vec / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum().clamp_min(1e-12)
        out = torch.zeros_like(vec)
        out.scatter_(0, sorted_idx, filtered)
        return out

    return torch.softmax(scaled, dim=-1)


def _sample_from_probs(probs: torch.Tensor, rng: torch.Generator | None = None) -> int:
    if rng is not None and probs.device.type != "cpu":
        # Draw on CPU when caller supplies a CPU Generator so tests stay deterministic.
        return int(torch.multinomial(probs.cpu(), 1, generator=rng).item())
    return int(torch.multinomial(probs, 1, generator=rng).item())


def _sample_with_generator(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    valid_vocab_size: int | None = None,
    rng: torch.Generator | None = None,
) -> int:
    masked = _mask_padding_logits(logits, valid_vocab_size)
    if temperature <= 0.0:
        return int(torch.argmax(masked.detach().to(torch.float32)).item())
    if rng is None:
        return _sample_next_token(masked, temperature, top_p)
    probs = _logits_to_probs(masked, temperature, top_p)
    return _sample_from_probs(probs, rng=rng)
