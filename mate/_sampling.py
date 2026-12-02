"""Shared sampling, EOS detection, loop guard, and incremental detokenization helpers."""
from __future__ import annotations

from collections.abc import Sequence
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

    def step_batch(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        if len(token_ids) == 1:
            return self.step(token_ids[0])
        self._ids.extend(int(t) for t in token_ids)
        total_ids = len(self._ids)
        cur_text = self._decode(self._ids[self._prefix_offset :])
        if cur_text.endswith("\ufffd"):
            for trim in (1, 2, 3):
                end_idx = total_ids - trim
                if end_idx <= self._read_offset:
                    break
                sub_text = self._decode(self._ids[self._prefix_offset : end_idx])
                if not sub_text.endswith("\ufffd"):
                    prefix_len = len(self._prefix_text)
                    if sub_text.startswith(self._prefix_text) or len(sub_text) > prefix_len:
                        delta = sub_text[prefix_len:]
                    else:
                        delta = ""
                    self._read_offset = end_idx
                    self._prefix_text = sub_text
                    self._maybe_slide()
                    return delta
            if (total_ids - self._read_offset) < 4:
                return ""

        prefix_len = len(self._prefix_text)
        if cur_text.startswith(self._prefix_text) or len(cur_text) > prefix_len:
            delta = cur_text[prefix_len:]
        else:
            delta = ""

        self._read_offset = total_ids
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


class OnlineLoopDetector:
    """Rolling-window detector for span loops, template loops, and single-token stuttering."""

    __slots__ = (
        "_min_span",
        "_max_span",
        "_max_repeats",
        "_single_token_limit",
        "_template_ngram",
        "_template_max_hits",
        "_template_window",
        "_cap",
        "_buf",
        "_last_tok",
        "_single_run",
    )

    def __init__(
        self,
        min_span: int = 8,
        max_span: int = 256,
        max_repeats: int = 3,
        template_ngram: int = 6,
        template_max_hits: int = 8,
        template_window: int = 512,
    ) -> None:
        self._min_span = max(1, int(min_span))
        self._max_span = max(self._min_span, int(max_span))
        self._max_repeats = max(2, int(max_repeats))
        self._single_token_limit = 32
        self._template_ngram = max(4, int(template_ngram))
        self._template_max_hits = max(3, int(template_max_hits))
        self._template_window = max(64, int(template_window))
        self._cap = max(self._max_span * self._max_repeats + 16, self._template_window + 16)
        self._buf: list[int] = []
        self._last_tok: int | None = None
        self._single_run = 0

    def reset(self) -> None:
        self._buf.clear()
        self._last_tok = None
        self._single_run = 0

    def push(self, token_id: int) -> bool:
        tok = int(token_id)
        if tok == self._last_tok:
            self._single_run += 1
        else:
            self._last_tok = tok
            self._single_run = 1

        buf = self._buf
        buf.append(tok)
        if len(buf) > self._cap * 2:
            del buf[: -self._cap]

        if self._single_run >= self._single_token_limit:
            return True

        n = len(buf)
        k = self._max_repeats
        max_l = min(self._max_span, n // k)
        if max_l >= self._min_span:
            last_idx = n - 1
            for span in range(self._min_span, max_l + 1):
                if buf[last_idx - span] != tok:
                    continue
                if buf[n - k * span : n - span] == buf[n - (k - 1) * span : n]:
                    return True

        # Template-loop check: catch repetitive bullet/clause templates where only 1-2 words vary
        # (e.g. "- That the entire field of X is a social construct" repeated 8+ times in 512 tokens).
        ng = self._template_ngram
        if n >= ng * self._template_max_hits:
            needle = buf[n - ng : n]
            win_start = max(0, n - self._template_window)
            hits = 0
            limit = n - ng + 1
            first_tok = needle[0]
            pos = win_start
            while pos < limit:
                if buf[pos] == first_tok and buf[pos : pos + ng] == needle:
                    hits += 1
                    if hits >= self._template_max_hits:
                        return True
                    pos += ng
                else:
                    pos += 1
        return False

    update = push


_GPU_SAMPLE_STEP: dict[int, torch.Tensor] = {}


def _apply_sampling_penalties(
    logits: torch.Tensor,
    generated_ids: Sequence[int] | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_sequence_breaker_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    if not generated_ids:
        return logits

    rep = float(repetition_penalty)
    pres = float(presence_penalty)
    freq = float(frequency_penalty)
    dry_mult = float(dry_multiplier)

    has_rep = rep != 1.0 and rep > 0.0
    has_pf = pres != 0.0 or freq != 0.0
    has_dry = dry_mult > 0.0
    if not (has_rep or has_pf or has_dry):
        return logits

    vocab = int(logits.shape[-1])
    if vocab <= 0:
        return logits

    out = logits.clone()

    if has_rep or has_pf:
        counts: dict[int, int] = {}
        for raw_t in generated_ids:
            tid = int(raw_t)
            if 0 <= tid < vocab:
                counts[tid] = counts.get(tid, 0) + 1
        if counts:
            idx_list = list(counts.keys())
            idx_t = torch.tensor(idx_list, dtype=torch.long, device=out.device)
            if has_rep:
                vals = out.index_select(-1, idx_t)
                penalized = torch.where(vals > 0.0, vals / rep, vals * rep)
                out.index_copy_(-1, idx_t, penalized)
            if has_pf:
                pen_list = [pres + freq * counts[tid] for tid in idx_list]
                pen_t = torch.tensor(pen_list, dtype=out.dtype, device=out.device)
                out[..., idx_t] = out[..., idx_t] - pen_t

    if has_dry:
        seq = [int(t) for t in generated_ids]
        n = len(seq)
        if n >= 2:
            breakers = (
                {int(b) for b in dry_sequence_breaker_ids}
                if dry_sequence_breaker_ids is not None
                else set()
            )
            last_tok = seq[-1]
            if last_tok not in breakers:
                allowed_len = max(1, int(dry_allowed_length))
                base = max(1.0, float(dry_base))
                start_idx = max(0, n - 1024)
                max_match: dict[int, int] = {}
                for i in range(start_idx, n - 1):
                    if seq[i] != last_tok:
                        continue
                    cand = seq[i + 1]
                    if cand in breakers or not (0 <= cand < vocab):
                        continue
                    match_len = 1
                    while (
                        i - match_len >= start_idx
                        and seq[i - match_len] == seq[n - 1 - match_len]
                        and seq[i - match_len] not in breakers
                    ):
                        match_len += 1
                    if match_len >= allowed_len:
                        prev = max_match.get(cand, 0)
                        if match_len > prev:
                            max_match[cand] = match_len
                if max_match:
                    idx_list = list(max_match.keys())
                    pen_list = [
                        dry_mult * (base ** min(64, m_len - allowed_len))
                        for m_len in max_match.values()
                    ]
                    idx_t = torch.tensor(idx_list, dtype=torch.long, device=out.device)
                    pen_t = torch.tensor(pen_list, dtype=out.dtype, device=out.device)
                    out[..., idx_t] = out[..., idx_t] - pen_t

    return out


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    min_p: float = 0.0,
    top_k: int = 0,
    seed: int | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    generated_ids: Sequence[int] | None = None,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_sequence_breaker_ids: Sequence[int] | None = None,
) -> int:
    has_penalties = bool(generated_ids) and (
        (float(repetition_penalty) != 1.0 and float(repetition_penalty) > 0.0)
        or float(presence_penalty) != 0.0
        or float(frequency_penalty) != 0.0
        or float(dry_multiplier) > 0.0
    )

    if logits.is_cuda and logits.ndim == 1 and int(top_k) <= 0 and seed is None:
        try:
            from mate.cuda_ext._ops_spec import gpu_sample_top_p_min_p, has_spec_gpu_ops

            if has_spec_gpu_ops():
                gpu_logits = logits.detach()
                if has_penalties:
                    gpu_logits = _apply_sampling_penalties(
                        gpu_logits.to(dtype=torch.float32),
                        generated_ids=generated_ids,
                        repetition_penalty=repetition_penalty,
                        presence_penalty=presence_penalty,
                        frequency_penalty=frequency_penalty,
                        dry_multiplier=dry_multiplier,
                        dry_base=dry_base,
                        dry_allowed_length=dry_allowed_length,
                        dry_sequence_breaker_ids=dry_sequence_breaker_ids,
                    )
                dev_idx = int(gpu_logits.device.index or 0)
                step_c = _GPU_SAMPLE_STEP.get(dev_idx)
                if step_c is None or step_c.device != gpu_logits.device:
                    step_c = torch.zeros((1,), dtype=torch.int64, device=gpu_logits.device)
                    _GPU_SAMPLE_STEP[dev_idx] = step_c
                tok = gpu_sample_top_p_min_p(
                    gpu_logits.unsqueeze(0),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    min_p=float(min_p),
                    seed=0x5EED1234,
                    step_counter=step_c,
                )
                return int(tok[0].item())
        except Exception:
            pass

    if temperature <= 0.0:
        vec = torch.nan_to_num(
            logits.detach().to(dtype=torch.float32), nan=-1e9, posinf=1e4, neginf=-1e9
        )
        if has_penalties:
            vec = _apply_sampling_penalties(
                vec,
                generated_ids=generated_ids,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                dry_multiplier=dry_multiplier,
                dry_base=dry_base,
                dry_allowed_length=dry_allowed_length,
                dry_sequence_breaker_ids=dry_sequence_breaker_ids,
            )
        return int(torch.argmax(vec).item())

    probs = _logits_to_probs(
        logits,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        generated_ids=generated_ids,
        dry_multiplier=dry_multiplier,
        dry_base=dry_base,
        dry_allowed_length=dry_allowed_length,
        dry_sequence_breaker_ids=dry_sequence_breaker_ids,
    )
    rng: torch.Generator | None = None
    if seed is not None:
        gen_dev = probs.device if probs.device.type in ("cpu", "cuda") else torch.device("cpu")
        rng = torch.Generator(device=gen_dev)
        rng.manual_seed(int(seed))
    return _sample_from_probs(probs, rng=rng)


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
    if rng is not None and rng.device != p.device:
        return torch.multinomial(p.to(device=rng.device), 1, generator=rng).to(device=probs.device)
    return torch.multinomial(p, 1, generator=rng)


def _logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
    valid_vocab_size: int | None = None,
    min_p: float = 0.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    generated_ids: Sequence[int] | None = None,
    dry_multiplier: float = 0.0,
    dry_base: float = 1.75,
    dry_allowed_length: int = 2,
    dry_sequence_breaker_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    raw = torch.nan_to_num(
        logits.detach().to(dtype=torch.float32), nan=-1e9, posinf=1e4, neginf=-1e9
    )
    raw = _apply_sampling_penalties(
        raw,
        generated_ids=generated_ids,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        dry_multiplier=dry_multiplier,
        dry_base=dry_base,
        dry_allowed_length=dry_allowed_length,
        dry_sequence_breaker_ids=dry_sequence_breaker_ids,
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

    k = int(top_k)
    if k > 0 and k < int(scaled.shape[-1]):
        kth_vals = torch.topk(scaled, k, dim=-1).values[..., -1:]
        scaled = torch.where(scaled >= kth_vals, scaled, torch.full_like(scaled, float("-inf")))

    mp = float(min_p)
    if 0.0 < mp <= 1.0:
        base_probs = torch.softmax(scaled, dim=-1)
        max_prob = base_probs.max(dim=-1, keepdim=True).values
        keep = base_probs >= (max_prob * mp)
        top_idx = torch.argmax(scaled, dim=-1, keepdim=True)
        keep.scatter_(-1, top_idx, True)
        scaled = torch.where(keep, scaled, torch.full_like(scaled, float("-inf")))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < top_p
        keep[..., 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        out = torch.zeros_like(scaled)
        out.scatter_(-1, sorted_idx, filtered)
        return out

    return torch.softmax(scaled, dim=-1)


def _sample_from_probs(probs: torch.Tensor, rng: torch.Generator | None = None) -> int:
    p = _sanitize_probs(probs)
    if rng is not None and rng.device != p.device:
        return int(torch.multinomial(p.to(device=rng.device), 1, generator=rng).item())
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
