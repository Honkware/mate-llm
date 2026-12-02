"""Zero-host-sync GPU speculative verification, Top-P/Min-P sampling, and C++ Suffix Trie."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ._build import _use_direct_ext, get_cuda_ext, is_available

_MASK64 = 0xFFFFFFFFFFFFFFFF
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_GOLDEN64 = 0x9E3779B97F4A7C15
_MAX_INDEX_LEN = 16


def has_spec_gpu_ops() -> bool:
    """Return True if the compiled CUDA extension exports mate_spec_gpu kernels."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return (
        hasattr(ext, "mate_cuda_spec_verify_greedy")
        and hasattr(ext, "mate_cuda_spec_verify_stochastic")
        and hasattr(ext, "mate_cuda_gpu_sample_top_p_min_p")
    )


def has_cpp_suffix_trie() -> bool:
    """Return True if the compiled extension exports MateCppSuffixTrie."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "MateCppSuffixTrie")


def _mix_seed_step(seed: int, step: int) -> int:
    x = (int(seed) & _MASK64) ^ (((int(step) & _MASK64) + _GOLDEN64) & _MASK64)
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return int((x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF)


def _sanitize_logits_f32(logits: torch.Tensor) -> torch.Tensor:
    lg = logits.to(dtype=torch.float32)
    return torch.nan_to_num(lg, nan=-1e30, posinf=1e30, neginf=-1e30).clamp(-1e30, 1e30)


def _sanitize_scaled_f32(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    inv_t = 1.0 / float(temperature)
    scaled = logits.to(dtype=torch.float32) * inv_t
    return torch.nan_to_num(scaled, nan=-1e30, posinf=1e30, neginf=-1e30).clamp(-1e30, 1e30)


def spec_verify_greedy(
    target_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    out_tokens: torch.Tensor | None = None,
    out_n_accepted: torch.Tensor | None = None,
    out_next_token: torch.Tensor | None = None,
    scratch_argmax: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync greedy speculative verification with in-place seq_lens update.

    Dispatches to ``mate_cuda_spec_verify_greedy`` when running on CUDA with the
    compiled extension; otherwise runs an exact pure-PyTorch implementation.
    """
    if target_logits.ndim != 3:
        raise ValueError(f"target_logits must be 3D [B, K+1, V], got shape {tuple(target_logits.shape)}")
    if draft_ids.ndim != 2:
        raise ValueError(f"draft_ids must be 2D [B, K], got shape {tuple(draft_ids.shape)}")
    bsz, kp1, vocab = target_logits.shape
    k = int(draft_ids.shape[1])
    if vocab <= 0:
        raise ValueError(f"vocab size V must be > 0, got {vocab}")
    if int(draft_ids.shape[0]) != bsz or kp1 != k + 1:
        raise ValueError(
            f"shape mismatch: target_logits={tuple(target_logits.shape)}, draft_ids={tuple(draft_ids.shape)}"
        )
    if seq_lens.numel() < bsz:
        raise ValueError(f"seq_lens must have at least {bsz} elements, got {seq_lens.numel()}")

    dev = target_logits.device
    if out_tokens is None:
        out_tokens = torch.empty((bsz, kp1), dtype=torch.int64, device=dev)
    if out_n_accepted is None:
        out_n_accepted = torch.empty((bsz,), dtype=torch.int32, device=dev)
    if out_next_token is None:
        out_next_token = torch.empty((bsz,), dtype=torch.int64, device=dev)

    if (
        target_logits.is_cuda
        and draft_ids.is_cuda
        and seq_lens.is_cuda
        and out_tokens.is_cuda
        and out_n_accepted.is_cuda
        and out_next_token.is_cuda
        and seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
        and out_tokens.dtype == torch.int64
        and out_tokens.is_contiguous()
        and out_n_accepted.dtype == torch.int32
        and out_n_accepted.is_contiguous()
        and out_next_token.dtype == torch.int64
        and out_next_token.is_contiguous()
        and _use_direct_ext()
        and has_spec_gpu_ops()
    ):
        ext = get_cuda_ext()
        use_scratch = (
            scratch_argmax is not None
            and scratch_argmax.is_cuda
            and scratch_argmax.dtype == torch.int64
            and scratch_argmax.is_contiguous()
            and scratch_argmax.numel() >= bsz * kp1
        )
        if use_scratch:
            try:
                ext.mate_cuda_spec_verify_greedy(
                    target_logits,
                    draft_ids,
                    seq_lens,
                    out_tokens,
                    out_n_accepted,
                    out_next_token,
                    scratch_argmax,
                )
                return out_tokens, out_n_accepted, out_next_token
            except TypeError:
                pass
        ext.mate_cuda_spec_verify_greedy(
            target_logits,
            draft_ids,
            seq_lens,
            out_tokens,
            out_n_accepted,
            out_next_token,
        )
        return out_tokens, out_n_accepted, out_next_token

    if bsz == 0:
        return out_tokens, out_n_accepted, out_next_token

    lg_f32 = _sanitize_logits_f32(target_logits)
    if (
        scratch_argmax is not None
        and scratch_argmax.device == dev
        and scratch_argmax.dtype == torch.int64
        and scratch_argmax.is_contiguous()
        and scratch_argmax.numel() >= bsz * kp1
    ):
        row_argmax = scratch_argmax.view(-1)[: bsz * kp1].view(bsz, kp1)
        torch.argmax(lg_f32, dim=-1, out=row_argmax)
    else:
        row_argmax = torch.argmax(lg_f32, dim=-1).to(dtype=torch.int64)
    d_i64 = draft_ids.to(device=dev, dtype=torch.int64)

    if k > 0:
        matches = row_argmax[:, :k] == d_i64
        prefix_ok = torch.cumprod(matches.to(dtype=torch.int32), dim=1)
        n_acc = prefix_ok.sum(dim=1).to(dtype=torch.int32)
    else:
        n_acc = torch.zeros((bsz,), dtype=torch.int32, device=dev)

    out_tokens.view(-1)[: bsz * kp1].view(bsz, kp1).copy_(row_argmax)
    out_n_accepted.view(-1)[:bsz].copy_(n_acc)
    next_tok = row_argmax.gather(1, n_acc.to(dtype=torch.int64).unsqueeze(1)).squeeze(1)
    out_next_token.view(-1)[:bsz].copy_(next_tok)
    seq_lens.view(-1)[:bsz].add_(n_acc.to(device=seq_lens.device, dtype=seq_lens.dtype) + 1)
    return out_tokens, out_n_accepted, out_next_token


def spec_verify_stochastic(
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    temperature: float = 1.0,
    seed: int = 0,
    step_counter: torch.Tensor | None = None,
    out_tokens: torch.Tensor | None = None,
    out_n_accepted: torch.Tensor | None = None,
    out_next_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-host-sync lossless stochastic speculative verification (Leviathan/Chen).

    Dispatches to ``mate_cuda_spec_verify_stochastic`` when running on CUDA with the
    compiled extension; otherwise executes the exact pure-PyTorch rejection sampler.
    """
    if target_logits.ndim != 3 or draft_logits.ndim != 3:
        raise ValueError(
            f"target_logits and draft_logits must be 3D, got {tuple(target_logits.shape)} and {tuple(draft_logits.shape)}"
        )
    if draft_ids.ndim != 2:
        raise ValueError(f"draft_ids must be 2D [B, K], got shape {tuple(draft_ids.shape)}")
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}")

    bsz, kp1, vocab = target_logits.shape
    k = int(draft_ids.shape[1])
    if vocab <= 0:
        raise ValueError(f"vocab size V must be > 0, got {vocab}")
    if (
        int(draft_logits.shape[0]) != bsz
        or int(draft_ids.shape[0]) != bsz
        or kp1 != k + 1
        or int(draft_logits.shape[1]) != k
        or int(draft_logits.shape[2]) != vocab
    ):
        raise ValueError(
            f"shape mismatch: target={tuple(target_logits.shape)}, "
            f"draft={tuple(draft_logits.shape)}, draft_ids={tuple(draft_ids.shape)}"
        )
    if seq_lens.numel() < bsz:
        raise ValueError(f"seq_lens must have at least {bsz} elements, got {seq_lens.numel()}")

    dev = target_logits.device
    if step_counter is None:
        step_counter = torch.zeros((1,), dtype=torch.int64, device=dev)
    if step_counter.numel() < 1:
        raise ValueError("step_counter must have at least 1 element")
    if out_tokens is None:
        out_tokens = torch.empty((bsz, kp1), dtype=torch.int64, device=dev)
    if out_n_accepted is None:
        out_n_accepted = torch.empty((bsz,), dtype=torch.int32, device=dev)
    if out_next_token is None:
        out_next_token = torch.empty((bsz,), dtype=torch.int64, device=dev)

    if (
        target_logits.is_cuda
        and draft_logits.is_cuda
        and draft_ids.is_cuda
        and seq_lens.is_cuda
        and step_counter.is_cuda
        and out_tokens.is_cuda
        and out_n_accepted.is_cuda
        and out_next_token.is_cuda
        and seq_lens.dtype == torch.int32
        and seq_lens.is_contiguous()
        and step_counter.dtype == torch.int64
        and step_counter.is_contiguous()
        and out_tokens.dtype == torch.int64
        and out_tokens.is_contiguous()
        and out_n_accepted.dtype == torch.int32
        and out_n_accepted.is_contiguous()
        and out_next_token.dtype == torch.int64
        and out_next_token.is_contiguous()
        and _use_direct_ext()
        and has_spec_gpu_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_spec_verify_stochastic(
            target_logits,
            draft_logits,
            draft_ids,
            seq_lens,
            float(temperature),
            int(seed),
            step_counter,
            out_tokens,
            out_n_accepted,
            out_next_token,
        )
        return out_tokens, out_n_accepted, out_next_token

    step = int(step_counter.view(-1)[0].item())
    if bsz == 0:
        step_counter.view(-1)[0] += 1
        return out_tokens, out_n_accepted, out_next_token

    gen = torch.Generator(device=dev)
    gen.manual_seed(_mix_seed_step(int(seed), step))

    out_tok_view = out_tokens.view(-1)[: bsz * kp1].view(bsz, kp1)
    out_n_view = out_n_accepted.view(-1)[:bsz]
    out_next_view = out_next_token.view(-1)[:bsz]

    d_i64 = draft_ids.to(device=dev, dtype=torch.int64)
    active = torch.ones((bsz,), dtype=torch.bool, device=dev)
    n_acc = torch.zeros((bsz,), dtype=torch.int32, device=dev)

    for j in range(k):
        if not bool(active.any().item()):
            break
        p_j = torch.softmax(_sanitize_scaled_f32(target_logits[:, j, :], temperature), dim=-1)
        q_j = torch.softmax(_sanitize_scaled_f32(draft_logits[:, j, :], temperature), dim=-1)

        d_j = d_i64[:, j]
        valid_d = (d_j >= 0) & (d_j < vocab)
        safe_d = d_j.clamp(0, vocab - 1)
        p_d = p_j.gather(1, safe_d.unsqueeze(1)).squeeze(1)
        q_d = q_j.gather(1, safe_d.unsqueeze(1)).squeeze(1)
        ratio = torch.where(
            q_d > 0.0,
            torch.clamp(p_d / q_d.clamp_min(1e-30), max=1.0),
            torch.ones_like(p_d),
        )
        u = torch.rand((bsz,), generator=gen, device=dev, dtype=torch.float32)

        accept_j = active & valid_d & (u < ratio)
        reject_j = active & (~accept_j)

        if bool(accept_j.any().item()):
            out_tok_view[accept_j, j] = d_j[accept_j]
            n_acc[accept_j] += 1

        if bool(reject_j.any().item()):
            p_rej = p_j[reject_j]
            q_rej = q_j[reject_j]
            diff = torch.clamp(p_rej - q_rej, min=0.0)
            diff_sum = diff.sum(dim=-1, keepdim=True)
            zero_rows = (diff_sum <= 0.0).squeeze(1)
            if bool(zero_rows.any().item()):
                fallback_arg = torch.argmax(p_rej[zero_rows], dim=-1)
                fallback_oh = torch.zeros_like(diff[zero_rows])
                fallback_oh.scatter_(1, fallback_arg.unsqueeze(1), 1.0)
                diff[zero_rows] = fallback_oh
                diff_sum = diff.sum(dim=-1, keepdim=True)
            res_probs = diff / diff_sum.clamp_min(1e-30)
            corr = torch.multinomial(res_probs, num_samples=1, generator=gen).squeeze(1)
            out_tok_view[reject_j, j] = corr
            out_next_view[reject_j] = corr
            active[reject_j] = False

    if bool(active.any().item()):
        p_bonus = torch.softmax(_sanitize_scaled_f32(target_logits[active, k, :], temperature), dim=-1)
        bonus = torch.multinomial(p_bonus, num_samples=1, generator=gen).squeeze(1)
        out_tok_view[active, k] = bonus
        out_next_view[active] = bonus

    out_n_view.copy_(n_acc)
    seq_lens.view(-1)[:bsz].add_(n_acc.to(device=seq_lens.device, dtype=seq_lens.dtype) + 1)
    step_counter.view(-1)[0] += 1
    return out_tokens, out_n_accepted, out_next_token


def gpu_sample_top_p_min_p(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seed: int = 0,
    step_counter: torch.Tensor | None = None,
    out_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-host-sync GPU Top-P / Min-P / Temperature sampler with exact CPU fallback.

    Dispatches to ``mate_cuda_gpu_sample_top_p_min_p`` when running on CUDA with the
    compiled extension; otherwise executes the exact pure-PyTorch implementation.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D [B, V], got shape {tuple(logits.shape)}")
    bsz, vocab = logits.shape
    if vocab <= 0:
        raise ValueError(f"vocab size V must be > 0, got {vocab}")
    if not (0.0 < float(top_p) <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
    if not (0.0 <= float(min_p) <= 1.0):
        raise ValueError(f"min_p must be in [0.0, 1.0], got {min_p}")

    dev = logits.device
    if step_counter is None:
        step_counter = torch.zeros((1,), dtype=torch.int64, device=dev)
    if step_counter.numel() < 1:
        raise ValueError("step_counter must have at least 1 element")
    if out_tokens is None:
        out_tokens = torch.empty((bsz,), dtype=torch.int64, device=dev)
    if out_tokens.numel() < bsz:
        raise ValueError(f"out_tokens must have at least {bsz} elements, got {out_tokens.numel()}")

    if (
        logits.is_cuda
        and step_counter.is_cuda
        and out_tokens.is_cuda
        and step_counter.dtype == torch.int64
        and step_counter.is_contiguous()
        and out_tokens.dtype == torch.int64
        and out_tokens.is_contiguous()
        and _use_direct_ext()
        and has_spec_gpu_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_gpu_sample_top_p_min_p(
            logits,
            float(temperature),
            float(top_p),
            float(min_p),
            int(seed),
            step_counter,
            out_tokens,
        )
        return out_tokens

    step = int(step_counter.view(-1)[0].item())
    if bsz == 0:
        step_counter.view(-1)[0] += 1
        return out_tokens

    out_view = out_tokens.view(-1)[:bsz]
    if float(temperature) <= 0.0:
        lg_f32 = _sanitize_logits_f32(logits)
        out_view.copy_(torch.argmax(lg_f32, dim=-1).to(dtype=torch.int64))
        step_counter.view(-1)[0] += 1
        return out_tokens

    scaled = _sanitize_scaled_f32(logits, float(temperature))
    probs = torch.softmax(scaled, dim=-1)
    argmax_idx = torch.argmax(scaled, dim=-1, keepdim=True)

    if float(min_p) > 0.0:
        p_max = probs.max(dim=-1, keepdim=True).values
        keep_min = probs >= (float(min_p) * p_max)
        keep_min.scatter_(1, argmax_idx, True)
        probs = torch.where(keep_min, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-30)

    gen = torch.Generator(device=dev)
    gen.manual_seed(_mix_seed_step(int(seed), step))

    if float(top_p) < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True, stable=True)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumprobs - sorted_probs) < float(top_p)
        keep[:, 0] = True
        filtered = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        picked_rank = torch.multinomial(filtered, num_samples=1, generator=gen)
        sampled = sorted_idx.gather(1, picked_rank).squeeze(1)
    else:
        sampled = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)

    out_view.copy_(sampled.to(dtype=torch.int64))
    step_counter.view(-1)[0] += 1
    return out_tokens


def _py_mix_token(tok: int) -> int:
    x = ((int(tok) & _MASK64) + _GOLDEN64) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _py_make_key(hash_val: int, length: int) -> int:
    return (hash_val ^ ((int(length) * _GOLDEN64) & _MASK64)) & _MASK64


class _PySuffixTrie:
    """Exact pure-Python rolling 64-bit hash-map suffix trie matching MateCppSuffixTrie."""

    __slots__ = ("_history", "_table")

    def __init__(self) -> None:
        self._history: list[int] = []
        self._table: dict[int, list[int]] = {}

    def _suffix_equals(self, end_a: int, end_b: int, length: int) -> bool:
        if end_a - length + 1 < 0 or end_b - length + 1 < 0:
            return False
        hist = self._history
        for off in range(length):
            if hist[end_a - off] != hist[end_b - off]:
                return False
        return True

    def reset(self) -> None:
        self._history.clear()
        self._table.clear()

    def observe(self, tokens: Sequence[int]) -> None:
        hist = self._history
        table = self._table
        for raw_tok in tokens:
            tok = int(raw_tok)
            pos = len(hist)
            hist.append(tok)
            max_l = min(pos + 1, _MAX_INDEX_LEN)
            h = _FNV_OFFSET
            for length in range(1, max_l + 1):
                cur_tok = hist[pos - length + 1]
                h = ((h * _FNV_PRIME) & _MASK64) ^ _py_mix_token(cur_tok)
                key = _py_make_key(h, length)
                bucket = table.get(key)
                if bucket is None:
                    table[key] = [pos]
                else:
                    bucket.append(pos)

    def crop(self, new_len: int) -> None:
        target = max(0, int(new_len))
        hist = self._history
        table = self._table
        if target >= len(hist):
            return
        while len(hist) > target:
            pos = len(hist) - 1
            max_l = min(pos + 1, _MAX_INDEX_LEN)
            h = _FNV_OFFSET
            for length in range(1, max_l + 1):
                cur_tok = hist[pos - length + 1]
                h = ((h * _FNV_PRIME) & _MASK64) ^ _py_mix_token(cur_tok)
                key = _py_make_key(h, length)
                bucket = table.get(key)
                if bucket is not None:
                    if bucket and bucket[-1] == pos:
                        bucket.pop()
                    else:
                        for idx in range(len(bucket) - 1, -1, -1):
                            if bucket[idx] == pos:
                                bucket.pop(idx)
                                break
                    if not bucket:
                        del table[key]
            hist.pop()

    def propose(
        self,
        max_k: int,
        min_match_len: int = 2,
        max_match_len: int = 16,
    ) -> list[int]:
        hist = self._history
        n = len(hist)
        k_cap = int(max_k)
        if k_cap <= 0 or n < 2:
            return []

        min_len = max(1, int(min_match_len))
        max_len = min(int(max_match_len), n - 1)
        if max_len < min_len:
            return []

        idx_cap = min(max_len, _MAX_INDEX_LEN)
        keys = [0] * (idx_cap + 1)
        h = _FNV_OFFSET
        for length in range(1, idx_cap + 1):
            cur_tok = hist[n - length]
            h = ((h * _FNV_PRIME) & _MASK64) ^ _py_mix_token(cur_tok)
            keys[length] = _py_make_key(h, length)

        end_cur = n - 1
        table = self._table

        if max_len > _MAX_INDEX_LEN:
            bucket = table.get(keys[_MAX_INDEX_LEN])
            if bucket is not None:
                best_len = _MAX_INDEX_LEN
                best_pos = -1
                checked = 0
                for cand in reversed(bucket):
                    if cand >= end_cur:
                        continue
                    checked += 1
                    if checked > 128:
                        break
                    if not self._suffix_equals(cand, end_cur, _MAX_INDEX_LEN):
                        continue
                    matched = _MAX_INDEX_LEN
                    while matched < max_len and (cand - matched) >= 0:
                        if hist[cand - matched] != hist[end_cur - matched]:
                            break
                        matched += 1
                    if matched > best_len:
                        best_len = matched
                        best_pos = cand
                        if best_len == max_len:
                            break
                if best_pos >= 0:
                    start = best_pos + 1
                    take = min(k_cap, n - start)
                    return list(hist[start : start + take])

        for length in range(idx_cap, min_len - 1, -1):
            bucket = table.get(keys[length])
            if bucket is None:
                continue
            for cand in reversed(bucket):
                if cand >= end_cur:
                    continue
                if not self._suffix_equals(cand, end_cur, length):
                    continue
                start = cand + 1
                take = min(k_cap, n - start)
                return list(hist[start : start + take])

        return []

    def size(self) -> int:
        return len(self._history)


class CppSuffixTrie:
    """Fast rolling 64-bit hash-map suffix trie with native C++ acceleration and exact CPU fallback."""

    __slots__ = ("_impl", "_native")

    def __init__(self, *, force_python: bool = False) -> None:
        if not force_python and has_cpp_suffix_trie():
            ext = get_cuda_ext()
            self._impl: Any = ext.MateCppSuffixTrie()
            self._native = True
        else:
            self._impl = _PySuffixTrie()
            self._native = False

    @property
    def is_native(self) -> bool:
        """Return True when backed by the compiled C++ MateCppSuffixTrie."""
        return self._native

    def reset(self) -> None:
        self._impl.reset()

    def observe(self, tokens: Sequence[int] | torch.Tensor) -> None:
        if isinstance(tokens, torch.Tensor):
            seq = [int(v) for v in tokens.detach().cpu().reshape(-1).tolist()]
        else:
            seq = [int(v) for v in tokens]
        if seq:
            self._impl.observe(seq)

    def crop(self, new_len: int) -> None:
        self._impl.crop(int(new_len))

    def propose(
        self,
        max_k: int,
        min_match_len: int = 2,
        max_match_len: int = 16,
    ) -> list[int]:
        return [
            int(t)
            for t in self._impl.propose(
                int(max_k),
                int(min_match_len),
                int(max_match_len),
            )
        ]

    def size(self) -> int:
        return int(self._impl.size())

    def __len__(self) -> int:
        return self.size()


POLYGRAPH_PLAN_SIZE = 8
POLYGRAPH_SLOT_ACTIVE_BATCH = 0
POLYGRAPH_SLOT_MAX_BATCH = 1
POLYGRAPH_SLOT_ACTIVE_TOKENS = 2
POLYGRAPH_SLOT_MAX_TOKENS = 3
POLYGRAPH_SLOT_ACTIVE_TILES = 4
POLYGRAPH_SLOT_MAX_TILES = 5
POLYGRAPH_SLOT_START_POS = 6
POLYGRAPH_SLOT_SEQ_LEN = 7

OSTINATO_PLAN_SIZE = 12
OSTINATO_SLOT_ADAPTIVE_HORIZON = 8
OSTINATO_SLOT_PREDICTED_COLD = 9
OSTINATO_SLOT_COLD_BUDGET = 10
OSTINATO_SLOT_STAGING_EPOCH = 11


def has_polygraph_ops() -> bool:
    """Return True if the compiled CUDA extension exports PolyGraph / DA-MoE ops."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return (
        hasattr(ext, "mate_cuda_polygraph_update_plan")
        and hasattr(ext, "mate_cuda_polygraph_tile_guard_copy")
        and hasattr(ext, "mate_cuda_damoe_select_switch_bucket")
    )


def polygraph_update_plan(
    plan_buf: torch.Tensor,
    *,
    active_batch: int = 1,
    max_batch: int = 1,
    active_tokens: int = 1,
    max_tokens: int = 1,
    active_tiles: int = 1,
    max_tiles: int = 1,
    start_pos: int = 0,
    seq_len: int = 0,
) -> torch.Tensor:
    """Zero-host-sync update of a fixed-address int32[8] PolyGraph PlanBuffer.

    Layout:
      [0] active_batch, [1] max_batch, [2] active_tokens, [3] max_tokens,
      [4] active_tiles, [5] max_tiles, [6] start_pos, [7] seq_len.
    """
    if plan_buf.dtype != torch.int32:
        raise ValueError(f"plan_buf must have dtype int32, got {plan_buf.dtype}")
    if plan_buf.numel() < POLYGRAPH_PLAN_SIZE:
        raise ValueError(
            f"plan_buf must have at least {POLYGRAPH_PLAN_SIZE} elements, got {plan_buf.numel()}"
        )

    if (
        plan_buf.is_cuda
        and plan_buf.is_contiguous()
        and _use_direct_ext()
        and has_polygraph_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_polygraph_update_plan(
            plan_buf,
            int(active_batch),
            int(max_batch),
            int(active_tokens),
            int(max_tokens),
            int(active_tiles),
            int(max_tiles),
            int(start_pos),
            int(seq_len),
        )
        return plan_buf

    vals = torch.tensor(
        [
            int(active_batch),
            int(max_batch),
            int(active_tokens),
            int(max_tokens),
            int(active_tiles),
            int(max_tiles),
            int(start_pos),
            int(seq_len),
        ],
        dtype=torch.int32,
        device=plan_buf.device,
    )
    plan_buf.view(-1)[:POLYGRAPH_PLAN_SIZE].copy_(vals)
    return plan_buf


def polygraph_tile_guard_copy(
    src: torch.Tensor,
    dst: torch.Tensor,
    plan_buf: torch.Tensor,
) -> torch.Tensor:
    """CUDA-Graph-safe tile-guarded copy reading active_tiles from plan_buf[4].

    Copies tiles ``[0 .. active_tiles)`` along dimension 0 from ``src`` to ``dst``
    and leaves inactive tiles ``[active_tiles .. max_tiles)`` untouched.
    """
    if src.ndim < 1:
        raise ValueError("src must have at least 1 dimension [max_tiles, ...]")
    if src.shape != dst.shape:
        raise ValueError(f"src and dst shape mismatch: {tuple(src.shape)} vs {tuple(dst.shape)}")
    if src.dtype != dst.dtype:
        raise ValueError(f"src and dst dtype mismatch: {src.dtype} vs {dst.dtype}")
    if plan_buf.dtype != torch.int32:
        raise ValueError(f"plan_buf must have dtype int32, got {plan_buf.dtype}")
    if plan_buf.numel() < POLYGRAPH_PLAN_SIZE:
        raise ValueError(
            f"plan_buf must have at least {POLYGRAPH_PLAN_SIZE} elements, got {plan_buf.numel()}"
        )

    if (
        src.is_cuda
        and dst.is_cuda
        and plan_buf.is_cuda
        and src.is_contiguous()
        and dst.is_contiguous()
        and plan_buf.is_contiguous()
        and _use_direct_ext()
        and has_polygraph_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_polygraph_tile_guard_copy(src, dst, plan_buf)
        return dst

    max_tiles = int(src.shape[0])
    if max_tiles == 0 or src.numel() == 0:
        return dst
    active_tiles = int(plan_buf.view(-1)[POLYGRAPH_SLOT_ACTIVE_TILES].item())
    active_tiles = max(0, min(active_tiles, max_tiles))
    if active_tiles > 0:
        dst[:active_tiles].copy_(src[:active_tiles])
    return dst


def damoe_select_switch_bucket(
    active_experts: torch.Tensor | int,
    total_experts: int,
    out_bucket: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select DA-MoE SWITCH bucket index (0=sparse, 1=medium, 2=dense).

    Bucket rule (exact integer math matching PolyGraphPlanBuffer and CUDA):
      - 0 (sparse): total_experts <= 0 or active <= 0 or active * 4 <= total_experts
      - 1 (medium): 25% < active <= 50% (active * 2 <= total_experts)
      - 2 (dense):  active > 50% of total_experts
    """
    if isinstance(active_experts, int):
        active_t = torch.tensor([int(active_experts)], dtype=torch.int32)
    else:
        active_t = active_experts
        if active_t.dtype != torch.int32:
            active_t = active_t.to(dtype=torch.int32)

    dev = active_t.device
    if out_bucket is None:
        out_bucket = torch.empty_like(active_t, dtype=torch.int32, device=dev)
    elif out_bucket.numel() < active_t.numel():
        raise ValueError(
            f"out_bucket must have at least {active_t.numel()} elements, got {out_bucket.numel()}"
        )

    if (
        active_t.is_cuda
        and out_bucket.is_cuda
        and active_t.is_contiguous()
        and out_bucket.is_contiguous()
        and out_bucket.dtype == torch.int32
        and _use_direct_ext()
        and has_polygraph_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_damoe_select_switch_bucket(active_t, int(total_experts), out_bucket)
        return out_bucket

    n = active_t.numel()
    if n == 0:
        return out_bucket

    total = int(total_experts)
    if total <= 0:
        out_bucket.view(-1)[:n].zero_()
        return out_bucket

    a64 = active_t.to(dtype=torch.int64).clamp(min=0, max=total)
    buckets = torch.full_like(a64, 2, dtype=torch.int32)
    buckets = torch.where((a64 * 2) <= total, torch.ones_like(buckets), buckets)
    buckets = torch.where((a64 == 0) | ((a64 * 4) <= total), torch.zeros_like(buckets), buckets)
    out_bucket.view(-1)[:n].copy_(buckets.view(-1).to(device=out_bucket.device, dtype=out_bucket.dtype))
    return out_bucket


def has_ostinato_spec_ops() -> bool:
    """Return True if the compiled CUDA extension exports Ostinato-Spec budget horizon ops."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "mate_cuda_ostinato_budget_horizon")


def ostinato_budget_horizon(
    plan_buf: torch.Tensor,
    router_topk_ids: torch.Tensor,
    hot_expert_mask: torch.Tensor,
    *,
    max_horizon: int | None = None,
    cold_budget: int = 0,
    min_horizon: int = 1,
) -> torch.Tensor:
    """Update PolyGraph/Ostinato PlanBuffer with router-budgeted adaptive speculative horizon.

    Counts unique cold experts across candidate positions ``0 .. max_horizon - 1`` where
    ``hot_expert_mask[e] == 0``, selects the largest horizon ``h`` in ``[min_horizon, max_horizon]``
    whose cumulative unique cold experts ``<= cold_budget``, and writes ``plan_buf[2] = h``,
    ``plan_buf[4] = h``, plus ``plan_buf[8..11]`` when ``plan_buf.numel() >= 12``.
    """
    if plan_buf.dtype != torch.int32:
        raise ValueError(f"plan_buf must have dtype int32, got {plan_buf.dtype}")
    if plan_buf.numel() < POLYGRAPH_PLAN_SIZE:
        raise ValueError(
            f"plan_buf must have at least {POLYGRAPH_PLAN_SIZE} elements, got {plan_buf.numel()}"
        )
    if router_topk_ids.ndim != 2:
        raise ValueError(
            f"router_topk_ids must be 2D [num_positions, top_k], got shape {tuple(router_topk_ids.shape)}"
        )
    if hot_expert_mask.ndim != 1:
        raise ValueError(
            f"hot_expert_mask must be 1D [num_experts], got shape {tuple(hot_expert_mask.shape)}"
        )

    num_positions = int(router_topk_ids.shape[0])
    eff_max = num_positions if max_horizon is None else min(num_positions, int(max_horizon))
    eff_max = max(0, eff_max)
    eff_min = min(max(1, int(min_horizon)), eff_max)
    eff_budget = max(0, int(cold_budget))

    if (
        plan_buf.is_cuda
        and router_topk_ids.is_cuda
        and hot_expert_mask.is_cuda
        and plan_buf.is_contiguous()
        and _use_direct_ext()
        and has_ostinato_spec_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_ostinato_budget_horizon(
            plan_buf,
            router_topk_ids,
            hot_expert_mask,
            int(eff_max),
            int(eff_budget),
            int(eff_min),
        )
        return plan_buf

    topk_cpu = router_topk_ids.detach().to(device="cpu", dtype=torch.int32).tolist()
    hot_cpu = [bool(v) for v in hot_expert_mask.detach().to(device="cpu").tolist()]
    num_experts = len(hot_cpu)

    seen_cold: set[int] = set()
    best_h = eff_min
    cold_at_best = 0
    for pos in range(eff_max):
        for eid in topk_cpu[pos]:
            if 0 <= eid < num_experts and not hot_cpu[eid]:
                seen_cold.add(eid)
        h = pos + 1
        cum_cold = len(seen_cold)
        if h == eff_min:
            best_h = h
            cold_at_best = cum_cold
        if h >= eff_min and cum_cold <= eff_budget:
            best_h = h
            cold_at_best = cum_cold

    flat = plan_buf.view(-1)
    flat[POLYGRAPH_SLOT_ACTIVE_TOKENS] = int(best_h)
    flat[POLYGRAPH_SLOT_ACTIVE_TILES] = int(best_h)
    if flat.numel() >= OSTINATO_PLAN_SIZE:
        prev_epoch = int(flat[OSTINATO_SLOT_STAGING_EPOCH].item())
        flat[OSTINATO_SLOT_ADAPTIVE_HORIZON] = int(best_h)
        flat[OSTINATO_SLOT_PREDICTED_COLD] = int(cold_at_best)
        flat[OSTINATO_SLOT_COLD_BUDGET] = int(eff_budget)
        flat[OSTINATO_SLOT_STAGING_EPOCH] = prev_epoch + 1
    return plan_buf


INT4_EPI_LINEAR = 0
INT4_EPI_ARGMAX = 1
INT4_EPI_TOPK16 = 2
DFLASH_ATTN_SPLITS = 16


def has_dflash_int4_ops() -> bool:
    """Return True if the compiled CUDA extension exports bare-metal INT4 and DFlash kernels."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return (
        hasattr(ext, "mate_cuda_int4_gemm")
        and hasattr(ext, "mate_cuda_dflash2_grouped_dynamic_conv")
        and hasattr(ext, "mate_cuda_dflash2_candidate_selector")
        and hasattr(ext, "mate_cuda_dflash_rope_kv_append")
        and hasattr(ext, "mate_cuda_dflash_gqa_attn")
    )


def choose_int4_group_size(in_features: int, requested_group_size: int = 128) -> int:
    """Choose group size in {32, 64, 128} dividing K_pad without redundant padding."""
    req = int(requested_group_size)
    if req not in (32, 64, 128):
        raise ValueError(f"group_size must be 32, 64, or 128, got {requested_group_size}")
    in_f = int(in_features)
    if in_f <= 0:
        raise ValueError(f"in_features must be > 0, got {in_features}")
    k_pad32 = max(32, ((in_f + 31) // 32) * 32)
    for cand in (128, 64, 32):
        if cand <= req and (k_pad32 % cand) == 0:
            return cand
    return 32


def pack_int4_half_split(
    weight: torch.Tensor,
    group_size: int = 128,
    chunk_rows: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pack [N, K] weight into 32-element half-split uint8 [N, K_pad/2] + [N, K_pad/G] scale."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    eff_g = choose_int4_group_size(in_f, group_size)
    k_pad = max(32, ((in_f + 31) // 32) * 32)
    scale_dtype = torch.float16 if weight.dtype == torch.float16 else torch.bfloat16

    dev = weight.device
    qweight = torch.empty((out_f, k_pad // 2), dtype=torch.uint8, device=dev)
    qscale = torch.empty((out_f, k_pad // eff_g), dtype=scale_dtype, device=dev)

    step = max(1, int(chunk_rows))
    for start in range(0, out_f, step):
        end = min(start + step, out_f)
        rows = end - start
        w = weight[start:end].detach().to(dtype=torch.float32)
        if k_pad > in_f:
            w = torch.nn.functional.pad(w, (0, k_pad - in_f), value=0.0)
        w_grp = w.view(rows, k_pad // eff_g, eff_g)
        scale = torch.maximum(w_grp.amax(dim=-1) / 7.0, (-w_grp.amin(dim=-1)) / 8.0).clamp_min(1e-8)
        qs_chunk = scale.to(dtype=scale_dtype)
        qscale[start:end] = qs_chunk
        scale_f32 = qs_chunk.to(dtype=torch.float32).unsqueeze(-1).clamp_min(1e-8)
        q = torch.round(w_grp / scale_f32).clamp(-8.0, 7.0).to(torch.int8)
        u = (q + 8).to(torch.uint8).view(rows, k_pad // 32, 2, 16)
        qweight[start:end] = ((u[:, :, 0, :] & 0x0F) | ((u[:, :, 1, :] & 0x0F) << 4)).reshape(
            rows, k_pad // 2
        )
        del w, w_grp, scale, qs_chunk, scale_f32, q, u

    return qweight, qscale, eff_g


def unpack_int4_half_split(
    qweight: torch.Tensor,
    qscale: torch.Tensor,
    in_features: int,
    group_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize 32-element half-split packed INT4 weights back to [N, in_features]."""
    out_f = int(qweight.shape[0])
    k_pad = int(qweight.shape[1]) * 2
    eff_dtype = qscale.dtype if dtype is None else dtype
    blk = qweight.view(out_f, k_pad // 32, 16)
    lo = (blk & 0x0F).to(torch.int8) - 8
    hi = ((blk >> 4) & 0x0F).to(torch.int8) - 8
    unpacked = torch.cat((lo, hi), dim=-1).reshape(out_f, k_pad // int(group_size), int(group_size))
    scaled = (unpacked.to(torch.float32) * qscale.to(torch.float32).unsqueeze(-1)).reshape(out_f, k_pad)
    if k_pad != int(in_features):
        scaled = scaled[:, : int(in_features)]
    return scaled.to(dtype=eff_dtype)


def _int4_gemm_ref_logits(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    qscale: torch.Tensor,
    group_size: int,
    bias: torch.Tensor | None,
    softcap: float,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(qweight.shape[0])
    k_pad = int(qweight.shape[1]) * 2
    g = int(group_size)
    num_groups = k_pad // g

    xf = x_2d.to(dtype=torch.float32)
    if k_pad > k:
        xf = torch.nn.functional.pad(xf, (0, k_pad - k), value=0.0)
    xg = xf.view(m, num_groups, g)
    amax = xg.abs().amax(dim=-1)
    x_sc = torch.where(amax > 1e-8, amax / 127.0, torch.zeros_like(amax))
    inv_sc = torch.where(amax > 1e-8, 127.0 / amax.clamp_min(1e-8), torch.zeros_like(amax))
    qx = torch.round(xg * inv_sc.unsqueeze(-1)).clamp(-127.0, 127.0)
    x_sum8 = qx.sum(dim=-1) * 8.0

    blk = qweight.view(n, k_pad // 32, 16)
    u_lo = (blk & 0x0F).to(torch.float32)
    u_hi = ((blk >> 4) & 0x0F).to(torch.float32)
    u_all = torch.cat((u_lo, u_hi), dim=-1).reshape(n, num_groups, g)

    # Zero-point identity: sum((u - 8) * qx) == sum(u * qx) - 8 * sum(qx).
    dots = torch.einsum("mgk,ngk->mng", qx, u_all) - x_sum8.unsqueeze(1)
    scales = x_sc.unsqueeze(1) * qscale.to(torch.float32).unsqueeze(0)
    z = (dots * scales).sum(dim=-1)
    if bias is not None and bias.numel() > 0:
        z = z + bias.to(device=z.device, dtype=torch.float32).view(1, n)
    if softcap > 0.0:
        cap = float(softcap)
        z = torch.tanh(z / cap) * cap
    return z


def int4_gemm(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qscale: torch.Tensor,
    group_size: int = 128,
    *,
    bias: torch.Tensor | None = None,
    softcap: float = 0.0,
    epilogue_mode: int = INT4_EPI_LINEAR,
    valid_vocab_size: int = 0,
    top_k: int = 16,
    x_q8_u32: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
    x_sum8: torch.Tensor | None = None,
    cta_vals: torch.Tensor | None = None,
    cta_idx: torch.Tensor | None = None,
    out_y: torch.Tensor | None = None,
    out_vals: torch.Tensor | None = None,
    out_idx: torch.Tensor | None = None,
    d2t: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Execute bare-metal Group-32/64/128 INT4 linear + fused Argmax/Top-16 epilogue."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got shape {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(qweight.shape[0])
    k_pad = int(qweight.shape[1]) * 2
    g = int(group_size)
    if g not in (32, 64, 128):
        raise ValueError(f"group_size must be 32, 64, or 128, got {group_size}")
    if (k_pad % 32) != 0 or (k_pad % g) != 0 or k_pad < k:
        raise ValueError(f"invalid k_pad={k_pad} for k={k}, group_size={g}")
    epi = int(epilogue_mode)
    if epi not in (INT4_EPI_LINEAR, INT4_EPI_ARGMAX, INT4_EPI_TOPK16):
        raise ValueError(f"invalid epilogue_mode={epilogue_mode}")
    if epi != INT4_EPI_LINEAR and m > 16:
        raise ValueError(f"fused argmax/topk16 epilogue requires M <= 16, got M={m}")
    if epi == INT4_EPI_TOPK16 and not (1 <= int(top_k) <= 256):
        raise ValueError(f"top_k must be in [1, 256], got {top_k}")

    dev = x.device
    if epi == INT4_EPI_LINEAR:
        if out_y is None:
            out_y = torch.empty((m, n), dtype=x.dtype, device=dev)
    elif epi == INT4_EPI_ARGMAX:
        if out_idx is None:
            out_idx = torch.empty((m,), dtype=torch.int64, device=dev)
    else:
        if out_vals is None:
            out_vals = torch.empty((m, int(top_k)), dtype=torch.float32, device=dev)
        if out_idx is None:
            out_idx = torch.empty((m, int(top_k)), dtype=torch.int64, device=dev)

    if (
        x.is_cuda
        and qweight.is_cuda
        and qscale.is_cuda
        and _use_direct_ext()
        and has_dflash_int4_ops()
    ):
        num_groups = k_pad // g
        if x_q8_u32 is None:
            x_q8_u32 = torch.empty((m, k_pad // 4), dtype=torch.int32, device=dev)
        if x_scale is None:
            x_scale = torch.empty((m, num_groups), dtype=torch.float32, device=dev)
        if x_sum8 is None:
            x_sum8 = torch.empty((m, num_groups), dtype=torch.int32, device=dev)
        if epi != INT4_EPI_LINEAR and (cta_vals is None or cta_idx is None):
            req_ctas = ((n + 63) // 64) if epi == INT4_EPI_ARGMAX else ((n + 255) // 256)
            req_elems = max(1, m * req_ctas * (16 if epi == INT4_EPI_TOPK16 else 1))
            if cta_vals is None:
                cta_vals = torch.empty((req_elems,), dtype=torch.float32, device=dev)
            if cta_idx is None:
                cta_idx = torch.empty((req_elems,), dtype=torch.int32, device=dev)

        x_in = x if x.stride(1) == 1 else x.contiguous()
        d2t_in = (
            None
            if d2t is None
            else (d2t if (d2t.is_cuda and d2t.device == dev and d2t.is_contiguous()) else d2t.to(device=dev).contiguous())
        )
        ext = get_cuda_ext()
        ext.mate_cuda_int4_gemm(
            x_in,
            qweight,
            qscale,
            g,
            bias,
            float(softcap),
            epi,
            int(valid_vocab_size),
            int(top_k),
            x_q8_u32,
            x_scale,
            x_sum8,
            cta_vals,
            cta_idx,
            out_y,
            out_vals,
            out_idx,
            d2t_in,
        )
        if epi == INT4_EPI_LINEAR:
            assert out_y is not None
            return out_y
        if epi == INT4_EPI_ARGMAX:
            assert out_idx is not None
            return out_idx
        assert out_vals is not None and out_idx is not None
        return out_vals, out_idx

    if m == 0:
        if epi == INT4_EPI_LINEAR:
            assert out_y is not None
            return out_y
        if epi == INT4_EPI_ARGMAX:
            assert out_idx is not None
            return out_idx
        assert out_vals is not None and out_idx is not None
        return out_vals, out_idx

    z = _int4_gemm_ref_logits(x, qweight, qscale, g, bias, float(softcap))
    if epi == INT4_EPI_LINEAR:
        assert out_y is not None
        out_y.view(-1)[: m * n].view(m, n).copy_(z.to(dtype=out_y.dtype))
        return out_y

    eff_valid = int(valid_vocab_size) if (0 < int(valid_vocab_size) < n) else n
    if eff_valid < n:
        z[:, eff_valid:] = float("-inf")

    if epi == INT4_EPI_ARGMAX:
        assert out_idx is not None
        vals, idx = torch.max(z, dim=-1)
        if d2t is not None and d2t.numel() >= n:
            idx = idx + d2t.to(device=idx.device, dtype=torch.int64)[idx]
        out_idx.view(-1)[:m].copy_(idx.to(dtype=out_idx.dtype))
        if out_vals is not None and out_vals.numel() >= m:
            out_vals.view(-1)[:m].copy_(vals)
        return out_idx

    assert out_vals is not None and out_idx is not None
    tk = int(top_k)
    k_avail = min(tk, eff_valid)
    vals, idx = torch.topk(z[:, :eff_valid], k_avail, dim=-1, largest=True, sorted=True)
    if d2t is not None and d2t.numel() >= n:
        idx = idx + d2t.to(device=idx.device, dtype=torch.int64)[idx]
    if k_avail < tk:
        pad_v = torch.full((m, tk - k_avail), float("-inf"), dtype=torch.float32, device=dev)
        pad_fill = -1 if tk > 16 else 0
        pad_i = torch.full((m, tk - k_avail), pad_fill, dtype=torch.int64, device=dev)
        vals = torch.cat((vals, pad_v), dim=-1)
        idx = torch.cat((idx, pad_i), dim=-1)
    out_vals.view(-1)[: m * tk].view(m, tk).copy_(vals)
    out_idx.view(-1)[: m * tk].view(m, tk).copy_(idx.to(dtype=out_idx.dtype))
    return out_vals, out_idx


def dflash2_grouped_dynamic_conv(
    hidden: torch.Tensor,
    dyn: torch.Tensor,
    base_kernel: torch.Tensor,
    group_size: int,
    *,
    tap_idx: int = 0,
    residual: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused DFlash2 causal grouped dynamic convolution (+ optional residual add)."""
    if hidden.ndim != 3:
        raise ValueError(f"hidden must be 3D [B, L, H], got shape {tuple(hidden.shape)}")
    bsz, length, h_dim = int(hidden.shape[0]), int(hidden.shape[1]), int(hidden.shape[2])
    g_sz = int(group_size)
    if g_sz <= 0 or (h_dim % g_sz) != 0:
        raise ValueError(f"H ({h_dim}) must be divisible by group_size ({group_size})")
    groups = h_dim // g_sz

    if out is None:
        out = torch.empty_like(hidden, memory_format=torch.contiguous_format)

    if (
        hidden.is_cuda
        and dyn.is_cuda
        and base_kernel.is_cuda
        and out.is_cuda
        and (residual is None or residual.is_cuda)
        and hidden.stride(2) == 1
        and out.is_contiguous()
        and base_kernel.is_contiguous()
        and _use_direct_ext()
        and has_dflash_int4_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_dflash2_grouped_dynamic_conv(
            hidden,
            dyn,
            base_kernel,
            g_sz,
            int(tap_idx),
            residual,
            out,
        )
        return out

    base_2d = base_kernel[int(tap_idx)] if base_kernel.ndim == 3 else base_kernel
    dyn_4d = dyn[:, :, int(tap_idx), :, :] if dyn.ndim == 5 else dyn
    k_conv = int(base_2d.shape[0])

    blocks = hidden.to(torch.float32).view(bsz, length, groups, g_sz)
    dyn_f32 = dyn_4d.to(torch.float32).view(bsz, length, k_conv, groups, 1)
    acc = (
        residual.to(torch.float32).view(bsz, length, groups, g_sz).clone()
        if residual is not None
        else torch.zeros((bsz, length, groups, g_sz), dtype=torch.float32, device=hidden.device)
    )
    for off in range(k_conv):
        vals = (
            blocks
            if off == 0
            else torch.nn.functional.pad(blocks[:, :-off], (0, 0, 0, 0, off, 0))
        )
        kern = base_2d[off].to(torch.float32).view(1, 1, groups, g_sz)
        acc = acc + (kern + dyn_f32[:, :, off]) * vals
    out.copy_(acc.view(bsz, length, h_dim).to(dtype=out.dtype))
    return out


def dflash2_candidate_selector(
    h_proj: torch.Tensor,
    unary_logits: torch.Tensor,
    candidates: torch.Tensor,
    pred_codebook: torch.Tensor,
    succ_codebook: torch.Tensor,
    anchor_id_buf: torch.Tensor,
    *,
    temperature: float = 0.0,
    u_rand: torch.Tensor | None = None,
    seed: int = 0,
    step_counter: torch.Tensor | None = None,
    out_tokens: torch.Tensor | None = None,
    out_probs: torch.Tensor | None = None,
    out_sub_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-CTA zero-sync DFlash2 bilinear candidate path selector."""
    hp = h_proj[0] if (h_proj.ndim == 3 and int(h_proj.shape[0]) == 1) else h_proj
    ul = unary_logits[0] if (unary_logits.ndim == 3 and int(unary_logits.shape[0]) == 1) else unary_logits
    cd = candidates[0] if (candidates.ndim == 3 and int(candidates.shape[0]) == 1) else candidates
    if hp.ndim != 2 or ul.ndim != 2 or cd.ndim != 2:
        raise ValueError("h_proj, unary_logits, and candidates must be 2D or [1, K, ...]")

    k_steps = int(hp.shape[0])
    rank = int(hp.shape[1])
    c_cnt = int(ul.shape[1])
    dev = hp.device

    if out_tokens is None:
        out_tokens = torch.empty((k_steps,), dtype=torch.int64, device=dev)
    if out_probs is None:
        out_probs = torch.empty((k_steps,), dtype=torch.float32, device=dev)
    if out_sub_probs is None:
        out_sub_probs = torch.empty((k_steps, c_cnt), dtype=torch.float32, device=dev)

    if (
        hp.is_cuda
        and ul.is_cuda
        and cd.is_cuda
        and pred_codebook.is_cuda
        and succ_codebook.is_cuda
        and anchor_id_buf.is_cuda
        and out_tokens.is_cuda
        and out_probs.is_cuda
        and out_sub_probs.is_cuda
        and k_steps <= 16
        and c_cnt <= 64
        and rank <= 1024
        and _use_direct_ext()
        and has_dflash_int4_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_dflash2_candidate_selector(
            hp.contiguous(),
            ul.contiguous(),
            cd.contiguous(),
            pred_codebook.contiguous(),
            succ_codebook.contiguous(),
            anchor_id_buf,
            float(temperature),
            u_rand.contiguous() if u_rand is not None else None,
            int(seed),
            step_counter,
            out_tokens,
            out_probs,
            out_sub_probs,
        )
        return out_tokens, out_probs, out_sub_probs

    if k_steps == 0:
        return out_tokens, out_probs, out_sub_probs

    v_cb = int(pred_codebook.shape[0])
    cur_pred = int(anchor_id_buf.view(-1)[0].item())
    if cur_pred < 0 or cur_pred >= v_cb:
        cur_pred = 0

    step_val = int(step_counter.view(-1)[0].item()) if step_counter is not None else 0
    gen: torch.Generator | None = None
    if float(temperature) > 0.0 and u_rand is None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(_mix_seed_step(int(seed), step_val))

    hp_f32 = hp.to(torch.float32)
    ul_f32 = ul.to(torch.float32)
    cd_i64 = cd.to(torch.int64)
    pred_f32 = pred_codebook.to(torch.float32)
    succ_f32 = succ_codebook.to(torch.float32)

    tok_list: list[int] = []
    prob_list: list[float] = []
    for pos in range(k_steps):
        s_pred = pred_f32[cur_pred] * hp_f32[pos]
        c_row = cd_i64[pos]
        safe_c = c_row.clamp(0, v_cb - 1)
        scores = ul_f32[pos] + torch.mv(succ_f32.index_select(0, safe_c), s_pred)
        scores = _sanitize_logits_f32(scores)
        if float(temperature) <= 0.0:
            chosen_c = int(torch.argmax(scores).item())
            sub_p = torch.zeros((c_cnt,), dtype=torch.float32, device=dev)
            sub_p[chosen_c] = 1.0
            out_sub_probs[pos].copy_(sub_p)
            chosen_tok = int(c_row[chosen_c].item())
            tok_list.append(chosen_tok)
            prob_list.append(1.0)
        else:
            probs_k = torch.softmax(_sanitize_scaled_f32(scores, float(temperature)), dim=-1)
            out_sub_probs[pos].copy_(probs_k)
            if u_rand is not None:
                u_val = float(u_rand.view(-1)[pos].item())
            else:
                assert gen is not None
                u_val = float(torch.rand((), generator=gen, dtype=torch.float32).item())
            cdf = torch.cumsum(probs_k, dim=0)
            hits = (u_val < cdf).nonzero(as_tuple=False)
            if hits.numel() > 0:
                chosen_c = int(hits[0].item())
            else:
                pos_hits = (probs_k > 0.0).nonzero(as_tuple=False)
                chosen_c = int(pos_hits[-1].item()) if pos_hits.numel() > 0 else (c_cnt - 1)
            chosen_tok = int(c_row[chosen_c].item())
            tok_list.append(chosen_tok)
            prob_list.append(float(probs_k[chosen_c].item()))
        cur_pred = chosen_tok if (0 <= chosen_tok < v_cb) else 0

    out_tokens.view(-1)[:k_steps].copy_(torch.tensor(tok_list, dtype=torch.int64, device=dev))
    out_probs.view(-1)[:k_steps].copy_(torch.tensor(prob_list, dtype=torch.float32, device=dev))
    if step_counter is not None and float(temperature) > 0.0 and u_rand is None:
        step_counter.view(-1)[0] = step_val + 1
    return out_tokens, out_probs, out_sub_probs


def _apply_half_split_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = x.to(torch.float32)
    cf = cos.to(torch.float32)
    sf = sin.to(torch.float32)
    rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return ((xf * cf) + (rot * sf)).to(dtype=x.dtype)


def dflash_rope_kv_append(
    q: torch.Tensor,
    k_cat: torch.Tensor,
    v_cat: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    state_i32: torch.Tensor,
    max_ctx: int,
) -> torch.Tensor:
    """Apply half-split RoPE to q in-place and write valid context + block KV into static caches."""
    if (
        q.is_cuda
        and k_cat.is_cuda
        and v_cat.is_cuda
        and cos_cache.is_cuda
        and sin_cache.is_cuda
        and k_cache.is_cuda
        and v_cache.is_cuda
        and state_i32.is_cuda
        and q.stride(3) == 1
        and k_cat.stride(3) == 1
        and v_cat.stride(3) == 1
        and _use_direct_ext()
        and has_dflash_int4_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_dflash_rope_kv_append(
            q,
            k_cat,
            v_cat,
            cos_cache,
            sin_cache,
            k_cache,
            v_cache,
            state_i32,
            int(max_ctx),
        )
        return q

    cache_len = int(state_i32.view(-1)[0].item())
    ctx_len = int(state_i32.view(-1)[1].item())
    blk = int(q.shape[2])
    d = int(q.shape[3])
    m_ctx = int(max_ctx)
    start_pos = cache_len + ctx_len
    end_pos = start_pos + blk

    cos_q = cos_cache[start_pos:end_pos].view(1, 1, blk, d)
    sin_q = sin_cache[start_pos:end_pos].view(1, 1, blk, d)
    q.copy_(_apply_half_split_rope_ref(q, cos_q, sin_q))

    if ctx_len > 0:
        cos_ctx = cos_cache[cache_len:start_pos].view(1, 1, ctx_len, d)
        sin_ctx = sin_cache[cache_len:start_pos].view(1, 1, ctx_len, d)
        k_ctx = _apply_half_split_rope_ref(k_cat[:, :, :ctx_len, :], cos_ctx, sin_ctx)
        k_cache[:, :, cache_len:start_pos, :].copy_(k_ctx.to(dtype=k_cache.dtype))
        v_cache[:, :, cache_len:start_pos, :].copy_(
            v_cat[:, :, :ctx_len, :].to(dtype=v_cache.dtype)
        )

    k_blk = _apply_half_split_rope_ref(k_cat[:, :, m_ctx : m_ctx + blk, :], cos_q, sin_q)
    k_cache[:, :, start_pos:end_pos, :].copy_(k_blk.to(dtype=k_cache.dtype))
    v_cache[:, :, start_pos:end_pos, :].copy_(
        v_cat[:, :, m_ctx : m_ctx + blk, :].to(dtype=v_cache.dtype)
    )
    return q


def dflash_gqa_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    state_i32: torch.Tensor,
    *,
    scale: float,
    sliding_window: int = 0,
    partial_out: torch.Tensor | None = None,
    partial_m: torch.Tensor | None = None,
    partial_l: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-KV non-causal GQA attention over [win_start, end_pos) -> [1, BLK, H_q * D]."""
    h_q = int(q.shape[1])
    blk = int(q.shape[2])
    d = int(q.shape[3])
    dev = q.device
    if out is None:
        out = torch.empty((1, blk, h_q * d), dtype=q.dtype, device=dev)

    if (
        q.is_cuda
        and k_cache.is_cuda
        and v_cache.is_cuda
        and state_i32.is_cuda
        and out.is_cuda
        and q.stride(3) == 1
        and d <= 256
        and _use_direct_ext()
        and has_dflash_int4_ops()
    ):
        req_meta = DFLASH_ATTN_SPLITS * h_q * blk
        if partial_out is None:
            partial_out = torch.empty((req_meta * d,), dtype=torch.float32, device=dev)
        if partial_m is None:
            partial_m = torch.empty((req_meta,), dtype=torch.float32, device=dev)
        if partial_l is None:
            partial_l = torch.empty((req_meta,), dtype=torch.float32, device=dev)
        ext = get_cuda_ext()
        ext.mate_cuda_dflash_gqa_attn(
            q,
            k_cache,
            v_cache,
            state_i32,
            float(scale),
            int(sliding_window),
            partial_out,
            partial_m,
            partial_l,
            out,
        )
        return out

    cache_len = int(state_i32.view(-1)[0].item())
    ctx_len = int(state_i32.view(-1)[1].item())
    end_pos = min(int(k_cache.shape[2]), max(0, cache_len + ctx_len + blk))
    sw = int(sliding_window)
    win_start = max(0, end_pos - sw) if sw > 0 else 0
    if win_start >= end_pos:
        out.zero_()
        return out

    h_kv = int(k_cache.shape[1])
    k_all = k_cache[:, :, win_start:end_pos, :].to(dtype=torch.float32)
    v_all = v_cache[:, :, win_start:end_pos, :].to(dtype=torch.float32)
    if h_q != h_kv:
        rep = h_q // h_kv
        k_all = k_all.repeat_interleave(rep, dim=1)
        v_all = v_all.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q.to(torch.float32), k_all.transpose(-2, -1)) * float(scale)
    weights = torch.softmax(scores, dim=-1)
    attn = torch.matmul(weights, v_all).transpose(1, 2).reshape(1, blk, h_q * d)
    out.copy_(attn.to(dtype=out.dtype))
    return out


def has_dflash2_tree_ops() -> bool:
    """Return True if the compiled CUDA extension exports DFlash2 lattice tree and BF16 rescore ops."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return (
        hasattr(ext, "mate_cuda_dflash2_selector_tree")
        and hasattr(ext, "mate_cuda_two_level_bf16_rescore")
    )


def dflash2_selector_tree(
    h_proj: torch.Tensor,
    unary_logits: torch.Tensor,
    candidates: torch.Tensor,
    pred_codebook: torch.Tensor,
    succ_codebook: torch.Tensor,
    anchor_id_buf: torch.Tensor,
    tree_temperature: float = 1.25,
    max_nodes: int = 16,
    out_tokens: torch.Tensor | None = None,
    out_parent_idx: torch.Tensor | None = None,
    out_pos_offsets: torch.Tensor | None = None,
    out_mask_bits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-CTA best-first DFlash2 lattice verify tree builder with exact CPU fallback."""
    hp = h_proj[0] if (h_proj.ndim == 3 and int(h_proj.shape[0]) == 1) else h_proj
    ul = unary_logits[0] if (unary_logits.ndim == 3 and int(unary_logits.shape[0]) == 1) else unary_logits
    cd = candidates[0] if (candidates.ndim == 3 and int(candidates.shape[0]) == 1) else candidates
    if hp.ndim != 2 or ul.ndim != 2 or cd.ndim != 2:
        raise ValueError("h_proj, unary_logits, and candidates must be 2D or [1, K, ...]")

    k_steps = int(hp.shape[0])
    rank = int(hp.shape[1])
    c_cnt = int(ul.shape[1])
    nodes = int(max_nodes)
    temp = float(tree_temperature)

    if not (1 <= k_steps <= 15):
        raise ValueError(f"K must be in [1, 15], got {k_steps}")
    if not (1 <= c_cnt <= 16):
        raise ValueError(f"C must be in [1, 16], got {c_cnt}")
    if not (1 <= rank <= 1024):
        raise ValueError(f"R must be in [1, 1024], got {rank}")
    if not (2 <= nodes <= 16):
        raise ValueError(f"max_nodes must be in [2, 16], got {nodes}")
    if temp <= 0.0:
        raise ValueError(f"tree_temperature must be > 0.0, got {tree_temperature}")
    if tuple(ul.shape) != (k_steps, c_cnt) or tuple(cd.shape) != (k_steps, c_cnt):
        raise ValueError(
            f"unary_logits {tuple(ul.shape)} and candidates {tuple(cd.shape)} must match ({k_steps}, {c_cnt})"
        )
    if (
        pred_codebook.ndim != 2
        or succ_codebook.ndim != 2
        or pred_codebook.shape != succ_codebook.shape
        or int(pred_codebook.shape[1]) != rank
        or int(pred_codebook.shape[0]) <= 0
    ):
        raise ValueError("pred_codebook and succ_codebook must have shape [V_cb, R]")
    if cd.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"candidates must be int64 or int32, got {cd.dtype}")
    if anchor_id_buf.dtype not in (torch.int64, torch.int32) or anchor_id_buf.numel() < 1:
        raise ValueError("anchor_id_buf must be int64 or int32 with >= 1 element")

    dev = hp.device
    if out_tokens is None:
        out_tokens = torch.empty((nodes,), dtype=torch.int64, device=dev)
    elif out_tokens.dtype != torch.int64 or out_tokens.numel() < nodes:
        raise ValueError(f"out_tokens must be int64 with >= {nodes} elements")

    if out_parent_idx is None:
        out_parent_idx = torch.empty((nodes,), dtype=torch.int32, device=dev)
    elif out_parent_idx.dtype != torch.int32 or out_parent_idx.numel() < nodes:
        raise ValueError(f"out_parent_idx must be int32 with >= {nodes} elements")

    if out_pos_offsets is None:
        out_pos_offsets = torch.empty((nodes,), dtype=torch.int32, device=dev)
    elif out_pos_offsets.dtype != torch.int32 or out_pos_offsets.numel() < nodes:
        raise ValueError(f"out_pos_offsets must be int32 with >= {nodes} elements")

    if out_mask_bits is None:
        out_mask_bits = torch.empty((nodes,), dtype=torch.int32, device=dev)
    elif out_mask_bits.dtype != torch.int32 or out_mask_bits.numel() < nodes:
        raise ValueError(f"out_mask_bits must be int32 with >= {nodes} elements")

    if (
        hp.is_cuda
        and ul.is_cuda
        and cd.is_cuda
        and pred_codebook.is_cuda
        and succ_codebook.is_cuda
        and anchor_id_buf.is_cuda
        and out_tokens.is_cuda
        and out_parent_idx.is_cuda
        and out_pos_offsets.is_cuda
        and out_mask_bits.is_cuda
        and out_tokens.is_contiguous()
        and out_parent_idx.is_contiguous()
        and out_pos_offsets.is_contiguous()
        and out_mask_bits.is_contiguous()
        and _use_direct_ext()
        and has_dflash2_tree_ops()
    ):
        ext = get_cuda_ext()
        ext.mate_cuda_dflash2_selector_tree(
            hp.contiguous(),
            ul.contiguous(),
            cd.contiguous(),
            pred_codebook.contiguous(),
            succ_codebook.contiguous(),
            anchor_id_buf,
            temp,
            nodes,
            out_tokens,
            out_parent_idx,
            out_pos_offsets,
            out_mask_bits,
        )
        return out_tokens, out_parent_idx, out_pos_offsets, out_mask_bits

    v_cb = int(pred_codebook.shape[0])
    anchor = int(anchor_id_buf.view(-1)[0].item())
    eff_temp = max(temp, 1e-4)

    hp_f32 = hp.detach().to(dtype=torch.float32)
    ul_f32 = ul.detach().to(dtype=torch.float32)
    cd_i64 = cd.detach().to(dtype=torch.int64)

    # Frontier items: [score_f32, parent_node, step_pos, cand_tok, popped]
    frontier: list[list[Any]] = []

    def _expand(parent_node: int, step_pos: int, pred_tok: int, parent_cum_logp: float) -> None:
        safe_pred = pred_tok if (0 <= pred_tok < v_cb) else 0
        s_pred = pred_codebook[safe_pred].to(device=dev, dtype=torch.float32) * hp_f32[step_pos]
        c_row = cd_i64[step_pos]
        safe_c = c_row.clamp(0, v_cb - 1).to(device=succ_codebook.device)
        succ_rows = succ_codebook.index_select(0, safe_c).to(device=dev, dtype=torch.float32)
        raw_scores = _sanitize_logits_f32(ul_f32[step_pos] + torch.mv(succ_rows, s_pred))
        e = _sanitize_scaled_f32(raw_scores, eff_temp)
        m_val = e.max()
        shift = m_val + torch.log(torch.exp(e - m_val).sum().clamp_min(1e-30))
        child_scores = (float(parent_cum_logp) + (e - shift)).detach().cpu().tolist()
        cand_toks = c_row.detach().cpu().tolist()
        for c_idx in range(c_cnt):
            frontier.append(
                [float(child_scores[c_idx]), parent_node, step_pos, int(cand_toks[c_idx]), False]
            )

    tokens_list: list[int] = [anchor]
    parents_list: list[int] = [-1]
    pos_offsets_list: list[int] = [0]
    mask_bits_list: list[int] = [1]

    _expand(0, 0, anchor, 0.0)

    for node in range(1, nodes):
        best_idx = -1
        best_score = float("-inf")
        for idx_f, entry in enumerate(frontier):
            if entry[4]:
                continue
            sc = float(entry[0])
            if best_idx < 0 or sc > best_score:
                best_score = sc
                best_idx = idx_f

        if best_idx < 0:
            tokens_list.append(anchor)
            parents_list.append(0)
            pos_offsets_list.append(1)
            mask_bits_list.append(1 | (1 << node))
        else:
            entry = frontier[best_idx]
            entry[4] = True
            p_node = int(entry[1])
            st_pos = int(entry[2])
            tk = int(entry[3])
            mask_val = mask_bits_list[p_node] | (1 << node)
            tokens_list.append(tk)
            parents_list.append(p_node)
            pos_offsets_list.append(st_pos + 1)
            mask_bits_list.append(mask_val)
            if st_pos + 1 < k_steps:
                _expand(node, st_pos + 1, tk, best_score)

    out_tokens.view(-1)[:nodes].copy_(torch.tensor(tokens_list, dtype=torch.int64, device=dev))
    out_parent_idx.view(-1)[:nodes].copy_(torch.tensor(parents_list, dtype=torch.int32, device=dev))
    out_pos_offsets.view(-1)[:nodes].copy_(torch.tensor(pos_offsets_list, dtype=torch.int32, device=dev))
    out_mask_bits.view(-1)[:nodes].copy_(torch.tensor(mask_bits_list, dtype=torch.int32, device=dev))
    return out_tokens, out_parent_idx, out_pos_offsets, out_mask_bits


def two_level_bf16_rescore(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    cand_ids: torch.Tensor | None = None,
    extra_ids: torch.Tensor | None = None,
    valid_vocab_size: int = 0,
    softcap: float = 0.0,
    scratch_scores: torch.Tensor | None = None,
    scratch_ids: torch.Tensor | None = None,
    out_argmax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Two-level exact BF16/FP16 candidate rescore over INT4 top-k + draft tree candidates."""
    if cand_ids is None:
        raise ValueError("cand_ids is required for two_level_bf16_rescore")
    if hidden.ndim != 2:
        raise ValueError(f"hidden must be 2D [M, K], got shape {tuple(hidden.shape)}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [V, K], got shape {tuple(weight.shape)}")
    m, k = int(hidden.shape[0]), int(hidden.shape[1])
    vocab = int(weight.shape[0])
    if m > 16:
        raise ValueError(f"two_level_bf16_rescore requires M <= 16, got M={m}")
    if vocab <= 0 or k <= 0 or int(weight.shape[1]) != k:
        raise ValueError(
            f"weight shape {tuple(weight.shape)} incompatible with hidden shape {tuple(hidden.shape)}"
        )
    if cand_ids.ndim != 2 or int(cand_ids.shape[0]) != m:
        raise ValueError(f"cand_ids must have shape [M, C] with M={m}, got {tuple(cand_ids.shape)}")
    c_cnt = int(cand_ids.shape[1])
    if not (1 <= c_cnt <= 16):
        raise ValueError(f"cand_ids width C must be in [1, 16], got C={c_cnt}")
    if cand_ids.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"cand_ids must be int64 or int32, got {cand_ids.dtype}")

    e_cnt = 0
    if extra_ids is not None and extra_ids.numel() > 0:
        if extra_ids.ndim != 2 or int(extra_ids.shape[0]) != m:
            raise ValueError(
                f"extra_ids must have shape [M, E] with M={m}, got {tuple(extra_ids.shape)}"
            )
        e_cnt = int(extra_ids.shape[1])
        if e_cnt > 16:
            raise ValueError(f"extra_ids width E must be <= 16, got E={e_cnt}")
        if extra_ids.dtype not in (torch.int64, torch.int32):
            raise ValueError(f"extra_ids must be int64 or int32, got {extra_ids.dtype}")

    total_slots = c_cnt + e_cnt
    dev = hidden.device
    if out_argmax is None:
        out_argmax = torch.empty((m,), dtype=torch.int64, device=dev)
    elif out_argmax.dtype != torch.int64 or out_argmax.numel() < m:
        raise ValueError(f"out_argmax must be int64 with >= {m} elements")

    if m == 0:
        return out_argmax

    if (
        hidden.is_cuda
        and weight.is_cuda
        and cand_ids.is_cuda
        and (bias is None or bias.is_cuda)
        and (extra_ids is None or extra_ids.is_cuda)
        and out_argmax.is_cuda
        and weight.dtype in (torch.bfloat16, torch.float16)
        and hidden.is_contiguous()
        and weight.is_contiguous()
        and cand_ids.is_contiguous()
        and (bias is None or bias.is_contiguous())
        and (extra_ids is None or extra_ids.is_contiguous())
        and out_argmax.is_contiguous()
        and _use_direct_ext()
        and has_dflash2_tree_ops()
    ):
        if scratch_scores is None:
            scratch_scores = torch.empty((m, 32), dtype=torch.float32, device=dev)
        if scratch_ids is None:
            scratch_ids = torch.empty((m, 32), dtype=torch.int64, device=dev)
        ext = get_cuda_ext()
        ext.mate_cuda_two_level_bf16_rescore(
            hidden,
            weight,
            bias,
            cand_ids,
            extra_ids if e_cnt > 0 else None,
            int(valid_vocab_size),
            float(softcap),
            scratch_scores,
            scratch_ids,
            out_argmax,
        )
        return out_argmax

    eff_valid = int(valid_vocab_size) if (0 < int(valid_vocab_size) < vocab) else vocab
    all_ids = cand_ids.to(device=dev, dtype=torch.int64)
    if e_cnt > 0 and extra_ids is not None:
        all_ids = torch.cat((all_ids, extra_ids.to(device=dev, dtype=torch.int64)), dim=1)

    valid = (all_ids >= 0) & (all_ids < eff_valid)
    safe_ids = torch.where(valid, all_ids, torch.zeros_like(all_ids))
    w_sel = (
        weight.index_select(0, safe_ids.to(device=weight.device).reshape(-1))
        .view(m, total_slots, k)
        .to(device=dev, dtype=torch.float32)
    )
    scores = (hidden.to(dtype=torch.float32).unsqueeze(1) * w_sel).sum(dim=-1)
    if bias is not None and bias.numel() > 0:
        b_sel = (
            bias.index_select(0, safe_ids.to(device=bias.device).reshape(-1))
            .view(m, total_slots)
            .to(device=dev, dtype=torch.float32)
        )
        scores = scores + b_sel
    if float(softcap) > 0.0:
        cap = float(softcap)
        scores = torch.tanh(scores / cap) * cap
    scores = _sanitize_logits_f32(scores)

    flt_min_neg = -3.4028234663852886e38
    i64_max = (1 << 63) - 1
    masked_scores = torch.where(valid, scores, torch.full_like(scores, flt_min_neg))
    masked_ids = torch.where(valid, all_ids, torch.full_like(all_ids, i64_max))

    if scratch_scores is not None and scratch_scores.numel() >= m * total_slots:
        if scratch_scores.ndim == 2 and int(scratch_scores.shape[1]) >= total_slots:
            scratch_scores[:m, :total_slots].copy_(masked_scores)
        else:
            scratch_scores.view(-1)[: m * total_slots].view(m, total_slots).copy_(masked_scores)
    if scratch_ids is not None and scratch_ids.numel() >= m * total_slots:
        if scratch_ids.ndim == 2 and int(scratch_ids.shape[1]) >= total_slots:
            scratch_ids[:m, :total_slots].copy_(masked_ids)
        else:
            scratch_ids.view(-1)[: m * total_slots].view(m, total_slots).copy_(masked_ids)

    max_scores = masked_scores.max(dim=-1, keepdim=True).values
    best_ids = torch.where(
        masked_scores == max_scores,
        masked_ids,
        torch.full_like(masked_ids, i64_max),
    ).min(dim=-1).values
    best_ids = torch.where(valid.any(dim=-1), best_ids, torch.zeros_like(best_ids))
    out_argmax.view(-1)[:m].copy_(best_ids)
    return out_argmax


def has_r4kv_compact_batched_op() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_r4kv_compact_batched."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "mate_cuda_r4kv_compact_batched")


def has_r4kv_compact_batched_n_keep_dev() -> bool:
    """Return True if mate_cuda_r4kv_compact_batched accepts optional n_keep_dev."""
    if not has_r4kv_compact_batched_op():
        return False
    try:
        fn = getattr(get_cuda_ext(), "mate_cuda_r4kv_compact_batched", None)
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return fn is not None and "n_keep_dev" in (getattr(fn, "__doc__", "") or "")


def r4kv_compact_batched(
    kp_ptrs: torch.Tensor,
    vp_ptrs: torch.Tensor,
    ks_ptrs: torch.Tensor,
    vs_ptrs: torch.Tensor,
    path_idx: torch.Tensor,
    start_pos: int,
    max_seq_len: int,
    n_kv_heads: int,
    kp_stride_elem: int,
    ks_stride_elem: int,
    kp_elem_bytes: int,
    ks_elem_bytes: int,
    vp_stride_elem: int = -1,
    *,
    n_keep_dev: torch.Tensor | None = None,
) -> None:
    """Batched all-layers alias-safe R4KV compaction with optional GPU-resident n_keep_dev."""
    if n_keep_dev is not None:
        if n_keep_dev.dtype != torch.int32 or n_keep_dev.numel() < 1:
            raise ValueError("n_keep_dev must be int32 with >= 1 element")
    ext = get_cuda_ext()
    if n_keep_dev is not None:
        ext.mate_cuda_r4kv_compact_batched(
            kp_ptrs,
            vp_ptrs,
            ks_ptrs,
            vs_ptrs,
            path_idx,
            int(start_pos),
            int(max_seq_len),
            int(n_kv_heads),
            int(kp_stride_elem),
            int(ks_stride_elem),
            int(kp_elem_bytes),
            int(ks_elem_bytes),
            int(vp_stride_elem),
            n_keep_dev=n_keep_dev,
        )
    else:
        ext.mate_cuda_r4kv_compact_batched(
            kp_ptrs,
            vp_ptrs,
            ks_ptrs,
            vs_ptrs,
            path_idx,
            int(start_pos),
            int(max_seq_len),
            int(n_kv_heads),
            int(kp_stride_elem),
            int(ks_stride_elem),
            int(kp_elem_bytes),
            int(ks_elem_bytes),
            int(vp_stride_elem),
        )


def has_gather_layer_taps_op() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_gather_layer_taps."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "mate_cuda_gather_layer_taps")


def gather_layer_taps(
    layer_taps: Sequence[torch.Tensor],
    path_idx: torch.Tensor,
    n_keep: int,
    out_ctx_buf: torch.Tensor,
    *,
    tap_ptrs_i64: torch.Tensor | None = None,
    n_keep_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch gather + concat of target layer taps into out_ctx_buf[0, :n_keep, :].

    Reads ``layer_taps[t][0, path_idx[k], :]`` and writes directly into
    ``out_ctx_buf[0, k, t * H : (t + 1) * H]`` (or 2D ``out_ctx_buf[k, ...]``).
    When ``n_keep_dev`` (int32[1]) is provided, ``n_keep`` serves as the launch upper bound
    and only slots ``k < n_keep_dev[0]`` are written.
    Dispatches to ``mate_cuda_gather_layer_taps`` on CUDA when inputs are uniform
    contiguous bfloat16/float16/float32 tensors; otherwise runs an exact PyTorch fallback.
    """
    k_cnt = int(n_keep)
    n_taps = len(layer_taps)
    if k_cnt < 0:
        raise ValueError(f"n_keep must be >= 0, got {k_cnt}")
    if n_keep_dev is not None and (n_keep_dev.dtype != torch.int32 or n_keep_dev.numel() < 1):
        raise ValueError("n_keep_dev must be int32 with >= 1 element")
    if k_cnt == 0 or n_taps == 0:
        return out_ctx_buf
    if path_idx.numel() < k_cnt:
        raise ValueError(f"path_idx has {path_idx.numel()} elements, need >= {k_cnt}")
    if out_ctx_buf.ndim not in (2, 3) or (out_ctx_buf.ndim == 3 and int(out_ctx_buf.shape[0]) != 1):
        raise ValueError(
            f"out_ctx_buf must be [cap, D] or [1, cap, D], got shape {tuple(out_ctx_buf.shape)}"
        )

    t0 = layer_taps[0]
    if t0.ndim not in (2, 3):
        raise ValueError(f"layer_taps[0] must be 2D or 3D, got shape {tuple(t0.shape)}")
    hidden_dim = int(t0.shape[-1])
    cap_k = int(out_ctx_buf.shape[1]) if out_ctx_buf.ndim == 3 else int(out_ctx_buf.shape[0])
    out_dim = int(out_ctx_buf.shape[-1])
    if cap_k < k_cnt or out_dim < n_taps * hidden_dim:
        raise ValueError(
            f"out_ctx_buf shape {tuple(out_ctx_buf.shape)} too small for "
            f"n_keep={k_cnt}, n_taps={n_taps}, hidden_dim={hidden_dim}"
        )

    if (
        out_ctx_buf.is_cuda
        and out_ctx_buf.is_contiguous()
        and out_ctx_buf.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and path_idx.is_cuda
        and path_idx.is_contiguous()
        and path_idx.dtype == torch.int32
        and (n_keep_dev is None or (n_keep_dev.is_cuda and n_keep_dev.is_contiguous()))
        and _use_direct_ext()
        and has_gather_layer_taps_op()
    ):
        dev = out_ctx_buf.device
        dtype = out_ctx_buf.dtype
        uniform = True
        for tap in layer_taps:
            if (
                not tap.is_cuda
                or tap.device != dev
                or tap.dtype != dtype
                or not tap.is_contiguous()
                or tap.ndim != 3
                or int(tap.shape[0]) != 1
                or int(tap.shape[2]) != hidden_dim
            ):
                uniform = False
                break
        if uniform:
            if (
                tap_ptrs_i64 is None
                or not tap_ptrs_i64.is_cuda
                or tap_ptrs_i64.device != dev
                or tap_ptrs_i64.dtype != torch.int64
                or not tap_ptrs_i64.is_contiguous()
                or tap_ptrs_i64.numel() < n_taps
            ):
                tap_ptrs_i64 = torch.tensor(
                    [int(t.data_ptr()) for t in layer_taps],
                    dtype=torch.int64,
                    device=dev,
                )
            ext = get_cuda_ext()
            if n_keep_dev is not None:
                try:
                    ext.mate_cuda_gather_layer_taps(
                        tap_ptrs_i64,
                        path_idx,
                        k_cnt,
                        n_taps,
                        hidden_dim,
                        out_ctx_buf,
                        n_keep_dev=n_keep_dev,
                    )
                    return out_ctx_buf
                except TypeError:
                    # Old .so ignores negative path_idx slots written by tree_accept.
                    pass
            ext.mate_cuda_gather_layer_taps(
                tap_ptrs_i64,
                path_idx,
                k_cnt,
                n_taps,
                hidden_dim,
                out_ctx_buf,
            )
            return out_ctx_buf

    eff_k = k_cnt
    if n_keep_dev is not None:
        eff_k = max(0, min(k_cnt, int(n_keep_dev.view(-1)[0].item())))
    if eff_k == 0:
        return out_ctx_buf

    idx_l = path_idx.reshape(-1)[:eff_k].to(dtype=torch.long)
    out_view = out_ctx_buf[0] if out_ctx_buf.ndim == 3 else out_ctx_buf
    has_neg = bool((idx_l < 0).any().item())
    for t_i, tap in enumerate(layer_taps):
        t3 = tap.unsqueeze(0) if tap.ndim == 2 else tap
        if t3.ndim != 3 or int(t3.shape[0]) != 1 or int(t3.shape[2]) != hidden_dim:
            raise ValueError(
                f"layer_taps[{t_i}] shape {tuple(tap.shape)} incompatible with hidden_dim={hidden_dim}"
            )
        idx_dev = idx_l if idx_l.device == t3.device else idx_l.to(device=t3.device)
        if has_neg:
            for k_i in range(eff_k):
                src_i = int(idx_dev[k_i].item())
                if src_i < 0:
                    continue
                row = t3[0, src_i]
                if row.device != out_ctx_buf.device or row.dtype != out_ctx_buf.dtype:
                    row = row.to(device=out_ctx_buf.device, dtype=out_ctx_buf.dtype)
                out_view[k_i, t_i * hidden_dim : (t_i + 1) * hidden_dim].copy_(row)
        else:
            sel = t3[0].index_select(0, idx_dev)
            if sel.device != out_ctx_buf.device or sel.dtype != out_ctx_buf.dtype:
                sel = sel.to(device=out_ctx_buf.device, dtype=out_ctx_buf.dtype)
            out_view[:eff_k, t_i * hidden_dim : (t_i + 1) * hidden_dim].copy_(sel)
    return out_ctx_buf


def has_int4_rescore_topk_op() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_int4_rescore_topk."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "mate_cuda_int4_rescore_topk")


def int4_rescore_topk(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qscale: torch.Tensor,
    group_size: int,
    cand_ids: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    valid_vocab_size: int = 0,
    softcap: float = 0.0,
    top_k: int = 16,
    scratch_scores: torch.Tensor | None = None,
    scratch_ids: torch.Tensor | None = None,
    out_vals: torch.Tensor | None = None,
    out_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact full-K W4A16 INT4 candidate rescore + sorted deduplicated Top-K (k <= 16)."""
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got shape {tuple(x.shape)}")
    if qweight.ndim != 2 or qweight.dtype != torch.uint8:
        raise ValueError(f"qweight must be 2D uint8 [N, K_pad/2], got {tuple(qweight.shape)} {qweight.dtype}")
    if qscale.ndim != 2:
        raise ValueError(f"qscale must be 2D [N, K_pad/G], got shape {tuple(qscale.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(qweight.shape[0])
    k_pad = int(qweight.shape[1]) * 2
    g = int(group_size)
    if g not in (32, 64, 128):
        raise ValueError(f"group_size must be 32, 64, or 128, got {group_size}")
    if m > 16:
        raise ValueError(f"int4_rescore_topk requires M <= 16, got M={m}")
    if n <= 0 or k <= 0 or k_pad < k or (k_pad % 32) != 0 or (k_pad % g) != 0:
        raise ValueError(f"invalid dimensions N={n}, K={k}, K_pad={k_pad}, group_size={g}")
    if cand_ids.ndim != 2 or int(cand_ids.shape[0]) != m:
        raise ValueError(f"cand_ids must be 2D [M, C] with M={m}, got {tuple(cand_ids.shape)}")
    c_cnt = int(cand_ids.shape[1])
    if not (1 <= c_cnt <= 256):
        raise ValueError(f"cand_ids width C must be in [1, 256], got C={c_cnt}")
    if cand_ids.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"cand_ids must be int64 or int32, got {cand_ids.dtype}")
    tk = int(top_k)
    if not (1 <= tk <= 16):
        raise ValueError(f"top_k must be in [1, 16], got {top_k}")

    dev = x.device
    if out_vals is None:
        out_vals = torch.empty((m, tk), dtype=torch.float32, device=dev)
    elif out_vals.dtype != torch.float32 or out_vals.numel() < m * tk:
        raise ValueError(f"out_vals must be float32 with >= {m * tk} elements")
    if out_idx is None:
        out_idx = torch.empty((m, tk), dtype=torch.int64, device=dev)
    elif out_idx.dtype not in (torch.int64, torch.int32) or out_idx.numel() < m * tk:
        raise ValueError(f"out_idx must be int64/int32 with >= {m * tk} elements")

    if m == 0:
        return out_vals, out_idx

    if (
        x.is_cuda
        and qweight.is_cuda
        and qscale.is_cuda
        and cand_ids.is_cuda
        and (bias is None or bias.is_cuda)
        and out_vals.is_cuda
        and out_idx.is_cuda
        and qweight.is_contiguous()
        and qscale.is_contiguous()
        and cand_ids.is_contiguous()
        and (bias is None or bias.is_contiguous())
        and out_vals.is_contiguous()
        and out_idx.is_contiguous()
        and _use_direct_ext()
        and has_int4_rescore_topk_op()
    ):
        if scratch_scores is None:
            scratch_scores = torch.empty((m, c_cnt), dtype=torch.float32, device=dev)
        if scratch_ids is None:
            scratch_ids = torch.empty((m, c_cnt), dtype=torch.int64, device=dev)
        x_in = x if x.stride(1) == 1 else x.contiguous()
        ext = get_cuda_ext()
        ext.mate_cuda_int4_rescore_topk(
            x_in,
            qweight,
            qscale,
            g,
            bias,
            cand_ids,
            int(valid_vocab_size),
            float(softcap),
            tk,
            scratch_scores,
            scratch_ids,
            out_vals,
            out_idx,
        )
        return out_vals, out_idx

    eff_valid = int(valid_vocab_size) if (0 < int(valid_vocab_size) < n) else n
    c_i64 = cand_ids.to(device=dev, dtype=torch.int64)
    valid = (c_i64 >= 0) & (c_i64 < eff_valid)
    safe_ids = torch.where(valid, c_i64, torch.zeros_like(c_i64))
    flat_ids = safe_ids.reshape(-1).to(device=qweight.device)

    qw_sel = qweight.index_select(0, flat_ids)
    qs_sel = qscale.index_select(0, flat_ids)
    w_sel = unpack_int4_half_split(qw_sel, qs_sel, k, g, dtype=torch.float32).to(device=dev)
    w_sel = w_sel.view(m, c_cnt, k)
    scores = (x.to(dtype=torch.float32).unsqueeze(1) * w_sel).sum(dim=-1)
    if bias is not None and bias.numel() > 0:
        b_sel = (
            bias.index_select(0, safe_ids.reshape(-1).to(device=bias.device))
            .view(m, c_cnt)
            .to(device=dev, dtype=torch.float32)
        )
        scores = scores + b_sel
    if float(softcap) > 0.0:
        cap = float(softcap)
        scores = torch.tanh(scores / cap) * cap
    scores = _sanitize_logits_f32(scores)

    flt_min_neg = -3.4028234663852886e38
    i64_max = (1 << 63) - 1
    masked_scores = torch.where(valid, scores, torch.full_like(scores, flt_min_neg))
    masked_ids = torch.where(valid, c_i64, torch.full_like(c_i64, i64_max))

    if scratch_scores is not None and scratch_scores.numel() >= m * c_cnt:
        if scratch_scores.ndim == 2 and int(scratch_scores.shape[1]) >= c_cnt:
            scratch_scores[:m, :c_cnt].copy_(masked_scores)
        else:
            scratch_scores.view(-1)[: m * c_cnt].view(m, c_cnt).copy_(masked_scores)
    if scratch_ids is not None and scratch_ids.numel() >= m * c_cnt:
        if scratch_ids.ndim == 2 and int(scratch_ids.shape[1]) >= c_cnt:
            scratch_ids[:m, :c_cnt].copy_(masked_ids)
        else:
            scratch_ids.view(-1)[: m * c_cnt].view(m, c_cnt).copy_(masked_ids)

    sc_cpu = masked_scores.detach().cpu().tolist()
    id_cpu = masked_ids.detach().cpu().tolist()
    res_vals: list[list[float]] = []
    res_ids: list[list[int]] = []
    for row_i in range(m):
        best_by_id: dict[int, float] = {}
        for slot in range(c_cnt):
            tok_id = int(id_cpu[row_i][slot])
            if tok_id >= i64_max or tok_id < 0:
                continue
            val = float(sc_cpu[row_i][slot])
            prev = best_by_id.get(tok_id)
            if prev is None or val > prev:
                best_by_id[tok_id] = val
        ordered = sorted(best_by_id.items(), key=lambda kv: (-kv[1], kv[0]))
        rv: list[float] = []
        ri: list[int] = []
        for k_it in range(tk):
            if k_it < len(ordered):
                ri.append(ordered[k_it][0])
                rv.append(ordered[k_it][1])
            else:
                ri.append(0)
                rv.append(flt_min_neg)
        res_vals.append(rv)
        res_ids.append(ri)

    out_vals.view(-1)[: m * tk].view(m, tk).copy_(
        torch.tensor(res_vals, dtype=torch.float32, device=dev)
    )
    out_idx.view(-1)[: m * tk].view(m, tk).copy_(
        torch.tensor(res_ids, dtype=out_idx.dtype, device=dev)
    )
    return out_vals, out_idx


def has_rmsnorm_op() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_rmsnorm."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "mate_cuda_rmsnorm")


def rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel CUDA-Graph-safe RMSNorm with optional weight_offset and exact CPU fallback."""
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    dim = int(x.shape[-1])
    if dim <= 0 or weight.numel() != dim:
        raise ValueError(f"weight numel {weight.numel()} must equal x.shape[-1]={dim}")

    if out is None:
        out_t = torch.empty_like(x)
    else:
        if out.shape != x.shape or out.dtype != x.dtype:
            raise ValueError(
                f"out shape/dtype {tuple(out.shape)}/{out.dtype} must match x {tuple(x.shape)}/{x.dtype}"
            )
        out_t = out

    if (
        x.is_cuda
        and weight.is_cuda
        and out_t.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and out_t.is_contiguous()
        and _use_direct_ext()
        and has_rmsnorm_op()
    ):
        x_in = x if x.is_contiguous() else x.contiguous()
        w_in = weight if weight.is_contiguous() else weight.contiguous()
        ext = get_cuda_ext()
        ext.mate_cuda_rmsnorm(x_in, w_in, float(eps), float(weight_offset), out_t)
        return out_t

    xf = x.to(dtype=torch.float32)
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    wf = weight.to(device=x.device, dtype=torch.float32).view(*([1] * (x.ndim - 1)), dim)
    if float(weight_offset) != 0.0:
        wf = wf + float(weight_offset)
    y = (xf * inv_rms * wf).to(dtype=x.dtype)
    if out is not None:
        out_t.copy_(y)
        return out_t
    return y


def has_tree_accept_op() -> bool:
    """Return True if the compiled CUDA extension exports mate_cuda_tree_accept."""
    if not is_available():
        return False
    try:
        ext = get_cuda_ext()
    except (RuntimeError, OSError, ImportError, AttributeError, ValueError):
        return False
    return hasattr(ext, "mate_cuda_tree_accept")


def tree_accept(
    tree_tokens: torch.Tensor,
    tree_parent: torch.Tensor,
    verify_argmax: torch.Tensor,
    m_tok: int | None = None,
    *,
    out_acc_path_i32: torch.Tensor | None = None,
    out_emitted_i64: torch.Tensor | None = None,
    out_meta_i64: torch.Tensor | None = None,
    out_packed_i64: torch.Tensor | None = None,
    out_n_keep_i32: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-warp zero-host-sync GPU speculative tree acceptance walk with exact CPU fallback.

    Returns ``(out_acc_path_i32, out_emitted_i64, out_meta_i64)`` where
    ``out_meta_i64 = [n_keep, n_acc (n_keep - 1), next_root_tok]``.
    When ``out_packed_i64`` (int64[>= 3 + 2*m_tok]) is provided, populates
    ``[meta[0..2], emitted[0..m_tok-1], acc_path[0..m_tok-1]]`` in-place.
    When ``out_n_keep_i32`` (int32[>= 1]) is provided, writes ``n_keep`` into slot 0.
    """
    m = int(tree_tokens.numel()) if m_tok is None else int(m_tok)
    if not (1 <= m <= 32):
        raise ValueError(f"m_tok must be in [1, 32], got {m}")
    if tree_tokens.numel() < m or tree_parent.numel() < m or verify_argmax.numel() < m:
        raise ValueError(
            f"inputs too small for m_tok={m}: "
            f"tokens={tree_tokens.numel()}, parent={tree_parent.numel()}, argmax={verify_argmax.numel()}"
        )
    if tree_tokens.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"tree_tokens must be int64 or int32, got {tree_tokens.dtype}")
    if tree_parent.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"tree_parent must be int32 or int64, got {tree_parent.dtype}")
    if verify_argmax.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"verify_argmax must be int64 or int32, got {verify_argmax.dtype}")

    dev = tree_tokens.device
    if out_acc_path_i32 is None:
        out_acc_path_i32 = torch.empty((m,), dtype=torch.int32, device=dev)
    elif out_acc_path_i32.dtype != torch.int32 or out_acc_path_i32.numel() < m:
        raise ValueError(f"out_acc_path_i32 must be int32 with >= {m} elements")

    if out_emitted_i64 is None:
        out_emitted_i64 = torch.empty((m,), dtype=torch.int64, device=dev)
    elif out_emitted_i64.dtype != torch.int64 or out_emitted_i64.numel() < m:
        raise ValueError(f"out_emitted_i64 must be int64 with >= {m} elements")

    if out_meta_i64 is None:
        out_meta_i64 = torch.empty((3,), dtype=torch.int64, device=dev)
    elif out_meta_i64.dtype != torch.int64 or out_meta_i64.numel() < 3:
        raise ValueError("out_meta_i64 must be int64 with >= 3 elements")

    need_packed = 3 + 2 * m
    if out_packed_i64 is not None and (
        out_packed_i64.dtype != torch.int64 or out_packed_i64.numel() < need_packed
    ):
        raise ValueError(f"out_packed_i64 must be int64 with >= {need_packed} elements")
    if out_n_keep_i32 is not None and (
        out_n_keep_i32.dtype != torch.int32 or out_n_keep_i32.numel() < 1
    ):
        raise ValueError("out_n_keep_i32 must be int32 with >= 1 element")

    if (
        tree_tokens.is_cuda
        and tree_parent.is_cuda
        and verify_argmax.is_cuda
        and out_acc_path_i32.is_cuda
        and out_emitted_i64.is_cuda
        and out_meta_i64.is_cuda
        and out_acc_path_i32.is_contiguous()
        and out_emitted_i64.is_contiguous()
        and out_meta_i64.is_contiguous()
        and (out_packed_i64 is None or (out_packed_i64.is_cuda and out_packed_i64.is_contiguous()))
        and (out_n_keep_i32 is None or (out_n_keep_i32.is_cuda and out_n_keep_i32.is_contiguous()))
        and _use_direct_ext()
        and has_tree_accept_op()
    ):
        ext = get_cuda_ext()
        tok_c = tree_tokens.contiguous()
        par_c = tree_parent.contiguous()
        argm_c = verify_argmax.contiguous()
        if out_packed_i64 is not None or out_n_keep_i32 is not None:
            try:
                ext.mate_cuda_tree_accept(
                    tok_c,
                    par_c,
                    argm_c,
                    m,
                    out_acc_path_i32,
                    out_emitted_i64,
                    out_meta_i64,
                    out_packed_i64=out_packed_i64,
                    out_n_keep_i32=out_n_keep_i32,
                )
                return out_acc_path_i32, out_emitted_i64, out_meta_i64
            except TypeError:
                ext.mate_cuda_tree_accept(
                    tok_c,
                    par_c,
                    argm_c,
                    m,
                    out_acc_path_i32,
                    out_emitted_i64,
                    out_meta_i64,
                )
                if out_packed_i64 is not None:
                    p_view = out_packed_i64.view(-1)
                    p_view[:3].copy_(out_meta_i64.view(-1)[:3])
                    p_view[3 : 3 + m].copy_(out_emitted_i64.view(-1)[:m])
                    p_view[3 + m : 3 + 2 * m].copy_(out_acc_path_i32.view(-1)[:m])
                if out_n_keep_i32 is not None:
                    out_n_keep_i32.view(-1)[:1].copy_(out_meta_i64.view(-1)[:1])
                return out_acc_path_i32, out_emitted_i64, out_meta_i64
        ext.mate_cuda_tree_accept(
            tok_c,
            par_c,
            argm_c,
            m,
            out_acc_path_i32,
            out_emitted_i64,
            out_meta_i64,
        )
        return out_acc_path_i32, out_emitted_i64, out_meta_i64

    tok_list = [int(v) for v in tree_tokens.detach().reshape(-1)[:m].cpu().tolist()]
    par_list = [int(v) for v in tree_parent.detach().reshape(-1)[:m].cpu().tolist()]
    argm_list = [int(v) for v in verify_argmax.detach().reshape(-1)[:m].cpu().tolist()]

    children_of: list[list[int]] = [[] for _ in range(m)]
    for c_idx in range(1, m):
        p_idx = par_list[c_idx]
        if 0 <= p_idx < c_idx:
            children_of[p_idx].append(c_idx)

    acc_idx: list[int] = [0]
    emitted: list[int] = []
    cur_node = 0
    while True:
        pred_tok = argm_list[cur_node]
        matched_child = -1
        for c_idx in children_of[cur_node]:
            if tok_list[c_idx] == pred_tok:
                matched_child = c_idx
                break
        emitted.append(pred_tok)
        if matched_child >= 0:
            acc_idx.append(matched_child)
            cur_node = matched_child
        else:
            break

    n_keep = len(acc_idx)
    n_acc = n_keep - 1
    next_root_tok = emitted[-1]
    acc_padded = acc_idx + [-1] * (m - n_keep)
    emit_padded = emitted + [-1] * (m - n_keep)

    out_acc_path_i32.view(-1)[:m].copy_(torch.tensor(acc_padded, dtype=torch.int32, device=dev))
    out_emitted_i64.view(-1)[:m].copy_(torch.tensor(emit_padded, dtype=torch.int64, device=dev))
    out_meta_i64.view(-1)[:3].copy_(
        torch.tensor([n_keep, n_acc, next_root_tok], dtype=torch.int64, device=dev)
    )
    if out_packed_i64 is not None:
        packed_vals = [n_keep, n_acc, next_root_tok] + emit_padded + acc_padded
        out_packed_i64.view(-1)[:need_packed].copy_(
            torch.tensor(packed_vals, dtype=torch.int64, device=dev)
        )
    if out_n_keep_i32 is not None:
        out_n_keep_i32.view(-1)[:1].copy_(torch.tensor([n_keep], dtype=torch.int32, device=dev))
    return out_acc_path_i32, out_emitted_i64, out_meta_i64


__all__ = [
    "DFLASH_ATTN_SPLITS",
    "INT4_EPI_ARGMAX",
    "INT4_EPI_LINEAR",
    "INT4_EPI_TOPK16",
    "OSTINATO_PLAN_SIZE",
    "OSTINATO_SLOT_ADAPTIVE_HORIZON",
    "OSTINATO_SLOT_COLD_BUDGET",
    "OSTINATO_SLOT_PREDICTED_COLD",
    "OSTINATO_SLOT_STAGING_EPOCH",
    "POLYGRAPH_PLAN_SIZE",
    "POLYGRAPH_SLOT_ACTIVE_BATCH",
    "POLYGRAPH_SLOT_ACTIVE_TILES",
    "POLYGRAPH_SLOT_ACTIVE_TOKENS",
    "POLYGRAPH_SLOT_MAX_BATCH",
    "POLYGRAPH_SLOT_MAX_TILES",
    "POLYGRAPH_SLOT_MAX_TOKENS",
    "POLYGRAPH_SLOT_SEQ_LEN",
    "POLYGRAPH_SLOT_START_POS",
    "CppSuffixTrie",
    "choose_int4_group_size",
    "damoe_select_switch_bucket",
    "dflash2_candidate_selector",
    "dflash2_grouped_dynamic_conv",
    "dflash2_selector_tree",
    "dflash_gqa_attn",
    "dflash_rope_kv_append",
    "gather_layer_taps",
    "gpu_sample_top_p_min_p",
    "has_cpp_suffix_trie",
    "has_dflash2_tree_ops",
    "has_dflash_int4_ops",
    "has_gather_layer_taps_op",
    "has_int4_rescore_topk_op",
    "has_ostinato_spec_ops",
    "has_polygraph_ops",
    "has_r4kv_compact_batched_n_keep_dev",
    "has_r4kv_compact_batched_op",
    "has_rmsnorm_op",
    "has_spec_gpu_ops",
    "has_tree_accept_op",
    "int4_gemm",
    "int4_rescore_topk",
    "ostinato_budget_horizon",
    "pack_int4_half_split",
    "polygraph_tile_guard_copy",
    "polygraph_update_plan",
    "r4kv_compact_batched",
    "rmsnorm",
    "spec_verify_greedy",
    "spec_verify_stochastic",
    "tree_accept",
    "two_level_bf16_rescore",
    "unpack_int4_half_split",
]
