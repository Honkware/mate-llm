"""Zero-host-sync GPU speculative verification, Top-P/Min-P sampling, and C++ Suffix Trie."""
from __future__ import annotations

from typing import Any, Sequence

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
    except Exception:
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
    except Exception:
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


__all__ = [
    "CppSuffixTrie",
    "gpu_sample_top_p_min_p",
    "has_cpp_suffix_trie",
    "has_spec_gpu_ops",
    "spec_verify_greedy",
    "spec_verify_stochastic",
]
