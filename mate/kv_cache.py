"""3-bit IsoQuant (FWHT + paired-quaternion SO(4)) adaptive compressed-space KV cache."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ._bridge import as_f32_contiguous, get_lib, get_max_gpu_ops, np_ptr
from ._hadamard import _hadamard_matrix, _next_pow2

# 8-level optimal Lloyd-Max centroids for N(0, 1) (scaled by 1/sqrt(padded_dim) per head).
LLOYD_MAX_3BIT_UNIT = np.array(
    [-2.15199, -1.34391, -0.75601, -0.24509, 0.24509, 0.75601, 1.34391, 2.15199],
    dtype=np.float32,
)


def random_so4_quaternions(n_heads: int, padded_dim: int, seed: int = 0) -> np.ndarray:
    """Sample unit quaternion pairs (q_L, q_R) for block-diagonal SO(4) rotations.

    Shape: [n_heads, padded_dim // 4 * 8] where each 8-tuple is [qL_w,x,y,z, qR_w,x,y,z].
    """
    if padded_dim < 8 or (padded_dim & (padded_dim - 1)) != 0:
        raise ValueError(f"padded_dim must be a power of 2 >= 8, got {padded_dim}")
    rng = np.random.default_rng(seed)
    n_blocks = padded_dim // 4
    raw = rng.standard_normal((n_heads, n_blocks, 2, 4), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    quats = raw / np.maximum(norms, 1e-8)
    return np.ascontiguousarray(quats.reshape(n_heads, n_blocks * 8), dtype=np.float32)


class IsoQuantKVCache:
    """Adaptive 3-bit compressed-space KV cache with batching and arbitrary head_dim.

    Supports batch_size >= 1, GQA (n_kv_heads <= n_q_heads), and arbitrary head_dim
    (zero-padded internally to the next power of 2 >= 8).

    Set `fp16_token_budget > 0` to keep short contexts in dense FP16 (zero rotation/unpack
    overhead while context fits comfortably) and automatically promote the cache into
    3-bit IsoQuant compressed storage once seq_len exceeds the budget.
    """

    def __init__(
        self,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        batch_size: int = 1,
        fp16_token_budget: int = 0,
        seed: int = 0,
    ):
        if head_dim < 1:
            raise ValueError(f"head_dim must be positive, got {head_dim}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.padded_dim = _next_pow2(head_dim)
        self.max_seq_len = max_seq_len
        self.fp16_token_budget = max(0, fp16_token_budget)
        self.bytes_per_vec = (self.padded_dim * 3) // 8
        self.seq_len = 0

        self.quats_k = random_so4_quaternions(n_kv_heads, self.padded_dim, seed=seed)
        self.quats_v = random_so4_quaternions(n_kv_heads, self.padded_dim, seed=seed + 1009)
        self.codebook = np.ascontiguousarray(
            LLOYD_MAX_3BIT_UNIT / math.sqrt(float(self.padded_dim)), dtype=np.float32
        )

        # Start in dense FP16 buffer when fp16_token_budget > 0; promote lazily on pressure.
        self.compressed = self.fp16_token_budget == 0
        self._dense_k: torch.Tensor | None = None
        self._dense_v: torch.Tensor | None = None
        self.k_packed: np.ndarray | None = None
        self.k_scales: np.ndarray | None = None
        self.v_packed: np.ndarray | None = None
        self.v_scales: np.ndarray | None = None

        if self.compressed:
            self._alloc_compressed_buffers()
        else:
            cap = min(max_seq_len, self.fp16_token_budget)
            self._dense_k = torch.empty((batch_size, n_kv_heads, cap, head_dim), dtype=torch.float16)
            self._dense_v = torch.empty((batch_size, n_kv_heads, cap, head_dim), dtype=torch.float16)

    def _alloc_compressed_buffers(self) -> None:
        self.k_packed = np.zeros(
            (self.batch_size, self.n_kv_heads, self.max_seq_len, self.bytes_per_vec), dtype=np.uint8
        )
        self.k_scales = np.zeros((self.batch_size, self.n_kv_heads, self.max_seq_len), dtype=np.float32)
        self.v_packed = np.zeros(
            (self.batch_size, self.n_kv_heads, self.max_seq_len, self.bytes_per_vec), dtype=np.uint8
        )
        self.v_scales = np.zeros((self.batch_size, self.n_kv_heads, self.max_seq_len), dtype=np.float32)

    def _pad_last_dim_np(self, arr: np.ndarray) -> np.ndarray:
        if self.padded_dim == self.head_dim:
            return np.ascontiguousarray(arr, dtype=np.float32)
        pad_w = self.padded_dim - self.head_dim
        return np.ascontiguousarray(
            np.pad(arr, ((0, 0), (0, 0), (0, 0), (0, pad_w)), mode="constant"),
            dtype=np.float32,
        )

    def _pack_into_slots(self, k_bhsd: np.ndarray, v_bhsd: np.ndarray, start_pos: int) -> None:
        assert self.k_packed is not None and self.k_scales is not None
        assert self.v_packed is not None and self.v_scales is not None
        seq_add = k_bhsd.shape[2]
        k_pad = self._pad_last_dim_np(k_bhsd)
        v_pad = self._pad_last_dim_np(v_bhsd)
        try:
            lib = get_lib()
        except (FileNotFoundError, OSError, RuntimeError):
            lib = None

        if lib is None:
            h_mat = _hadamard_matrix(self.padded_dim)
            n_blocks = self.padded_dim // 4
            n_groups = self.padded_dim // 8
            cb = self.codebook
            shifts = np.arange(8, dtype=np.uint32) * np.uint32(3)

            def _pack_np(x_seq: np.ndarray, quats_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                y = x_seq @ h_mat
                v = y.reshape(seq_add, n_blocks, 4)
                qv = quats_h.reshape(1, n_blocks, 8)
                l0, l1, l2, l3 = qv[..., 0], qv[..., 1], qv[..., 2], qv[..., 3]
                r0, r1, r2, r3 = qv[..., 4], -qv[..., 5], -qv[..., 6], -qv[..., 7]
                v0, v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
                t0 = l0 * v0 - l1 * v1 - l2 * v2 - l3 * v3
                t1 = l0 * v1 + l1 * v0 + l2 * v3 - l3 * v2
                t2 = l0 * v2 - l1 * v3 + l2 * v0 + l3 * v1
                t3 = l0 * v3 + l1 * v2 - l2 * v1 + l3 * v0
                o0 = t0 * r0 - t1 * r1 - t2 * r2 - t3 * r3
                o1 = t0 * r1 + t1 * r0 + t2 * r3 - t3 * r2
                o2 = t0 * r2 - t1 * r3 + t2 * r0 + t3 * r1
                o3 = t0 * r3 + t1 * r2 - t2 * r1 + t3 * r0
                rot = np.stack((o0, o1, o2, o3), axis=-1).reshape(seq_add, self.padded_dim)
                sc = np.sqrt(np.sum(rot * rot, axis=-1)).astype(np.float32)
                sc_safe = np.where(sc < 1e-8, np.float32(1.0), sc)
                normed = rot / sc_safe[:, None]
                codes = np.argmin(np.abs(normed[..., None] - cb[None, None, :]), axis=-1).astype(np.uint32)
                codes_g = codes.reshape(seq_add, n_groups, 8)
                bits24 = np.bitwise_or.reduce(codes_g << shifts[None, None, :], axis=-1)
                packed = np.stack(
                    (bits24 & 0xFF, (bits24 >> 8) & 0xFF, (bits24 >> 16) & 0xFF), axis=-1
                ).astype(np.uint8).reshape(seq_add, self.bytes_per_vec)
                return packed, sc_safe

            for b in range(self.batch_size):
                for h in range(self.n_kv_heads):
                    kp_dst, ks_dst = _pack_np(k_pad[b, h], self.quats_k[h])
                    vp_dst, vs_dst = _pack_np(v_pad[b, h], self.quats_v[h])
                    self.k_packed[b, h, start_pos : start_pos + seq_add] = kp_dst
                    self.k_scales[b, h, start_pos : start_pos + seq_add] = ks_dst
                    self.v_packed[b, h, start_pos : start_pos + seq_add] = vp_dst
                    self.v_scales[b, h, start_pos : start_pos + seq_add] = vs_dst
            return

        for b in range(self.batch_size):
            for h in range(self.n_kv_heads):
                kp_dst = np.ascontiguousarray(self.k_packed[b, h, start_pos : start_pos + seq_add])
                ks_dst = np.ascontiguousarray(self.k_scales[b, h, start_pos : start_pos + seq_add])
                vp_dst = np.ascontiguousarray(self.v_packed[b, h, start_pos : start_pos + seq_add])
                vs_dst = np.ascontiguousarray(self.v_scales[b, h, start_pos : start_pos + seq_add])

                lib.mate_isoquant_pack_3bit(
                    np_ptr(k_pad[b, h]), np_ptr(self.quats_k[h]), np_ptr(self.codebook),
                    np_ptr(kp_dst), np_ptr(ks_dst), seq_add, self.padded_dim,
                )
                lib.mate_isoquant_pack_3bit(
                    np_ptr(v_pad[b, h]), np_ptr(self.quats_v[h]), np_ptr(self.codebook),
                    np_ptr(vp_dst), np_ptr(vs_dst), seq_add, self.padded_dim,
                )
                self.k_packed[b, h, start_pos : start_pos + seq_add] = kp_dst
                self.k_scales[b, h, start_pos : start_pos + seq_add] = ks_dst
                self.v_packed[b, h, start_pos : start_pos + seq_add] = vp_dst
                self.v_scales[b, h, start_pos : start_pos + seq_add] = vs_dst

    def _promote_to_compressed(self) -> None:
        assert self._dense_k is not None and self._dense_v is not None
        self._alloc_compressed_buffers()
        if self.seq_len > 0:
            k_np = self._dense_k[:, :, : self.seq_len, :].to(torch.float32).cpu().numpy()
            v_np = self._dense_v[:, :, : self.seq_len, :].to(torch.float32).cpu().numpy()
            self._pack_into_slots(k_np, v_np, start_pos=0)
        self._dense_k = None
        self._dense_v = None
        self.compressed = True

    def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Append K, V of shape [batch, seq_add, n_kv_heads, head_dim] or [seq_add, n_kv_heads, head_dim]."""
        if k.ndim == 3:
            if self.batch_size != 1:
                raise ValueError(f"3D K/V input requires batch_size=1, cache has batch_size={self.batch_size}")
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
        b_sz, seq_add, n_h, dim = k.shape
        if b_sz != self.batch_size or n_h != self.n_kv_heads or dim != self.head_dim:
            raise ValueError(
                f"expected ({self.batch_size}, *, {self.n_kv_heads}, {self.head_dim}), got {tuple(k.shape)}"
            )
        if self.seq_len + seq_add > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: {self.seq_len} + {seq_add} > max_seq_len={self.max_seq_len}"
            )

        if not self.compressed and (self.seq_len + seq_add > self.fp16_token_budget):
            self._promote_to_compressed()

        if not self.compressed:
            assert self._dense_k is not None and self._dense_v is not None
            pos = self.seq_len
            self._dense_k[:, :, pos : pos + seq_add, :] = k.detach().permute(0, 2, 1, 3).to(torch.float16).cpu()
            self._dense_v[:, :, pos : pos + seq_add, :] = v.detach().permute(0, 2, 1, 3).to(torch.float16).cpu()
            self.seq_len += seq_add
            return

        # Transpose [B, S, H, D] -> [B, H, S, D] contiguous.
        k_np = np.ascontiguousarray(
            as_f32_contiguous(k).detach().cpu().numpy().transpose(0, 2, 1, 3), dtype=np.float32
        )
        v_np = np.ascontiguousarray(
            as_f32_contiguous(v).detach().cpu().numpy().transpose(0, 2, 1, 3), dtype=np.float32
        )
        self._pack_into_slots(k_np, v_np, start_pos=self.seq_len)
        self.seq_len += seq_add

    def decode_attention(self, q: torch.Tensor) -> torch.Tensor:
        """Compute decode attention for query [batch, n_q_heads, head_dim] or [n_q_heads, head_dim]."""
        if self.seq_len == 0:
            raise ValueError("cannot attend over empty KV cache")

        squeeze_b = False
        if q.ndim == 2:
            if self.batch_size != 1:
                raise ValueError(f"2D query requires batch_size=1, cache has batch_size={self.batch_size}")
            q = q.unsqueeze(0)
            squeeze_b = True

        b_sz, n_q_heads, dim = q.shape
        if b_sz != self.batch_size or dim != self.head_dim or n_q_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"invalid query shape {tuple(q.shape)} for batch={self.batch_size}, kv_heads={self.n_kv_heads}, dim={self.head_dim}"
            )
        gqa_ratio = n_q_heads // self.n_kv_heads
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        if not self.compressed:
            assert self._dense_k is not None and self._dense_v is not None
            qf = q.to(torch.float32)
            kf = self._dense_k[:, :, : self.seq_len, :].to(device=q.device, dtype=torch.float32)
            vf = self._dense_v[:, :, : self.seq_len, :].to(device=q.device, dtype=torch.float32)
            if gqa_ratio > 1:
                kf = kf.repeat_interleave(gqa_ratio, dim=1)
                vf = vf.repeat_interleave(gqa_ratio, dim=1)
            scores = torch.einsum("bhd,bhsd->bhs", qf, kf) * attn_scale
            probs = torch.softmax(scores, dim=-1)
            out = torch.einsum("bhs,bhsd->bhd", probs, vf).to(q.dtype)
            return out.squeeze(0) if squeeze_b else out

        assert self.k_packed is not None and self.k_scales is not None
        assert self.v_packed is not None and self.v_scales is not None

        # Optional MAX GPU op dispatch when query lives on a GPU and MAX is installed.
        if q.device.type != "cpu":
            max_ops = get_max_gpu_ops()
            if (
                max_ops is not None
                and hasattr(max_ops, "mate_isoquant_decode_attn")
                and self.padded_dim <= 256
            ):
                q_pad = as_f32_contiguous(q)
                if self.padded_dim > self.head_dim:
                    q_pad = F.pad(q_pad, (0, self.padded_dim - self.head_dim)).contiguous()
                kp_t = torch.from_numpy(
                    np.ascontiguousarray(self.k_packed[:, :, : self.seq_len, :])
                ).to(q.device)
                ks_t = torch.from_numpy(
                    np.ascontiguousarray(self.k_scales[:, :, : self.seq_len])
                ).to(q.device)
                vp_t = torch.from_numpy(
                    np.ascontiguousarray(self.v_packed[:, :, : self.seq_len, :])
                ).to(q.device)
                vs_t = torch.from_numpy(
                    np.ascontiguousarray(self.v_scales[:, :, : self.seq_len])
                ).to(q.device)
                qk_t = torch.from_numpy(self.quats_k).to(q.device)
                qv_t = torch.from_numpy(self.quats_v).to(q.device)
                cb_t = torch.from_numpy(self.codebook).to(q.device)
                scale_t = torch.tensor([attn_scale], dtype=torch.float32, device=q.device)
                out_t = torch.empty(
                    (self.batch_size, n_q_heads, self.padded_dim), dtype=torch.float32, device=q.device
                )
                max_ops.mate_isoquant_decode_attn(
                    out_t, q_pad, kp_t, ks_t, vp_t, vs_t, qk_t, qv_t, cb_t, scale_t,
                )
                res = out_t[:, :, : self.head_dim].to(q.dtype)
                return res.squeeze(0) if squeeze_b else res

        q_np = np.ascontiguousarray(as_f32_contiguous(q).detach().cpu().numpy(), dtype=np.float32)
        if self.padded_dim > self.head_dim:
            q_np = np.ascontiguousarray(
                np.pad(q_np, ((0, 0), (0, 0), (0, self.padded_dim - self.head_dim)), mode="constant"),
                dtype=np.float32,
            )
        out_np = np.empty((self.batch_size, n_q_heads, self.padded_dim), dtype=np.float32)

        lib = get_lib()
        for b in range(self.batch_size):
            for qh in range(n_q_heads):
                kvh = qh // gqa_ratio
                lib.mate_isoquant_decode_attn(
                    np_ptr(q_np[b, qh]),
                    np_ptr(self.k_packed[b, kvh]),
                    np_ptr(self.k_scales[b, kvh]),
                    np_ptr(self.v_packed[b, kvh]),
                    np_ptr(self.v_scales[b, kvh]),
                    np_ptr(self.quats_k[kvh]),
                    np_ptr(self.quats_v[kvh]),
                    np_ptr(self.codebook),
                    np_ptr(out_np[b, qh]),
                    self.seq_len,
                    self.padded_dim,
                    float(attn_scale),
                )

        res = torch.from_numpy(out_np[:, :, : self.head_dim].copy()).to(device=q.device, dtype=q.dtype)
        return res.squeeze(0) if squeeze_b else res

    def memory_bytes(self) -> int:
        if not self.compressed:
            return self.batch_size * self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2
        active_packed = self.batch_size * self.n_kv_heads * self.seq_len * self.bytes_per_vec * 2
        active_scales = self.batch_size * self.n_kv_heads * self.seq_len * 4 * 2
        meta = self.quats_k.nbytes + self.quats_v.nbytes + self.codebook.nbytes
        return active_packed + active_scales + meta

    def fp16_equivalent_bytes(self) -> int:
        return self.batch_size * self.n_kv_heads * self.seq_len * self.head_dim * 2 * 2
