"""Canonical Hadamard matrix cache and Walsh-Hadamard transform (FWHT) math (DP1 leaf)."""
from __future__ import annotations

import math

import numpy as np
import torch

_HADAMARD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _next_pow2(n: int) -> int:
    """Return the smallest power of 2 >= max(8, n)."""
    p = 8
    while p < n:
        p <<= 1
    return p


def _get_hadamard_mat(
    dim: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return cached normalized Sylvester Hadamard matrix H_dim / sqrt(dim)."""
    dev = torch.device(device)
    key = (dim, str(dev), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        h = torch.tensor([[1.0]], dtype=work_dtype)
        while h.shape[0] < dim:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        mat = (h * (1.0 / math.sqrt(float(dim)))).to(device=dev, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


_hadamard_matrix = _get_hadamard_mat


def _fwht_butterfly_blocks(y: torch.Tensor, block: int) -> torch.Tensor:
    """Normalized in-order butterfly FWHT over contiguous last-dim blocks of size `block`."""
    orig_shape = y.shape
    z = y.reshape(-1, block)
    h = 1
    while h < block:
        z = z.reshape(-1, block // (2 * h), 2, h)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        z = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h <<= 1
    return (z * (1.0 / math.sqrt(float(block)))).reshape(orig_shape)


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Normalized Walsh-Hadamard transform along the power-of-2 last dimension."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    if x.device.type != "cpu" and dim <= 256:
        h_mat = _get_hadamard_mat(dim, x.device, x.dtype)
        return (x.reshape(-1, dim) @ h_mat).reshape(orig_shape)
    return _fwht_butterfly_blocks(x, dim)


def _fwht_torch_subspace(
    x: torch.Tensor,
    signs: torch.Tensor,
    block: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact orthogonal subspace FWHT on any PyTorch device (CUDA/ROCm/MPS/CPU fallback)."""
    orig_shape = x.shape
    y = x.to(torch.float32)
    sg = signs.to(device=x.device, dtype=torch.float32)
    if not inverse:
        y = y * sg
    if block in (64, 128) and x.device.type != "cpu":
        h_mat = _get_hadamard_mat(block, x.device, torch.float32)
        y = (y.reshape(-1, block) @ h_mat).reshape(orig_shape)
    else:
        y = _fwht_butterfly_blocks(y, block)
    if inverse:
        y = y * sg
    return y


def _signed_fwht_torch(
    x: torch.Tensor,
    signs: torch.Tensor,
    subspace_dim: int,
    inverse: bool = False,
) -> torch.Tensor:
    """Matrix-backed orthogonal signed subspace FWHT in float32."""
    h_mat = _get_hadamard_mat(subspace_dim, x.device, torch.float32)
    orig_shape = x.shape
    xf = x.to(torch.float32)
    sg = signs.to(device=x.device, dtype=torch.float32)
    if not inverse:
        y = (xf * sg).reshape(-1, subspace_dim) @ h_mat
        return y.reshape(orig_shape)
    y = (xf.reshape(-1, subspace_dim) @ h_mat).reshape(orig_shape)
    return y * sg


def _signed_fwht_np(
    x: np.ndarray,
    signs: np.ndarray,
    subspace_dim: int,
    inverse: bool = False,
) -> np.ndarray:
    """Pure-NumPy orthogonal signed subspace FWHT along the last dimension."""
    src = np.ascontiguousarray(x, dtype=np.float32)
    sg = np.asarray(signs, dtype=np.float32)
    orig_shape = src.shape
    y = (src * sg) if not inverse else src
    z = y.reshape(-1, subspace_dim).astype(np.float32, copy=True)
    h = 1
    while h < subspace_dim:
        z = z.reshape(-1, subspace_dim // (2 * h), 2, h)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        out = np.empty_like(z)
        out[:, :, 0, :] = a + b
        out[:, :, 1, :] = a - b
        z = out.reshape(-1, subspace_dim)
        h <<= 1
    res = (z * np.float32(1.0 / math.sqrt(float(subspace_dim)))).reshape(orig_shape)
    if inverse:
        res = res * sg
    return np.ascontiguousarray(res, dtype=np.float32)
