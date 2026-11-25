"""PyTorch TrellisLinear and TrellisQLoRALinear backed by fused Mojo kernels."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cuda_ext
from ._bridge import as_f32_contiguous, get_lib, get_max_gpu_ops
from .cptc import is_poly_alu_lut
from .quantize import QuantizedMatrix, SUBSPACE_DIM, dequantize_matrix, quantize_matrix


_HADAMARD_CACHE: dict[tuple[int, str], torch.Tensor] = {}
_GEMV_CFG_CACHE: dict[tuple[int, int, int, int, int, int, int, str], torch.Tensor] = {}


def _get_hadamard_mat(block: int, device: torch.device) -> torch.Tensor:
    key = (block, str(device))
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        while h.shape[0] < block:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        mat = (h * (1.0 / math.sqrt(float(block)))).to(device=device).contiguous()
        _HADAMARD_CACHE[key] = mat
    return mat


def _get_gemv_cfg(
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    out_features: int,
    padded_in: int,
    subspace_dim: int,
    device: torch.device,
) -> torch.Tensor:
    key = (bits, trellis_depth, a0, a1, out_features, padded_in, subspace_dim, str(device))
    cfg = _GEMV_CFG_CACHE.get(key)
    if cfg is None:
        cfg = torch.tensor(
            [bits, trellis_depth, a0, a1, out_features, padded_in, subspace_dim],
            dtype=torch.int32,
            device=device,
        )
        _GEMV_CFG_CACHE[key] = cfg
    return cfg


def _fwht_torch_subspace(x: torch.Tensor, signs: torch.Tensor, block: int, inverse: bool) -> torch.Tensor:
    """Exact orthogonal subspace FWHT on any PyTorch device (CUDA/ROCm/MPS/CPU fallback)."""
    orig_shape = x.shape
    y = x.to(torch.float32)
    sg = signs.to(device=x.device, dtype=torch.float32)
    if not inverse:
        y = y * sg
    if block in (64, 128) and x.device.type != "cpu":
        h_mat = _get_hadamard_mat(block, x.device)
        y = (y.reshape(-1, block) @ h_mat).reshape(orig_shape)
    else:
        y = y.reshape(-1, y.shape[-1] // block, block)
        h = 1
        while h < block:
            y = y.reshape(-1, block // (2 * h), 2, h)
            a = y[:, :, 0, :]
            b = y[:, :, 1, :]
            y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
            h <<= 1
        y = y.reshape(orig_shape) * (1.0 / math.sqrt(float(block)))
    if inverse:
        y = y * sg
    return y


def _gpu_tile_decode_chunk(
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    row_start: int,
    row_end: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = SUBSPACE_DIM,
) -> torch.Tensor:
    """On-device CPTC chunk decoder for non-CPU fallback without full-matrix materialization."""
    device = packed.device
    tile_rows = 256 // subspace_dim
    n_groups = padded_in // subspace_dim
    p_start = row_start // tile_rows
    p_end = (row_end + tile_rows - 1) // tile_rows
    n_blocks = p_end - p_start
    bpt = (256 * bits) // 8
    m_bits = trellis_depth - bits
    total_bits = 256 * bits
    mask = (1 << trellis_depth) - 1

    t_lo = p_start * n_groups
    t_hi = p_end * n_groups
    chunk_bytes = packed[t_lo * bpt : t_hi * bpt].reshape(-1, bpt).to(torch.int64)
    scales = tile_scales[t_lo:t_hi].to(torch.float32).unsqueeze(-1)

    ext = torch.cat([chunk_bytes, chunk_bytes[:, :3]], dim=1)
    bit_starts = ((torch.arange(256, device=device, dtype=torch.int64) * bits - m_bits) % total_bits)
    byte_idx = bit_starts >> 3
    bit_off = bit_starts & 7

    w0 = ext[:, byte_idx]
    w1 = ext[:, byte_idx + 1]
    w2 = ext[:, byte_idx + 2]
    q = (((w0 | (w1 << 8) | (w2 << 16)) >> bit_off) & mask)

    if bool((lut_f32[0] > 0.0).item()):
        mult = ((a1 & 0xFFFF) << 16) | (a0 & 0xFFFF)
        h = (q * mult) & 0xFFFFFFFF
        s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        vals = (s.to(torch.float32) - 510.0) * (lut_f32[0] * scales)
    else:
        x0 = ((q * a0) & 0xFFFF) >> 10
        x1 = ((q * a1) & 0xFFFF) >> 10
        idx = x0 + x1
        pos = idx >= 64
        fold = torch.where(pos, 126 - idx, idx)
        vals = lut_f32[fold]
        vals = torch.where(pos, -vals, vals) * scales

    mat = (
        vals.reshape(n_blocks, n_groups, tile_rows, subspace_dim)
        .permute(0, 2, 1, 3)
        .reshape(n_blocks * tile_rows, padded_in)
    )
    local_start = row_start - p_start * tile_rows
    return mat[local_start : local_start + (row_end - row_start)]


def _gpu_fallback_fwd(
    x_in: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    signs_in: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = SUBSPACE_DIM,
    row_chunk: int = 64,
) -> torch.Tensor:
    x_rot = _fwht_torch_subspace(x_in, signs_in, subspace_dim, inverse=False)
    y = torch.empty((x_in.shape[0], out_features), dtype=torch.float32, device=x_in.device)
    for r0 in range(0, out_features, row_chunk):
        r1 = min(out_features, r0 + row_chunk)
        w_chunk = _gpu_tile_decode_chunk(
            packed, tile_scales, lut_f32, r0, r1, padded_in, bits, trellis_depth, a0, a1, subspace_dim
        )
        y[:, r0:r1] = x_rot @ w_chunk.T
    return y


def _gpu_fallback_bwd_dx(
    dy: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    signs_in: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int = SUBSPACE_DIM,
    row_chunk: int = 64,
) -> torch.Tensor:
    dx_rot = torch.zeros((dy.shape[0], padded_in), dtype=torch.float32, device=dy.device)
    for r0 in range(0, out_features, row_chunk):
        r1 = min(out_features, r0 + row_chunk)
        w_chunk = _gpu_tile_decode_chunk(
            packed, tile_scales, lut_f32, r0, r1, padded_in, bits, trellis_depth, a0, a1, subspace_dim
        )
        dx_rot.addmm_(dy[:, r0:r1], w_chunk)
    return _fwht_torch_subspace(dx_rot, signs_in, subspace_dim, inverse=True)


_DECODE_SCRATCH: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_PREFILL_CHUNK_TILES = 32768


def _get_decode_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    bufs = _DECODE_SCRATCH.get(key)
    if bufs is None:
        p_buf = torch.zeros((_PREFILL_CHUNK_TILES * 128,), dtype=torch.uint8, device=device)
        s_buf = torch.zeros((_PREFILL_CHUNK_TILES,), dtype=torch.float32, device=device)
        o_buf = torch.empty((_PREFILL_CHUNK_TILES, 256), dtype=torch.float32, device=device)
        bufs = (p_buf, s_buf, o_buf)
        _DECODE_SCRATCH[key] = bufs
    return bufs


_STATE_VALS_CACHE: dict[tuple[int, int, int, int, int, str], torch.Tensor] = {}


def _build_state_vals_1024(
    lut_f32: torch.Tensor, trellis_depth: int, a0: int, a1: int
) -> torch.Tensor:
    device = lut_f32.device
    key = (
        int(lut_f32.data_ptr()),
        int(lut_f32._version),
        trellis_depth,
        a0,
        a1,
        str(device),
    )
    cached = _STATE_VALS_CACHE.get(key)
    if cached is not None:
        return cached
    n_states = 1 << trellis_depth
    q = torch.arange(n_states, device=device, dtype=torch.int64)
    if bool((lut_f32[0] > 0.0).item()):
        mult = ((a1 & 0xFFFF) << 16) | (a0 & 0xFFFF)
        h = (q * mult) & 0xFFFFFFFF
        s = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
        vals = ((s.to(torch.float32) - 510.0) * lut_f32[0]).to(torch.float32)
    else:
        x0 = ((q * a0) & 0xFFFF) >> 10
        x1 = ((q * a1) & 0xFFFF) >> 10
        idx = x0 + x1
        is_neg = idx >= 64
        lut_idx = torch.where(is_neg, 126 - idx, idx)
        vals = lut_f32[lut_idx]
        vals = torch.where(is_neg, -vals, vals).to(torch.float32)
    sv = torch.zeros((1024,), dtype=torch.float32, device=device)
    sv[:n_states] = vals
    if len(_STATE_VALS_CACHE) > 2048:
        _STATE_VALS_CACHE.clear()
    _STATE_VALS_CACHE[key] = sv
    return sv


def _gpu_max_prefill_fwd(
    max_ops,
    x_rot: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
) -> torch.Tensor:
    """Chunked GPU Mojo tile decode (4 MB temp) + cuBLAS GEMM for large-batch prefill/eval."""
    device = x_rot.device
    tile_rows = 256 // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (256 * bits) // 8
    chunk_blocks = max(1, _PREFILL_CHUNK_TILES // n_groups)

    sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1)
    p_buf, s_buf, o_buf = _get_decode_scratch(device)
    y = torch.empty((x_rot.shape[0], out_features), dtype=torch.float32, device=device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        n_tiles = t_hi - t_lo
        p_buf[: n_tiles * bpt].copy_(packed[t_lo * bpt : t_hi * bpt])
        s_buf[:n_tiles].copy_(tile_scales[t_lo:t_hi])
        cfg = torch.tensor([bits, trellis_depth, a0, a1, n_tiles], dtype=torch.int32, device=device)
        max_ops.loom_cptc_decode_tiles(o_buf, p_buf, s_buf, sv, cfg)
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            o_buf[:n_tiles]
            .view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        y[:, r0:r1] = x_rot @ w_chunk.T
    return y


def _gpu_max_prefill_bwd_dx(
    max_ops,
    dy2d: torch.Tensor,
    packed: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_f32: torch.Tensor,
    out_features: int,
    padded_in: int,
    bits: int,
    trellis_depth: int,
    a0: int,
    a1: int,
    subspace_dim: int,
) -> torch.Tensor:
    """Chunked GPU Mojo tile decode (4 MB temp) + cuBLAS GEMM for large-batch dX backward."""
    device = dy2d.device
    tile_rows = 256 // subspace_dim
    n_groups = padded_in // subspace_dim
    total_blocks = (out_features + tile_rows - 1) // tile_rows
    bpt = (256 * bits) // 8
    chunk_blocks = max(1, _PREFILL_CHUNK_TILES // n_groups)

    sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1)
    p_buf, s_buf, o_buf = _get_decode_scratch(device)
    dx_rot = torch.zeros((dy2d.shape[0], padded_in), dtype=torch.float32, device=device)

    for p0 in range(0, total_blocks, chunk_blocks):
        p1 = min(total_blocks, p0 + chunk_blocks)
        nb = p1 - p0
        t_lo = p0 * n_groups
        t_hi = p1 * n_groups
        n_tiles = t_hi - t_lo
        p_buf[: n_tiles * bpt].copy_(packed[t_lo * bpt : t_hi * bpt])
        s_buf[:n_tiles].copy_(tile_scales[t_lo:t_hi])
        cfg = torch.tensor([bits, trellis_depth, a0, a1, n_tiles], dtype=torch.int32, device=device)
        max_ops.loom_cptc_decode_tiles(o_buf, p_buf, s_buf, sv, cfg)
        r0 = p0 * tile_rows
        r1 = min(out_features, p1 * tile_rows)
        w_chunk = (
            o_buf[:n_tiles]
            .view(nb, n_groups, tile_rows, subspace_dim)
            .permute(0, 2, 1, 3)
            .reshape(nb * tile_rows, padded_in)[: r1 - r0]
        )
        dx_rot.addmm_(dy2d[:, r0:r1], w_chunk)
    return dx_rot


class _TrellisLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: torch.Tensor,
        tile_scales: torch.Tensor,
        lut_f32: torch.Tensor,
        lut_i8: torch.Tensor,
        signs_in: torch.Tensor,
        op_cfg: torch.Tensor,
        out_features: int,
        in_features: int,
        padded_in: int,
        bits: int,
        trellis_depth: int,
        a0: int,
        a1: int,
        i8_scale: float,
        compute_mode: str,
        subspace_dim: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = as_f32_contiguous(x.reshape(-1, in_features))
        batch_m = x2d.shape[0]

        if padded_in > in_features:
            x_in = F.pad(x2d, (0, padded_in - in_features)).contiguous()
        else:
            x_in = x2d

        if x.device.type != "cpu":
            if (
                x.device.type == "cuda"
                and batch_m < 16
                and 8 <= trellis_depth <= 16
                and 1 <= bits <= 6
                and subspace_dim in (64, 128)
                and cuda_ext.is_available()
            ):
                x_rot = cuda_ext.signed_fwht(x_in, signs_in, subspace_dim, False)
                y = cuda_ext.trellis_gemv(
                    x_rot,
                    packed,
                    tile_scales,
                    lut_f32,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                    out_dtype=torch.float32,
                )
            else:
                max_ops = get_max_gpu_ops()
                if (
                    max_ops is not None
                    and batch_m >= 16
                    and trellis_depth <= 10
                    and subspace_dim in (64, 128)
                    and (padded_in // subspace_dim) <= _PREFILL_CHUNK_TILES
                    and hasattr(max_ops, "loom_cptc_decode_tiles")
                ):
                    x_rot = _fwht_torch_subspace(x_in, signs_in, subspace_dim, inverse=False).contiguous()
                    y = _gpu_max_prefill_fwd(
                        max_ops, x_rot, packed, tile_scales, lut_f32,
                        out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
                    )
                elif (
                    max_ops is not None
                    and trellis_depth <= 10
                    and subspace_dim in (64, 128)
                    and hasattr(max_ops, "loom_trellis_gemv_m1")
                ):
                    x_rot = _fwht_torch_subspace(x_in, signs_in, subspace_dim, inverse=False).contiguous()
                    y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x.device)
                    sv = _build_state_vals_1024(lut_f32, trellis_depth, a0, a1)
                    gemv_cfg = _get_gemv_cfg(
                        bits, trellis_depth, a0, a1, out_features, padded_in, subspace_dim, x.device
                    )
                    max_ops.loom_trellis_gemv_m1(y, x_rot, packed, tile_scales, sv, gemv_cfg)
                elif (
                    max_ops is not None
                    and hasattr(max_ops, "loom_trellis_linear_fwd")
                    and subspace_dim in (64, 128)
                ):
                    x_rot = _fwht_torch_subspace(x_in, signs_in, subspace_dim, inverse=False).contiguous()
                    y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x.device)
                    max_ops.loom_trellis_linear_fwd[{"subspace_dim": subspace_dim}](
                        y, x_rot, packed, tile_scales, lut_f32, op_cfg,
                    )
                else:
                    y = _gpu_fallback_fwd(
                        x_in, packed, tile_scales, lut_f32, signs_in,
                        out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
                    )
        else:
            y = torch.empty((batch_m, out_features), dtype=torch.float32, device=x.device)
            lib = get_lib()
            if compute_mode == "int8":
                lib.loom_trellis_linear_fwd_i8(
                    x_in.data_ptr(),
                    packed.data_ptr(),
                    tile_scales.data_ptr(),
                    lut_i8.data_ptr(),
                    float(i8_scale),
                    signs_in.data_ptr(),
                    y.data_ptr(),
                    batch_m,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                )
            else:
                lib.loom_trellis_linear_fwd_f32(
                    x_in.data_ptr(),
                    packed.data_ptr(),
                    tile_scales.data_ptr(),
                    lut_f32.data_ptr(),
                    signs_in.data_ptr(),
                    y.data_ptr(),
                    batch_m,
                    out_features,
                    padded_in,
                    bits,
                    trellis_depth,
                    a0,
                    a1,
                    subspace_dim,
                )

        ctx.save_for_backward(packed, tile_scales, lut_f32, signs_in, op_cfg)
        ctx.meta = (
            orig_shape,
            orig_dtype,
            out_features,
            in_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
        )
        out_shape = (*orig_shape[:-1], out_features)
        return y.reshape(out_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        packed, tile_scales, lut_f32, signs_in, op_cfg = ctx.saved_tensors
        (
            orig_shape,
            orig_dtype,
            out_features,
            in_features,
            padded_in,
            bits,
            trellis_depth,
            a0,
            a1,
            subspace_dim,
        ) = ctx.meta

        dy2d = as_f32_contiguous(grad_output.reshape(-1, out_features))
        batch_m = dy2d.shape[0]

        if grad_output.device.type != "cpu":
            max_ops = get_max_gpu_ops()
            if (
                max_ops is not None
                and batch_m >= 16
                and trellis_depth <= 10
                and subspace_dim in (64, 128)
                and (padded_in // subspace_dim) <= _PREFILL_CHUNK_TILES
                and hasattr(max_ops, "loom_cptc_decode_tiles")
            ):
                dx_rot = _gpu_max_prefill_bwd_dx(
                    max_ops, dy2d, packed, tile_scales, lut_f32,
                    out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
                )
                dx_pad = _fwht_torch_subspace(dx_rot, signs_in, subspace_dim, inverse=True)
            elif (
                max_ops is not None
                and hasattr(max_ops, "loom_trellis_linear_bwd_dx")
                and subspace_dim in (64, 128)
            ):
                dx_rot = torch.empty((batch_m, padded_in), dtype=torch.float32, device=grad_output.device)
                max_ops.loom_trellis_linear_bwd_dx[{"subspace_dim": subspace_dim}](
                    dx_rot, dy2d, packed, tile_scales, lut_f32, op_cfg,
                )
                dx_pad = _fwht_torch_subspace(dx_rot, signs_in, subspace_dim, inverse=True)
            else:
                dx_pad = _gpu_fallback_bwd_dx(
                    dy2d, packed, tile_scales, lut_f32, signs_in,
                    out_features, padded_in, bits, trellis_depth, a0, a1, subspace_dim,
                )
        else:
            dx_pad = torch.empty((batch_m, padded_in), dtype=torch.float32, device=grad_output.device)
            lib = get_lib()
            lib.loom_trellis_linear_bwd_dx(
                dy2d.data_ptr(),
                packed.data_ptr(),
                tile_scales.data_ptr(),
                lut_f32.data_ptr(),
                signs_in.data_ptr(),
                dx_pad.data_ptr(),
                batch_m,
                out_features,
                padded_in,
                bits,
                trellis_depth,
                a0,
                a1,
                subspace_dim,
            )

        dx = dx_pad[:, :in_features].reshape(orig_shape).to(orig_dtype)
        return (dx,) + (None,) * 16


class TrellisLinear(nn.Module):
    """Frozen CPTC-TQIR quantized linear layer with zero-materialization fwd & bwd."""

    def __init__(
        self,
        qm: QuantizedMatrix,
        bias: torch.Tensor | None = None,
        compute_mode: str = "fp32",
    ):
        super().__init__()
        if compute_mode not in ("fp32", "int8"):
            raise ValueError(f"compute_mode must be 'fp32' or 'int8', got {compute_mode!r}")
        self.out_features = qm.out_features
        self.in_features = qm.in_features
        self.padded_in = qm.padded_in
        self.bits = qm.bits
        self.trellis_depth = qm.trellis_depth
        self.a0 = qm.a0
        self.a1 = qm.a1
        self.i8_scale = qm.i8_scale
        self.role = qm.role
        self.subspace_dim = qm.subspace_dim
        self.compute_mode = compute_mode

        self.register_buffer("packed", qm.packed.contiguous())
        self.register_buffer("tile_scales", qm.tile_scales.contiguous())
        self.register_buffer("lut_f32", qm.lut_f32.contiguous())
        self.register_buffer("lut_i8", qm.lut_i8.contiguous())
        self.register_buffer("lut_e2m5", qm.lut_e2m5.contiguous())
        self.register_buffer("signs_in", qm.signs_in.contiguous())
        self._is_poly_alu: bool = is_poly_alu_lut(qm.lut_f32.detach().cpu().numpy())
        self.register_buffer(
            "op_cfg",
            torch.tensor([qm.bits, qm.trellis_depth, qm.a0, qm.a1], dtype=torch.int32),
            persistent=False,
        )

        if bias is not None:
            self.bias = nn.Parameter(
                bias.detach().to(device=qm.packed.device).clone(), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def _apply(self, fn, recurse: bool = True):
        orig_scales = self.tile_scales
        orig_scale_dtype = orig_scales.dtype
        orig_lut = self.lut_f32
        super()._apply(fn, recurse=recurse)
        target_scale_dtype = torch.float16 if orig_scale_dtype == torch.float16 else torch.float32
        if self.tile_scales.dtype != target_scale_dtype:
            self.tile_scales = orig_scales.to(
                device=self.tile_scales.device, dtype=target_scale_dtype
            ).contiguous()
        if self.lut_f32.dtype != torch.float32:
            self.lut_f32 = orig_lut.to(
                device=self.lut_f32.device, dtype=torch.float32
            ).contiguous()
        return self

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 3,
        trellis_depth: int = 12,
        mode: str = "mse",
        hessian: torch.Tensor | None = None,
        beam_width: int = 0,
        seed: int = 0,
        role: str = "dense",
        compute_mode: str = "fp32",
    ) -> TrellisLinear:
        qm = quantize_matrix(
            linear.weight.data,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            hessian=hessian,
            beam_width=beam_width,
            seed=seed,
            role=role,
        )
        return cls(qm, bias=linear.bias, compute_mode=compute_mode)

    def to_quantized_matrix(self) -> QuantizedMatrix:
        return QuantizedMatrix(
            out_features=self.out_features,
            in_features=self.in_features,
            padded_in=self.padded_in,
            bits=self.bits,
            trellis_depth=self.trellis_depth,
            a0=self.a0,
            a1=self.a1,
            i8_scale=self.i8_scale,
            packed=self.packed.detach().cpu(),
            tile_scales=self.tile_scales.detach().float().cpu(),
            lut_f32=self.lut_f32.detach().cpu(),
            lut_i8=self.lut_i8.detach().cpu(),
            lut_e2m5=self.lut_e2m5.detach().cpu(),
            signs_in=self.signs_in.detach().cpu(),
            role=self.role,
            subspace_dim=self.subspace_dim,
        )

    def dequantize(self) -> torch.Tensor:
        return dequantize_matrix(self.to_quantized_matrix())

    def weight_bytes(self) -> int:
        return (
            self.packed.numel()
            + self.tile_scales.numel() * self.tile_scales.element_size()
            + self.lut_i8.numel()
            + self.signs_in.numel()
        )

    def forward_from_rotated(
        self,
        x_rot: torch.Tensor,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Run quantized projection directly on pre-rotated FP32 activations (skips FWHT)."""
        import os

        orig_shape = x_rot.shape
        x_rot2d = x_rot if x_rot.ndim == 2 else x_rot.reshape(-1, self.padded_in)
        target_dtype = x_rot.dtype if out_dtype is None else out_dtype
        batch_m = int(x_rot2d.shape[0])
        if (
            x_rot2d.device.type == "cuda"
            and (not torch.is_grad_enabled() or not x_rot.requires_grad)
            and batch_m <= 16
            and self.subspace_dim in (64, 128)
            and 8 <= self.trellis_depth <= 16
            and 1 <= self.bits <= 6
            and cuda_ext.is_available()
        ):
            use_v1 = os.environ.get("LOOM_USE_GEMV_V1", "").strip() == "1"
            use_v2 = os.environ.get("LOOM_USE_GEMV_V2", "").strip() == "1"
            if use_v1:
                y = cuda_ext.trellis_gemv(
                    x_rot2d, self.packed, self.tile_scales, self.lut_f32,
                    self.out_features, self.padded_in, self.bits, self.trellis_depth,
                    self.a0, self.a1, self.subspace_dim, out_dtype=target_dtype,
                )
            elif use_v2:
                gemv_fn = cuda_ext.trellis_gemv_v2 if batch_m == 1 else cuda_ext.trellis_gemv_tc
                y = gemv_fn(
                    x_rot2d, self.packed, self.tile_scales, self.lut_f32,
                    self.out_features, self.padded_in, self.bits, self.trellis_depth,
                    self.a0, self.a1, self.subspace_dim, out_dtype=target_dtype,
                )
            elif batch_m == 1:
                dp4a_env = os.environ.get("LOOM_GEMV_DP4A", "1").strip().lower()
                use_dp4a = (
                    target_dtype in (torch.bfloat16, torch.float16)
                    and self.trellis_depth <= 10
                    and (
                        (dp4a_env in ("1", "all") and 2 <= self.bits <= 4)
                        or (dp4a_env == "23" and self.bits in (2, 3))
                        or (dp4a_env == "2" and self.bits == 2)
                    )
                )
                if use_dp4a:
                    y = cuda_ext.trellis_gemv_v3_i8(
                        x_rot2d, self.packed, self.tile_scales, self.lut_f32,
                        self.out_features, self.padded_in, self.bits, self.trellis_depth,
                        self.a0, self.a1, self.subspace_dim, out_dtype=target_dtype,
                    )
                else:
                    y = cuda_ext.trellis_gemv_v3(
                        x_rot2d, self.packed, self.tile_scales, self.lut_f32,
                        self.out_features, self.padded_in, self.bits, self.trellis_depth,
                        self.a0, self.a1, self.subspace_dim, out_dtype=target_dtype,
                        poly_alu=self._is_poly_alu,
                    )
            else:
                y = cuda_ext.trellis_gemv_tc_v3(
                    x_rot2d, self.packed, self.tile_scales, self.lut_f32,
                    self.out_features, self.padded_in, self.bits, self.trellis_depth,
                    self.a0, self.a1, self.subspace_dim, out_dtype=target_dtype,
                )
            out = y.reshape(*orig_shape[:-1], self.out_features)
            if self.bias is not None:
                out = out + self.bias.to(out.dtype)
            return out

        x_unrot = _fwht_torch_subspace(x_rot2d, self.signs_in, self.subspace_dim, inverse=True)
        return self.forward(
            x_unrot[:, : self.in_features].reshape(*orig_shape[:-1], self.in_features).to(target_dtype)
        )

    def uses_dp4a_i8(self, out_dtype: torch.dtype) -> bool:
        """Return True if M=1 decode on this projection routes to DP4A INT8 GEMV."""
        import os

        if (
            out_dtype not in (torch.bfloat16, torch.float16)
            or self.trellis_depth > 10
            or self.subspace_dim not in (64, 128)
            or os.environ.get("LOOM_USE_GEMV_V1", "").strip() == "1"
            or os.environ.get("LOOM_USE_GEMV_V2", "").strip() == "1"
        ):
            return False
        dp4a_env = os.environ.get("LOOM_GEMV_DP4A", "1").strip().lower()
        return (
            (dp4a_env in ("1", "all") and 2 <= self.bits <= 4)
            or (dp4a_env == "23" and self.bits in (2, 3))
            or (dp4a_env == "2" and self.bits == 2)
        )

    def forward_from_rotated_i8(
        self,
        x_i8: torch.Tensor,
        x_scales: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run M=1 DP4A INT8 GEMV directly from pre-quantized rotated activations."""
        y = cuda_ext.trellis_gemv_v3_i8_preq(
            x_i8, x_scales, self.packed, self.tile_scales, self.lut_f32,
            self.out_features, self.padded_in, self.bits, self.trellis_depth,
            self.a0, self.a1, self.subspace_dim, out_dtype=out_dtype,
        )
        out = y.reshape(*x_i8.shape[:-1], self.out_features)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.device.type == "cuda"
            and (not torch.is_grad_enabled() or not x.requires_grad)
            and self.subspace_dim in (64, 128)
            and 8 <= self.trellis_depth <= 16
            and 1 <= self.bits <= 6
            and cuda_ext.is_available()
        ):
            orig_shape = x.shape
            x2d = x.reshape(-1, self.in_features)
            if x2d.shape[0] <= 16:
                if self.padded_in > self.in_features:
                    x_in = F.pad(x2d, (0, self.padded_in - self.in_features)).contiguous()
                else:
                    x_in = x2d.contiguous()
                x_rot = cuda_ext.signed_fwht(x_in, self.signs_in, self.subspace_dim, False)
                return self.forward_from_rotated(
                    x_rot.reshape(*orig_shape[:-1], self.padded_in),
                    out_dtype=x.dtype,
                )

        out = _TrellisLinearFn.apply(
            x,
            self.packed,
            self.tile_scales,
            self.lut_f32,
            self.lut_i8,
            self.signs_in,
            self.op_cfg,
            self.out_features,
            self.in_features,
            self.padded_in,
            self.bits,
            self.trellis_depth,
            self.a0,
            self.a1,
            self.i8_scale,
            self.compute_mode,
            self.subspace_dim,
        )
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out


class TrellisQLoRALinear(nn.Module):
    """Frozen 2-4 bit CPTC-TQIR base linear + trainable low-rank LoRA adapter."""

    def __init__(
        self,
        base: TrellisLinear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        adapter_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if hasattr(base, "packed"):
            dev = base.packed.device
        else:
            first_buf = next(iter(base.buffers()), None)
            if first_buf is not None:
                dev = first_buf.device
            else:
                first_param = next(iter(base.parameters()), None)
                dev = first_param.device if first_param is not None else torch.device("cpu")
        self.lora_A = nn.Parameter(
            torch.empty((r, base.in_features), dtype=adapter_dtype, device=dev)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, r), dtype=adapter_dtype, device=dev)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_ad = self.dropout(x).to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_ad, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)

    def total_bytes(self) -> int:
        base_b = self.base.weight_bytes()
        lora_b = (self.lora_A.numel() + self.lora_B.numel()) * self.lora_A.element_size()
        return base_b + lora_b


def maybe_pack_fp16_tile_scales(module: nn.Module) -> int:
    """Convert eligible CUDA TrellisLinear tile_scales from FP32 to FP16 in-place.

    Halves tile_scales memory traffic for DP4A INT8 decode without precision loss
    whenever every non-zero scale lies comfortably in the FP16 normal range.
    """
    import os

    if os.environ.get("LOOM_FP16_SCALES", "1").strip().lower() in ("0", "false", "no"):
        return 0
    converted = 0
    for m in module.modules():
        if not isinstance(m, TrellisLinear):
            continue
        sc = m.tile_scales
        if not sc.is_cuda or sc.dtype != torch.float32 or sc.numel() == 0:
            continue
        abs_sc = sc.abs()
        amax = float(abs_sc.max().item())
        if amax >= 32768.0 or not math.isfinite(amax):
            continue
        nz = abs_sc[abs_sc > 0]
        if nz.numel() > 0 and float(nz.min().item()) < 1e-4:
            continue
        m.tile_scales = sc.to(torch.float16).contiguous()
        converted += 1
    return converted

