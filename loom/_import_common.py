"""Shared Safetensors shard I/O and tensor quantization helpers for format importers."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from ._policy import RoleQuantPolicy, classify_module_role
from .quantize import TILE_LEN, QuantizedMatrix, choose_subspace_dim, quantize_matrix

GGUF_MAGIC = b"GGUF"

_MTP_TENSOR_KEYWORDS: tuple[str, ...] = (
    "mtp",
    "drafter",
    "dspark",
    "nextn",
)

_MULTIMODAL_TENSOR_KEYWORDS: tuple[str, ...] = (
    "vision",
    "visual",
    "mmproj",
    "mm_projector",
    "multi_modal",
    "audio",
    "v_proj_mm",
)


def _is_mtp_tensor(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in _MTP_TENSOR_KEYWORDS)


def _is_preserved_head(name: str, role: str) -> bool:
    if role == "head":
        return True
    low = name.lower()
    if any(k in low for k in _MULTIMODAL_TENSOR_KEYWORDS):
        return True
    if any(k in low for k in _MTP_TENSOR_KEYWORDS):
        return True
    return (
        "token_embd" in low
        or "position_embd" in low
        or low in ("output.weight", "output")
        or "_conv" in low
        or "_clip" in low
        or "_bias" in low
        or "gate_inp" in low
        or "router" in low
        or "sink_proj" in low
    )


def _quantize_3d_expert_stack(
    tensor: torch.Tensor,
    bits: int,
    trellis_depth: int,
    mode: str,
    beam_width: int,
    seed: int,
    chunk_experts: int = 32,
) -> QuantizedMatrix:
    """Quantize a 3D [n_exp, out_f, in_f] MoE expert stack in bounded-memory chunks."""
    n_exp, out_f, in_f = tensor.shape
    b = choose_subspace_dim(in_f)
    tile_rows = TILE_LEN // b
    if out_f % tile_rows != 0 or n_exp <= chunk_experts:
        return quantize_matrix(
            tensor.reshape(n_exp * out_f, in_f),
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            beam_width=beam_width,
            seed=seed,
            role="routed_expert",
        )

    packed_parts: list[torch.Tensor] = []
    scale_parts: list[torch.Tensor] = []
    first_qm: QuantizedMatrix | None = None
    for e0 in range(0, n_exp, chunk_experts):
        e1 = min(n_exp, e0 + chunk_experts)
        sub = tensor[e0:e1].reshape((e1 - e0) * out_f, in_f)
        qm_c = quantize_matrix(
            sub,
            bits=bits,
            trellis_depth=trellis_depth,
            mode=mode,
            beam_width=beam_width,
            seed=seed,
            role="routed_expert",
        )
        if first_qm is None:
            first_qm = qm_c
        packed_parts.append(qm_c.packed)
        scale_parts.append(qm_c.tile_scales)

    assert first_qm is not None
    return QuantizedMatrix(
        out_features=n_exp * out_f,
        in_features=in_f,
        padded_in=first_qm.padded_in,
        bits=first_qm.bits,
        trellis_depth=first_qm.trellis_depth,
        a0=first_qm.a0,
        a1=first_qm.a1,
        i8_scale=first_qm.i8_scale,
        packed=torch.cat(packed_parts, dim=0),
        tile_scales=torch.cat(scale_parts, dim=0),
        lut_f32=first_qm.lut_f32,
        lut_i8=first_qm.lut_i8,
        lut_e2m5=first_qm.lut_e2m5,
        signs_in=first_qm.signs_in,
        role="routed_expert",
        subspace_dim=first_qm.subspace_dim,
    )


class _SafetensorsShardReader:
    """Lazy reader across single or sharded Hugging Face Safetensors files."""

    def __init__(self, path: str | Path):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"checkpoint path not found: {p}")

        self.root_dir = p.parent if p.is_file() else p
        self.key_to_shard: dict[str, Path] = {}
        self._handles: dict[Path, object] = {}

        if p.is_file() and p.suffix == ".safetensors":
            self._index_shard(p)
        else:
            index_file: Path | None = None
            if p.is_file() and p.name.endswith(".index.json"):
                index_file = p
            elif p.is_dir():
                cand = p / "model.safetensors.index.json"
                if cand.is_file():
                    index_file = cand
                else:
                    idx_files = sorted(p.glob("*.safetensors.index.json"))
                    if idx_files:
                        index_file = idx_files[0]

            if index_file is not None:
                data = json.loads(index_file.read_text(encoding="utf-8"))
                wmap = data.get("weight_map", {})
                for key, shard_name in wmap.items():
                    self.key_to_shard[key] = index_file.parent / shard_name
            else:
                single = p / "model.safetensors"
                if single.is_file():
                    self._index_shard(single)
                else:
                    shards = sorted(p.glob("*.safetensors"))
                    if not shards:
                        raise FileNotFoundError(f"no .safetensors files found in {p}")
                    for shard in shards:
                        self._index_shard(shard)

    def _index_shard(self, shard_path: Path) -> None:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                self.key_to_shard[k] = shard_path

    def keys(self) -> list[str]:
        return list(self.key_to_shard.keys())

    def has(self, key: str) -> bool:
        return key in self.key_to_shard

    def get_tensor(self, key: str) -> torch.Tensor:
        shard = self.key_to_shard[key]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(str(shard), framework="pt", device="cpu")
            self._handles[shard] = handle
        return handle.get_tensor(key)

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> _SafetensorsShardReader:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _load_config_json(root_dir: Path) -> dict[str, object]:
    cfg_path = root_dir / "config.json"
    if cfg_path.is_file():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _store_or_quantize_tensor(
    name: str,
    tensor: torch.Tensor,
    pol: RoleQuantPolicy,
    mode: str,
    seed: int,
    qms: dict[str, QuantizedMatrix],
    extra: dict[str, torch.Tensor],
    moe_3d_shapes: dict[str, list[int]],
    by_role: dict[str, int],
) -> tuple[int, int, int]:
    """Quantize a 2D/3D weight or preserve heads/embeddings (BF16) and 1D norms (original dtype)."""
    if tensor.ndim == 3 and min(tensor.shape[1], tensor.shape[2]) >= 64:
        layer_name = name[:-7] if name.endswith(".weight") else name
        orig_b = tensor.numel() * 2
        by_role["routed_expert"] = by_role.get("routed_expert", 0) + 1
        qm = _quantize_3d_expert_stack(
            tensor.to(torch.float32),
            bits=pol.routed_expert_bits,
            trellis_depth=pol.trellis_depth,
            mode=mode,
            beam_width=pol.beam_width,
            seed=seed,
        )
        qms[layer_name] = qm
        moe_3d_shapes[layer_name] = list(tensor.shape)
        return 1, orig_b, qm.compressed_bytes

    if tensor.ndim != 2 or min(tensor.shape) < 64:
        extra[name] = tensor
        return 0, 0, 0

    role = classify_module_role(name)
    if _is_preserved_head(name, role):
        extra[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        return 0, 0, 0

    layer_name = name[:-7] if name.endswith(".weight") else name
    orig_b = tensor.numel() * 2
    by_role[role] = by_role.get(role, 0) + 1

    if role == "shared_expert" and pol.shared_expert_bits >= 8:
        w_f32 = tensor.to(torch.float32)
        amax = w_f32.abs().amax(dim=1).clamp(min=1e-8)
        scales = amax / 127.0
        qw = torch.clamp(torch.round(w_f32 / scales.unsqueeze(1)), -127, 127).to(torch.int8)
        extra[f"{layer_name}.int8_qweight"] = qw
        extra[f"{layer_name}.int8_scales"] = scales
        return 1, orig_b, qw.numel() + scales.numel() * 4

    if role == "routed_expert":
        bits = pol.routed_expert_bits
    elif role == "shared_expert":
        bits = pol.shared_expert_bits
    else:
        bits = pol.dense_bits

    qm = quantize_matrix(
        tensor.to(torch.float32),
        bits=bits,
        trellis_depth=pol.trellis_depth,
        mode=mode,
        beam_width=pol.beam_width,
        seed=seed,
        role=role,
    )
    qms[layer_name] = qm
    return 1, orig_b, qm.compressed_bytes
