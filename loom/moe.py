"""Role-based MoE mixed precision (2b routed / 3-4b dense / 8b shared) + LRU expert paging."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fused import fused_swiglu
from .linear import TrellisLinear, TrellisQLoRALinear
from .quantize import QuantizedMatrix, load_checkpoint, save_checkpoint


@dataclass(slots=True)
class RoleQuantPolicy:
    """Bitwidth policy by architectural role (RotaryQuant / CPTC-TQIR defaults)."""

    dense_bits: int = 3
    routed_expert_bits: int = 2
    shared_expert_bits: int = 8  # per-channel INT8 for high-kurtosis shared experts
    trellis_depth: int = 12
    beam_width: int = 0
    compute_mode: str = "fp32"


def classify_module_role(name: str) -> str:
    low = name.lower()
    if "lm_head" in low or "embed" in low:
        return "head"
    if "shared_expert" in low or "shared_mlp" in low:
        return "shared_expert"
    if "experts." in low or "block_sparse_moe.experts" in low or "routed" in low:
        return "routed_expert"
    return "dense"


class Int8Linear(nn.Module):
    """Per-output-channel symmetric INT8 linear layer for high-kurtosis shared experts."""

    def __init__(self, qweight: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.out_features, self.in_features = qweight.shape
        self.role = "shared_expert"
        self.register_buffer("qweight", qweight.to(torch.int8).contiguous())
        self.register_buffer("scales", scales.to(torch.float32).contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> Int8Linear:
        w = linear.weight.detach().to(torch.float32)
        amax = w.abs().amax(dim=1).clamp(min=1e-8)
        scales = amax / 127.0
        qw = torch.clamp(torch.round(w / scales.unsqueeze(1)), -127, 127).to(torch.int8)
        return cls(qw, scales, bias=linear.bias)

    def weight_bytes(self) -> int:
        return self.qweight.numel() + self.scales.numel() * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scales.to(x.dtype).unsqueeze(1)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class QuantizedExpertFFN(nn.Module):
    """SwiGLU expert MLP using either 2-bit CPTC-TQIR (routed) or 8-bit INT8 (shared)."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        return self.down_proj(fused_swiglu(g, u))

    def weight_bytes(self) -> int:
        total = 0
        for m in (self.gate_proj, self.up_proj, self.down_proj):
            if hasattr(m, "total_bytes"):
                total += m.total_bytes()
            elif hasattr(m, "weight_bytes"):
                total += m.weight_bytes()
        return total


class LRUExpertPager:
    """LRU cache paging cold routed experts to Safetensors files on disk.

    Automatically bypassed when resident_budget >= num_experts so resident models
    never pay serialization or I/O overhead.
    """

    def __init__(
        self,
        experts: list[QuantizedExpertFFN],
        resident_budget: int | None = None,
        backing_dir: str | Path | None = None,
    ):
        self.num_experts = len(experts)
        self.resident_budget = self.num_experts if resident_budget is None else max(1, resident_budget)
        self.bypassed = self.resident_budget >= self.num_experts
        self.hits = 0
        self.misses = 0
        self.evictions = 0

        self._resident: OrderedDict[int, QuantizedExpertFFN] = OrderedDict()
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._paths: dict[int, Path] = {}

        if self.bypassed:
            for idx, exp in enumerate(experts):
                self._resident[idx] = exp
            return

        if backing_dir is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="loom_experts_")
            root = Path(self._tmp_dir.name)
        else:
            root = Path(backing_dir)
            root.mkdir(parents=True, exist_ok=True)

        # Spill all experts to compact Safetensors files, keeping only resident_budget hot.
        for idx, exp in enumerate(experts):
            path = root / f"expert_{idx:04d}.safetensors"
            self._save_expert(exp, path)
            self._paths[idx] = path
            if idx < self.resident_budget:
                self._resident[idx] = exp

    @staticmethod
    def _save_expert(exp: QuantizedExpertFFN, path: Path) -> None:
        qms: dict[str, QuantizedMatrix] = {}
        extra: dict[str, torch.Tensor] = {}
        meta: dict[str, object] = {}
        for sub_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(exp, sub_name)
            if isinstance(mod, TrellisLinear):
                qms[sub_name] = mod.to_quantized_matrix()
                meta[sub_name] = {"kind": "trellis", "compute_mode": mod.compute_mode}
            else:
                raise TypeError(f"LRUExpertPager expects TrellisLinear projections, got {type(mod)}")
        save_checkpoint(path, qms, extra_tensors=extra, model_meta=meta)

    @staticmethod
    def _load_expert(path: Path) -> QuantizedExpertFFN:
        qms, _, meta = load_checkpoint(path)
        mods: dict[str, TrellisLinear] = {}
        for sub_name in ("gate_proj", "up_proj", "down_proj"):
            cm = str(meta.get(sub_name, {}).get("compute_mode", "fp32"))  # type: ignore[union-attr]
            mods[sub_name] = TrellisLinear(qms[sub_name], compute_mode=cm)
        return QuantizedExpertFFN(mods["gate_proj"], mods["up_proj"], mods["down_proj"])

    def get(self, expert_idx: int) -> QuantizedExpertFFN:
        if self.bypassed:
            self.hits += 1
            return self._resident[expert_idx]

        if expert_idx in self._resident:
            self.hits += 1
            self._resident.move_to_end(expert_idx)
            return self._resident[expert_idx]

        self.misses += 1
        while len(self._resident) >= self.resident_budget:
            self._resident.popitem(last=False)
            self.evictions += 1

        loaded = self._load_expert(self._paths[expert_idx])
        self._resident[expert_idx] = loaded
        return loaded

    def resident_bytes(self) -> int:
        return sum(e.weight_bytes() for e in self._resident.values())

    def close(self) -> None:
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None


class TrellisMoEBlock(nn.Module):
    """Sparse MoE FFN with 2-bit CPTC-TQIR routed experts, 8-bit shared expert, and LRU paging."""

    def __init__(
        self,
        hidden_dim: int,
        expert_dim: int,
        num_experts: int,
        top_k: int = 2,
        shared_dim: int | None = None,
        policy: RoleQuantPolicy | None = None,
        resident_budget: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.expert_dim = expert_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.policy = policy or RoleQuantPolicy()
        self.router = nn.Linear(hidden_dim, num_experts, bias=False)

        gen = torch.Generator().manual_seed(seed)
        routed_list: list[QuantizedExpertFFN] = []
        for idx in range(num_experts):
            g_lin = nn.Linear(hidden_dim, expert_dim, bias=False)
            u_lin = nn.Linear(hidden_dim, expert_dim, bias=False)
            d_lin = nn.Linear(expert_dim, hidden_dim, bias=False)
            with torch.no_grad():
                g_lin.weight.normal_(0.0, 0.02, generator=gen)
                u_lin.weight.normal_(0.0, 0.02, generator=gen)
                d_lin.weight.normal_(0.0, 0.02, generator=gen)
            routed_list.append(
                QuantizedExpertFFN(
                    TrellisLinear.from_linear(
                        g_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=seed + idx * 3 + 1,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                    TrellisLinear.from_linear(
                        u_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=seed + idx * 3 + 2,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                    TrellisLinear.from_linear(
                        d_lin,
                        bits=self.policy.routed_expert_bits,
                        trellis_depth=self.policy.trellis_depth,
                        beam_width=self.policy.beam_width,
                        seed=seed + idx * 3 + 3,
                        role="routed_expert",
                        compute_mode=self.policy.compute_mode,
                    ),
                )
            )

        self.pager = LRUExpertPager(routed_list, resident_budget=resident_budget)
        # Register resident experts as submodules when not paging so LoRA / state_dict work cleanly.
        self.routed_experts = nn.ModuleList(routed_list) if self.pager.bypassed else None

        self.shared_expert: QuantizedExpertFFN | None = None
        if shared_dim is not None and shared_dim > 0:
            sg = nn.Linear(hidden_dim, shared_dim, bias=False)
            su = nn.Linear(hidden_dim, shared_dim, bias=False)
            sd = nn.Linear(shared_dim, hidden_dim, bias=False)
            with torch.no_grad():
                sg.weight.normal_(0.0, 0.02, generator=gen)
                su.weight.normal_(0.0, 0.02, generator=gen)
                sd.weight.normal_(0.0, 0.02, generator=gen)
            self.shared_expert = QuantizedExpertFFN(
                Int8Linear.from_linear(sg),
                Int8Linear.from_linear(su),
                Int8Linear.from_linear(sd),
            )

    def attach_lora(self, r: int = 4, alpha: float = 8.0) -> None:
        if self.routed_experts is None:
            raise RuntimeError("LoRA attachment requires resident experts (disable disk paging)")
        for exp in self.routed_experts:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                sub = getattr(exp, attr)
                if isinstance(sub, TrellisLinear):
                    setattr(exp, attr, TrellisQLoRALinear(sub, r=r, alpha=alpha))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_dim)
        logits = self.router(x2d)
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = torch.softmax(top_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        out = torch.zeros_like(x2d)
        for k_slot in range(self.top_k):
            idxs = top_idx[:, k_slot]
            weights = probs[:, k_slot].unsqueeze(-1)
            for exp_id in idxs.unique().tolist():
                mask = idxs == exp_id
                exp = self.routed_experts[exp_id] if self.routed_experts is not None else self.pager.get(exp_id)
                out[mask] = out[mask] + exp(x2d[mask]) * weights[mask]

        if self.shared_expert is not None:
            out = out + self.shared_expert(x2d)
        return out.reshape(orig_shape)
