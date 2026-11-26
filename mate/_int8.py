"""Per-output-channel symmetric INT8 linear layer."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
