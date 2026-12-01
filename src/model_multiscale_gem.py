"""Ablatie: MultiScaleCNN cu GeM (p=3 fix) in loc de GAP.

Encoder, rezolutie si clasificator identice cu modelul de referinta.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .model_multiscale import MultiScaleCNN


class GeMPool2d(nn.Module):
    """Generalized mean pooling pe activari nenegative, numeric stabil pentru AMP."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        if p <= 0 or eps <= 0:
            raise ValueError("p si eps trebuie sa fie strict pozitive")
        self.p = float(p)
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Astept feature map BCHW, am primit {tuple(x.shape)}")
        # Encoderul termina cu ReLU. Float32 reduce erorile numerice sub BF16/FP16.
        pooled = x.float().clamp_min(self.eps).pow(self.p).mean(dim=(-2, -1), keepdim=True)
        return pooled.pow(1.0 / self.p).to(dtype=x.dtype)


class MultiScaleCNNGeM(MultiScaleCNN):
    """Aceeasi arhitectura si acelasi numar de parametri, doar GAP -> GeM."""

    def __init__(self, num_classes: int = 5, dropout: float = 0.3) -> None:
        super().__init__(num_classes=num_classes, dropout=dropout)
        self.pool = GeMPool2d(p=3.0)


if __name__ == "__main__":
    model = MultiScaleCNNGeM().eval()
    with torch.inference_mode():
        out = model(torch.zeros(1, 3, 384, 384))
    print("Output:", tuple(out.shape))
    print("Params:", sum(p.numel() for p in model.parameters()))
