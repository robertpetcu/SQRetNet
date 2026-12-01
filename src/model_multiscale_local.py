"""MultiScaleCNN cu evidenta locala 0/1 si context global, fara pretraining.

Feature maps: encoder[:7] -> (B,128,48,48), encoder[7:] -> (B,256,24,24)
pentru imagini 384x384. Harta de evidenta NU este o segmentare clinica.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model_multiscale import MultiScaleCNN


class MultiScaleCNNLocalEvidence(MultiScaleCNN):
    """Clasificator 5 clase cu attention pooling local si GAP global.

    - forward(x) -> logits (B,5), compatibil cu evaluarea existenta.
    - forward(x, return_aux=True) -> logits (B,5), evidence_logit (B,).
    - explain_local(x) -> logits, evidence, raw_map, attention, fov_mask.

    Pentru masca de atentie este obligatorie normalizarea exacta a inputului.
    """

    def __init__(
        self,
        num_classes: int = 5,
        dropout: float = 0.3,
        *,
        normalization: Mapping[str, Any],
        attention_temperature: float = 1.0,
    ) -> None:
        super().__init__(num_classes=num_classes, dropout=dropout)
        if num_classes != 5:
            raise ValueError("Head-ul auxiliar presupune clasele 0 si 1 intr-un task cu 5 clase")
        if attention_temperature <= 0:
            raise ValueError("attention_temperature trebuie sa fie > 0")

        mean = normalization["mean"]
        std = normalization["std"]
        if not isinstance(mean, Sequence) or not isinstance(std, Sequence):
            raise ValueError("Normalizarea trebuie sa contina mean/std RGB")
        if len(mean) != 3 or len(std) != 3 or any(float(s) <= 0 for s in std):
            raise ValueError("Mean/std RGB invalide")

        self.register_buffer("input_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.fov_threshold = float(normalization.get("transform_params", {}).get("threshold", 8)) / 255.0
        self.attention_temperature = float(attention_temperature)

        self.local_features = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.local_evidence = nn.Conv2d(64, 1, kernel_size=1)
        self.classifier = nn.Sequential(
            nn.Linear(256 + 64 + 1, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    @torch.no_grad()
    def _valid_fov(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        """Estimeaza validitatea FOV din RGB-ul denormalizat (nu din label).

        Area downsampling reduce selectarea celulelor din padding; fallback
        pentru imagini complet negre evita softmax(-inf, ..., -inf) = NaN.
        """
        rgb = x.detach().float() * self.input_std + self.input_mean
        binary = (rgb.amax(dim=1, keepdim=True) > self.fov_threshold).float()
        coverage = F.interpolate(binary, size=size, mode="area")
        valid = coverage > 0.5
        has_fov = valid.flatten(1).any(dim=1).view(-1, 1, 1, 1)
        return torch.where(has_fov, valid, torch.ones_like(valid))

    def _forward_all(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Input-ul trebuie sa fie (B,3,H,W), primit {tuple(x.shape)}")

        intermediate = self.features[:7](x)  # (B,128,48,48) la input 384
        local = self.local_features(intermediate)
        scores = self.local_evidence(local).float()  # float32: softmax stabil cu AMP
        valid = self._valid_fov(x, scores.shape[-2:])

        masked_scores = (scores / self.attention_temperature).masked_fill(~valid, -1e4)
        attention = torch.softmax(masked_scores.flatten(2), dim=-1).view_as(scores)

        # Attention-ul este strict zero pe padding, cu suma 1 pe pozitiile valide.
        local_vector = (local.float() * attention).sum(dim=(-2, -1))
        evidence_logit = (scores * attention).sum(dim=(-2, -1)).squeeze(1)

        deep = self.features[7:](intermediate)  # (B,256,24,24)
        global_vector = self.pool(deep).flatten(1).float()
        fused = torch.cat((global_vector, local_vector, evidence_logit.unsqueeze(1)), dim=1)
        logits = self.classifier(fused)
        return logits, evidence_logit, scores, attention, valid

    def forward(self, x: Tensor, *, return_aux: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        logits, evidence, _, _, _ = self._forward_all(x)
        return (logits, evidence) if return_aux else logits

    @torch.no_grad()
    def explain_local(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Harta bruta S, alpha si masca FOV pentru inspectie, fara Grad-CAM."""
        return self._forward_all(x)
