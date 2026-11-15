"""ArcFace (Deng et al., CVPR 2019): margem angular aditiva (spec 03: REQ-MOD-02).

logit_y = s · cos(θ_y + m)   para a classe correta;   s · cos(θ_j)   para as demais.

Usada SÓ no treino: força embeddings da mesma identidade a ficarem angularmente próximos,
o que combina diretamente com o matching por cosseno (§8). Não faz parte do checkpoint de inferência.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    def __init__(self, embedding_dim: int, n_classes: int, scale: float = 30.0, margin: float = 0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = float(scale), float(margin)
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        # para θ + m > π, cos(θ+m) deixa de ser monótono: usa a penalidade linear (implementação original)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def logits(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cos = F.linear(F.normalize(emb, dim=1), F.normalize(self.weight, dim=1)).float().clamp(-1 + 1e-7, 1 - 1e-7)
        sin = torch.sqrt(1.0 - cos * cos)
        cos_m = cos * self.cos_m - sin * self.sin_m  # cos(θ + m)
        cos_m = torch.where(cos > self.th, cos_m, cos - self.mm)
        one_hot = F.one_hot(labels, cos.size(1)).to(cos.dtype)
        return self.s * (one_hot * cos_m + (1.0 - one_hot) * cos)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retorna (loss, acurácia de treino sobre os logits sem margem)."""
        logits = self.logits(emb, labels)
        loss = F.cross_entropy(logits, labels)
        with torch.no_grad():
            plain = F.linear(F.normalize(emb, dim=1), F.normalize(self.weight, dim=1))
            acc = (plain.argmax(1) == labels).float().mean()
        return loss, acc
