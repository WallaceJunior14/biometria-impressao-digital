"""EfficientNet-B0 → embedding 256-d L2-normalizado (spec 03: REQ-MOD-01, REQ-MOD-03, REQ-TRN-03).

    imagem 3×224×224 → EfficientNet-B0 (timm, ImageNet-1k, GAP 1280-d)
                     → Dropout → Linear(1280→256) → BatchNorm1d → L2  = EMBEDDING

Não há cabeça de classificação aqui: a ArcFace (losses.py) só existe no treino (CONST-01).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FingerprintEmbedder(nn.Module):
    def __init__(self, backbone: str = "efficientnet_b0", pretrained: bool = True,
                 embedding_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        import timm

        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)  # saída = GAP
        n_feat = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_feat, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        self.embedding_dim = embedding_dim
        self._frozen: list[nn.Module] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), dim=1)

    # ------------------------------------------------------------------ congelamento (REQ-TRN-03)
    def stem_and_blocks(self, n_blocks: int) -> list[nn.Module]:
        """Stem + primeiros `n_blocks` estágios da EfficientNet (timm: conv_stem, bn1, blocks[i])."""
        b = self.backbone
        mods = [m for m in (getattr(b, "conv_stem", None), getattr(b, "bn1", None)) if m is not None]
        return mods + list(b.blocks[:n_blocks])

    def freeze(self, n_blocks: int) -> None:
        self.unfreeze()
        self._frozen = self.stem_and_blocks(n_blocks)
        for m in self._frozen:
            for p in m.parameters():
                p.requires_grad_(False)
        self.train(self.training)

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)
        self._frozen = []

    def train(self, mode: bool = True):
        """Módulos congelados ficam em eval(): BatchNorm não atualiza estatísticas."""
        super().train(mode)
        for m in self._frozen:
            m.eval()
        return self

    def frozen_description(self) -> str:
        if not self._frozen:
            return "nenhuma"
        return f"conv_stem + bn1 + blocks[0:{len(self._frozen) - 2}]"


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def build_model(cfg: dict, pretrained: bool | None = None) -> FingerprintEmbedder:
    m = cfg["model"]
    return FingerprintEmbedder(
        backbone=m["backbone"],
        pretrained=m["pretrained"] if pretrained is None else pretrained,
        embedding_dim=int(m["embedding_dim"]),
        dropout=float(m["dropout"]),
    )


def save_checkpoint(path: str | Path, model: FingerprintEmbedder, meta: dict) -> float:
    """Salva só o embedder (sem ArcFace) + metadados. Retorna o tamanho em MB (REQ-MOD-02/03)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
    return path.stat().st_size / 1024**2


def load_checkpoint(path: str | Path, cfg: dict, map_location="cpu") -> tuple[FingerprintEmbedder, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("meta", {})
