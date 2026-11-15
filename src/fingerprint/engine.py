"""Dataset PyTorch, extração de embeddings e scoring de pares (specs 03 e 04).

Compartilhado por train.py (validação a cada época) e extract_embeddings.py / evaluate.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .augment import augment
from .preprocessing import load_gray, to_model_input


class FingerprintImages(Dataset):
    """Lê os PNGs 224×224 do cache (cache/processed/<variante>/<db>/<amostra>.png).

    labels: dict finger_id → índice de classe (treino) ou None (inferência: retorna -1).
    augment_cfg: config de augmentação (treino) ou None.
    """

    def __init__(self, samples: pd.DataFrame, processed_dir: Path, pcfg: dict,
                 labels: dict[int, int] | None = None, augment_cfg: dict | None = None,
                 perturb=None):
        self.samples = samples.reset_index(drop=True)
        self.dir = Path(processed_dir)
        self.pcfg = pcfg
        self.labels = labels
        self.augment_cfg = augment_cfg
        self.perturb = perturb  # callable(uint8)->uint8 opcional (robustez, spec 07)
        self._rng: np.random.Generator | None = None
        missing = [s for s in self.samples["sample"] if not self.path(s).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} imagens pré-processadas ausentes em {self.dir} (ex.: {missing[:3]}). "
                "Rode `python preprocess.py` antes."
            )

    def path(self, sample: str) -> Path:
        return self.dir / (Path(sample).stem + ".png")

    def __len__(self) -> int:
        return len(self.samples)

    def _generator(self) -> np.random.Generator:
        # torch.initial_seed() difere por worker do DataLoader e deriva da seed global → reprodutível
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % 2**32)
        return self._rng

    def __getitem__(self, idx: int):
        row = self.samples.iloc[idx]
        img = load_gray(self.path(row["sample"]))
        if self.augment_cfg is not None:
            img = augment(img, self.augment_cfg, self._generator())
        if self.perturb is not None:
            img = self.perturb(img)
        x = torch.from_numpy(to_model_input(img, self.pcfg))
        y = self.labels[int(row["finger_id"])] if self.labels is not None else -1
        return x, y


@torch.no_grad()
def embed(model: torch.nn.Module, dataset: FingerprintImages, device: torch.device,
          batch_size: int = 64, num_workers: int = 0) -> dict[str, np.ndarray]:
    """Embeddings L2-normalizados de todas as amostras → {nome_amostra: vetor float32}."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    out = []
    for x, _ in loader:
        out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
    emb = np.concatenate(out) if out else np.zeros((0, getattr(model, "embedding_dim", 0)), np.float32)
    return dict(zip(dataset.samples["sample"].tolist(), emb))


def score_pairs(pairs: pd.DataFrame, embeddings: dict[str, np.ndarray]) -> pd.DataFrame:
    """Similaridade de cosseno para cada par (§8). Embeddings já são L2-normalizados → produto interno.

    Retorna as colunas exigidas pelo enunciado: amostra_1, amostra_2, tipo, score.
    Pares com amostra sem embedding (FTA) são descartados aqui e devem ser contados à parte.
    """
    ok = pairs["amostra_1"].isin(embeddings.keys()) & pairs["amostra_2"].isin(embeddings.keys())
    p = pairs[ok]
    a = np.stack([embeddings[s] for s in p["amostra_1"]]) if len(p) else np.zeros((0, 1))
    b = np.stack([embeddings[s] for s in p["amostra_2"]]) if len(p) else np.zeros((0, 1))
    out = p[["amostra_1", "amostra_2", "tipo"]].copy()
    out["score"] = np.einsum("ij,ij->i", a, b).astype(np.float64) if len(p) else []
    return out.reset_index(drop=True)


def split_scores(scores: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (scores.loc[scores["tipo"] == "genuine", "score"].to_numpy(),
            scores.loc[scores["tipo"] == "impostor", "score"].to_numpy())
