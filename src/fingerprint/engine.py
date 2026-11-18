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


@torch.no_grad()
def time_inference(model: torch.nn.Module, dataset: FingerprintImages, device: torch.device,
                   warmup: int = 10, runs: int = 100) -> dict:
    """REQ-EMB-02: tempo médio de inferência por amostra (batch 1, com aquecimento).

    Mede só a CNN (tensor 3×224×224 já pré-processado → embedding), sincronizando a GPU a cada
    chamada. As amostras são percorridas em ordem, repetindo se houver menos que `runs`.
    """
    import time

    model.eval()
    xs = [dataset[i % len(dataset)][0].unsqueeze(0) for i in range(warmup + runs)]
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    times = []
    for k, x in enumerate(xs):
        x = x.to(device)
        sync()
        t0 = time.perf_counter()
        model(x)
        sync()
        if k >= warmup:
            times.append((time.perf_counter() - t0) * 1000.0)
    t = np.asarray(times)
    return {"device": str(device), "batch_size": 1, "warmup": warmup, "runs": runs,
            "mean_ms": round(float(t.mean()), 3), "std_ms": round(float(t.std()), 3),
            "median_ms": round(float(np.median(t)), 3)}


def load_run(checkpoint: str | Path, cfg: dict, device: torch.device):
    """Carrega um checkpoint de train.py → (modelo em eval, meta, model_card, config da variante).

    O model card (results/train/<run>/model_card.json) traz nº de parâmetros, tamanho e origem dos pesos.
    """
    import json

    from .model import load_checkpoint
    from .utils import resolve_path, variant_config

    model, meta = load_checkpoint(checkpoint, cfg, map_location="cpu")
    run = meta.get("run") or Path(checkpoint).parent.name
    card_path = resolve_path(cfg["paths"]["results_root"]) / "train" / run / "model_card.json"
    if not card_path.exists():
        raise FileNotFoundError(f"{card_path} ausente (gerado por train.py ao fim do treino)")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    vcfg = variant_config(cfg, meta.get("variant", card.get("variant", "full")))
    return model.to(device).eval(), meta, card, vcfg


def embed_split(model: torch.nn.Module, dataset: str, split: str, variant: str, cfg: dict,
                device: torch.device, num_workers: int = 0):
    """REQ-EMB-01: embeddings de todas as amostras de ``protocols/<db>/<split>.csv``, exceto FTA.

    Retorna (embeddings {amostra: vetor}, amostras do split, conjunto de amostras FTA do split).
    """
    from .data import processed_dir, read_split
    from .evaluation import fta_samples

    samples = read_split(dataset, split, cfg)
    fta = fta_samples(dataset, variant, cfg) & set(samples["sample"])
    ok = samples[~samples["sample"].isin(fta)]
    ds = FingerprintImages(ok, processed_dir(dataset, cfg, variant), cfg["preprocessing"])
    emb = embed(model, ds, device, batch_size=int(cfg["training"]["eval_batch_size"]), num_workers=num_workers)
    return emb, samples, fta, ds


def save_embeddings(path: str | Path, embeddings: dict[str, np.ndarray], samples: pd.DataFrame,
                    fta: set[str], dim: int) -> Path:
    """``embeddings.npz``: sample_ids, embeddings float32 N×D (NaN nas amostras FTA), fta_mask."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = samples["sample"].tolist()
    mat = np.full((len(ids), dim), np.nan, np.float32)
    for k, sid in enumerate(ids):
        if sid in embeddings:
            mat[k] = embeddings[sid]
    np.savez_compressed(path, sample_ids=np.array(ids), embeddings=mat,
                        fta_mask=np.array([sid in fta for sid in ids]))
    return path


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {str(s): e for s, e, f in zip(z["sample_ids"], z["embeddings"], z["fta_mask"]) if not f}


# Scoring: implementação única em matching.py (spec 04); reexportado aqui por compatibilidade.
from .matching import score_pairs, split_scores  # noqa: E402,F401
