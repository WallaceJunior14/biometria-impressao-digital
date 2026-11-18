"""Matching por similaridade de cosseno e arquivo de scores (spec 04: REQ-MAT-01, REQ-MAT-02).

    emb A ┐
          ├→ cosseno → score ∈ [-1, 1] → (score >= τ ?) → genuíno / impostor
    emb B ┘

Convenção (constituição): score maior = mais semelhante; ``score >= threshold`` → match.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCORE_COLUMNS = ["amostra_1", "amostra_2", "tipo", "score"]  # §11 do enunciado (ordem exata)
SCORE_DECIMALS = 4


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
    """REQ-MAT-01: similaridade de cosseno entre vetores (ou linhas de duas matrizes N×D).

    Os embeddings do modelo já saem L2-normalizados; a renormalização aqui é só uma proteção
    barata, e garante score ∈ [-1, 1] para qualquer entrada.
    """
    a, b = l2_normalize(a), l2_normalize(b)
    s = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
    return float(s) if np.ndim(s) == 0 else s


def score_pairs(pairs: pd.DataFrame, embeddings: dict[str, np.ndarray],
                probe_embeddings: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Score de cosseno para cada par do protocolo → colunas ``amostra_1, amostra_2, tipo, score``.

    Quando ``probe_embeddings`` é fornecido (Experimento D — REQ-ROB-03), ``amostra_1`` (galeria limpa)
    é lida de ``embeddings`` e ``amostra_2`` (probe degradado) de ``probe_embeddings``.
    Pares em que alguma amostra não tem embedding (FTA) são descartados aqui; quem chama conta
    esses pares à parte (REQ-MET-05).
    """
    probes = embeddings if probe_embeddings is None else probe_embeddings
    ok = pairs["amostra_1"].isin(embeddings.keys()) & pairs["amostra_2"].isin(probes.keys())
    p = pairs.loc[ok, ["amostra_1", "amostra_2", "tipo"]].reset_index(drop=True)
    if len(p) == 0:
        return p.assign(score=np.zeros(0, np.float64))
    a = np.stack([embeddings[s] for s in p["amostra_1"]])
    b = np.stack([probes[s] for s in p["amostra_2"]])
    return p.assign(score=cosine(a, b).astype(np.float64))


def split_scores(scores: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(scores genuínos, scores impostores)."""
    return (scores.loc[scores["tipo"] == "genuine", "score"].to_numpy(np.float64),
            scores.loc[scores["tipo"] == "impostor", "score"].to_numpy(np.float64))


def write_scores(scores: pd.DataFrame, path: str | Path) -> Path:
    """REQ-MAT-02: grava ``scores.csv`` com as colunas exatas e 4 casas decimais."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = scores[SCORE_COLUMNS].copy()
    out["score"] = out["score"].round(SCORE_DECIMALS)
    out.to_csv(path, index=False, float_format=f"%.{SCORE_DECIMALS}f", lineterminator="\n")
    return path


def read_scores(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if list(df.columns) != SCORE_COLUMNS:
        raise ValueError(f"{path}: colunas {list(df.columns)} ≠ {SCORE_COLUMNS}")
    return df


def fta_pairs(pairs: pd.DataFrame, fta_samples: set[str]) -> dict:
    """REQ-MET-05: quantos pares do protocolo ficam de fora por envolver amostra com FTA."""
    hit = pairs["amostra_1"].isin(fta_samples) | pairs["amostra_2"].isin(fta_samples)
    return {
        "n_pairs_protocol": int(len(pairs)),
        "n_pairs_fta": int(hit.sum()),
        "n_genuine_fta": int((hit & (pairs["tipo"] == "genuine")).sum()),
        "n_impostor_fta": int((hit & (pairs["tipo"] == "impostor")).sum()),
    }
