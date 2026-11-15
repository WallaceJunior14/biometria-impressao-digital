"""Indexação das bases FVC e leitura dos CSVs de protocolo (spec 01: REQ-DATA-01, REQ-DATA-02)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .utils import resolve_path

# Ex.: 101_3.tif  -> finger_id=101, impression=3
FILENAME_RE = re.compile(r"^(\d+)_(\d+)\.(tif|tiff|bmp|png)$", re.IGNORECASE)
IMPRESSIONS_PER_FINGER = 8
SET_A_MAX_ID = 100  # FVC: dedos 1–100 = set A, 101–110 = set B

INDEX_COLUMNS = ["dataset", "set", "finger_id", "impression", "sample", "path_rel"]


class DatasetLayoutError(RuntimeError):
    """Estrutura da pasta do dataset diferente do esperado."""


def index_dataset(name: str, cfg: dict) -> pd.DataFrame:
    """Varre recursivamente a pasta do dataset e devolve uma linha por amostra.

    Aceita tanto ``FVC2004_DB1/101_1.tif`` (plano) quanto ``FVC2004/DB1/DB1_B/101_1.tif``.
    ``path_rel`` é relativo a ``paths.datasets_root`` e usa '/' (portável entre SOs).
    """
    ds_cfg = cfg["datasets"][name]
    root = resolve_path(cfg["paths"]["datasets_root"])
    ds_dir = resolve_path(ds_cfg["dir"])
    if not ds_dir.is_dir():
        raise DatasetLayoutError(
            f"[{name}] pasta não encontrada: {ds_dir}. Veja o README (seção 'Obtenção dos datasets')."
        )

    rows = []
    for path in sorted(ds_dir.rglob("*")):
        m = FILENAME_RE.match(path.name)
        if not (path.is_file() and m):
            continue
        finger_id, impression = int(m.group(1)), int(m.group(2))
        rows.append(
            {
                "dataset": name,
                "set": "A" if finger_id <= SET_A_MAX_ID else "B",
                "finger_id": finger_id,
                "impression": impression,
                "sample": path.name,
                "path_rel": path.relative_to(root).as_posix(),
            }
        )
    if not rows:
        raise DatasetLayoutError(f"[{name}] nenhuma imagem no padrão '<dedo>_<impressão>.tif' em {ds_dir}.")

    df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    validate_index(df, name)
    return df.sort_values(["finger_id", "impression"]).reset_index(drop=True)


def validate_index(df: pd.DataFrame, name: str) -> None:
    """REQ-DATA-02: cada dedo deve ter exatamente as impressões 1..8, sem duplicatas."""
    problems = []
    dup = df[df.duplicated(["finger_id", "impression"], keep=False)]
    if not dup.empty:
        problems.append(f"amostras duplicadas: {sorted(dup['sample'].unique())[:10]}")
    expected = set(range(1, IMPRESSIONS_PER_FINGER + 1))
    for fid, grp in df.groupby("finger_id"):
        got = set(grp["impression"])
        if got != expected:
            problems.append(
                f"dedo {fid}: impressões {sorted(got)} (esperado 1..{IMPRESSIONS_PER_FINGER})"
            )
    if problems:
        raise DatasetLayoutError(f"[{name}] estrutura inválida:\n  - " + "\n  - ".join(problems[:20]))


def summarize_index(df: pd.DataFrame) -> dict:
    return {
        s: {"fingers": int(g["finger_id"].nunique()), "samples": int(len(g))}
        for s, g in df.groupby("set")
    }


# --------------------------------------------------------------------------- cache pré-processado
def processed_dir(name: str, cfg: dict, variant: str = "full") -> Path:
    """``cache/processed/<variante>/<db>/``: PNGs 224×224 gerados por preprocess.py (spec 02)."""
    return resolve_path(cfg["paths"]["processed_root"]) / variant / name


# --------------------------------------------------------------------------- leitura de protocolos
def protocol_dir(name: str, cfg: dict) -> Path:
    return resolve_path(cfg["paths"]["protocols_root"]) / name


def read_split(name: str, split: str, cfg: dict) -> pd.DataFrame:
    """Lê ``protocols/<db>/<split>.csv`` (split ∈ train, validation, test, full)."""
    return pd.read_csv(protocol_dir(name, cfg) / f"{split}.csv")


def read_pairs(name: str, split: str, cfg: dict, impostor_mode: str) -> pd.DataFrame:
    """Lê ``protocols/<db>/<split>_pairs_<mode>.csv`` → colunas amostra_1, amostra_2, tipo."""
    return pd.read_csv(protocol_dir(name, cfg) / f"{split}_pairs_{impostor_mode}.csv")
