"""Threshold congelado, schema do metrics.json e extração de embeddings com FTA (specs 04 e 05).

Separado dos scripts para poder ser testado sem GPU nem dataset:
    save_threshold / load_threshold   REQ-THR-01, REQ-THR-02
    build_metrics / validate_metrics  REQ-MET-01…07 (tabela padronizada §26)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import verification_report
from .utils import PROJECT_ROOT, resolve_path, sha256_file

# REQ-MET-07: campos obrigatórios (tabela padronizada §26 + rastreabilidade)
METRICS_SCHEMA: dict[str, type | tuple] = {
    "modalidade": str, "dataset": str, "cnn": str, "pre_treinamento": str,
    "n_parametros": int, "dim_embedding": int, "matching": str,
    "threshold": float, "eer": float, "auc": float, "fmr": float, "fnmr": float,
    "tar_at_far_1": (float, type(None)), "fta": float,
    "tempo_inferencia_ms": float, "tamanho_modelo_mb": float, "hardware": dict,
    "seed": int, "protocol": str, "impostor_mode": str, "n_genuine": int, "n_impostor": int,
}
RATE_FIELDS = ("eer", "auc", "fmr", "fnmr", "fta")


class ThresholdError(RuntimeError):
    """Threshold ausente ou incompatível com o checkpoint avaliado (REQ-THR-02)."""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def short_name(dataset: str) -> str:
    """fvc2004_db1 → fvc2004 (nome curto usado nos ids de experimento)."""
    return dataset.split("_")[0]


def _rel(p: str | Path) -> str:
    """Caminho relativo à raiz do projeto (arquivos versionados não guardam caminhos absolutos)."""
    p = Path(p).resolve()
    return p.relative_to(PROJECT_ROOT).as_posix() if p.is_relative_to(PROJECT_ROOT) else p.as_posix()


# --------------------------------------------------------------------------- threshold (spec 04)
def save_threshold(path: str | Path, value: float, checkpoint: str | Path, *, source_split: str,
                   dataset: str, impostor_mode: str, report: dict, rule: str = "eer_on_validation") -> dict:
    """REQ-THR-01: grava o τ escolhido na validação, amarrado ao hash do checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "value": float(value), "rule": rule, "source_split": source_split,
        "source_dataset": dataset, "impostor_mode": impostor_mode,
        "checkpoint": _rel(checkpoint), "checkpoint_hash": sha256_file(checkpoint),
        "timestamp": now_iso(),
        "validation": {k: report[k] for k in ("eer", "auc", "d_prime", "n_genuine", "n_impostor")},
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    return data


def load_threshold(path: str | Path, checkpoint: str | Path | None = None) -> dict:
    """REQ-THR-02: lê o τ congelado; nunca o recalcula. Aborta se faltar ou se o checkpoint mudou."""
    path = Path(path)
    if not path.exists():
        raise ThresholdError(f"{path} não existe: rode antes `evaluate.py --split validation` "
                             "(o threshold é definido só na validação e congelado, CONST-03)")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("source_split") != "validation":
        raise ThresholdError(f"{path}: threshold não veio da validação ({data.get('source_split')!r})")
    if checkpoint is not None and sha256_file(checkpoint) != data["checkpoint_hash"]:
        raise ThresholdError(f"{path}: o checkpoint {checkpoint} mudou depois que o threshold foi "
                             "congelado; recalcule o threshold na validação")
    return data


# --------------------------------------------------------------------------- FTA (REQ-MET-05)
def fta_samples(dataset: str, variant: str, cfg: dict) -> set[str]:
    """Amostras marcadas como FTA pelo controle de qualidade (results/quality/<variante>/<db>_quality.csv)."""
    q = resolve_path(cfg["paths"]["results_root"]) / "quality" / variant / f"{dataset}_quality.csv"
    if not q.exists():
        raise FileNotFoundError(f"{q} ausente: rode `python preprocess.py --variant {variant}`")
    df = pd.read_csv(q)
    return set(df.loc[df["fta"].astype(bool), "sample"])


# --------------------------------------------------------------------------- metrics.json (spec 05)
def build_metrics(*, scores: pd.DataFrame, threshold: dict, card: dict, cfg: dict, dataset: str,
                  split: str, impostor_mode: str, n_samples: int, n_fta_samples: int, fta_pairs: dict,
                  timing: dict, timing_cpu: dict | None, hardware: dict, extra: dict | None = None) -> dict:
    """Monta o metrics.json no schema da tabela padronizada (§26) + detalhes para o artigo."""
    from .matching import split_scores

    g, i = split_scores(scores)
    far_targets = tuple(cfg["evaluation"]["far_targets"])
    rep = verification_report(g, i, threshold=threshold["value"], far_targets=far_targets)
    tar = {f"{100 * t['far_target']:g}%": t for t in rep["tar_at_far"]}
    tar1 = tar.get("1%")
    warnings = [f"TAR@FAR={k}: só {t['expected_false_accepts']} falsas aceitações esperadas com "
                f"{t['n_impostor']} impostores — estimativa instável" for k, t in tar.items() if not t["reliable"]]
    m = {
        # ---- tabela padronizada (§26)
        "modalidade": "Impressão digital (verificação 1:1)",
        "dataset": f"{dataset} / {split}",
        "cnn": card["backbone"],
        "pre_treinamento": card.get("weights_origin", "?"),
        "n_parametros": int(card["n_parameters_inference"]),
        "dim_embedding": int(card["embedding_dim"]),
        "matching": "cosseno",
        "threshold": float(threshold["value"]),
        "eer": rep["eer"], "auc": rep["auc"], "fmr": rep["fmr"], "fnmr": rep["fnmr"],
        "tar_at_far_1": tar1["tar"] if tar1 else None,
        "fta": n_fta_samples / n_samples if n_samples else 0.0,
        "tempo_inferencia_ms": float(timing["mean_ms"]),
        "tamanho_modelo_mb": float(card["checkpoint_size_mb"]),
        "hardware": hardware,
        # ---- rastreabilidade
        "seed": int(card["seed"]), "protocol": f"protocols/{dataset}/{split}_pairs_{impostor_mode}.csv",
        "impostor_mode": impostor_mode, "n_genuine": rep["n_genuine"], "n_impostor": rep["n_impostor"],
        "train_dataset": card["dataset_train"], "variant": card["variant"], "run": card["run"],
        "threshold_rule": threshold["rule"], "threshold_source": f"{threshold['source_dataset']} / validation",
        "threshold_timestamp": threshold["timestamp"], "checkpoint_hash": threshold["checkpoint_hash"],
        "timestamp": now_iso(),
        # ---- detalhes
        "eer_threshold_own_set": rep["eer_threshold"],  # só informativo (REQ-MET-02), não é usado para decidir
        "tar_at_far": rep["tar_at_far"],
        "d_prime": rep["d_prime"], "genuine_mean": rep["genuine_mean"], "impostor_mean": rep["impostor_mean"],
        "fta_detail": {"n_samples": int(n_samples), "n_fta_samples": int(n_fta_samples), **fta_pairs},
        "inference_timing": timing, "inference_timing_cpu": timing_cpu,
        "warnings": warnings,
    }
    if extra:
        m.update(extra)
    validate_metrics(m)
    return m


def validate_metrics(m: dict) -> None:
    """REQ-MET-07: confere campos obrigatórios, tipos e faixas. Levanta ValueError se inválido."""
    missing = [k for k in METRICS_SCHEMA if k not in m]
    if missing:
        raise ValueError(f"metrics.json sem os campos obrigatórios {missing}")
    for k, typ in METRICS_SCHEMA.items():
        v = m[k]
        if typ is float and isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            continue  # inteiro é aceito onde se espera float
        if typ is int and isinstance(v, np.integer):
            continue
        if not isinstance(v, typ):
            raise ValueError(f"metrics.json: {k}={v!r} deveria ser {typ}")
    for k in RATE_FIELDS:
        if not 0.0 <= float(m[k]) <= 1.0:
            raise ValueError(f"metrics.json: {k}={m[k]} fora de [0, 1]")
    if m["tar_at_far_1"] is not None and not 0.0 <= m["tar_at_far_1"] <= 1.0:
        raise ValueError("metrics.json: tar_at_far_1 fora de [0, 1]")
    if not -1.0 <= m["threshold"] <= 1.0:
        raise ValueError("metrics.json: threshold de cosseno fora de [-1, 1]")
    if m["n_genuine"] <= 0 or m["n_impostor"] <= 0:
        raise ValueError("metrics.json: sem pares genuínos ou impostores")
    if "threshold_timestamp" in m and "timestamp" in m:
        if datetime.fromisoformat(m["threshold_timestamp"]) > datetime.fromisoformat(m["timestamp"]):
            raise ValueError("metrics.json: threshold posterior à avaliação (CONST-03)")


def write_json(path: str | Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"não serializável: {type(o)}")
