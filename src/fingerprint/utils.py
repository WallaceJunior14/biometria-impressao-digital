"""Utilitários comuns: configuração, seeds, hashes e informações de hardware (CONST-04, CONST-10)."""
from __future__ import annotations

import copy
import hashlib
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- config
def load_config(path: str | os.PathLike = "config.yaml", overrides: dict[str, Any] | None = None) -> dict:
    """Lê o YAML de configuração e aplica overrides no formato {"a.b.c": valor}."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg


def apply_overrides(cfg: dict, overrides: dict[str, Any]) -> dict:
    """Retorna uma cópia de `cfg` com chaves pontilhadas sobrescritas (usado na ablação)."""
    cfg = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return cfg


def resolve_path(p: str | os.PathLike) -> Path:
    """Caminhos relativos do config são relativos à raiz do projeto, não ao cwd."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- seeds
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fixa seeds de random, numpy e (se instalado) torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# --------------------------------------------------------------------------- hashes
def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def config_hash(obj: Any, n: int = 10) -> str:
    """Hash curto e estável de um trecho do config (identifica caches/variantes)."""
    import json

    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:n]


def variant_config(cfg: dict, variant: str) -> dict:
    """Aplica os overrides de uma variante de ablação (`ablation.variants`) ao config."""
    for v in cfg.get("ablation", {}).get("variants", []):
        if v["name"] == variant:
            return apply_overrides(cfg, v.get("override", {}))
    raise KeyError(f"variante {variant!r} não definida em ablation.variants")


# --------------------------------------------------------------------------- hardware
def hardware_info() -> dict[str, Any]:
    """Descrição do hardware/software para metrics.json e README (§14, §18)."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    except ImportError:
        info["torch"] = None
    return info
