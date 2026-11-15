"""Divisão por identidade e geração de pares genuínos/impostores (spec 01: REQ-PROT-01…07).

Tudo aqui é determinístico: mesma entrada + mesma seed → mesmos DataFrames → mesmos bytes no disco.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import sha256_file

SPLIT_COLUMNS = ["sample", "finger_id", "impression", "set", "path_rel"]
PAIR_COLUMNS = ["amostra_1", "amostra_2", "tipo"]
SPLITS = ("train", "validation", "test")
IMPOSTOR_MODES = ("fvc", "exhaustive")


class ProtocolError(RuntimeError):
    pass


# --------------------------------------------------------------------------- divisão por identidade
def split_identities(index: pd.DataFrame, split_cfg: dict, seed: int) -> dict[str, list[int]]:
    """REQ-PROT-01: embaralha os dedos do set A com `seed` e corta em treino/validação/teste.

    Os dedos do set B vão para o split indicado em ``split_cfg['set_b_to']``.
    """
    set_a = sorted(index.loc[index["set"] == "A", "finger_id"].unique().tolist())
    set_b = sorted(index.loc[index["set"] == "B", "finger_id"].unique().tolist())
    n_train, n_val, n_test = (int(split_cfg[k]) for k in SPLITS)

    if not set_a:
        raise ProtocolError(
            "Nenhum dedo do set A (IDs 1–100) encontrado. O set A é necessário para treinar/testar; "
            "o set B (101–110) sozinho tem só 10 identidades. Veja specs/01-data-protocol/spec.md."
        )
    if n_train + n_val + n_test != len(set_a):
        raise ProtocolError(
            f"split {n_train}/{n_val}/{n_test} soma {n_train + n_val + n_test}, "
            f"mas o set A tem {len(set_a)} dedos. Ajuste protocol.split no config.yaml."
        )

    rng = np.random.default_rng(seed)
    perm = [set_a[i] for i in rng.permutation(len(set_a))]
    out = {
        "train": sorted(perm[:n_train]),
        "validation": sorted(perm[n_train : n_train + n_val]),
        "test": sorted(perm[n_train + n_val :]),
    }
    target = split_cfg.get("set_b_to")
    if set_b and target:
        if target not in out:
            raise ProtocolError(f"protocol.split.set_b_to inválido: {target!r}")
        out[target] = sorted(out[target] + set_b)
    return out


def subset(index: pd.DataFrame, fingers: list[int]) -> pd.DataFrame:
    df = index[index["finger_id"].isin(fingers)]
    return df.sort_values(["finger_id", "impression"])[SPLIT_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------- pares
def genuine_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """REQ-PROT-03: todas as combinações C(n,2) de impressões do mesmo dedo (sem simétricos)."""
    rows = []
    for _, grp in df.sort_values(["finger_id", "impression"]).groupby("finger_id", sort=True):
        for a, b in itertools.combinations(grp["sample"].tolist(), 2):
            rows.append((a, b, "genuine"))
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def impostor_pairs(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """REQ-PROT-04.

    fvc        – 1ª impressão de cada dedo × 1ª impressão dos demais (protocolo oficial FVC).
    exhaustive – todas as amostras de dedos diferentes.
    """
    df = df.sort_values(["finger_id", "impression"])
    if mode == "fvc":
        firsts = df[df["impression"] == 1]["sample"].tolist()
        rows = [(a, b, "impostor") for a, b in itertools.combinations(firsts, 2)]
    elif mode == "exhaustive":
        samples = df["sample"].to_numpy()
        fingers = df["finger_id"].to_numpy()
        i, j = np.triu_indices(len(samples), k=1)
        keep = fingers[i] != fingers[j]
        rows = list(zip(samples[i[keep]], samples[j[keep]], itertools.repeat("impostor")))
    else:
        raise ProtocolError(f"impostor_mode desconhecido: {mode!r} (use {IMPOSTOR_MODES})")
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


# --------------------------------------------------------------------------- montagem do protocolo
def build_protocol(index: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Gera todos os CSVs de um dataset como {nome_arquivo: DataFrame} (REQ-PROT-02, 05)."""
    pcfg = cfg["protocol"]
    seed = int(cfg["seeds"]["protocol"])
    fingers = split_identities(index, pcfg["split"], seed)

    tables: dict[str, pd.DataFrame] = {}
    splits = {name: subset(index, f) for name, f in fingers.items()}
    splits["full"] = subset(index, sorted(index.loc[index["set"] == "A", "finger_id"].unique()))
    for name, df in splits.items():
        tables[f"{name}.csv"] = df

    for split_name, modes in pcfg["pair_sets"].items():
        df = splits[split_name]
        gen = genuine_pairs(df)
        tables[f"{split_name}_genuine_pairs.csv"] = gen
        for mode in modes:
            imp = impostor_pairs(df, mode)
            tables[f"{split_name}_impostor_pairs_{mode}.csv"] = imp
            tables[f"{split_name}_pairs_{mode}.csv"] = pd.concat([gen, imp], ignore_index=True)
    return tables


def write_protocol(tables: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, dict]:
    """Escreve os CSVs com formatação fixa (LF, sem índice) e devolve o manifesto com hashes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for fname in sorted(tables):
        path = out_dir / fname
        tables[fname].to_csv(path, index=False, lineterminator="\n")
        manifest[fname] = {"rows": int(len(tables[fname])), "sha256": sha256_file(path)}
    return manifest


def protocol_stats(tables: dict[str, pd.DataFrame]) -> list[dict]:
    """Contagens por split para o README (REQ-PROT-07)."""
    rows = []
    for split in (*SPLITS, "full"):
        df = tables.get(f"{split}.csv")
        if df is None:
            continue
        row = {
            "split": split,
            "fingers": int(df["finger_id"].nunique()),
            "samples": int(len(df)),
            "genuine": len(tables[f"{split}_genuine_pairs.csv"]) if f"{split}_genuine_pairs.csv" in tables else None,
        }
        for mode in IMPOSTOR_MODES:
            key = f"{split}_impostor_pairs_{mode}.csv"
            row[f"impostor_{mode}"] = len(tables[key]) if key in tables else None
        rows.append(row)
    return rows


def render_readme(name: str, cfg: dict, stats: list[dict], manifest: dict[str, dict]) -> str:
    """README determinístico (sem data/hora) para conferência entre duplas."""
    fmt = lambda v: "—" if v is None else f"{v:,}".replace(",", ".")  # noqa: E731
    split = cfg["protocol"]["split"]
    lines = [
        f"# Protocolo — {name}",
        "",
        "Gerado por `python make_protocols.py`. **Não editar à mão.**",
        "",
        f"- Seed: `{cfg['seeds']['protocol']}`",
        f"- Divisão do set A por identidade (dedo): treino {split['train']} / validação {split['validation']} "
        f"/ teste {split['test']}; set B → `{split.get('set_b_to')}`",
        "- Genuínos: todas as C(8,2)=28 combinações por dedo, sem simétricos.",
        "- Impostores `fvc`: 1ª impressão de cada dedo × 1ª impressão dos demais (protocolo oficial FVC).",
        "- Impostores `exhaustive`: todas as amostras de dedos diferentes.",
        "- `full` = set A completo (avaliação cross-dataset).",
        "",
        "## Contagens",
        "",
        "| split | dedos | amostras | genuínos | impostores fvc | impostores exhaustive |",
        "|---|---|---|---|---|---|",
    ]
    for r in stats:
        lines.append(
            f"| {r['split']} | {r['fingers']} | {r['samples']} | {fmt(r['genuine'])} "
            f"| {fmt(r['impostor_fvc'])} | {fmt(r['impostor_exhaustive'])} |"
        )
    lines += [
        "",
        "## Hashes SHA-256 (conferência com a outra dupla)",
        "",
        "Verifique com `python make_protocols.py --verify`.",
        "",
        "| arquivo | linhas | sha256 |",
        "|---|---|---|",
    ]
    for fname, meta in manifest.items():
        lines.append(f"| `{fname}` | {meta['rows']} | `{meta['sha256']}` |")
    return "\n".join(lines) + "\n"


def write_manifest(manifest: dict, out_dir: Path) -> None:
    with open(out_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")


def verify_protocol(out_dir: Path) -> list[str]:
    """Compara os CSVs no disco com o manifest.json. Retorna a lista de divergências."""
    mpath = out_dir / "manifest.json"
    if not mpath.exists():
        return [f"{mpath} não existe"]
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    problems = []
    for fname, meta in manifest.items():
        path = out_dir / fname
        if not path.exists():
            problems.append(f"{fname}: ausente")
        elif sha256_file(path) != meta["sha256"]:
            problems.append(f"{fname}: hash diferente")
    return problems
