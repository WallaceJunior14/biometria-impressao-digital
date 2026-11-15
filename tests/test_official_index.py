"""Confere os pares `full` gerados contra as listas OFICIAIS da FVC (index_a.MFR / index_a.MFA).

Requer os dados reais em datasets/ (ver docs/DATASETS.md); caso contrário, o teste é pulado.
REQ-PROT-03/04 + §12 do enunciado (usar o protocolo oficial quando existir).
"""
from __future__ import annotations

import pytest

from fingerprint.data import index_dataset
from fingerprint.protocol import build_protocol
from fingerprint.utils import load_config, resolve_path

CFG = load_config("config.yaml")


def _read_official(path):
    pairs = set()
    for line in path.read_text(encoding="ascii").split("\n"):
        if line.strip():
            a, b = line.split()
            pairs.add((a, b))
    return pairs


@pytest.mark.parametrize("name", list(CFG["datasets"]))
def test_full_pairs_match_official_fvc_index(name):
    official_dir = resolve_path(CFG["datasets"][name]["dir"]) / "official_index"
    if not (official_dir / "index_a.MFR").exists():
        pytest.skip(f"{official_dir} ausente (dados reais não instalados)")

    tables = build_protocol(index_dataset(name, CFG), CFG)
    ours_gen = set(zip(tables["full_genuine_pairs.csv"]["amostra_1"], tables["full_genuine_pairs.csv"]["amostra_2"]))
    ours_imp = set(
        zip(tables["full_impostor_pairs_fvc.csv"]["amostra_1"], tables["full_impostor_pairs_fvc.csv"]["amostra_2"])
    )
    norm = lambda s: {tuple(sorted(p)) for p in s}  # noqa: E731  (ordem dentro do par é irrelevante)

    assert norm(ours_gen) == norm(_read_official(official_dir / "index_a.MFR"))  # genuínos  = 2800
    assert norm(ours_imp) == norm(_read_official(official_dir / "index_a.MFA"))  # impostores = 4950
