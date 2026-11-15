"""Critérios de aceite da spec 01 (dados e protocolo), verificados com um dataset sintético.

Os arquivos sintéticos são vazios: a Fase 1 só depende dos nomes `<dedo>_<impressão>.tif`.
"""
from __future__ import annotations

import pandas as pd
import pytest

from fingerprint.data import DatasetLayoutError, index_dataset
from fingerprint.protocol import (
    ProtocolError,
    build_protocol,
    protocol_stats,
    verify_protocol,
    write_manifest,
    write_protocol,
)
from fingerprint.utils import load_config


def _make_fake_db(root, fingers, impressions=range(1, 9), nested=False):
    for f in fingers:
        sub = root / ("DB1_A" if f <= 100 else "DB1_B") if nested else root
        sub.mkdir(parents=True, exist_ok=True)
        for i in impressions:
            (sub / f"{f}_{i}.tif").touch()


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config("config.yaml")
    cfg["paths"]["datasets_root"] = str(tmp_path / "datasets")
    cfg["paths"]["protocols_root"] = str(tmp_path / "protocols")
    cfg["datasets"] = {"fake_db": {"dir": str(tmp_path / "datasets" / "FAKE_DB1")}}
    return cfg


@pytest.fixture
def full_db(cfg, tmp_path):
    _make_fake_db(tmp_path / "datasets" / "FAKE_DB1", range(1, 111))
    return index_dataset("fake_db", cfg)


# ------------------------------------------------------------------ REQ-DATA-01/02
def test_index_columns_and_sets(full_db):
    assert list(full_db.columns) == ["dataset", "set", "finger_id", "impression", "sample", "path_rel"]
    assert (full_db.groupby("set")["finger_id"].nunique() == pd.Series({"A": 100, "B": 10})).all()
    assert full_db["path_rel"].str.startswith("FAKE_DB1/").all()


def test_index_accepts_nested_layout(cfg, tmp_path):
    _make_fake_db(tmp_path / "datasets" / "FAKE_DB1", range(1, 111), nested=True)
    assert len(index_dataset("fake_db", cfg)) == 880


def test_missing_impression_fails(cfg, tmp_path):
    _make_fake_db(tmp_path / "datasets" / "FAKE_DB1", [1, 2])
    (tmp_path / "datasets" / "FAKE_DB1" / "2_5.tif").unlink()
    with pytest.raises(DatasetLayoutError, match="dedo 2"):
        index_dataset("fake_db", cfg)


def test_missing_folder_fails(cfg):
    with pytest.raises(DatasetLayoutError, match="não encontrada"):
        index_dataset("fake_db", cfg)


def test_set_b_only_fails_with_clear_message(cfg, tmp_path):
    _make_fake_db(tmp_path / "datasets" / "FAKE_DB1", range(101, 111))
    with pytest.raises(ProtocolError, match="set A"):
        build_protocol(index_dataset("fake_db", cfg), cfg)


# ------------------------------------------------------------------ REQ-PROT-01: disjunção por identidade
def test_splits_are_identity_disjoint(full_db, cfg):
    t = build_protocol(full_db, cfg)
    ids = {s: set(t[f"{s}.csv"]["finger_id"]) for s in ("train", "validation", "test")}
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]
    assert ids["train"] | ids["validation"] | ids["test"] == set(range(1, 111))
    assert set(range(101, 111)) <= ids["validation"]  # set B → validação


def test_pairs_never_leak_across_splits(full_db, cfg):
    t = build_protocol(full_db, cfg)
    train_samples = set(t["train.csv"]["sample"])
    for split in ("validation", "test"):
        allowed = set(t[f"{split}.csv"]["sample"])
        for mode in ("fvc", "exhaustive"):
            pairs = t[f"{split}_pairs_{mode}.csv"]
            used = set(pairs["amostra_1"]) | set(pairs["amostra_2"])
            assert used <= allowed
            assert not used & train_samples


# ------------------------------------------------------------------ contagens esperadas (tabela da spec 01)
EXPECTED = {
    "train": dict(fingers=60, samples=480, genuine=None, impostor_fvc=None, impostor_exhaustive=None),
    "validation": dict(fingers=30, samples=240, genuine=840, impostor_fvc=435, impostor_exhaustive=27_840),
    "test": dict(fingers=20, samples=160, genuine=560, impostor_fvc=190, impostor_exhaustive=12_160),
    "full": dict(fingers=100, samples=800, genuine=2_800, impostor_fvc=4_950, impostor_exhaustive=None),
}


def test_counts_match_spec(full_db, cfg):
    stats = {r.pop("split"): r for r in protocol_stats(build_protocol(full_db, cfg))}
    assert stats == EXPECTED


# ------------------------------------------------------------------ REQ-PROT-03/04: semântica dos pares
def test_pair_semantics(full_db, cfg):
    t = build_protocol(full_db, cfg)
    finger = lambda s: int(s.split("_")[0])  # noqa: E731
    for split in ("validation", "test"):
        for mode in ("fvc", "exhaustive"):
            p = t[f"{split}_pairs_{mode}.csv"]
            same = p["amostra_1"].map(finger) == p["amostra_2"].map(finger)
            assert (same == (p["tipo"] == "genuine")).all()
            assert not p.duplicated(["amostra_1", "amostra_2"]).any()
            # sem pares simétricos (a,b) e (b,a)
            keys = set(zip(p["amostra_1"], p["amostra_2"]))
            assert not any((b, a) in keys for a, b in keys)
        fvc_imp = t[f"{split}_impostor_pairs_fvc.csv"]
        assert fvc_imp["amostra_1"].str.endswith("_1.tif").all()
        assert fvc_imp["amostra_2"].str.endswith("_1.tif").all()


# ------------------------------------------------------------------ REQ-PROT-06/07: idempotência e hashes
def test_idempotent_and_verifiable(full_db, cfg, tmp_path):
    out1, out2 = tmp_path / "p1", tmp_path / "p2"
    m1 = write_protocol(build_protocol(full_db, cfg), out1)
    m2 = write_protocol(build_protocol(full_db, cfg), out2)
    assert m1 == m2

    write_manifest(m1, out1)
    assert verify_protocol(out1) == []
    (out1 / "test.csv").write_text("adulterado\n", encoding="utf-8")
    assert verify_protocol(out1) == ["test.csv: hash diferente"]


def test_seed_changes_split(full_db, cfg):
    a = build_protocol(full_db, cfg)["test.csv"]["finger_id"].unique()
    cfg["seeds"]["protocol"] = 123
    b = build_protocol(full_db, cfg)["test.csv"]["finger_id"].unique()
    assert set(a) != set(b)
