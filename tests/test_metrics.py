"""Critérios de aceite das métricas (specs 04/05): casos com resposta conhecida."""
from __future__ import annotations

import numpy as np
import pytest

from fingerprint.metrics import auc, eer, fmr_fnmr, roc_curve, tar_at_far, verification_report


def test_perfect_separation():
    g, i = [0.9, 0.8, 0.95], [0.1, 0.2, 0.3]
    e, t = eer(g, i)
    assert e == 0.0 and 0.3 <= t <= 0.8
    assert auc(g, i) == 1.0
    assert tar_at_far(g, i, 0.01)["tar"] == 1.0


def test_total_overlap_identical_scores():
    g = i = [0.5] * 10
    assert auc(g, i) == pytest.approx(0.5)
    e, _ = eer(g, i)
    assert 0.0 <= e <= 1.0


def test_fmr_fnmr_definition():
    g, i = [0.2, 0.6, 0.9], [0.1, 0.5, 0.7]
    fmr, fnmr = fmr_fnmr(g, i, 0.6)  # aceita score >= 0,6
    assert fmr == pytest.approx(1 / 3)   # 0,7 aceito indevidamente
    assert fnmr == pytest.approx(1 / 3)  # 0,2 rejeitado indevidamente


def test_eer_symmetric_case():
    # 1 erro de cada lado com 4 amostras → EER = 25%
    g, i = [0.35, 0.6, 0.7, 0.8], [0.1, 0.2, 0.3, 0.65]
    e, t = eer(g, i)
    assert e == pytest.approx(0.25)
    fmr, fnmr = fmr_fnmr(g, i, t)
    assert fmr == pytest.approx(0.25) and fnmr == pytest.approx(0.25)


def test_eer_matches_gaussian_theory():
    """Duas normais com variância 1 e médias ±d/2: EER = Φ(-d/2)."""
    from math import erf, sqrt

    rng = np.random.default_rng(0)
    d = 2.0
    g, i = rng.normal(d / 2, 1, 200_000), rng.normal(-d / 2, 1, 200_000)
    theory = 0.5 * (1 + erf((-d / 2) / sqrt(2)))  # ≈ 0,1587
    assert eer(g, i)[0] == pytest.approx(theory, abs=0.003)
    # AUC teórica = Φ(d/√2) ≈ 0,9214
    assert auc(g, i) == pytest.approx(0.5 * (1 + erf((d / sqrt(2)) / sqrt(2))), abs=0.003)


def test_auc_matches_bruteforce_with_ties():
    rng = np.random.default_rng(1)
    g, i = rng.integers(0, 10, 300) / 10, rng.integers(0, 8, 400) / 10
    brute = np.mean((g[:, None] > i[None, :]) + 0.5 * (g[:, None] == i[None, :]))
    assert auc(g, i) == pytest.approx(brute, abs=1e-12)


def test_roc_monotone_and_bounded():
    rng = np.random.default_rng(2)
    far, tar, _ = roc_curve(rng.normal(1, 1, 500), rng.normal(0, 1, 500))
    assert far[0] == 0 and far[-1] == 1 and tar[-1] == 1
    assert np.all(np.diff(far) >= 0) and np.all(np.diff(tar) >= 0)


def test_tar_at_far_reliability_flag():
    rng = np.random.default_rng(3)
    small = tar_at_far(rng.normal(1, 1, 100), rng.normal(0, 1, 190), 0.01)   # 1,9 eventos
    large = tar_at_far(rng.normal(1, 1, 100), rng.normal(0, 1, 12_160), 0.01)
    assert not small["reliable"] and large["reliable"]
    assert large["fmr_achieved"] <= 0.01


def test_report_with_frozen_threshold():
    rep = verification_report([0.9, 0.8, 0.4], [0.1, 0.5, 0.2], threshold=0.45)
    assert rep["fmr"] == pytest.approx(1 / 3) and rep["fnmr"] == pytest.approx(1 / 3)
    assert {"eer", "auc", "d_prime", "tar_at_far"} <= rep.keys()


# --------------------------------------------------------------------------- spec 04 & 05 (matching, threshold, schema)
def test_cosine_self_orthogonal_and_opposite():  # REQ-MAT-01
    from fingerprint.matching import cosine

    v = np.array([3.0, 4.0, 0.0])  # não normalizado de propósito
    u = np.array([0.0, 0.0, 5.0])
    assert cosine(v, v) == pytest.approx(1.0)
    assert cosine(v, u) == pytest.approx(0.0)
    assert cosine(v, -v) == pytest.approx(-1.0)
    batch = cosine(np.stack([v, v]), np.stack([v, u]))
    assert np.allclose(batch, [1.0, 0.0])


def test_scores_csv_columns_and_fta_accounting(tmp_path):  # REQ-MAT-02, REQ-MET-05
    import pandas as pd

    from fingerprint.matching import SCORE_COLUMNS, fta_pairs, read_scores, score_pairs, write_scores

    pairs = pd.DataFrame([
        {"amostra_1": "1_1.tif", "amostra_2": "1_2.tif", "tipo": "genuine"},
        {"amostra_1": "1_1.tif", "amostra_2": "2_1.tif", "tipo": "impostor"},
        {"amostra_1": "1_1.tif", "amostra_2": "3_1.tif", "tipo": "impostor"},  # 3_1 = FTA
    ])
    emb = {"1_1.tif": np.array([1.0, 0.0]), "1_2.tif": np.array([0.8, 0.6]), "2_1.tif": np.array([0.0, 1.0])}
    fp = fta_pairs(pairs, {"3_1.tif"})
    scores = score_pairs(pairs, emb)
    assert len(scores) == fp["n_pairs_protocol"] - fp["n_pairs_fta"] == 2
    out = write_scores(scores, tmp_path / "scores.csv")
    header, first_row = out.read_text(encoding="utf-8").splitlines()[:2]
    assert header == ",".join(SCORE_COLUMNS)
    assert len(first_row.split(",")[-1].split(".")[1]) == 4  # 4 casas decimais
    assert len(read_scores(out)) == 2


def test_threshold_freeze_and_tamper_detection(tmp_path):  # REQ-THR-01, REQ-THR-02, CONST-03
    from fingerprint.evaluation import ThresholdError, load_threshold, save_threshold

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights-v1")
    thr_file = tmp_path / "threshold.json"

    with pytest.raises(ThresholdError):  # teste sem validação prévia → aborta
        load_threshold(thr_file, ckpt)

    rep = verification_report([0.8, 0.9], [0.1, 0.2])
    saved = save_threshold(thr_file, rep["eer_threshold"], ckpt, source_split="validation",
                           dataset="fvc2004_db1", impostor_mode="exhaustive", report=rep)
    loaded = load_threshold(thr_file, ckpt)
    assert loaded["value"] == pytest.approx(saved["value"])

    ckpt.write_bytes(b"weights-v2-modified")
    with pytest.raises(ThresholdError):  # checkpoint mudou → threshold antigo inválido
        load_threshold(thr_file, ckpt)


def test_experiment_a_artifacts_and_schema():  # REQ-MET-07, REQ-THR-01, REQ-THR-02
    import json
    from datetime import datetime

    from fingerprint.evaluation import validate_metrics
    from fingerprint.matching import read_scores
    from fingerprint.utils import PROJECT_ROOT

    summary = PROJECT_ROOT / "results" / "summary" / "A_fvc2004_mean_std.json"
    if not summary.exists():
        pytest.skip("Experimento A ainda não executado")
    agg = json.loads(summary.read_text(encoding="utf-8"))
    assert agg["n_seeds"] == 3 and agg["seeds"] == [42, 123, 2026]
    assert (PROJECT_ROOT / "results" / "summary" / "standard_table.md").exists()

    for seed in (42, 123, 2026):
        thr = json.loads((PROJECT_ROOT / f"results/train/fvc2004_db1_full_seed{seed}/threshold.json").read_text())
        exp_dir = PROJECT_ROOT / f"results/A_fvc2004_seed{seed}"
        m = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))
        validate_metrics(m)
        assert m["threshold"] == pytest.approx(thr["value"])
        assert datetime.fromisoformat(thr["timestamp"]) <= datetime.fromisoformat(m["timestamp"])
        scores = read_scores(exp_dir / "scores.csv")
        assert len(scores) == m["n_genuine"] + m["n_impostor"] == 12_720
        for fig in ("roc.png", "det.png", "distributions.png"):
            assert (exp_dir / fig).exists()


def test_experiment_c_cross_dataset_artifacts():  # REQ-CROSS-01…04, REQ-CROSS-06
    import json

    from fingerprint.evaluation import validate_metrics
    from fingerprint.matching import read_scores
    from fingerprint.utils import PROJECT_ROOT

    cross_md = PROJECT_ROOT / "results" / "summary" / "cross_matrix.md"
    if not cross_md.exists():
        pytest.skip("Experimento C ainda não executado")
    assert "FVC2004 DB1" in cross_md.read_text(encoding="utf-8")

    for seed in (42, 123, 2026):
        thr = json.loads((PROJECT_ROOT / f"results/train/fvc2004_db1_full_seed{seed}/threshold.json").read_text())
        for folder, expected_pairs in ((f"C_fvc2004_to_fvc2002_seed{seed}", 7750),
                                       (f"C_fvc2004_to_fvc2002_test_seed{seed}", 12_720)):
            d = PROJECT_ROOT / "results" / folder
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            validate_metrics(m)
            # REQ-CROSS-02: threshold da origem congelado, modelo congelado em eval() sem gradiente
            assert m["threshold"] == pytest.approx(thr["value"])
            assert m["threshold_source"] == "fvc2004_db1 / validation"
            assert m["model_eval_mode"] is True and m["grad_enabled"] is False
            assert len(read_scores(d / "scores.csv")) == expected_pairs



def test_robustness_perturbations_and_experiment_d():  # REQ-ROB-01…06
    import json

    from fingerprint.evaluation import validate_metrics
    from fingerprint.perturbations import apply_gaussian_blur, apply_rotation, sample_sign
    from fingerprint.utils import PROJECT_ROOT

    # Determinismo do sinal da rotação (REQ-ROB-05) e identidade no nível original
    img = np.arange(64, dtype=np.uint8).reshape(8, 8)
    assert sample_sign("7_1.tif", 42) == sample_sign("7_1.tif", 42) in (-1, 1)
    assert np.array_equal(apply_gaussian_blur(img, 0.0), img)
    rot0, ang0 = apply_rotation(img, 0.0, sample="7_1.tif", seed=42)
    assert ang0 == 0.0 and np.array_equal(rot0, img)

    rob_dir = PROJECT_ROOT / "results" / "D_robustness"
    if not (rob_dir / "robustness_curves.png").exists():
        pytest.skip("Experimento D ainda não executado")

    # Critério de aceite spec 07: nível original reproduz exatamente o Experimento A; 2 perturbações × 4 níveis × 3 seeds
    exp_a = json.loads((PROJECT_ROOT / "results/summary/A_fvc2004_mean_std.json").read_text(encoding="utf-8"))
    for kind in ("gaussian_blur", "rotation"):
        for level in ("original", "low", "medium", "high"):
            lvl_m = json.loads((rob_dir / f"{kind}_{level}" / "metrics.json").read_text(encoding="utf-8"))
            validate_metrics(lvl_m)
            assert lvl_m["n_seeds"] == 3 and len(lvl_m["by_seed"]) == 3
            if level == "original":
                assert lvl_m["eer"] == pytest.approx(exp_a["metrics"]["eer"]["mean"], abs=1e-9)
                assert lvl_m["auc"] == pytest.approx(exp_a["metrics"]["auc"]["mean"], abs=1e-9)


def test_ablation_artifacts():  # REQ-ABL-01…05
    import json

    from fingerprint.evaluation import validate_metrics
    from fingerprint.utils import PROJECT_ROOT

    abl_md = PROJECT_ROOT / "results" / "summary" / "ablation.md"
    if not abl_md.exists():
        pytest.skip("Ablação ainda não executada")
    assert "no_normalization" in abl_md.read_text(encoding="utf-8")
    for sub in ("no_normalization_seed42", "no_normalization_cross_fvc2002_seed42",
                "no_normalization_cross_fvc2002_test_seed42"):
        m = json.loads((PROJECT_ROOT / "results" / "ablation" / sub / "metrics.json").read_text(encoding="utf-8"))
        validate_metrics(m)



def test_error_analysis_and_run_all():  # REQ-ERR-01…05, CONST-04
    import json

    from fingerprint.utils import PROJECT_ROOT

    err_dir = PROJECT_ROOT / "results" / "errors"
    if not (err_dir / "error_cases.json").exists():
        pytest.skip("Análise de erros ainda não executada")

    data = json.loads((err_dir / "error_cases.json").read_text(encoding="utf-8"))
    assert len(data["experiments"]) >= 2
    for exp_rep in data["experiments"]:
        fms = [c for c in exp_rep["cases"] if c["error_type"] == "FM"]
        fnms = [c for c in exp_rep["cases"] if c["error_type"] == "FNM"]
        assert len(fms) >= 3 and len(fnms) >= 3
        for c in exp_rep["cases"]:
            assert (PROJECT_ROOT / c["figure"]).exists()
            assert len(c["hypothesis"]) > 30
            if c["error_type"] == "FM":
                assert c["score"] >= c["threshold"]
            else:
                assert c["score"] < c["threshold"]

    assert (err_dir / "error_cases.md").exists()
    assert (PROJECT_ROOT / "run_all.sh").exists()
