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
