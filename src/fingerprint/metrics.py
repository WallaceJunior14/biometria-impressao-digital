"""Métricas de verificação biométrica 1:1 (spec 05: REQ-MET-01…04).

Convenção (CONST, §8): score maior = mais semelhante. Decisão: ``score >= threshold`` → match (aceita).

    FMR(t)  = fração de impostores com score >= t   (falsa aceitação / false match)
    FNMR(t) = fração de genuínos  com score <  t   (falsa rejeição / false non-match)
    TAR(t)  = 1 - FNMR(t)

Implementado só com numpy, sem dependência de scikit-learn, para ser fácil de auditar.
"""
from __future__ import annotations

import numpy as np


def _as_arrays(genuine, impostor) -> tuple[np.ndarray, np.ndarray]:
    g = np.asarray(genuine, dtype=np.float64).ravel()
    i = np.asarray(impostor, dtype=np.float64).ravel()
    if g.size == 0 or i.size == 0:
        raise ValueError("são necessários scores genuínos e impostores")
    return g, i


def fmr_fnmr(genuine, impostor, threshold: float) -> tuple[float, float]:
    """REQ-MET-01: FMR e FNMR num limiar fixo (ex.: o congelado na validação)."""
    g, i = _as_arrays(genuine, impostor)
    return float(np.mean(i >= threshold)), float(np.mean(g < threshold))


def error_curves(genuine, impostor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FMR e FNMR em todos os limiares relevantes (cada score observado + extremos).

    Retorna (thresholds crescentes, fmr decrescente, fnmr crescente).
    """
    g, i = _as_arrays(genuine, impostor)
    thr = np.unique(np.concatenate([g, i]))
    thr = np.concatenate([[-np.inf], thr, [np.inf]])
    gs, is_ = np.sort(g), np.sort(i)
    # nº de impostores com score >= t  = n - (nº com score < t)
    fmr = 1.0 - np.searchsorted(is_, thr, side="left") / is_.size
    fnmr = np.searchsorted(gs, thr, side="left") / gs.size
    return thr, fmr, fnmr


def eer(genuine, impostor) -> tuple[float, float]:
    """REQ-MET-02: Equal Error Rate e o limiar correspondente.

    Encontra o primeiro limiar em que FNMR >= FMR e interpola linearmente entre ele e o
    anterior, no ponto em que as duas curvas se cruzam.
    """
    thr, fmr, fnmr = error_curves(genuine, impostor)
    k = int(np.argmax(fnmr >= fmr))  # existe: em +inf, fnmr=1 >= fmr=0
    if k == 0:
        return float(fmr[0]), float(thr[1])
    d0, d1 = fnmr[k - 1] - fmr[k - 1], fnmr[k] - fmr[k]  # d0 < 0 <= d1
    a = d0 / (d0 - d1) if d1 != d0 else 0.0
    rate = fmr[k - 1] + a * (fmr[k] - fmr[k - 1])
    t_lo, t_hi = thr[k - 1], thr[k]
    if np.isinf(t_lo):
        t = t_hi
    elif np.isinf(t_hi):
        t = t_lo
    else:
        t = t_lo + a * (t_hi - t_lo)
    return float(rate), float(t)


def roc_curve(genuine, impostor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """REQ-MET-03: curva ROC → (FAR=FMR, TAR=1-FNMR, thresholds), com FAR crescente."""
    thr, fmr, fnmr = error_curves(genuine, impostor)
    return fmr[::-1], (1.0 - fnmr)[::-1], thr[::-1]


def auc(genuine, impostor) -> float:
    """REQ-MET-03: área sob a ROC = P(score genuíno > score impostor) (+0,5 nos empates).

    Calculada pela estatística de Mann–Whitney, que é exata e não depende de discretização.
    """
    g, i = _as_arrays(genuine, impostor)
    allv = np.concatenate([g, i])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size, np.float64)
    sorted_v = allv[order]
    # ranks médios para empates
    _, first, counts = np.unique(sorted_v, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1.0
    ranks[order] = np.repeat(avg, counts)
    r_g = ranks[: g.size].sum()
    return float((r_g - g.size * (g.size + 1) / 2.0) / (g.size * i.size))


def tar_at_far(genuine, impostor, far: float) -> dict:
    """REQ-MET-04: TAR no menor limiar com FMR <= far.

    Também informa se a estimativa é estável: com N impostores, FMR = far corresponde a
    far·N falsas aceitações; abaixo de ~10 eventos a estimativa é ruidosa.
    """
    g, i = _as_arrays(genuine, impostor)
    thr, fmr, fnmr = error_curves(g, i)
    ok = np.nonzero(fmr <= far)[0]
    k = int(ok[0])  # sempre existe (em +inf, fmr = 0)
    n_events = far * i.size
    return {
        "far_target": far,
        "tar": float(1.0 - fnmr[k]),
        "threshold": float(thr[k]),
        "fmr_achieved": float(fmr[k]),
        "n_impostor": int(i.size),
        "expected_false_accepts": round(float(n_events), 2),
        "reliable": bool(n_events >= 10),
    }


def verification_report(genuine, impostor, threshold: float | None = None, far_targets=(0.01, 0.001)) -> dict:
    """Bloco de métricas usado por train.py (validação) e evaluate.py (teste)."""
    g, i = _as_arrays(genuine, impostor)
    e, t_eer = eer(g, i)
    out = {
        "n_genuine": int(g.size),
        "n_impostor": int(i.size),
        "eer": e,
        "eer_threshold": t_eer,
        "auc": auc(g, i),
        "genuine_mean": float(g.mean()),
        "impostor_mean": float(i.mean()),
        # separação das distribuições (d-prime), útil para comparar modelos
        "d_prime": float(abs(g.mean() - i.mean()) / np.sqrt(0.5 * (g.var() + i.var()) + 1e-12)),
        "tar_at_far": [tar_at_far(g, i, f) for f in far_targets],
    }
    if threshold is not None:
        fmr, fnmr = fmr_fnmr(g, i, threshold)
        out.update(threshold=float(threshold), fmr=fmr, fnmr=fnmr)
    return out
