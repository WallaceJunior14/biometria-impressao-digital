"""Figuras para o artigo e a apresentação (specs 02, 05, 07, 09).

Todas as figuras são legíveis em escala de cinza (o artigo pode ser impresso).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PIPELINE_COLUMNS = [
    ("raw", "1. Bruta + ROI"),
    ("mask", "2. Máscara ROI"),
    ("crop", "3. Recorte (janela)"),
    ("normalized", "4. Normalizada"),
    ("final", "5. Entrada CNN 224×224"),
]


def _overlay_roi(gray: np.ndarray, mask: np.ndarray, box: tuple[int, int, int] | None) -> np.ndarray:
    """Imagem bruta com o contorno da ROI (tracejado escuro/claro) e a janela de recorte."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, (220, 30, 30), 3)
    if box is not None:
        x0, y0, s = box
        cv2.rectangle(rgb, (x0, y0), (x0 + s, y0 + s), (30, 60, 220), 2)
    return rgb


def plot_training(history, out_path: str | Path, title: str = "") -> Path:
    """Curvas de treino: loss ArcFace (treino) e EER/AUC de validação por época (REQ-TRN-06)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(history["epoch"], history["train_loss"], "k-o", ms=3, label="loss ArcFace (treino)")
    a1.set_xlabel("época"), a1.set_ylabel("loss"), a1.grid(alpha=0.3)
    a1b = a1.twinx()
    a1b.plot(history["epoch"], history["train_acc"], color="0.55", ls="--", label="acurácia (treino)")
    a1b.set_ylabel("acurácia"), a1b.set_ylim(0, 1)
    a2.plot(history["epoch"], 100 * history["val_eer"], "k-o", ms=3, label="EER validação")
    best = history["val_eer"].idxmin()
    a2.axvline(history.loc[best, "epoch"], color="0.5", ls=":", label=f"melhor época ({history.loc[best, 'epoch']})")
    a2.set_xlabel("época"), a2.set_ylabel("EER (%)"), a2.grid(alpha=0.3), a2.legend(fontsize=8)
    if "unfrozen" in history:
        first = history.index[history["unfrozen"]].min() if history["unfrozen"].any() else None
        if first is not None:
            for ax in (a1, a2):
                ax.axvspan(history["epoch"].min() - 0.5, history.loc[first, "epoch"] - 0.5, color="0.9", zorder=0)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pipeline(items: list[tuple[str, object]], out_path: str | Path, title: str = "") -> Path:
    """`items` = [(nome_amostra, PreprocessResult com stages)] → grade amostras × etapas."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(items)
    fig, axes = plt.subplots(n, len(PIPELINE_COLUMNS), figsize=(3.0 * len(PIPELINE_COLUMNS), 3.0 * n), squeeze=False)
    for row, (sample, res) in enumerate(items):
        st = res.stages
        for col, (key, label) in enumerate(PIPELINE_COLUMNS):
            ax = axes[row, col]
            if key == "raw":
                ax.imshow(_overlay_roi(st["raw"], st["mask"], res.crop_box))
            elif key in st:
                ax.imshow(st[key] * (255 if key == "mask" else 1), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(label, fontsize=10)
            if col == 0:
                ax.set_ylabel(sample, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- verificação (spec 05: REQ-MET-08)
# Cada curva = (rótulo, scores genuínos, scores impostores). Estilos de linha distintos garantem
# leitura em escala de cinza quando há mais de uma curva (ex.: as 3 seeds).
_STYLES = [("k", "-"), ("0.35", "--"), ("0.55", "-."), ("0.2", ":"), ("0.65", (0, (5, 1, 1, 1)))]


def _save(fig, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc(curves: list[tuple[str, np.ndarray, np.ndarray]], out_path: str | Path, title: str = "",
             far_marks: tuple[float, ...] = (0.01, 0.001)) -> Path:
    """ROC com FAR em escala log (a região de FAR baixo é a que importa em biometria)."""
    from .metrics import auc, roc_curve

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    floor = 1.0
    for k, (label, g, i) in enumerate(curves):
        far, tar, _ = roc_curve(g, i)
        floor = min(floor, 1.0 / len(i))
        c, ls = _STYLES[k % len(_STYLES)]
        ax.plot(np.maximum(far, 1.0 / len(i)), tar, color=c, ls=ls, lw=1.6, label=f"{label} (AUC {auc(g, i):.4f})")
    for f in far_marks:
        ax.axvline(f, color="0.75", lw=0.8, ls=":")
        ax.text(f, 0.02, f" FAR={100 * f:g}%", fontsize=7, color="0.4", rotation=90, va="bottom")
    ax.set_xscale("log"), ax.set_xlim(floor, 1.0), ax.set_ylim(0, 1.005)
    ax.set_xlabel("FAR / FMR (escala log)"), ax.set_ylabel("TAR = 1 − FNMR")
    ax.grid(alpha=0.3, which="both"), ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Curva ROC" + (f"\n{title}" if title else ""), fontsize=9)
    return _save(fig, out_path)


def plot_det(curves: list[tuple[str, np.ndarray, np.ndarray]], out_path: str | Path, title: str = "",
             operating_points: list[tuple[str, float, float]] | None = None) -> Path:
    """DET (FNMR × FMR em eixos de desvio normal), com o ponto de EER e pontos de operação (FMR, FNMR)."""
    from scipy.stats import norm

    from .metrics import eer, error_curves

    ticks = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8])
    lo, hi = 0.0005, 0.9
    z = lambda p: norm.ppf(np.clip(p, lo, hi))  # noqa: E731
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for k, (label, g, i) in enumerate(curves):
        _, fmr, fnmr = error_curves(g, i)
        e, _ = eer(g, i)
        c, ls = _STYLES[k % len(_STYLES)]
        ax.plot(z(fmr), z(fnmr), color=c, ls=ls, lw=1.6, label=f"{label} (EER {100 * e:.2f}%)")
        ax.plot(z(e), z(e), "o", mfc="white", mec=c, ms=6)
    for label, fmr_v, fnmr_v in operating_points or []:
        ax.plot(z(fmr_v), z(fnmr_v), "kx", ms=8, mew=1.8, label=label)
    ax.plot([z(lo), z(hi)], [z(lo), z(hi)], color="0.8", lw=0.8, ls="--")
    ax.set_xticks(z(ticks)), ax.set_yticks(z(ticks))
    lbl = [f"{100 * t:g}" for t in ticks]
    ax.set_xticklabels(lbl, fontsize=8), ax.set_yticklabels(lbl, fontsize=8)
    ax.set_xlim(z(lo), z(hi)), ax.set_ylim(z(lo), z(hi))
    ax.set_xlabel("FMR (%)"), ax.set_ylabel("FNMR (%)")
    ax.grid(alpha=0.3), ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("Curva DET" + (f"\n{title}" if title else ""), fontsize=9)
    return _save(fig, out_path)


def plot_distributions(genuine: np.ndarray, impostor: np.ndarray, threshold: float, out_path: str | Path,
                       title: str = "", threshold_label: str = "τ (validação)",
                       reference_threshold: float | None = None,
                       reference_label: str = "τ EER destino (só ref.)") -> Path:
    """§15: histogramas normalizados genuíno × impostor com a linha vertical no threshold congelado.

    Genuíno = barras escuras sólidas, impostor = contorno hachurado: distinguíveis em escala de cinza.
    """
    from .metrics import eer, fmr_fnmr

    g, i = np.asarray(genuine), np.asarray(impostor)
    lo = min(g.min(), i.min(), threshold, reference_threshold if reference_threshold is not None else threshold)
    hi = max(g.max(), i.max(), threshold, reference_threshold if reference_threshold is not None else threshold)
    bins = np.linspace(lo - 0.02, hi + 0.02, 70)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(i, bins=bins, density=True, histtype="stepfilled", facecolor="white", edgecolor="0.35",
            hatch="////", lw=1.0, label=f"impostor (n={len(i):,})".replace(",", "."))
    ax.hist(g, bins=bins, density=True, histtype="stepfilled", color="0.15", alpha=0.75,
            label=f"genuíno (n={len(g):,})".replace(",", "."))
    fmr, fnmr = fmr_fnmr(g, i, threshold)
    ax.axvline(threshold, color="k", ls="--", lw=1.6,
               label=f"{threshold_label} = {threshold:.4f}\nFMR {100 * fmr:.2f}% · FNMR {100 * fnmr:.2f}%")
    if reference_threshold is not None:
        e_ref, _ = eer(g, i)
        ax.axvline(reference_threshold, color="0.45", ls=":", lw=1.4,
                   label=f"{reference_label} = {reference_threshold:.4f} (EER {100 * e_ref:.2f}%)")
    ax.set_xlabel("score (similaridade de cosseno)"), ax.set_ylabel("densidade")
    ax.grid(alpha=0.3), ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Distribuição dos scores" + (f"\n{title}" if title else ""), fontsize=9)
    return _save(fig, out_path)



# --------------------------------------------------------------------------- robustez (spec 07: REQ-ROB-06)
def plot_robustness_curves(summary_rows: list[dict], out_path: str | Path) -> Path:
    """EER, FNMR (@τ) e FMR (@τ) × nível de degradação para blur e rotação (média ± DP das 3 seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    specs = [
        ("gaussian_blur", "Blur gaussiano na imagem bruta (σ em pixels)"),
        ("rotation", "Rotação na imagem bruta (|ângulo| em graus)"),
    ]
    for ax, (kind, title) in zip(axes, specs):
        rows = [r for r in summary_rows if r["perturbation"] == kind]
        xs = list(range(len(rows)))
        xlabels = [f"{r['level']}\n({r['param_label']})" for r in rows]
        for key, label, color, ls, marker in [
            ("eer", "EER", "k", "-", "o"),
            ("fnmr", "FNMR (@τ congelado)", "0.25", "--", "s"),
            ("fmr", "FMR (@τ congelado)", "0.55", ":", "^"),
        ]:
            means = [100 * r[key]["mean"] for r in rows]
            stds = [100 * r[key]["std"] for r in rows]
            ax.errorbar(xs, means, yerr=stds, color=color, ls=ls, marker=marker, ms=5,
                        lw=1.6, capsize=3, label=label)
        ax.set_xticks(xs), ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_xlabel("nível de degradação (só probe / amostra_2)")
        ax.set_title(title, fontsize=9.5)
        ax.grid(alpha=0.3), ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("taxa de erro (%) — média ± DP (3 seeds)")
    fig.suptitle("Experimento D — Robustez a Blur e Rotação (FVC2004 DB1 / test, galeria limpa × probe degradado)",
                 fontsize=10.5)
    return _save(fig, out_path)


def plot_robustness_examples(examples: list[dict], out_path: str | Path, sample_name: str = "") -> Path:
    """Grade visual: 2 perturbações × 4 níveis (imagem bruta perturbada + entrada CNN 224×224)."""
    # 4 linhas: blur bruta, blur 224x224, rotação bruta, rotação 224x224; 4 colunas: original, low, medium, high
    blur = [e for e in examples if e["perturbation"] == "gaussian_blur"]
    rot = [e for e in examples if e["perturbation"] == "rotation"]
    fig, axes = plt.subplots(4, 4, figsize=(10.5, 9.6))
    row_defs = [
        (blur, "raw", "Blur — bruta"),
        (blur, "final", "Blur — pré-proc. 224×224"),
        (rot, "raw", "Rotação — bruta"),
        (rot, "final", "Rotação — pré-proc. 224×224"),
    ]
    for r, (items, key, row_label) in enumerate(row_defs):
        for c, item in enumerate(items):
            ax = axes[r, c]
            ax.imshow(item[key], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            if r in (0, 2):
                q = item["quality"]
                fta_tag = " [FTA-QC]" if q.fta else ""
                ax.set_title(f"{item['level']} ({item['param_label']})\nstd_ROI={q.roi_std:.2f}{fta_tag}", fontsize=8.5)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9)
    fig.suptitle(f"Exemplos visuais dos 4 níveis de degradação — amostra {sample_name} (FVC2004 DB1 / test)",
                 fontsize=10.5)
    return _save(fig, out_path)



# --------------------------------------------------------------------------- análise de erros + Grad-CAM (spec 09)
def _overlay_gradcam(gray_224: np.ndarray, cam_224: np.ndarray) -> np.ndarray:
    """Sobrepõe o mapa Grad-CAM (`cam_224` ∈ [0, 1]) com contornos de isonível e mapa de calor."""
    base = cv2.cvtColor(gray_224, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    cmap = plt.get_cmap("inferno")(np.clip(cam_224, 0.0, 1.0))[..., :3]
    blend = np.clip(0.55 * base + 0.45 * cmap, 0.0, 1.0)
    out = (blend * 255).astype(np.uint8)
    # Contorno das regiões mais ativas (cam >= 0,65) para leitura também em P&B
    mask_hi = (cam_224 >= 0.65).astype(np.uint8)
    contours, _ = cv2.findContours(mask_hi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return out


def plot_error_pair(case: dict, out_path: str | Path) -> Path:
    """REQ-ERR-02, REQ-ERR-05: figura individual de um caso de erro (2 brutas + 2 pré-proc. + 2 Grad-CAM)."""
    fig, axes = plt.subplots(1, 6, figsize=(13.8, 2.7))
    s1, s2 = case["sample_1"], case["sample_2"]
    cols = [
        (_overlay_roi(s1["raw"], s1["mask"], s1["crop_box"]),
         f"1. Bruta {s1['name']}\nfg={100 * s1['fg_frac']:.1f}% ({s1['foreground_px']} px)", None),
        (s1["final"], f"2. Pré-proc. {s1['name']}\nstd_ROI={s1['roi_std']:.2f}", "gray"),
        (_overlay_gradcam(s1["final"], s1["gradcam"]), f"3. Grad-CAM {s1['name']}", None),
        (_overlay_roi(s2["raw"], s2["mask"], s2["crop_box"]),
         f"4. Bruta {s2['name']}\nfg={100 * s2['fg_frac']:.1f}% ({s2['foreground_px']} px)", None),
        (s2["final"], f"5. Pré-proc. {s2['name']}\nstd_ROI={s2['roi_std']:.2f}", "gray"),
        (_overlay_gradcam(s2["final"], s2["gradcam"]), f"6. Grad-CAM {s2['name']}", None),
    ]
    for ax, (img, title, cmap) in zip(axes, cols):
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(title, fontsize=8)
    kind_lbl = "FALSO MATCH (impostor aceito)" if case["error_type"] == "FM" else "FALSO NON-MATCH (genuíno rejeitado)"
    fig.suptitle(
        f"{case['exp']} — {kind_lbl} #{case['rank']}: {s1['name']} × {s2['name']} | "
        f"score = {case['score']:.4f} vs τ = {case['threshold']:.4f} (Δ = {case['score'] - case['threshold']:+.4f})",
        fontsize=9.5,
    )
    return _save(fig, out_path)


def plot_error_grid(cases: list[dict], out_path: str | Path, title: str = "") -> Path:
    """Prancha com os 3 casos (3 linhas × 6 colunas) para inclusão direta no artigo."""
    n = len(cases)
    fig, axes = plt.subplots(n, 6, figsize=(13.8, 2.55 * n), squeeze=False)
    for r, case in enumerate(cases):
        s1, s2 = case["sample_1"], case["sample_2"]
        cols = [
            (_overlay_roi(s1["raw"], s1["mask"], s1["crop_box"]),
             f"{s1['name']} bruta\nfg={100 * s1['fg_frac']:.0f}% · std={s1['roi_std']:.2f}", None),
            (s1["final"], f"{s1['name']} 224×224", "gray"),
            (_overlay_gradcam(s1["final"], s1["gradcam"]), f"{s1['name']} Grad-CAM", None),
            (_overlay_roi(s2["raw"], s2["mask"], s2["crop_box"]),
             f"{s2['name']} bruta\nfg={100 * s2['fg_frac']:.0f}% · std={s2['roi_std']:.2f}", None),
            (s2["final"], f"{s2['name']} 224×224", "gray"),
            (_overlay_gradcam(s2["final"], s2["gradcam"]), f"{s2['name']} Grad-CAM", None),
        ]
        for c, (img, col_title, cmap) in enumerate(cols):
            ax = axes[r, c]
            if cmap:
                ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
            else:
                ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(col_title, fontsize=8)
        axes[r, 0].set_ylabel(
            f"#{case['rank']} ({case['error_type']})\nscore={case['score']:.4f}\nτ={case['threshold']:.4f}",
            fontsize=8.5,
        )
    if title:
        fig.suptitle(title, fontsize=10.5)
    return _save(fig, out_path)
