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
