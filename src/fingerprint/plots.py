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
