"""Controle de qualidade e FTA (spec 02: REQ-QUAL-01…03)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class QualityReport:
    foreground_px: int     # área da ROI segmentada (pixels @ 500 dpi)
    roi_mean: float        # intensidade média dentro da ROI, em [0,1]
    roi_std: float         # contraste dentro da ROI, em [0,1]
    global_std: float      # contraste da imagem inteira, em [0,1]
    fta: bool              # falha de aquisição
    fta_reason: str        # "" | "small_area" | "low_contrast" | "small_area+low_contrast"

    def as_dict(self) -> dict:
        return asdict(self)


def assess_quality(gray: np.ndarray, mask: np.ndarray, qcfg: dict) -> QualityReport:
    """Mede a área útil e o contraste e decide FTA pelos limiares de `config.yaml: quality`.

    `gray` é uint8 (H, W); `mask` é uint8/bool (H, W) com 1 = impressão digital.
    """
    f = gray.astype(np.float32) / 255.0
    m = mask.astype(bool)
    fg = int(m.sum())
    roi = f[m] if fg else np.empty(0, np.float32)
    roi_mean = float(roi.mean()) if fg else float("nan")
    roi_std = float(roi.std()) if fg else 0.0

    reasons = []
    if fg < int(qcfg["min_foreground_px"]):
        reasons.append("small_area")
    if roi_std < float(qcfg["min_roi_std"]):
        reasons.append("low_contrast")
    return QualityReport(
        foreground_px=fg,
        roi_mean=round(roi_mean, 4),
        roi_std=round(roi_std, 4),
        global_std=round(float(f.std()), 4),
        fta=bool(reasons),
        fta_reason="+".join(reasons),
    )
