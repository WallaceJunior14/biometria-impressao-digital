"""Perturbações para o Experimento D de robustez (spec 07: REQ-ROB-01, REQ-ROB-02, REQ-ROB-05).

Aplicadas à imagem BRUTA (antes do pré-processamento: ROI → recorte 400 px → normalização → 224×224),
simulando degradação real na aquisição:
  - gaussian_blur: dedo úmido, sujeira no prisma ou desenfoque óptico (σ ∈ {0, 1.0, 2.0, 3.5})
  - rotation:      dedo apoiado torto no sensor (ângulo ∈ {0°, ±10°, ±25°, ±45°}, sinal determinístico por amostra)
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from .augment import background_value


def sample_sign(sample: str, seed: int = 42) -> int:
    """REQ-ROB-05: sinal (+1 ou -1) determinístico por amostra a partir da seed do protocolo (42)."""
    digest = hashlib.sha256(f"{seed}:{sample}".encode("utf-8")).digest()
    return 1 if (digest[0] & 1) == 0 else -1


def apply_gaussian_blur(raw: np.ndarray, sigma: float) -> np.ndarray:
    """REQ-ROB-01, REQ-ROB-02: blur gaussiano isotrópico sobre a imagem bruta uint8."""
    sigma = float(sigma)
    if sigma <= 0.0:
        return raw.copy()
    return cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma, sigmaY=sigma)


def apply_rotation(raw: np.ndarray, deg: float, sample: str = "", seed: int = 42,
                   sign: int | None = None) -> tuple[np.ndarray, float]:
    """REQ-ROB-01, REQ-ROB-02, REQ-ROB-05: rotação em torno do centro da imagem bruta.

    Preenche a área externa com a mediana da borda da imagem bruta (tom do fundo do sensor).
    Retorna (imagem_rotacionada, ângulo_com_sinal).
    """
    deg = float(deg)
    if deg == 0.0:
        return raw.copy(), 0.0
    s = sign if sign is not None else sample_sign(sample, seed)
    angle = deg * (1 if s >= 0 else -1)
    h, w = raw.shape[:2]
    bg = background_value(raw if raw.ndim == 2 else raw[..., 0])
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(raw, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
    return out, angle


def perturb_raw(raw: np.ndarray, kind: str, param: float, sample: str = "",
                seed: int = 42) -> tuple[np.ndarray, dict]:
    """Aplica `kind` ∈ {'gaussian_blur', 'rotation'} com parâmetro `param` à imagem bruta."""
    if kind == "gaussian_blur":
        return apply_gaussian_blur(raw, param), {"perturbation": kind, "sigma": float(param)}
    if kind == "rotation":
        img, angle = apply_rotation(raw, param, sample=sample, seed=seed)
        return img, {"perturbation": kind, "abs_deg": float(param), "signed_deg": angle}
    raise ValueError(f"perturbação desconhecida: {kind!r}")
