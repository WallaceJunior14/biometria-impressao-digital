"""Augmentação de treino sobre as imagens 224×224 do cache (spec 03: REQ-TRN-02).

Só é usada em train.py. Cada transformação simula uma variação real de aquisição:
  rotação / translação / escala → posicionamento do dedo no sensor
  random erasing                → captura parcial
  blur gaussiano                → dedo úmido / fora de foco
  brilho / contraste            → pressão e condição da pele (e neutraliza o tom de fundo, D-06)
"""
from __future__ import annotations

import cv2
import numpy as np


def background_value(img: np.ndarray) -> int:
    """Tom do fundo = mediana da borda (a janela de 400 px tem fundo nas bordas na maioria das imagens)."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return int(np.median(border))


def augment(img: np.ndarray, acfg: dict, rng: np.random.Generator) -> np.ndarray:
    """uint8 H×W → uint8 H×W aumentado (estocástico, controlado por `rng`)."""
    h, w = img.shape
    bg = background_value(img)

    angle = rng.uniform(-acfg["rotation_deg"], acfg["rotation_deg"])
    scale = rng.uniform(*acfg["scale"])
    tx, ty = rng.uniform(-acfg["translate"], acfg["translate"], size=2) * (w, h)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)

    if rng.random() < acfg.get("gaussian_blur_p", 0.0):
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.5, 1.5))

    b, c = acfg.get("brightness", 0.0), acfg.get("contrast", 0.0)
    if b or c:
        f = out.astype(np.float32)
        f = (f - 128.0) * rng.uniform(1 - c, 1 + c) + 128.0 + rng.uniform(-b, b) * 255.0
        out = np.clip(f, 0, 255).astype(np.uint8)

    if rng.random() < acfg.get("random_erasing_p", 0.0):
        # apaga uma faixa a partir de uma borda (captura parcial é tipicamente lateral/inferior)
        side = rng.integers(4)
        frac = rng.uniform(0.15, 0.35)
        bg2 = background_value(out)
        if side == 0:
            out[: int(h * frac)] = bg2
        elif side == 1:
            out[h - int(h * frac):] = bg2
        elif side == 2:
            out[:, : int(w * frac)] = bg2
        else:
            out[:, w - int(w * frac):] = bg2
    return out
