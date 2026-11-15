"""Pré-processamento padronizado de impressão digital (spec 02: REQ-PRE-01…05).

    dado bruto → escala de cinza → controle de qualidade/ROI → recorte → normalização → resize 224 → tensor 3×224×224

Tudo é determinístico (sem aleatoriedade); augmentações ficam só no treino (spec 03).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .quality import QualityReport, assess_quality

BG_RAW = 255     # fundo do sensor óptico (branco)


# --------------------------------------------------------------------------- E/S
def load_gray(path: str | Path) -> np.ndarray:
    """Lê como uint8 em escala de cinza. Usa imdecode para suportar caminhos com acentos no Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"não foi possível ler a imagem: {path}")
    return to_gray(img)


def save_png(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"falha ao codificar {path}")
    buf.tofile(str(path))


# --------------------------------------------------------------------------- etapas
def to_gray(img: np.ndarray) -> np.ndarray:
    """REQ-PRE-01: escala de cinza uint8."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def segment_roi(gray: np.ndarray, roi_cfg: dict) -> np.ndarray:
    """REQ-PRE-02: máscara da impressão digital por variância de blocos (1 = digital).

    Um bloco é foreground se tem textura (desvio-padrão alto) e não é quase branco.
    Depois: fechamento/abertura, maior componente conexo, preenchimento de buracos,
    suavização do contorno e dilatação de `margin_px`.
    """
    h, w = gray.shape
    if roi_cfg.get("method", "block_variance") == "none":
        return np.ones((h, w), np.uint8)

    b = int(roi_cfg["block_size"])
    f = gray.astype(np.float32) / 255.0
    H, W = h // b, w // b
    blocks = f[: H * b, : W * b].reshape(H, b, W, b)
    bstd, bmean = blocks.std(axis=(1, 3)), blocks.mean(axis=(1, 3))
    m = ((bstd > roi_cfg["std_threshold"]) & (bmean < roi_cfg["max_block_mean"])).astype(np.uint8)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), np.uint8)
    m = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = cv2.drawContours(np.zeros_like(m), contours, -1, 1, thickness=-1)

    full = np.zeros((h, w), np.uint8)
    full[: H * b, : W * b] = cv2.resize(m, (W * b, H * b), interpolation=cv2.INTER_NEAREST)
    # contorno suave (remove o "serrilhado" dos blocos) + margem
    full = (cv2.GaussianBlur(full.astype(np.float32), (2 * b + 1, 2 * b + 1), 0) > 0.5).astype(np.uint8)
    margin = int(roi_cfg.get("margin_px", 0))
    if margin > 0:
        full = cv2.dilate(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    return full


def _crop_padded(img: np.ndarray, x0: int, y0: int, size: int, pad_value: int) -> np.ndarray:
    """Recorta a janela [y0:y0+size, x0:x0+size], preenchendo com `pad_value` o que sair da imagem."""
    h, w = img.shape
    top, left = max(0, -y0), max(0, -x0)
    bottom, right = max(0, y0 + size - h), max(0, x0 + size - w)
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
    return padded[y0 + top : y0 + top + size, x0 + left : x0 + left + size]


def crop(gray: np.ndarray, mask: np.ndarray, crop_cfg: dict) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Recorta uma janela quadrada em torno da ROI. Retorna (gray, mask, (x0, y0, lado)).

    fixed_window – janela de `window_px` centrada no centroide da ROI. Como as duas bases têm
                   500 dpi, isso preserva a escala física (distância entre cristas) entre sensores.
    bbox         – caixa da ROI expandida para quadrado (escala varia com o tamanho do dedo).
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        ys, xs = np.array([gray.shape[0] // 2]), np.array([gray.shape[1] // 2])
    if crop_cfg.get("mode", "fixed_window") == "fixed_window":
        size = int(crop_cfg["window_px"])
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
    else:  # bbox
        x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()
        size = int(max(x_max - x_min, y_max - y_min)) + 1
        cx, cy = int((x_min + x_max) // 2), int((y_min + y_max) // 2)
    x0, y0 = cx - size // 2, cy - size // 2
    return (
        _crop_padded(gray, x0, y0, size, BG_RAW),
        _crop_padded(mask, x0, y0, size, 0),
        (x0, y0, size),
    )


def normalize(gray: np.ndarray, mask: np.ndarray, norm_cfg: dict) -> np.ndarray:
    """REQ-PRE-03: normalização de intensidade dentro da ROI, devolvendo uint8.

    Em todos os modos, o que está fora da ROI vira branco (255) ANTES da normalização, o que remove
    manchas e resíduos fora do dedo. A normalização (estilo Hong et al., 1998) é aplicada ao recorte
    inteiro com a média/desvio da ROI, então o fundo vira o "branco normalizado" de cada imagem e não
    surge borda artificial com o formato da máscara. A pequena variação do tom de fundo entre imagens
    é neutralizada no treino por jitter de brilho/contraste (spec 03).

    mean_var – z-score com média/desvio calculados só na ROI, recortado em ±clip_sigma e mapeado
               para [0,255]. Remove diferenças de brilho/contraste entre sensores e capturas.
    clahe    – equalização adaptativa (CLAHE) seguida do mesmo z-score.
    none     – sem normalização (ablação): cinza original.
    """
    method = norm_cfg.get("method", "mean_var")
    m = mask.astype(bool)
    gray = gray.copy()
    gray[~m] = BG_RAW
    if method == "none":
        return gray
    if method == "clahe":
        tile = int(norm_cfg.get("clahe_tile", 8))
        gray = cv2.createCLAHE(clipLimit=float(norm_cfg["clahe_clip"]), tileGridSize=(tile, tile)).apply(gray)
    elif method != "mean_var":
        raise ValueError(f"normalization.method desconhecido: {method!r}")

    f = gray.astype(np.float32) / 255.0
    roi = f[m] if m.any() else f.ravel()
    mu, sd = float(roi.mean()), float(roi.std())
    c = float(norm_cfg.get("clip_sigma", 3.0))
    z = np.clip((f - mu) / max(sd, 1e-6), -c, c)
    return np.round(z / c * 127.5 + 127.5).astype(np.uint8)


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """REQ-PRE-04: redimensiona a janela quadrada para size×size (INTER_AREA evita aliasing das cristas)."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def to_model_input(img_u8: np.ndarray, pcfg: dict) -> np.ndarray:
    """REQ-PRE-04: uint8 (224×224) → float32 (3×224×224) com normalização ImageNet."""
    x = img_u8.astype(np.float32) / 255.0
    if pcfg.get("to_three_channels", True):
        x = np.repeat(x[None], 3, axis=0)
        mean = np.asarray(pcfg["imagenet_mean"], np.float32)[:, None, None]
        std = np.asarray(pcfg["imagenet_std"], np.float32)[:, None, None]
        x = (x - mean) / std
    else:
        x = x[None]
    return np.ascontiguousarray(x, dtype=np.float32)


# --------------------------------------------------------------------------- pipeline completo
@dataclass
class PreprocessResult:
    image: np.ndarray | None          # uint8 size×size (None se não houver ROI)
    quality: QualityReport
    crop_box: tuple[int, int, int] | None = None
    stages: dict[str, np.ndarray] = field(default_factory=dict)  # só se keep_stages=True (figuras)


def preprocess(raw: np.ndarray, cfg: dict, keep_stages: bool = False) -> PreprocessResult:
    """Executa o pipeline inteiro sobre uma imagem bruta (já carregada)."""
    pcfg = cfg["preprocessing"]
    gray = to_gray(raw)
    mask = segment_roi(gray, pcfg["roi"])
    quality = assess_quality(gray, mask, cfg["quality"])
    stages: dict[str, np.ndarray] = {}
    if keep_stages:
        stages.update(raw=gray, mask=mask)

    if quality.foreground_px == 0:
        return PreprocessResult(image=None, quality=quality, stages=stages)

    g_crop, m_crop, box = crop(gray, mask, pcfg["crop"])
    norm = normalize(g_crop, m_crop, pcfg["normalization"])
    final = resize(norm, int(pcfg["resize"]["size"]))
    if keep_stages:
        stages.update(crop=g_crop, crop_mask=m_crop, normalized=norm, final=final)
    return PreprocessResult(image=final, quality=quality, crop_box=box, stages=stages)
