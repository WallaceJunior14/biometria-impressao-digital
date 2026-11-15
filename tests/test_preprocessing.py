"""Critérios de aceite da spec 02 (qualidade + pré-processamento), com digitais sintéticas.

A digital sintética é uma elipse com cristas senoidais (período de 9 px ≈ 0,46 mm @ 500 dpi)
sobre fundo branco, nos dois tamanhos de sensor (FVC2004: 640×480, FVC2002: 388×374).
"""
from __future__ import annotations

import numpy as np
import pytest

from fingerprint.preprocessing import crop, preprocess, segment_roi, to_model_input
from fingerprint.utils import load_config, variant_config

CFG = load_config("config.yaml")
SIZE = CFG["preprocessing"]["resize"]["size"]


def make_print(h: int, w: int, center: tuple[int, int], axes=(110, 150), period=9.0, noise=0, seed=0):
    """Digital sintética: cristas escuras senoidais dentro de uma elipse, fundo branco (uint8)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = center
    inside = ((xx - cx) / axes[0]) ** 2 + ((yy - cy) / axes[1]) ** 2 <= 1.0
    ridges = 0.5 + 0.5 * np.cos(2 * np.pi * ((xx - cx) * 0.6 + (yy - cy) * 0.8) / period)
    img = np.full((h, w), 255.0, np.float32)
    img[inside] = 40 + 200 * ridges[inside]
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), inside


# ------------------------------------------------------------------ REQ-PRE-04 / critérios
@pytest.mark.parametrize("hw", [(480, 640), (374, 388)])
def test_output_shape_and_tensor(hw):
    img, _ = make_print(*hw, center=(hw[0] // 2, hw[1] // 2))
    res = preprocess(img, CFG)
    assert res.image.shape == (SIZE, SIZE) and res.image.dtype == np.uint8
    x = to_model_input(res.image, CFG["preprocessing"])
    assert x.shape == (3, SIZE, SIZE) and x.dtype == np.float32
    assert np.isfinite(x).all()


def test_deterministic():  # REQ-PRE-05
    img, _ = make_print(480, 640, center=(240, 320), noise=10)
    a, b = preprocess(img, CFG), preprocess(img.copy(), CFG)
    assert np.array_equal(a.image, b.image)
    assert a.quality == b.quality


# ------------------------------------------------------------------ REQ-PRE-02: ROI
def test_roi_covers_finger_with_small_margin():
    img, inside = make_print(480, 640, center=(250, 300), noise=5)
    mask = segment_roi(img, CFG["preprocessing"]["roi"]).astype(bool)
    recall = (mask & inside).sum() / inside.sum()     # quanto do dedo foi mantido
    precision = (mask & inside).sum() / mask.sum()    # quanto da máscara é dedo (margem é intencional)
    assert recall > 0.98, f"recall = {recall:.2f}"
    assert precision > 0.70, f"precision = {precision:.2f}"


def test_roi_ignores_small_smudge():
    img, inside = make_print(480, 640, center=(200, 320))
    img[420:450, 40:70] = 30  # mancha escura pequena longe do dedo
    mask = segment_roi(img, CFG["preprocessing"]["roi"]).astype(bool)
    assert not mask[420:450, 40:70].any()


# ------------------------------------------------------------------ D-05: escala física preservada
def ridge_period(u8: np.ndarray) -> float:
    """Período dominante das cristas (px) no centro da imagem, via pico do espectro 2D."""
    x = u8.astype(float)[56:168, 56:168]
    x -= x.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(x)))
    c = F.shape[0] // 2
    F[c - 2 : c + 3, c - 2 : c + 3] = 0
    y, xx = np.unravel_index(F.argmax(), F.shape)
    return F.shape[0] / np.hypot(y - c, xx - c)


def test_fixed_window_preserves_ridge_scale():
    """Mesmo período de cristas (mesmos 500 dpi) → mesmo período na entrada da CNN,
    independentemente do sensor (tamanho da imagem) e do tamanho do dedo. O recorte por bbox não garante isso."""
    prints = [
        make_print(480, 640, center=(240, 320), axes=(80, 110))[0],   # dedo pequeno, sensor FVC2004
        make_print(480, 640, center=(240, 320), axes=(130, 170))[0],  # dedo grande, sensor FVC2004
        make_print(374, 388, center=(187, 194), axes=(130, 170))[0],  # dedo grande, sensor FVC2002
    ]
    fixed = [ridge_period(preprocess(p, CFG).image) for p in prints]
    expected = 9.0 * SIZE / CFG["preprocessing"]["crop"]["window_px"]
    assert np.allclose(fixed, expected, rtol=0.08), fixed

    bbox_cfg = variant_config(CFG, "bbox_crop")
    bbox = [ridge_period(preprocess(p, bbox_cfg).image) for p in prints[:2]]
    assert abs(bbox[0] - bbox[1]) / min(bbox) > 0.2, bbox  # escala muda com o tamanho do dedo


def test_window_centered_on_roi():
    img, _ = make_print(480, 640, center=(200, 420))
    mask = segment_roi(img, CFG["preprocessing"]["roi"])
    _, _, (x0, y0, s) = crop(img, mask, CFG["preprocessing"]["crop"])
    assert s == CFG["preprocessing"]["crop"]["window_px"]
    assert abs((x0 + s / 2) - 420) < 10 and abs((y0 + s / 2) - 200) < 10


# ------------------------------------------------------------------ REQ-PRE-03: normalização
def test_normalization_removes_brightness_contrast_differences():
    img, _ = make_print(480, 640, center=(240, 320))
    faint = (255 - (255 - img.astype(np.float32)) * 0.4).astype(np.uint8)  # captura "fraca" (60% menos contraste)
    center = np.s_[72:152, 72:152]  # região interna do dedo
    # Compara a distribuição de intensidades (não pixel a pixel: um deslocamento de 1 px no
    # centroide já muda a fase das cristas).

    def stats(cfg, x):
        r = preprocess(x, cfg).image.astype(float)[center]
        return r.mean(), r.std()

    (ma, sa), (mb, sb) = stats(CFG, img), stats(CFG, faint)
    assert abs(ma - mb) < 8 and 0.9 < sb / sa < 1.1, (ma, mb, sa, sb)

    no_norm = variant_config(CFG, "no_normalization")
    (na, nsa), (nb, nsb) = stats(no_norm, img), stats(no_norm, faint)
    assert nsb / nsa < 0.5 and abs(na - nb) > 40, (na, nb, nsa, nsb)  # sem normalização, diferença persiste


# ------------------------------------------------------------------ REQ-QUAL-01…03: FTA
def test_blank_image_is_fta():
    res = preprocess(np.full((480, 640), 255, np.uint8), CFG)
    assert res.quality.fta and res.image is None
    assert "small_area" in res.quality.fta_reason


def test_tiny_partial_capture_is_fta():
    img, _ = make_print(480, 640, center=(240, 320), axes=(40, 50))  # ≈ 6 300 px < 20 000
    res = preprocess(img, CFG)
    assert res.quality.fta and res.quality.fta_reason == "small_area"


def test_low_contrast_is_fta():
    img, _ = make_print(480, 640, center=(240, 320))
    washed = (230 + (img.astype(np.float32) - 40) / 215 * 20).astype(np.uint8)  # cristas quase brancas
    q = preprocess(washed, CFG).quality
    assert q.fta and "low_contrast" in q.fta_reason


def test_good_print_is_not_fta():
    img, _ = make_print(480, 640, center=(240, 320))
    assert not preprocess(img, CFG).quality.fta


# ------------------------------------------------------------------ variantes de ablação (spec 08)
@pytest.mark.parametrize("variant", ["full", "no_normalization", "no_roi", "bbox_crop"])
def test_all_ablation_variants_run(variant):
    img, _ = make_print(374, 388, center=(187, 194))
    res = preprocess(img, variant_config(CFG, variant))
    assert res.image is not None and res.image.shape == (SIZE, SIZE)
