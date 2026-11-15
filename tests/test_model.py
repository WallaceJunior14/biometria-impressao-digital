"""Critérios de aceite da spec 03 (modelo, ArcFace, augmentação, scoring). Pulado se não houver PyTorch."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from fingerprint.augment import augment  # noqa: E402
from fingerprint.engine import score_pairs  # noqa: E402
from fingerprint.losses import ArcFaceHead  # noqa: E402
from fingerprint.model import build_model, count_parameters, load_checkpoint, save_checkpoint  # noqa: E402
from fingerprint.utils import load_config  # noqa: E402

CFG = load_config("config.yaml")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(CFG, pretrained=False).eval()


def test_embedding_shape_and_unit_norm(model):  # REQ-MOD-01
    with torch.no_grad():
        e = model(torch.randn(4, 3, 224, 224))
    assert e.shape == (4, CFG["model"]["embedding_dim"])
    assert torch.allclose(e.norm(dim=1), torch.ones(4), atol=1e-5)


def test_parameter_count_efficientnet_b0(model):
    n = count_parameters(model)["total"]
    assert 4.0e6 < n < 4.5e6  # EfficientNet-B0 sem classificador (~4,0 M) + cabeça 1280×256


def test_freeze_and_unfreeze(model):  # REQ-TRN-03
    model.freeze(3)
    frozen = count_parameters(model)
    assert frozen["trainable"] < frozen["total"]
    model.train()
    assert not model.backbone.bn1.training  # BN congelada fica em eval
    assert model.head.training
    model.unfreeze()
    assert count_parameters(model)["trainable"] == frozen["total"]
    model.eval()


def test_checkpoint_has_no_arcface_and_roundtrips(model, tmp_path):  # REQ-MOD-02
    p = tmp_path / "best.pt"
    mb = save_checkpoint(p, model, {"epoch": 1})
    assert 10 < mb < 25
    sd = torch.load(p, weights_only=False)["state_dict"]
    assert not any("weight" == k or k.startswith("arc") for k in sd)
    m2, meta = load_checkpoint(p, CFG)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), m2(x), atol=1e-6)
    assert meta["epoch"] == 1


def test_arcface_margin_penalizes_true_class():
    torch.manual_seed(0)
    head = ArcFaceHead(8, 3, scale=30.0, margin=0.5)
    emb = torch.nn.functional.normalize(head.weight.detach().clone(), dim=1)  # cada emb = centro da sua classe
    y = torch.arange(3)
    logits = head.logits(emb, y)
    # cos(θ=0 + m) · s; tolerância cobre o clamp(1-1e-7) que evita NaN no gradiente (sen θ ≈ 4,5e-4)
    assert torch.allclose(logits.diagonal(), torch.full((3,), 30.0 * np.cos(0.5)), atol=0.02)
    assert (logits.diagonal() < 30.0 * 0.999).all()  # margem aplicada à classe correta
    loss, acc = head(emb, y)
    assert acc.item() == 1.0 and loss.item() > 0


def test_arcface_trains_toy_problem():
    torch.manual_seed(0)
    emb = torch.nn.Parameter(torch.randn(30, 16))
    y = torch.arange(30) % 3
    head = ArcFaceHead(16, 3)
    opt = torch.optim.Adam([emb, *head.parameters()], lr=0.05)
    first = None
    for _ in range(100):
        loss, acc = head(emb, y)
        first = first or loss.item()
        opt.zero_grad(), loss.backward(), opt.step()
    assert loss.item() < 0.2 * first and acc.item() == 1.0


def test_augment_is_reproducible_and_keeps_shape():
    img = (np.random.default_rng(0).random((224, 224)) * 255).astype(np.uint8)
    acfg = CFG["training"]["augmentation"]
    a = augment(img, acfg, np.random.default_rng(1))
    b = augment(img, acfg, np.random.default_rng(1))
    c = augment(img, acfg, np.random.default_rng(2))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_score_pairs_cosine_and_columns():  # REQ-MAT-01/02
    e = {"a": np.array([1.0, 0.0]), "b": np.array([1.0, 0.0]), "c": np.array([0.0, 1.0])}
    pairs = pd.DataFrame({"amostra_1": ["a", "a", "a"], "amostra_2": ["b", "c", "x"],
                          "tipo": ["genuine", "impostor", "impostor"]})
    s = score_pairs(pairs, e)
    assert list(s.columns) == ["amostra_1", "amostra_2", "tipo", "score"]
    assert s["score"].tolist() == [1.0, 0.0]  # par com "x" (sem embedding/FTA) descartado
