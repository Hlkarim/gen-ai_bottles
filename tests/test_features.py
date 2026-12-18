from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from src.features import FeatureExtractor


def _imgs(n: int = 3) -> list[Image.Image]:
    rng = np.random.default_rng(0)
    return [Image.fromarray(rng.integers(0, 255, (40, 50, 3), dtype=np.uint8)) for _ in range(n)]


def _fx() -> FeatureExtractor:
    torch.manual_seed(0)
    return FeatureExtractor(pretrained=False, image_size=64)


def test_global_shape_dtype():
    f = _fx().global_features(_imgs(3), batch_size=2)
    assert f.shape == (3, 384) and f.dtype == np.float32


def test_patch_shape():
    f = _fx().patch_features(_imgs(3), batch_size=2)
    assert f.shape == (3, 8 * 8, 384) and f.dtype == np.float32


def test_deterministic_and_batch_invariant():
    fx = _fx()
    imgs = _imgs(3)
    a = fx.global_features(imgs, batch_size=3)
    b = fx.global_features(imgs, batch_size=1)
    assert np.allclose(a, b, atol=1e-4)
    assert np.array_equal(fx.patch_features(imgs), fx.patch_features(imgs))


def test_frozen_eval_and_dims():  # F1
    fx = _fx()
    assert not fx.net.training
    assert all(not p.requires_grad for p in fx.net.parameters())
    assert fx.backbone_name == "resnet18" and fx.dim == 384
    assert fx.global_features(_imgs(1)).shape[1] == fx.dim
