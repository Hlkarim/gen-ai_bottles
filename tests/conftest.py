"""Shared fixtures: a tiny fake MVTec-like category. Never uses real data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import make_splits, save_splits  # noqa: E402

N_TRAIN_GOOD = 20
N_TEST_GOOD = 6
DEFECTS = {"crack": 8, "stain": 8}
SIZE = 64


def _img(rng: np.random.Generator, defect: bool) -> tuple[Image.Image, Image.Image | None]:
    base = np.full((SIZE, SIZE, 3), 180, np.uint8)
    base += rng.integers(0, 20, base.shape, dtype=np.uint8)
    mask = None
    if defect:
        m = np.zeros((SIZE, SIZE), np.uint8)
        y, x = rng.integers(8, SIZE - 24, 2)
        m[y : y + 12, x : x + 12] = 255
        base[m > 0] = rng.integers(0, 60, 3, dtype=np.uint8)
        mask = Image.fromarray(m)
    return Image.fromarray(base), mask


@pytest.fixture()
def fake_category(tmp_path: Path) -> Path:
    """data/bottle-like folder with train/good, test/good, test/<defect>, ground_truth."""
    return make_fake_category(tmp_path)


def make_fake_category(base: Path) -> Path:
    """Build the fake category under ``base/data/fake`` (plain function, usable from module fixtures)."""
    rng = np.random.default_rng(0)
    root = base / "data" / "fake"
    for i in range(N_TRAIN_GOOD):
        p = root / "train" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        _img(rng, False)[0].save(p)
    for i in range(N_TEST_GOOD):
        p = root / "test" / "good" / f"{i:03d}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        _img(rng, False)[0].save(p)
    for d, n in DEFECTS.items():
        for i in range(n):
            img, mask = _img(rng, True)
            p = root / "test" / d / f"{i:03d}.png"
            mp = root / "ground_truth" / d / f"{i:03d}_mask.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            mp.parent.mkdir(parents=True, exist_ok=True)
            img.save(p)
            mask.save(mp)
    return root


@pytest.fixture()
def fake_splits(fake_category: Path) -> dict:
    """Frozen splits for the fake category (k_shot=2), also saved next to the data."""
    splits = make_splits(fake_category, seed=0, k_shot=2)
    save_splits(splits, fake_category.parent / "splits.json")
    return splits
