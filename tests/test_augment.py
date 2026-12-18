"""Tests for the cheap baselines (copy-paste, augmentation) and shared geometry helpers."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.augment import (
    generate_augment_defects,
    generate_copypaste_defects,
    transform_pair,
)
from src.config import IMAGE_SIZE
from src.data import LeakageError, Record, records

KEYS = {"path", "family", "defect", "seed", "steps", "strength", "guidance", "temperature",
        "source_normal", "source_defect", "mask_path", "sha256", "label", "effective_steps"}


@pytest.fixture()
def recs(fake_splits):
    return records(fake_splits, "train", 0)[:5], records(fake_splits, "train_defect", 1)


def _run(kind, cat, splits, recs, out, seed=3, n=3):
    normals, defects = recs
    if kind == "copypaste":
        return generate_copypaste_defects(normals, defects, cat, n, seed, out, splits)
    return generate_augment_defects(defects, cat, n, seed, out, splits)


def _pix(tmp_path, e):
    return np.asarray(Image.open(tmp_path / e["path"]))


# G2
def test_transform_pair_image_follows_mask() -> None:
    img = np.zeros((40, 40, 3), np.uint8)
    mask = np.zeros((40, 40), bool)
    mask[10:20, 5:25] = True
    img[mask] = 200
    for s in range(20):
        out_img, out_mask = transform_pair(img, mask, np.random.default_rng(s), 64)
        assert out_mask.any() and out_img.shape == (64, 64, 3)
        assert out_img[out_mask].mean() > 150  # content moved with the mask


@pytest.mark.parametrize("kind", ["copypaste", "augment"])
class TestBaselines:
    # G1, G3
    def test_schema(self, kind, fake_category, fake_splits, recs, tmp_path) -> None:
        for i, e in enumerate(_run(kind, fake_category, fake_splits, recs, tmp_path / "results" / "s")):
            assert set(e) == KEYS and e["family"] == kind and e["label"] == 1
            assert e["steps"] is None and e["strength"] is None and e["guidance"] is None
            assert e["temperature"] is None and e["effective_steps"] is None and e["seed"] == 3 + i
            assert Image.open(tmp_path / e["path"]).size == (IMAGE_SIZE, IMAGE_SIZE)
            assert Image.open(tmp_path / e["mask_path"]).size == (IMAGE_SIZE, IMAGE_SIZE)
            assert (tmp_path / e["source_normal"]).is_file() and (tmp_path / e["source_defect"]).is_file()

    # G2
    def test_determinism(self, kind, fake_category, fake_splits, recs, tmp_path) -> None:
        a = _run(kind, fake_category, fake_splits, recs, tmp_path / "a")
        b = _run(kind, fake_category, fake_splits, recs, tmp_path / "b")
        c = _run(kind, fake_category, fake_splits, recs, tmp_path / "c", seed=4)
        assert [e["sha256"] for e in a] == [e["sha256"] for e in b]
        assert [e["sha256"] for e in a] != [e["sha256"] for e in c]
        for x, y in zip(a, b, strict=True):
            assert np.array_equal(_pix(tmp_path, x), _pix(tmp_path, y))

    # D3
    def test_leakage(self, kind, fake_category, fake_splits, recs, tmp_path) -> None:
        test_rec = records(fake_splits, "test", 0)[0]
        if kind == "copypaste":
            with pytest.raises(LeakageError):
                _run(kind, fake_category, fake_splits, (recs[0] + [test_rec], recs[1]), tmp_path / "o")
        test_def = records(fake_splits, "test", 1)[0]
        with pytest.raises(ValueError):
            _run(kind, fake_category, fake_splits, (recs[0], [test_def]), tmp_path / "o")

    # D4
    def test_mask_rules(self, kind, fake_category, fake_splits, recs, tmp_path) -> None:
        val_defect = records(fake_splits, "val", 1)[0]
        with pytest.raises(ValueError):
            _run(kind, fake_category, fake_splits, (recs[0], [val_defect]), tmp_path / "o")
        no_mask = Record(**{**recs[1][0].__dict__, "mask": None})
        with pytest.raises(ValueError):
            _run(kind, fake_category, fake_splits, (recs[0], [no_mask]), tmp_path / "o")


# G1
def test_augment_source_normal_is_source_defect(fake_category, fake_splits, recs, tmp_path) -> None:
    for e in _run("augment", fake_category, fake_splits, recs, tmp_path / "o"):
        assert e["source_normal"] == e["source_defect"]
        assert (np.asarray(Image.open(tmp_path / e["mask_path"])) > 127).any()
