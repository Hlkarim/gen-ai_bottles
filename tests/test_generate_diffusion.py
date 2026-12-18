"""Tests for diffusion-based defect generation (fake pipeline, no network)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import IMAGE_SIZE
from src.data import LeakageError, Record, records
from src.generate_diffusion import DiffusionConfig, generate_diffusion_defects, transform_mask

CFG = DiffusionConfig(steps=3, size=64)
KEYS = {"path", "family", "defect", "seed", "steps", "strength", "guidance", "temperature",
        "source_normal", "source_defect", "mask_path", "sha256"}


class FakePipe:
    """Deterministic perturbation of the input image, driven by the generator seed."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, **kw):
        self.calls.append(kw)
        base = torch.from_numpy(np.asarray(kw["image"], dtype=np.float32) / 255.0)
        noise = torch.rand(base.shape, generator=kw["generator"])
        arr = ((base * 0.5 + noise * 0.5) * 255).byte().numpy()
        return SimpleNamespace(images=[Image.fromarray(arr)])


@pytest.fixture()
def recs(fake_splits):
    return records(fake_splits, "train", 0)[:5], records(fake_splits, "train_defect", 1)


def _run(fake_category, fake_splits, recs, out, seed=7, n=3, pipe=None):
    normals, defects = recs
    return generate_diffusion_defects(pipe or FakePipe(), normals, defects, fake_category, n, CFG, seed,
                                      out, fake_splits)


def test_transform_mask_properties() -> None:
    m = np.zeros((40, 40), bool)
    m[5:15, 8:30] = True
    for s in range(30):
        out = transform_mask(m, np.random.default_rng(s), 64)
        assert out.shape == (64, 64) and out.dtype == bool and out.any()
        again = transform_mask(m, np.random.default_rng(s), 64)
        assert np.array_equal(out, again)


def test_transform_mask_empty_raises() -> None:
    with pytest.raises(ValueError):
        transform_mask(np.zeros((8, 8), bool), np.random.default_rng(0), 16)


def test_schema_and_files(fake_category, fake_splits, recs, tmp_path) -> None:
    out = tmp_path / "results" / "synthetic"
    pipe = FakePipe()
    entries = _run(fake_category, fake_splits, recs, out, pipe=pipe)
    assert len(entries) == 3
    for i, e in enumerate(entries):
        assert set(e) == KEYS
        assert e["family"] == "diffusion" and e["seed"] == 7 + i and e["steps"] == 3
        assert e["strength"] == 0.9 and e["temperature"] is None
        assert e["defect"] in {"crack", "stain"}
        p = tmp_path / e["path"]
        assert p.is_file() and Image.open(p).size == (IMAGE_SIZE, IMAGE_SIZE)
        assert Image.open(tmp_path / e["mask_path"]).size == (IMAGE_SIZE, IMAGE_SIZE)
        assert (tmp_path / e["source_normal"]).is_file() and (tmp_path / e["source_defect"]).is_file()
        assert p.name == f"diffusion_{e['defect']}_s7_st3_str0.9_{i:04d}.png"
    call = pipe.calls[0]
    assert call["num_inference_steps"] == 3 and call["image"].size == (64, 64)
    assert call["negative_prompt"] == CFG.negative_prompt
    assert "crack" in call["prompt"] or "stain" in call["prompt"]


def test_determinism(fake_category, fake_splits, recs, tmp_path) -> None:
    a = _run(fake_category, fake_splits, recs, tmp_path / "a")
    b = _run(fake_category, fake_splits, recs, tmp_path / "b")
    c = _run(fake_category, fake_splits, recs, tmp_path / "c", seed=8)
    assert [e["sha256"] for e in a] == [e["sha256"] for e in b]
    assert [e["sha256"] for e in a] != [e["sha256"] for e in c]


def test_leakage_test_record_rejected(fake_category, fake_splits, recs, tmp_path) -> None:
    test_rec = records(fake_splits, "test", 0)[0]
    with pytest.raises(LeakageError):
        _run(fake_category, fake_splits, (recs[0] + [test_rec], recs[1]), tmp_path / "o")


def test_defect_record_rules(fake_category, fake_splits, recs, tmp_path) -> None:
    val_defect = records(fake_splits, "val", 1)[0]
    with pytest.raises(ValueError):
        _run(fake_category, fake_splits, (recs[0], [val_defect]), tmp_path / "o")
    no_mask = Record(**{**recs[1][0].__dict__, "mask": None})
    with pytest.raises(ValueError):
        _run(fake_category, fake_splits, (recs[0], [no_mask]), tmp_path / "o")

