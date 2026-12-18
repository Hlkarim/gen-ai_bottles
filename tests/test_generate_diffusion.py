"""Tests for diffusion-based defect generation (fake pipeline, no network)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.ndimage import binary_dilation

from src.config import IMAGE_SIZE
from src.data import LeakageError, Record, load_image, records
from src.generate_diffusion import (
    NORMAL_PROMPT,
    DiffusionConfig,
    foreground_region,
    generate_diffusion_defects,
    generate_diffusion_normals,
    load_pipeline,
    transform_mask,
)

CFG = DiffusionConfig(steps=3, size=64)
KEYS = {"path", "family", "defect", "seed", "steps", "strength", "guidance", "temperature",
        "source_normal", "source_defect", "mask_path", "sha256", "label", "effective_steps"}


class FakePipe:
    """Deterministic perturbation of the input image, driven by the generator seed."""

    def __init__(self, bad_first: int = 0) -> None:
        self.calls: list[dict] = []
        self.bad_first = bad_first

    def __call__(self, **kw):
        self.calls.append(kw)
        if len(self.calls) <= self.bad_first:
            return SimpleNamespace(images=[Image.new("RGB", kw["image"].size, (0, 0, 0))])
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


# G2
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


# G2, G3
def test_schema_and_files(fake_category, fake_splits, recs, tmp_path) -> None:
    out = tmp_path / "results" / "synthetic"
    pipe = FakePipe()
    entries = _run(fake_category, fake_splits, recs, out, pipe=pipe)
    assert len(entries) == 3
    for i, e in enumerate(entries):
        assert set(e) == KEYS
        assert e["family"] == "diffusion" and e["seed"] == 7 + i and e["steps"] == 3
        assert e["strength"] == 0.9 and e["temperature"] is None
        assert e["label"] == 1 and e["effective_steps"] == 2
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


def _pix(tmp_path, e) -> np.ndarray:
    return np.asarray(Image.open(tmp_path / e["path"]))


# G2
def test_determinism(fake_category, fake_splits, recs, tmp_path) -> None:
    a = _run(fake_category, fake_splits, recs, tmp_path / "a")
    b = _run(fake_category, fake_splits, recs, tmp_path / "b")
    c = _run(fake_category, fake_splits, recs, tmp_path / "c", seed=8)
    assert [e["sha256"] for e in a] == [e["sha256"] for e in b]
    assert [e["sha256"] for e in a] != [e["sha256"] for e in c]
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(_pix(tmp_path, x), _pix(tmp_path, y))
    assert not np.array_equal(_pix(tmp_path, a[0]), _pix(tmp_path, c[0]))


# G2 (shortcut fix): unmasked pixels equal the resized original normal
def test_composite_preserves_unmasked_pixels(fake_category, fake_splits, recs, tmp_path) -> None:
    for e in _run(fake_category, fake_splits, recs, tmp_path / "o"):
        mask = np.asarray(Image.open(tmp_path / e["mask_path"])) > 127
        far = ~binary_dilation(mask, structure=np.ones((3, 3)), iterations=40)
        assert far.sum() > 0
        orig = load_image(tmp_path / e["source_normal"], CFG.size)
        orig = orig.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
        assert np.array_equal(_pix(tmp_path, e)[far], np.asarray(orig)[far])
        assert not np.array_equal(_pix(tmp_path, e)[mask], np.asarray(orig)[mask])


# G2
def test_mask_centroid_inside_foreground() -> None:
    m = np.zeros((40, 40), bool)
    m[5:15, 8:30] = True
    region = foreground_region(64)
    assert region[32, 32] and not region[0, 0]
    for s in range(40):
        out = transform_mask(m, np.random.default_rng(s), 64, region)
        ys, xs = np.where(out)
        assert region[int(ys.mean()), int(xs.mean())]


# G2
def test_retry_on_degenerate_output(fake_category, fake_splits, recs, tmp_path) -> None:
    pipe = FakePipe(bad_first=1)
    entries = _run(fake_category, fake_splits, recs, tmp_path / "o", n=1, pipe=pipe)
    assert len(entries) == 1 and len(pipe.calls) == 2
    with pytest.raises(RuntimeError, match="index 0"):
        _run(fake_category, fake_splits, recs, tmp_path / "p", n=1, pipe=FakePipe(bad_first=9))


# G2
def test_retry_on_nsfw_flag(fake_category, fake_splits, recs, tmp_path) -> None:
    class Flagged(FakePipe):
        def __call__(self, **kw):
            res = super().__call__(**kw)
            res.nsfw_content_detected = [len(self.calls) == 1]
            return res

    pipe = Flagged()
    _run(fake_category, fake_splits, recs, tmp_path / "o", n=1, pipe=pipe)
    assert len(pipe.calls) == 2


# G1
def test_controls_label_zero_same_masks(fake_category, fake_splits, recs, tmp_path) -> None:
    normals, defects = recs
    pipe = FakePipe()
    ctl = generate_diffusion_normals(pipe, normals, defects, fake_category, 3, CFG, 7,
                                     tmp_path / "c", fake_splits)
    real = _run(fake_category, fake_splits, recs, tmp_path / "r")
    assert pipe.calls[0]["prompt"] == NORMAL_PROMPT
    for c, r in zip(ctl, real, strict=True):
        assert set(c) == KEYS and c["label"] == 0 and c["family"] == "diffusion" and r["label"] == 1
        assert c["effective_steps"] == int(3 * 0.9) and c["source_normal"] == r["source_normal"]
        assert (tmp_path / c["path"]).name.startswith("diffusion-normal_")
        assert np.array_equal(np.asarray(Image.open(tmp_path / c["mask_path"])),
                              np.asarray(Image.open(tmp_path / r["mask_path"])))


def test_load_pipeline_options(monkeypatch) -> None:
    import sys
    import types

    seen: dict = {}

    class Pipe:
        def __init__(self, safety_checker=None, requires_safety_checker=True) -> None: ...

        @classmethod
        def from_pretrained(cls, model_id, **kw):
            seen.update(kw)
            return cls()

        def set_progress_bar_config(self, **kw) -> None: ...

        def to(self, device):
            return self

    mod = types.SimpleNamespace(AutoPipelineForInpainting=Pipe, StableDiffusionInpaintPipeline=Pipe)
    monkeypatch.setitem(sys.modules, "diffusers", mod)
    load_pipeline("m", "cpu", dtype="float16", revision="abc")
    assert seen["torch_dtype"] == torch.float32 and seen["revision"] == "abc"
    assert seen["safety_checker"] is None and seen["requires_safety_checker"] is False
    load_pipeline("m", "cuda")
    assert seen["torch_dtype"] == torch.float16


# D3
def test_leakage_test_record_rejected(fake_category, fake_splits, recs, tmp_path) -> None:
    test_rec = records(fake_splits, "test", 0)[0]
    with pytest.raises(LeakageError):
        _run(fake_category, fake_splits, (recs[0] + [test_rec], recs[1]), tmp_path / "o")


# D4
def test_defect_record_rules(fake_category, fake_splits, recs, tmp_path) -> None:
    val_defect = records(fake_splits, "val", 1)[0]
    with pytest.raises(ValueError):
        _run(fake_category, fake_splits, (recs[0], [val_defect]), tmp_path / "o")
    no_mask = Record(**{**recs[1][0].__dict__, "mask": None})
    with pytest.raises(ValueError):
        _run(fake_category, fake_splits, (recs[0], [no_mask]), tmp_path / "o")

