"""Tests for VAE-based defect generation (tiny CPU model, size=32)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import IMAGE_SIZE
from src.data import LeakageError, Record, records
from src.generate_vae import (
    ConvVAE,
    VAEConfig,
    generate_vae_defects,
    generate_vae_normals,
    train_vae,
    vae_loss,
)

CFG = VAEConfig(size=32, latent_dim=8, epochs=2, batch_size=8)


@pytest.fixture()
def recs(fake_splits):
    return records(fake_splits, "train", 0)[:8], records(fake_splits, "train_defect", 1)


# G1
def test_forward_shapes_and_loss() -> None:
    vae = ConvVAE(32, 8)
    x = torch.rand(4, 3, 32, 32)
    recon, mu, logvar = vae(x)
    assert recon.shape == x.shape and mu.shape == (4, 8) and logvar.shape == (4, 8)
    assert recon.min() >= 0 and recon.max() <= 1
    assert torch.isfinite(vae_loss(recon, x, mu, logvar, 1.0))


def test_size_must_be_multiple_of_16() -> None:
    with pytest.raises(ValueError):
        ConvVAE(30, 8)


# G2
def test_train_runs_and_is_deterministic(fake_category, fake_splits, recs) -> None:
    cfg = VAEConfig(size=32, latent_dim=8, epochs=6, batch_size=8)
    _, h1 = train_vae(*recs, fake_category, cfg, fake_splits, "cpu", 0)
    _, h2 = train_vae(*recs, fake_category, cfg, fake_splits, "cpu", 0)
    assert len(h1) == 6 and h1 == h2
    assert all(torch.isfinite(torch.tensor(h1)))
    assert h1[-1] < h1[0]


# D3, D4
def test_train_rejects_test_records(fake_category, fake_splits, recs) -> None:
    test_rec = records(fake_splits, "test", 0)[0]
    with pytest.raises(LeakageError):
        train_vae(recs[0] + [test_rec], recs[1], fake_category, CFG, fake_splits, "cpu", 0)
    val_defect = records(fake_splits, "val", 1)[0]
    with pytest.raises(ValueError):
        train_vae(recs[0], [val_defect], fake_category, CFG, fake_splits, "cpu", 0)


# G2, G3
def test_generation_schema_files_and_determinism(fake_category, fake_splits, recs, tmp_path) -> None:
    vae, _ = train_vae(*recs, fake_category, CFG, fake_splits, "cpu", 0)
    out_a = tmp_path / "results" / "a"
    a = generate_vae_defects(vae, *recs, fake_category, 3, 1.0, 5, out_a, fake_splits, "cpu")
    b = generate_vae_defects(vae, *recs, fake_category, 3, 1.0, 5, tmp_path / "results" / "b",
                             fake_splits, "cpu")
    c = generate_vae_defects(vae, *recs, fake_category, 3, 1.0, 6, tmp_path / "results" / "c",
                             fake_splits, "cpu")
    assert [e["sha256"] for e in a] == [e["sha256"] for e in b]
    assert [e["sha256"] for e in a] != [e["sha256"] for e in c]
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(np.asarray(Image.open(tmp_path / x["path"])),
                              np.asarray(Image.open(tmp_path / y["path"])))
    for i, e in enumerate(a):
        assert e["label"] == 1 and e["effective_steps"] is None
        assert e["family"] == "vae" and e["temperature"] == 1.0 and e["seed"] == 5 + i
        assert e["steps"] is None and e["strength"] is None and e["guidance"] is None
        p = tmp_path / e["path"]
        assert p.is_file() and Image.open(p).size == (IMAGE_SIZE, IMAGE_SIZE)
        assert (tmp_path / e["mask_path"]).is_file()
        assert e["path"].startswith("results/a/")


# D3
def test_generation_rejects_test_source(fake_category, fake_splits, recs, tmp_path) -> None:
    vae = ConvVAE(32, 8)
    test_rec = records(fake_splits, "test", 0)[0]
    with pytest.raises(LeakageError):
        generate_vae_defects(vae, [test_rec], recs[1], fake_category, 1, 1.0, 0, tmp_path / "o",
                             fake_splits, "cpu")


# D4
def test_generation_d4_rules(fake_category, fake_splits, recs, tmp_path) -> None:
    vae = ConvVAE(32, 8)
    val_defect = records(fake_splits, "val", 1)[0]
    with pytest.raises(ValueError):
        generate_vae_defects(vae, recs[0], [val_defect], fake_category, 1, 1.0, 0, tmp_path / "o",
                             fake_splits, "cpu")
    no_mask = Record(**{**recs[1][0].__dict__, "mask": None})
    with pytest.raises(ValueError):
        generate_vae_normals(vae, recs[0], [no_mask], fake_category, 1, 0, tmp_path / "o", fake_splits, "cpu")


# G2: paste only inside the (transformed) mask, away from it the normal is untouched
def test_paste_confined_to_mask(fake_category, fake_splits, recs, tmp_path) -> None:
    from scipy.ndimage import binary_dilation

    from src.data import load_image

    vae = ConvVAE(32, 8)
    for e in generate_vae_defects(vae, *recs, fake_category, 3, 1.0, 5, tmp_path / "results" / "a",
                                  fake_splits, "cpu"):
        mask = np.asarray(Image.open(tmp_path / e["mask_path"])) > 127
        far = ~binary_dilation(mask, iterations=8)
        orig = np.asarray(load_image(tmp_path / e["source_normal"], IMAGE_SIZE))
        assert np.array_equal(np.asarray(Image.open(tmp_path / e["path"]))[far], orig[far])


# G1
def test_vae_controls_label_zero(fake_category, fake_splits, recs, tmp_path) -> None:
    vae = ConvVAE(32, 8)
    a = generate_vae_normals(vae, *recs, fake_category, 3, 5, tmp_path / "results" / "a",
                             fake_splits, "cpu")
    b = generate_vae_normals(vae, *recs, fake_category, 3, 5, tmp_path / "results" / "b",
                             fake_splits, "cpu")
    for x, y in zip(a, b, strict=True):
        assert x["label"] == 0 and x["family"] == "vae" and x["temperature"] == 0.0
        assert (tmp_path / x["path"]).name.startswith("vae-normal_")
        assert np.array_equal(np.asarray(Image.open(tmp_path / x["path"])),
                              np.asarray(Image.open(tmp_path / y["path"])))
