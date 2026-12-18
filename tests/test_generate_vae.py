"""Tests for VAE-based defect generation (tiny CPU model, size=32)."""
from __future__ import annotations

import pytest
import torch
from PIL import Image

from src.config import IMAGE_SIZE
from src.data import LeakageError, records
from src.generate_vae import ConvVAE, VAEConfig, generate_vae_defects, train_vae, vae_loss

CFG = VAEConfig(size=32, latent_dim=8, epochs=2, batch_size=8)


@pytest.fixture()
def recs(fake_splits):
    return records(fake_splits, "train", 0)[:8], records(fake_splits, "train_defect", 1)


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


def test_train_runs_and_is_deterministic(fake_category, fake_splits, recs) -> None:
    cfg = VAEConfig(size=32, latent_dim=8, epochs=6, batch_size=8)
    _, h1 = train_vae(*recs, fake_category, cfg, fake_splits, "cpu", 0)
    _, h2 = train_vae(*recs, fake_category, cfg, fake_splits, "cpu", 0)
    assert len(h1) == 6 and h1 == h2
    assert all(torch.isfinite(torch.tensor(h1)))
    assert h1[-1] < h1[0]


def test_train_rejects_test_records(fake_category, fake_splits, recs) -> None:
    test_rec = records(fake_splits, "test", 0)[0]
    with pytest.raises(LeakageError):
        train_vae(recs[0] + [test_rec], recs[1], fake_category, CFG, fake_splits, "cpu", 0)
    val_defect = records(fake_splits, "val", 1)[0]
    with pytest.raises(ValueError):
        train_vae(recs[0], [val_defect], fake_category, CFG, fake_splits, "cpu", 0)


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
    for i, e in enumerate(a):
        assert e["family"] == "vae" and e["temperature"] == 1.0 and e["seed"] == 5 + i
        assert e["steps"] is None and e["strength"] is None and e["guidance"] is None
        p = tmp_path / e["path"]
        assert p.is_file() and Image.open(p).size == (IMAGE_SIZE, IMAGE_SIZE)
        assert (tmp_path / e["mask_path"]).is_file()
        assert e["path"].startswith("results/a/")


def test_generation_rejects_test_source(fake_category, fake_splits, recs, tmp_path) -> None:
    vae = ConvVAE(32, 8)
    test_rec = records(fake_splits, "test", 0)[0]
    with pytest.raises(LeakageError):
        generate_vae_defects(vae, [test_rec], recs[1], fake_category, 1, 1.0, 0, tmp_path / "o",
                             fake_splits, "cpu")
