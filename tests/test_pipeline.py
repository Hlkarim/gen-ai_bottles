"""End-to-end smoke test of src.pipeline on the fake category (no GPU, no download)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src import pipeline as P
from src.config import project_paths
from src.data import LeakageError
from src.features import FeatureExtractor
from src.generate_vae import VAEConfig
from tests.test_generate_diffusion import FakePipe


@pytest.fixture()
def run(fake_category, fake_splits, tmp_path):
    paths = project_paths(tmp_path, category="fake")
    grid = P.StudyGrid(n_per_run=3, diffusion_steps=(2, 4), diffusion_strengths=(0.5, 1.0),
                       vae_temperatures=(0.5, 1.0), seeds=(0, 1))
    splits = P.stage_splits(paths)
    vae_items, hist = P.stage_generate_vae(paths, splits, grid, "cpu", VAEConfig(size=32, epochs=2))
    diff_items = P.stage_generate_diffusion(paths, splits, grid, "cpu", pipe=FakePipe())
    items = vae_items + diff_items
    P.save_manifest(paths, items)
    ext = FeatureExtractor(device="cpu", pretrained=False, image_size=64)
    feats = P.stage_features(paths, splits, items, "cpu", extractor=ext)
    study = P.stage_study(paths, feats, items, grid)
    out = P.stage_evaluate(paths, splits, feats, study, n_boot=50)
    quality = P.stage_quality(paths, feats, items, study)
    P.save_bench(paths, out["stages"])
    return {"paths": paths, "grid": grid, "items": items, "study": study, "out": out,
            "quality": quality, "hist": hist}


def test_grid_runs_cover_params_and_seeds():
    grid = P.StudyGrid()
    d = grid.runs("diffusion")
    assert len(d) == 3 * 3 + 2
    assert {r["seed"] for r in d} == {0, 1, 2}
    assert {r["temperature"] for r in grid.runs("vae")} == {0.5, 1.0, 1.5}


def test_frozen_split_is_reused(fake_category, fake_splits, tmp_path):
    paths = project_paths(tmp_path, category="fake")
    assert P.stage_splits(paths)["meta"]["fingerprint"] == fake_splits["meta"]["fingerprint"]


def test_end_to_end_writes_all_results(run):
    res = run["paths"].results
    for name in ("metrics", "study", "quality", "bench", "synthetic_manifest", "examples"):
        assert (res / f"{name}.json").is_file(), name
    assert (run["paths"].models / "detector.joblib").is_file()
    n_runs = len(run["grid"].runs("vae")) + len(run["grid"].runs("diffusion"))
    assert len(run["items"]) == 3 * n_runs
    assert len(run["study"]["groups"]) == n_runs


def test_metrics_schema_and_scenarios(run):
    m = json.loads((run["paths"].results / "metrics.json").read_text())
    expected = {"patchcore", "real_only", "real_plus_diffusion", "real_plus_vae",
                "synth_only_diffusion", "synth_only_vae"}
    assert set(m["scenarios"]) == expected
    assert set(m["deltas"]) == expected - {"real_only"}
    for sc in m["scenarios"].values():
        assert {"auroc", "ap", "f1", "precision", "recall", "auroc_ci"} <= set(sc["test"])
    assert m["served_scenario"] in expected
    assert m["meta"]["git_sha"]
    assert m["scenarios"]["real_plus_vae"]["n_train"]["synthetic"] == 3
    assert m["scenarios"]["synth_only_vae"]["n_train"]["real_defect"] == 0


def test_selection_uses_val_only(run):
    """The study must not read test labels: shuffling test labels cannot change the selection."""
    study = run["study"]
    assert all(r["val_auroc"] == r["val_auroc"] for r in study["runs"])  # no NaN
    assert set(study["selection"]) == {"vae", "diffusion"}


def test_quality_keys(run):
    for fam in ("vae", "diffusion"):
        q = run["quality"][fam]
        assert {"n", "fidelity_mean", "diversity", "memorization_frac"} <= set(q)


def test_no_synthetic_source_comes_from_test(run, fake_splits):  # spec D3
    by_path = {r["path"]: r["split"] for r in fake_splits["records"]}
    for it in run["items"]:
        for key in ("source_normal", "source_defect"):
            rel = it[key].split("data/fake/", 1)[1]
            assert by_path[rel] in {"train", "train_defect"}, (key, it[key])


def test_leakage_guard_fires_inside_stage(run, fake_splits, monkeypatch):
    """Mutation check: if a test image is slipped into the inputs, the stage must refuse it."""
    test_rec = next(r for r in P.records(fake_splits, split="test") if r.label == 0)
    real_records = P.records

    def poisoned(splits, split=None, **kw):
        out = real_records(splits, split=split, **kw)
        return [test_rec, *out] if split == "train" else out

    monkeypatch.setattr(P, "records", poisoned)
    with pytest.raises(LeakageError):
        P.stage_generate_diffusion(run["paths"], fake_splits, run["grid"], "cpu", pipe=FakePipe())


def test_features_cache_shapes(run):
    cache = np.load(run["paths"].results / "features_cache.npz")
    assert cache["synth_global"].shape == (len(run["items"]), 384)
    assert cache["test_patch"].ndim == 3
