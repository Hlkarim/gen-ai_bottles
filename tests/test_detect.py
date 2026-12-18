from __future__ import annotations

import numpy as np
import pytest

from src.detect import PatchCoreLite, SupervisedDetector, load_bundle, save_bundle


def test_patchcore_outlier_scores_higher():
    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, (10, 20, 8)).astype(np.float32)
    pc = PatchCoreLite(memory_size=100, k=1, seed=0).fit(normal)
    assert len(pc.memory) == 100
    test_ok = rng.normal(0, 1, (4, 20, 8)).astype(np.float32)
    test_bad = test_ok.copy()
    test_bad[:, 0] += 10
    assert pc.score(test_bad).min() > pc.score(test_ok).max()


def test_patchcore_chunking_and_seed():
    rng = np.random.default_rng(1)
    feats = rng.normal(0, 1, (5, 30, 6)).astype(np.float32)
    a = PatchCoreLite(memory_size=50, k=2, seed=3).fit(feats)
    b = PatchCoreLite(memory_size=50, k=2, seed=3).fit(feats)
    assert np.array_equal(a.memory, b.memory)
    q = rng.normal(0, 1, (3, 30, 6)).astype(np.float32)
    assert np.allclose(a.score(q, chunk=7), a.score(q, chunk=4096), atol=1e-5)


def test_greedy_coreset_covers_isolated_cluster():  # G-detect
    rng = np.random.default_rng(0)
    big = rng.normal(0, 1, (5000, 8)).astype(np.float32)
    iso = (rng.normal(0, 0.01, (3, 8)) + 50).astype(np.float32)
    feats = np.vstack([big, iso]).reshape(-1, 1, 8)
    greedy = PatchCoreLite(memory_size=10, seed=0, coreset="greedy").fit(feats)
    assert (greedy.memory[:, 0] > 25).any()
    misses = 0
    for seed in range(10):
        rnd = PatchCoreLite(memory_size=10, seed=seed, coreset="random").fit(feats)
        misses += not (rnd.memory[:, 0] > 25).any()
    assert misses >= 9


def test_greedy_deterministic_and_validates_option():
    feats = np.random.default_rng(2).normal(0, 1, (4, 50, 6)).astype(np.float32)
    a = PatchCoreLite(memory_size=30, seed=1).fit(feats)
    b = PatchCoreLite(memory_size=30, seed=1).fit(feats)
    assert a.coreset == "greedy" and np.array_equal(a.memory, b.memory)
    assert PatchCoreLite().memory_size == 20000
    with pytest.raises(ValueError):
        PatchCoreLite(coreset="bogus")


def test_supervised_separates_blobs():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (60, 5)), rng.normal(3, 1, (20, 5))])
    y = np.r_[np.zeros(60), np.ones(20)]
    s = SupervisedDetector(seed=0).fit(X, y).score(X)
    assert roc_auc_score(y, s) > 0.95


def test_bundle_roundtrip_and_errors(tmp_path):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 3)), np.r_[np.zeros(10), np.ones(10)]
    det = SupervisedDetector().fit(X, y)
    p = save_bundle(tmp_path / "m" / "d.joblib", kind="supervised", model=det, threshold=0.4,
                    scenario="real_only", feature_size=224, meta={"a": 1})
    b = load_bundle(p)
    assert b["threshold"] == 0.4 and b["scenario"] == "real_only" and b["meta"] == {"a": 1}
    assert np.allclose(b["model"].score(X), det.score(X))
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "none.joblib")
    import joblib

    joblib.dump({"kind": "x"}, tmp_path / "bad.joblib")
    with pytest.raises(ValueError):
        load_bundle(tmp_path / "bad.joblib")
