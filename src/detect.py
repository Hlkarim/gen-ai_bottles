"""Detectors: PatchCore-lite (unsupervised) and logistic regression (supervised), plus bundles."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED

BUNDLE_KEYS = ("kind", "model", "threshold", "scenario", "feature_size", "meta")


class PatchCoreLite:
    """Random-subsampled patch memory bank; image score = max over patches of kNN distance."""

    def __init__(self, memory_size: int = 10000, k: int = 1, seed: int = SEED):
        self.memory_size = memory_size
        self.k = k
        self.seed = seed
        self.memory: np.ndarray | None = None

    def fit(self, patch_feats: np.ndarray) -> PatchCoreLite:
        flat = np.asarray(patch_feats, dtype=np.float32).reshape(-1, patch_feats.shape[-1])
        if len(flat) > self.memory_size:
            idx = np.random.default_rng(self.seed).choice(len(flat), self.memory_size, replace=False)
            flat = flat[np.sort(idx)]
        self.memory = np.ascontiguousarray(flat)
        return self

    def _kth_dist(self, q: torch.Tensor, mem: torch.Tensor, chunk: int) -> torch.Tensor:
        k = min(self.k, len(mem))
        best = None
        for j in range(0, len(mem), chunk):
            d = torch.cdist(q, mem[j : j + chunk])
            d = d.topk(min(k, d.shape[1]), dim=1, largest=False).values
            best = d if best is None else torch.cat([best, d], dim=1)
            best = best.topk(min(k, best.shape[1]), dim=1, largest=False).values
        return best[:, -1]

    def score(self, patch_feats: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """(N,) anomaly scores for (N, P, D) patch features."""
        if self.memory is None:
            raise RuntimeError("PatchCoreLite is not fitted")
        mem = torch.from_numpy(self.memory)
        scores = []
        for img in np.asarray(patch_feats, dtype=np.float32):
            d = self._kth_dist(torch.from_numpy(img), mem, chunk)
            scores.append(float(d.max()))
        return np.asarray(scores, dtype=np.float64)


class SupervisedDetector:
    """StandardScaler + class-balanced logistic regression."""

    def __init__(self, C: float = 1.0, seed: int = SEED):
        self.C = C
        self.seed = seed
        self.pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                # sklearn >= 1.10 deprecates C in favour of alpha = 1/C (identical model)
                ("clf", LogisticRegression(alpha=1.0 / C, class_weight="balanced", max_iter=5000,
                                           random_state=seed)),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> SupervisedDetector:
        self.pipe.fit(X, y)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Probability of the defect class."""
        return self.pipe.predict_proba(X)[:, 1]


def save_bundle(
    path: Path, *, kind: str, model, threshold: float, scenario: str, feature_size: int, meta: dict
) -> Path:
    """Persist a deployable detector with its threshold and metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "kind": kind,
        "model": model,
        "threshold": float(threshold),
        "scenario": scenario,
        "feature_size": int(feature_size),
        "meta": meta,
    }
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path) -> dict:
    """Load a bundle; FileNotFoundError if absent, ValueError if keys are missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Bundle not found: {path}")
    bundle = joblib.load(path)
    missing = [k for k in BUNDLE_KEYS if not isinstance(bundle, dict) or k not in bundle]
    if missing:
        raise ValueError(f"Bundle missing keys: {missing}")
    return bundle
