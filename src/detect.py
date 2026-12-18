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


def greedy_coreset(
    flat: np.ndarray, n: int, seed: int = SEED, device: str = "cpu", proj_dim: int = 128,
    chunk: int = 16384,
) -> np.ndarray:
    """Indices of an approximate k-center greedy coreset (PatchCore).

    Points are randomly projected to ``proj_dim`` dims (seeded), then the farthest point from the
    current selection is added ``n`` times, starting from a random point.
    """
    total, dim = flat.shape
    if n >= total:
        return np.arange(total)
    gen = torch.Generator().manual_seed(seed)
    proj = (torch.randn(dim, proj_dim, generator=gen) / proj_dim**0.5).to(device)
    z = torch.cat([torch.from_numpy(flat[i : i + chunk]).to(device) @ proj for i in range(0, total, chunk)])
    sq = (z * z).sum(1)
    cur = int(torch.randint(total, (1,), generator=gen))
    mind = torch.full((total,), float("inf"), device=device)
    picked = []
    for _ in range(n):
        picked.append(cur)
        d = sq + sq[cur] - 2.0 * (z @ z[cur])
        mind = torch.minimum(mind, d)
        mind[cur] = -1.0
        cur = int(torch.argmax(mind))
    return np.sort(np.asarray(picked))


class PatchCoreLite:
    """Patch memory bank (greedy k-center or random coreset); score = max over patches of kNN dist."""

    def __init__(self, memory_size: int = 20000, k: int = 1, seed: int = SEED,
                 coreset: str = "greedy", device: str = "cpu"):
        if coreset not in ("greedy", "random"):
            raise ValueError(f"coreset must be 'greedy' or 'random', got {coreset!r}")
        self.memory_size = memory_size
        self.k = k
        self.seed = seed
        self.coreset = coreset
        self.device = device
        self.memory: np.ndarray | None = None

    def fit(self, patch_feats: np.ndarray) -> PatchCoreLite:
        flat = np.asarray(patch_feats, dtype=np.float32).reshape(-1, patch_feats.shape[-1])
        if len(flat) > self.memory_size:
            if self.coreset == "random":
                rng = np.random.default_rng(self.seed)
                idx = np.sort(rng.choice(len(flat), self.memory_size, replace=False))
            else:
                idx = greedy_coreset(flat, self.memory_size, self.seed, self.device)
            flat = flat[idx]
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
