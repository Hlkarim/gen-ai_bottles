"""Quality of synthetic images in embedding space (cosine similarity after optional centering)."""
from __future__ import annotations

import numpy as np


def _norm(x: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
    """L2-normalise rows after subtracting ``center`` (ReLU embeddings are all positive, so raw
    cosine saturates near 1; centering on the train-normal mean removes that offset)."""
    x = np.asarray(x, dtype=np.float64)
    if center is not None:
        x = x - np.asarray(center, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fidelity(synth: np.ndarray, real: np.ndarray, center: np.ndarray | None = None) -> dict:
    """Cosine distance from each synthetic embedding to its nearest real one."""
    d = 1.0 - (_norm(synth, center) @ _norm(real, center).T).max(axis=1)
    return {"mean": float(d.mean()), "median": float(np.median(d))}


def diversity(synth: np.ndarray, center: np.ndarray | None = None) -> float:
    """Mean pairwise cosine distance (0 with fewer than 2 samples)."""
    n = len(synth)
    if n < 2:
        return 0.0
    z = _norm(synth, center)
    iu = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - (z @ z.T)[iu]))


def memorization(
    synth: np.ndarray, sources: np.ndarray, thr: float = 0.98, center: np.ndarray | None = None
) -> dict:
    """Similarity of each synthetic image to its own source normal image (row-wise cosine).

    A similarity >= ``thr`` means a near-copy of the source: the generator did nothing.
    ``frac`` is the fraction flagged; ``source_similarity_mean`` the mean similarity.
    """
    sim = np.sum(_norm(synth, center) * _norm(sources, center), axis=1)
    flagged = int(np.sum(sim >= thr))
    return {
        "frac": float(flagged / len(sim)) if len(sim) else 0.0,
        "n_flagged": flagged,
        "source_similarity_mean": float(sim.mean()) if len(sim) else 0.0,
    }


def calibrated_threshold(
    real_a: np.ndarray, real_b: np.ndarray, center: np.ndarray | None = None, q: float = 0.99
) -> float:
    """q-quantile of the real-vs-real pairwise cosine similarity (identical rows excluded)."""
    a, b = _norm(real_a, center), _norm(real_b, center)
    sim = a @ b.T
    vals = sim[sim < 1.0 - 1e-9]
    return float(np.quantile(vals, q)) if vals.size else 1.0


def quality_report(
    synth: np.ndarray, real_defect: np.ndarray, sources: np.ndarray,
    center: np.ndarray | None = None, thr: float = 0.98,
) -> dict:
    """Summary used in results/quality.json."""
    fid = fidelity(synth, real_defect, center)
    mem = memorization(synth, sources, thr, center)
    return {
        "n": len(synth),
        "fidelity_mean": fid["mean"],
        "fidelity_median": fid["median"],
        "diversity": diversity(synth, center),
        "memorization_frac": mem["frac"],
        "source_similarity_mean": mem["source_similarity_mean"],
    }
