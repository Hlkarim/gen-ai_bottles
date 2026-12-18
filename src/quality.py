"""Quality of synthetic images in embedding space (cosine distances)."""
from __future__ import annotations

import numpy as np


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fidelity(synth: np.ndarray, real: np.ndarray) -> dict:
    """Cosine distance from each synthetic embedding to its nearest real one."""
    d = 1.0 - (_norm(synth) @ _norm(real).T).max(axis=1)
    return {"mean": float(d.mean()), "median": float(np.median(d))}


def diversity(synth: np.ndarray) -> float:
    """Mean pairwise cosine distance (0 with fewer than 2 samples)."""
    n = len(synth)
    if n < 2:
        return 0.0
    z = _norm(synth)
    sim = z @ z.T
    iu = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - sim[iu]))


def memorization(synth: np.ndarray, sources: np.ndarray, thr: float = 0.98) -> dict:
    """Row-wise cosine similarity synth[i] vs sources[i]; flag pairs with sim >= thr."""
    sim = np.sum(_norm(synth) * _norm(sources), axis=1)
    flagged = int(np.sum(sim >= thr))
    return {"frac": float(flagged / len(sim)) if len(sim) else 0.0, "n_flagged": flagged}


def quality_report(synth: np.ndarray, real_defect: np.ndarray, sources: np.ndarray) -> dict:
    """Summary used in results/quality.json."""
    fid = fidelity(synth, real_defect)
    return {
        "n": len(synth),
        "fidelity_mean": fid["mean"],
        "fidelity_median": fid["median"],
        "diversity": diversity(synth),
        "memorization_frac": memorization(synth, sources)["frac"],
    }
