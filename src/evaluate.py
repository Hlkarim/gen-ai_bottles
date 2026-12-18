"""Metrics, threshold selection, bootstrap statistics and resource benchmarking."""
from __future__ import annotations

import threading
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import SEED


def _f1_at(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def _youden_at(y: np.ndarray, pred: np.ndarray) -> float:
    pos, neg = max(int(np.sum(y == 1)), 1), max(int(np.sum(y == 0)), 1)
    return float(np.sum(pred & (y == 1)) / pos - np.sum(pred & (y == 0)) / neg)


def choose_threshold(y_val: np.ndarray, s_val: np.ndarray, rule: str = "youden") -> float:
    """Validation threshold: ``youden`` (max TPR - FPR, prevalence-free) or ``f1``.

    Ties go to the lowest score. Returns the midpoint between the chosen score and the next
    lower distinct score (the chosen score itself when there is none), which is less optimistic
    than an exact validation score.
    """
    if rule not in ("youden", "f1"):
        raise ValueError(f"Unknown threshold rule: {rule}")
    y, s = np.asarray(y_val), np.asarray(s_val, dtype=float)
    crit = _youden_at if rule == "youden" else _f1_at
    uniq = np.unique(s)
    best_i, best_v = 0, -np.inf
    for i, t in enumerate(uniq):
        v = crit(y, s >= t)
        if v > best_v:
            best_i, best_v = i, v
    t = float(uniq[best_i])
    return t if best_i == 0 else float((t + uniq[best_i - 1]) / 2)


def _safe(fn, y: np.ndarray, s: np.ndarray) -> float:
    return float(fn(y, s)) if len(np.unique(y)) == 2 else float("nan")


def compute_metrics(y, s, threshold: float) -> dict:
    """Ranking and thresholded metrics as native Python numbers."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "auroc": _safe(roc_auc_score, y, s),
        "ap": _safe(average_precision_score, y, s),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "threshold": float(threshold),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


_METRICS = {"auroc": roc_auc_score, "ap": average_precision_score}


def _strat_idx(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap indices resampling positives and negatives separately."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(
    y, s, metric: str = "auroc", n_boot: int = 1000, seed: int = SEED, alpha: float = 0.05
) -> tuple[float, float]:
    """Stratified percentile bootstrap CI (NaN, NaN when y has a single class)."""
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric: {metric}")
    fn = _METRICS[metric]
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = _strat_idx(y, rng)
        vals.append(fn(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_delta(y, s_a, s_b, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Stratified paired bootstrap of AUROC(b) - AUROC(a) with shared resampled indices.

    ``p_le_0`` / ``p_ge_0`` are bootstrap fractions of deltas <= 0 / >= 0 (proxies, not p-values).
    ``p_two_sided`` = 2·min(p_le_0, p_ge_0), floored at 1/(n_boot+1) and capped at 1: a bootstrap
    proxy that only reflects test-set resampling (generation/training variance is not included).
    """
    y = np.asarray(y).astype(int)
    a, b = np.asarray(s_a, dtype=float), np.asarray(s_b, dtype=float)
    nan = float("nan")
    if len(np.unique(y)) < 2:
        return {"delta": nan, "ci_low": nan, "ci_high": nan, "p_le_0": nan, "p_ge_0": nan,
                "p_two_sided": nan, "n_boot": 0}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = _strat_idx(y, rng)
        deltas.append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
    point = float(roc_auc_score(y, b) - roc_auc_score(y, a))
    d = np.asarray(deltas)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_le, p_ge = float(np.mean(d <= 0)), float(np.mean(d >= 0))
    p_two = min(1.0, max(1.0 / (n_boot + 1), 2 * min(p_le, p_ge)))
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi), "p_le_0": p_le, "p_ge_0": p_ge,
            "p_two_sided": p_two, "n_boot": int(n_boot)}


def stratified_indices(y, n_boot: int = 1000, seed: int = SEED) -> list[np.ndarray]:
    """The stratified bootstrap resamples used by this module, for joint bootstraps elsewhere."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    return [_strat_idx(y, rng) for _ in range(n_boot)]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1), same keys as the input."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = float(running)
    return {k: out[k] for k in pvals}


class Bench:
    """Context manager measuring wall time, peak RSS (GB) and peak CUDA memory (GB)."""

    def __init__(self, name: str = "", interval: float = 0.05):
        self.name = name
        self.interval = interval
        self.result: dict = {}

    def _rss(self) -> int:
        return self._proc.memory_info().rss

    def _sample(self) -> None:
        while not self._stop.wait(self.interval):
            self._peak = max(self._peak, self._rss())

    def __enter__(self) -> Bench:
        import psutil

        self._proc = psutil.Process()
        self._peak = self._rss()
        self._cuda = False
        try:
            import torch

            self._cuda = torch.cuda.is_available()
            if self._cuda:
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        seconds = time.perf_counter() - self._t0
        self._stop.set()
        self._thread.join()
        peak = max(self._peak, self._rss())
        vram = None
        if self._cuda:
            import torch

            vram = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        self.result = {
            "seconds": round(seconds, 3),
            "peak_ram_gb": round(peak / 1024**3, 3),
            "peak_vram_gb": vram,
        }
