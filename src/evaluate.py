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


def choose_threshold(y_val: np.ndarray, s_val: np.ndarray) -> float:
    """Threshold maximising F1 on validation (ties -> lowest threshold)."""
    y, s = np.asarray(y_val), np.asarray(s_val, dtype=float)
    best_t, best_f = float(s.min()), -1.0
    for t in np.unique(s):
        f = _f1_at(y, s >= t)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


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


def bootstrap_ci(
    y, s, metric: str = "auroc", n_boot: int = 1000, seed: int = SEED, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI; resamples with a single class are skipped."""
    if metric not in _METRICS:
        raise ValueError(f"Unsupported metric: {metric}")
    fn = _METRICS[metric]
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(fn(y[idx], s[idx]))
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_delta(y, s_a, s_b, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Bootstrap of AUROC(b) - AUROC(a) with shared resampled indices."""
    y = np.asarray(y).astype(int)
    a, b = np.asarray(s_a, dtype=float), np.asarray(s_b, dtype=float)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            deltas.append(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
    point = float(roc_auc_score(y, b) - roc_auc_score(y, a))
    if not deltas:
        return {"delta": point, "ci_low": float("nan"), "ci_high": float("nan"), "p_le_0": float("nan")}
    d = np.asarray(deltas)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi), "p_le_0": float(np.mean(d <= 0))}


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
