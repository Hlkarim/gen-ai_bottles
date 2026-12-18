from __future__ import annotations

import json

import numpy as np

from src.evaluate import Bench, bootstrap_ci, choose_threshold, compute_metrics, paired_bootstrap_delta

Y = np.array([0, 0, 0, 1, 1, 1])
S = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9])


def test_choose_threshold_toy():
    # t=0.4: tp=3 fp=1 -> F1=0.857 ; t=0.7: tp=2 fp=0 fn=1 -> 0.8
    assert choose_threshold(Y, S) == 0.4
    assert choose_threshold(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_metrics_hand_computed():
    m = compute_metrics(Y, S, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["precision"] == 2 / 3 and m["recall"] == 2 / 3 and abs(m["f1"] - 2 / 3) < 1e-12
    assert abs(m["auroc"] - 8 / 9) < 1e-12
    assert (m["n_pos"], m["n_neg"], m["threshold"]) == (3, 3, 0.5)
    json.dumps(m)
    assert all(type(m[k]) in (int, float) for k in m)


def test_metrics_zero_division():
    m = compute_metrics(Y, S, 10.0)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(50), np.ones(50)]
    s = np.r_[rng.normal(0, 1, 50), rng.normal(1.5, 1, 50)]
    point = compute_metrics(y, s, 0.5)["auroc"]
    lo, hi = bootstrap_ci(y, s, n_boot=300, seed=1)
    assert lo <= point <= hi
    assert (lo, hi) == bootstrap_ci(y, s, n_boot=300, seed=1)
    lo2, hi2 = bootstrap_ci(y, s, metric="ap", n_boot=200)
    assert lo2 < hi2


def test_paired_delta_identical():
    r = paired_bootstrap_delta(Y, S, S, n_boot=100)
    assert r["delta"] == 0 and r["p_le_0"] == 1.0 and r["ci_low"] == 0 == r["ci_high"]


def test_paired_delta_improvement():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(60), np.ones(60)]
    a = rng.normal(0, 1, 120)
    b = a + 2 * y
    r = paired_bootstrap_delta(y, a, b, n_boot=200)
    assert r["delta"] > 0 and r["ci_low"] > 0 and r["p_le_0"] == 0.0


def test_bench_keys():
    with Bench("x") as b:
        sum(range(1000))
    assert set(b.result) == {"seconds", "peak_ram_gb", "peak_vram_gb"}
    assert b.result["seconds"] >= 0 and b.result["peak_ram_gb"] > 0
