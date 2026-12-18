from __future__ import annotations

import json

import numpy as np
import pytest

from src.evaluate import (
    Bench,
    bootstrap_ci,
    choose_threshold,
    compute_metrics,
    holm,
    paired_bootstrap_delta,
)

Y = np.array([0, 0, 0, 1, 1, 1])
S = np.array([0.1, 0.2, 0.6, 0.4, 0.7, 0.9])


def test_choose_threshold_youden_midpoint():  # E1
    # t=0.4 and t=0.7 tie at J=2/3 -> lowest (0.4); midpoint with next lower score 0.2 is 0.3
    assert abs(choose_threshold(Y, S) - 0.3) < 1e-12
    # perfectly separable: J=1 at 0.8; midpoint with 0.2 -> 0.5
    assert abs(choose_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) - 0.5) < 1e-12


def test_choose_threshold_f1_rule_and_no_lower_score():  # E1
    assert abs(choose_threshold(Y, S, rule="f1") - 0.3) < 1e-12  # F1 best at 0.4 -> midpoint 0.3
    assert choose_threshold(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_youden_is_prevalence_free():  # E1
    rng = np.random.default_rng(0)
    neg, pos = rng.normal(0, 1, 400), rng.normal(2, 1, 400)
    y1, s1 = np.r_[np.zeros(400), np.ones(400)], np.r_[neg, pos]
    y2, s2 = np.r_[np.zeros(400), np.ones(40)], np.r_[neg, pos[:40]]
    assert abs(choose_threshold(y1, s1) - choose_threshold(y2, s2)) < 1.0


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


def test_stratified_bootstrap_never_nan():  # E2
    y = np.r_[np.zeros(30), np.ones(2)]
    s = np.r_[np.random.default_rng(0).normal(0, 1, 30), [1.0, 2.0]]
    lo, hi = bootstrap_ci(y, s, n_boot=200)
    assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi
    r = paired_bootstrap_delta(y, s, -s, n_boot=200)
    assert all(np.isfinite(r[k]) for k in ("delta", "ci_low", "ci_high", "p_le_0"))
    assert r["n_boot"] == 200


def test_bootstrap_single_class_is_nan_not_crash():  # E2
    y = np.zeros(10)
    s = np.arange(10.0)
    lo, hi = bootstrap_ci(y, s, n_boot=10)
    assert np.isnan(lo) and np.isnan(hi)
    r = paired_bootstrap_delta(y, s, s, n_boot=10)
    assert np.isnan(r["delta"]) and set(r) >= {"delta", "ci_low", "ci_high", "p_le_0", "n_boot"}


def test_holm_known_values():  # E3
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert holm({"x": 0.9}) == {"x": 0.9}
    assert holm({"a": 0.5, "b": 0.6})["b"] == 1.0
    assert holm({}) == {}
