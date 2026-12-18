from __future__ import annotations

import numpy as np

from src.quality import calibrated_threshold, diversity, fidelity, memorization, quality_report

E = np.eye(3)


def test_fidelity():
    f = fidelity(np.array([[2.0, 0, 0], [1, 1, 0]]), E)
    assert abs(f["mean"] - (0 + (1 - 1 / np.sqrt(2))) / 2) < 1e-9


def test_diversity():
    assert diversity(E) == 1.0
    assert diversity(np.array([[1.0, 0, 0], [5.0, 0, 0]])) == 0.0
    assert diversity(E[:1]) == 0.0


def test_memorization_rowwise():
    synth = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    src = np.array([[1.0, 0, 0], [1, 0, 0], [0, 0, 2]])
    m = memorization(synth, src)
    assert m["n_flagged"] == 2 and abs(m["frac"] - 2 / 3) < 1e-12


def test_report_keys():
    r = quality_report(E, E, E)
    assert set(r) == {"n", "fidelity_mean", "fidelity_median", "diversity", "memorization_frac",
                      "source_similarity_mean"}
    assert r["n"] == 3 and r["memorization_frac"] == 1.0 and r["fidelity_mean"] == 0.0


POS = np.array([[10.0, 10.0, 1.0], [10.0, 9.0, 1.0], [9.0, 10.0, 1.0]])  # all-positive, saturated
CENTER = np.array([9.5, 9.5, 1.0])


def test_centering_removes_saturation():  # Q1
    assert diversity(POS) < 0.01
    assert diversity(POS, center=CENTER) > 1.0
    assert fidelity(POS[:1], POS[1:])["mean"] < 0.01
    assert fidelity(POS[:1], POS[1:], center=CENTER)["mean"] > 0.9


def test_memorization_threshold_boundary():  # Q3
    src = np.array([[1.0, 0.0]])
    for ang, flagged in ((0.19, 1), (0.21, 0)):  # cos(0.2 rad) = 0.98007
        synth = np.array([[np.cos(ang), np.sin(ang)]])
        m = memorization(synth, src, thr=0.98)
        assert m["n_flagged"] == flagged
        assert abs(m["source_similarity_mean"] - np.cos(ang)) < 1e-9


def test_memorization_centered():  # Q3
    m_raw = memorization(POS[:1], POS[1:2])
    m_cen = memorization(POS[:1], POS[1:2], center=CENTER)
    assert m_raw["frac"] == 1.0 and m_cen["frac"] == 0.0


def test_calibrated_threshold_quantile():  # Q4
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(30, 6)) + 5, rng.normal(size=(40, 6)) + 5
    c = a.mean(0)
    t = calibrated_threshold(a, b, center=c, q=0.9)
    za = (a - c) / np.linalg.norm(a - c, axis=1, keepdims=True)
    zb = (b - c) / np.linalg.norm(b - c, axis=1, keepdims=True)
    assert abs(t - np.quantile(za @ zb.T, 0.9)) < 1e-9
    assert calibrated_threshold(a, b, center=c, q=0.99) >= t
