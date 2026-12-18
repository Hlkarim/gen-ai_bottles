from __future__ import annotations

import numpy as np

from src.quality import diversity, fidelity, memorization, quality_report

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
    assert set(r) == {"n", "fidelity_mean", "fidelity_median", "diversity", "memorization_frac"}
    assert r["n"] == 3 and r["memorization_frac"] == 1.0 and r["fidelity_mean"] == 0.0
