"""Config: strict atomic JSON writing, constants."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.config import read_json, write_json


def test_write_json_sanitizes(tmp_path):  # R1
    obj = {"nan": float("nan"), "inf": float("inf"), "np_f": np.float32(1.5), "np_i": np.int64(3),
           "arr": np.array([1.0, np.nan]), "tup": (1, 2), "path": Path("a/b"),
           "nested": {"x": [np.float64(np.nan), np.bool_(True)]}}
    p = write_json(tmp_path / "o" / "r.json", obj)
    text = p.read_text()
    assert "NaN" not in text and "Infinity" not in text
    d = read_json(p)
    assert d["nan"] is None and d["inf"] is None and d["np_f"] == 1.5 and d["np_i"] == 3
    assert d["arr"] == [1.0, None] and d["tup"] == [1, 2] and d["path"] == "a/b"
    assert d["nested"]["x"] == [None, True] and "created_utc" in d["meta"]


def test_write_json_atomic_no_temp_left(tmp_path):  # R1
    p = tmp_path / "r.json"
    write_json(p, {"a": 1})
    write_json(p, {"a": 2})
    assert [f.name for f in tmp_path.iterdir()] == ["r.json"]
    assert json.loads(p.read_text())["a"] == 2


def test_write_json_failure_keeps_old_file(tmp_path):  # R1
    p = tmp_path / "r.json"
    write_json(p, {"a": 1})
    with pytest.raises(TypeError):
        write_json(p, {"a": object()})
    assert read_json(p)["a"] == 1
    assert [f.name for f in tmp_path.iterdir()] == ["r.json"]


def test_constants():
    assert config.VAL_FRAC_TEST_GOOD == 0.0 and config.VAL_FRAC_TRAIN_GOOD == 0.3
    assert config.NON_INFERIORITY_MARGIN == 0.05
