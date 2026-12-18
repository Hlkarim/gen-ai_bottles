"""Spec D1-D4: frozen, hashed, disjoint splits and the leakage guard."""
from __future__ import annotations

import json
import shutil

import pytest

from src.data import (
    LeakageError,
    SplitsFrozenError,
    assert_no_test,
    build_manifest,
    load_image,
    load_mask,
    load_splits,
    make_splits,
    records,
    save_splits,
)
from tests.conftest import DEFECTS, N_TEST_GOOD, N_TRAIN_GOOD


def test_manifest_counts_and_masks(fake_category):
    m = build_manifest(fake_category)
    assert len(m) == N_TRAIN_GOOD + N_TEST_GOOD + sum(DEFECTS.values())
    assert all(r["mask"] for r in m if r["label"] == 1)
    assert all(r["mask"] is None for r in m if r["label"] == 0)


def test_splits_are_disjoint_and_complete(fake_splits):  # D2
    paths = [r["path"] for r in fake_splits["records"]]
    assert len(paths) == len(set(paths))
    assert {r["split"] for r in fake_splits["records"]} == {"train", "train_defect", "val", "test"}


def test_k_shot_per_defect_type(fake_splits):
    for d in DEFECTS:
        assert len(records(fake_splits, split="train_defect", defect=d)) == 2


def test_train_has_only_normals_and_test_has_both(fake_splits):
    assert all(r.label == 0 for r in records(fake_splits, split="train"))
    assert all(r.label == 1 for r in records(fake_splits, split="train_defect"))
    test_labels = {r.label for r in records(fake_splits, split="test")}
    assert test_labels == {0, 1}


def test_splits_are_deterministic(fake_category):  # D1
    a = make_splits(fake_category, seed=0, k_shot=2)
    b = make_splits(fake_category, seed=0, k_shot=2)
    c = make_splits(fake_category, seed=1, k_shot=2)
    assert a["meta"]["fingerprint"] == b["meta"]["fingerprint"]
    assert a["meta"]["fingerprint"] != c["meta"]["fingerprint"]


def test_saved_splits_are_frozen(fake_splits, fake_category):  # D1
    path = fake_category.parent / "splits.json"
    with pytest.raises(SplitsFrozenError):
        save_splits(fake_splits, path)
    save_splits(fake_splits, path, force=True)


def test_tampered_splits_are_rejected(fake_splits, fake_category):
    path = fake_category.parent / "splits.json"
    data = json.loads(path.read_text())
    data["records"][0]["split"] = "test" if data["records"][0]["split"] != "test" else "train"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fingerprint"):
        load_splits(path)


def test_verify_files_detects_changed_image(fake_splits, fake_category):
    path = fake_category.parent / "splits.json"
    load_splits(path, fake_category, verify_files=True)
    victim = fake_category / fake_splits["records"][0]["path"]
    victim.write_bytes(victim.read_bytes() + b"x")
    with pytest.raises(ValueError, match="changed"):
        load_splits(path, fake_category, verify_files=True)


def test_leakage_guard_rejects_test_paths(fake_splits, fake_category):  # D3
    test_rec = records(fake_splits, split="test")[0]
    with pytest.raises(LeakageError):
        assert_no_test([test_rec.path], fake_splits, fake_category)
    with pytest.raises(LeakageError):
        assert_no_test([fake_category / test_rec.path], fake_splits, fake_category)


def test_leakage_guard_rejects_copied_test_image(fake_splits, fake_category, tmp_path):  # D3
    test_rec = records(fake_splits, split="test")[0]
    copy = tmp_path / "innocent_name.png"
    shutil.copy(fake_category / test_rec.path, copy)
    with pytest.raises(LeakageError):
        assert_no_test([copy], fake_splits, fake_category)


def test_leakage_guard_accepts_train_paths(fake_splits, fake_category):
    ok = [r.path for r in records(fake_splits, split="train")]
    ok += [r.path for r in records(fake_splits, split="train_defect")]
    assert_no_test(ok, fake_splits, fake_category)


def test_load_image_and_mask(fake_splits, fake_category):
    r = records(fake_splits, split="train_defect")[0]
    img = load_image(fake_category / r.path, size=32)
    mask = load_mask(fake_category / r.mask, size=32)
    assert img.size == (32, 32) and img.mode == "RGB"
    assert mask.shape == (32, 32) and mask.dtype == bool and mask.any()
