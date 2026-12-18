"""Spec D1-D4: frozen, hashed, disjoint splits and the leakage guard."""
from __future__ import annotations

import json
import os
import re
import shutil

import pytest

from src.config import K_SHOT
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
    sha256_file,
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


SPLIT_NAMES = ("train", "train_defect", "val", "test")


def test_splits_pairwise_disjoint_paths_and_hashes(fake_splits):  # D2
    paths = {s: {r.path for r in records(fake_splits, split=s)} for s in SPLIT_NAMES}
    shas = {s: {r.sha256 for r in records(fake_splits, split=s)} for s in SPLIT_NAMES}
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            assert not paths[a] & paths[b], (a, b)
            assert not shas[a] & shas[b], (a, b)


def test_val_has_both_labels_and_counts_match(fake_splits):  # D2
    assert {r.label for r in records(fake_splits, split="val")} == {0, 1}
    for s in SPLIT_NAMES:
        assert fake_splits["meta"]["n_by_split"][s] == len(records(fake_splits, split=s))


def test_default_k_shot_is_four():  # D2
    assert K_SHOT == 4


def test_defect_class_with_fewer_than_k_images(fake_category):  # D2
    splits = make_splits(fake_category, seed=0, k_shot=100)
    for d in DEFECTS:
        assert len(records(splits, split="train_defect", defect=d)) == DEFECTS[d]
        assert not records(splits, split="test", defect=d)


def test_all_test_good_stay_in_test_by_default(fake_splits):  # D2
    assert len(records(fake_splits, split="test", label=0)) == N_TEST_GOOD


def test_val_frac_test_good_positive_moves_normals(fake_category):  # D2
    splits = make_splits(fake_category, seed=0, k_shot=2, val_frac_test_good=0.5)
    assert len(records(splits, split="test", label=0)) == N_TEST_GOOD // 2


def test_saved_json_has_hashes_and_fingerprint(fake_splits, fake_category):  # D1
    data = json.loads((fake_category.parent / "splits.json").read_text())
    for r in data["records"]:
        assert r["sha256"] == sha256_file(fake_category / r["path"])
        if r["label"]:
            assert r["mask_sha256"] == sha256_file(fake_category / r["mask"])
        else:
            assert r["mask_sha256"] is None
    assert re.fullmatch(r"[0-9a-f]{64}", data["meta"]["fingerprint"])


def _tamper(path, field, value):
    data = json.loads(path.read_text())
    rec = next(r for r in data["records"] if r["label"] == 1)
    rec[field] = value
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("field,value", [("label", 0), ("mask", "ground_truth/other.png"),
                                         ("defect", "good"), ("mask_sha256", "0" * 64)])
def test_tamper_of_any_field_detected(fake_splits, fake_category, field, value):  # D1
    path = fake_category.parent / "splits.json"
    _tamper(path, field, value)
    with pytest.raises(ValueError, match="fingerprint"):
        load_splits(path)


def test_verify_files_detects_changed_mask(fake_splits, fake_category):  # D1
    path = fake_category.parent / "splits.json"
    rec = records(fake_splits, split="train_defect")[0]
    mask = fake_category / rec.mask
    mask.write_bytes(mask.read_bytes() + b"x")
    with pytest.raises(ValueError, match="Mask changed"):
        load_splits(path, fake_category, verify_files=True)


def test_leakage_relative_path_from_other_cwd(fake_splits, fake_category, tmp_path, monkeypatch):  # D3
    test_rec = records(fake_splits, split="test", label=1)[0]
    monkeypatch.chdir(fake_category.parent)  # a cwd that is not category_root
    rel = os.path.relpath(fake_category / test_rec.path, fake_category.parent)
    with pytest.raises(LeakageError):
        assert_no_test([rel], fake_splits, fake_category)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with pytest.raises(LeakageError):
        assert_no_test([test_rec.path], fake_splits, fake_category)


def test_leakage_dotdot_path_reaches_test_file(fake_splits, fake_category):  # D3
    test_rec = records(fake_splits, split="test", label=1)[0]
    sneaky = "train/good/../../" + test_rec.path
    with pytest.raises(LeakageError):
        assert_no_test([sneaky], fake_splits, fake_category)


def test_leakage_guard_rejects_test_mask(fake_splits, fake_category, tmp_path):  # D3, D4
    test_rec = records(fake_splits, split="test", label=1)[0]
    with pytest.raises(LeakageError):
        assert_no_test([test_rec.mask], fake_splits, fake_category)
    copy = tmp_path / "m.png"
    shutil.copy(fake_category / test_rec.mask, copy)
    with pytest.raises(LeakageError):
        assert_no_test([copy], fake_splits, fake_category)
