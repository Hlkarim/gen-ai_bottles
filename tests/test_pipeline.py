"""End-to-end tests of src.pipeline on the fake category (no GPU, no download)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src import pipeline as P
from src.config import project_paths
from src.data import LeakageError, load_splits, make_splits, save_splits
from src.features import FeatureExtractor
from src.generate_vae import VAEConfig
from tests.conftest import make_fake_category
from tests.test_generate_diffusion import FakePipe

SCENARIOS = {
    "patchcore",
    "real_only",
    "real_plus_diffusion",
    "real_plus_vae",
    "synth_only_diffusion",
    "synth_only_vae",
    "real_plus_diffusion_ctrl",
    "real_plus_vae_ctrl",
    "real_plus_copypaste",
    "real_plus_augment",
}


def _grid() -> P.StudyGrid:
    return P.StudyGrid(
        n_per_run=3,
        diffusion_steps=(2, 4),
        diffusion_strengths=(0.5, 1.0),
        vae_temperatures=(0.5, 1.0),
        seeds=(0, 1),
    )


def _run(root, extractor=None, test_y_perm=None):
    paths = project_paths(root, category="fake")
    grid = _grid()
    splits = P.stage_splits(paths)
    vae_items, _hist = P.stage_generate_vae(paths, splits, grid, "cpu", VAEConfig(size=32, epochs=2))
    items = vae_items + P.stage_generate_diffusion(paths, splits, grid, "cpu", pipe=FakePipe())
    items += P.stage_generate_baselines(paths, splits, grid)
    P.save_manifest(paths, items)
    ext = extractor or FeatureExtractor(device="cpu", pretrained=False, image_size=64)
    feats = P.stage_features(paths, splits, items, "cpu", extractor=ext)
    if test_y_perm is not None:
        feats["test_y"] = feats["test_y"][test_y_perm]
    study = P.stage_study(paths, feats, items, grid)
    out = P.stage_evaluate(paths, splits, feats, study, grid, n_boot=50, items=items)
    quality = P.stage_quality(paths, feats, study, grid)
    P.save_bench(paths, out["stages"])
    return {
        "paths": paths,
        "grid": grid,
        "items": items,
        "study": study,
        "out": out,
        "quality": quality,
        "feats": feats,
        "splits": splits,
    }


def _prepare(root):
    cat = make_fake_category(root)
    save_splits(make_splits(cat, seed=0, k_shot=2), cat.parent / "splits.json")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipe")
    _prepare(root)
    return _run(root)


def test_grid_runs_cover_every_seed_of_every_setting():  # G3
    grid = P.StudyGrid()
    assert len(grid.runs("diffusion")) == 3 * 3 * 3
    assert len(grid.runs("vae")) == 3 * 3
    assert {(r["steps"], r["strength"]) for r in grid.runs("diffusion") if r["seed"] == 2} == {
        (s, f) for s in (10, 20, 40) for f in (0.6, 0.8, 1.0)
    }
    assert grid.n_baseline == grid.n_per_run * 3


def test_frozen_split_is_reused(run):  # D1
    assert P.stage_splits(run["paths"])["meta"]["fingerprint"] == run["splits"]["meta"]["fingerprint"]


def test_end_to_end_writes_all_results(run):
    res = run["paths"].results
    for name in ("metrics", "study", "quality", "bench", "synthetic_manifest", "examples"):
        assert (res / f"{name}.json").is_file(), name
    model = run["paths"].models / "detector.joblib"
    assert model.is_file() and (model.parent / "detector.joblib.sha256").is_file()
    assert (run["paths"].models / "vae.pt").is_file()
    groups, grid = run["study"]["groups"], run["grid"]
    for fam in P.all_families(grid):
        for p in grid.runs(fam):
            assert len(groups[P.run_key(fam, p)]) == grid.n_per_run
    for s in grid.settings("diffusion"):  # one control set per diffusion setting (same artefacts)
        assert len(groups[P.control_key("diffusion", s)]) == grid.n_per_run
    assert len(groups[P.control_key("vae", {})]) == grid.n_baseline


def test_manifest_content(run):  # G3
    items = json.loads((run["paths"].results / "synthetic_manifest.json").read_text())["items"]
    for it in items:
        assert it["family"] and it["source_normal"] and it["mask_path"] and it["label"] in (0, 1)
        if it["family"] == "diffusion":
            assert it["steps"] is not None and it["strength"] is not None
        if it["family"] == "vae" and it["label"] == 1:
            assert it["temperature"] is not None


def test_metrics_schema_and_scenarios(run):  # E2 E3
    m = json.loads((run["paths"].results / "metrics.json").read_text())
    assert set(m["scenarios"]) == SCENARIOS
    assert set(m["deltas"]) == SCENARIOS - {"real_only"}
    for sc in m["scenarios"].values():
        assert {"auroc", "ap", "f1", "precision", "recall", "auroc_ci"} <= set(sc["test"])
        assert sc["test"]["threshold"] == sc["val"]["threshold"] == sc["threshold"]
    n = m["scenarios"]
    assert n["real_only"]["n_train"]["real_defect"] == 2 * 2 and n["real_only"]["n_train"]["synthetic"] == 0
    assert n["patchcore"]["n_train"]["real_defect"] == 0
    assert n["synth_only_vae"]["n_train"]["real_defect"] == 0
    assert n["real_plus_vae"]["n_train"]["synthetic"] == run["grid"].n_baseline  # all seeds of the setting
    assert n["real_plus_vae_ctrl"]["n_train"]["synthetic_normal"] == run["grid"].n_baseline
    assert set(m["run_level"]) == {"vae", "diffusion", "copypaste", "augment"}
    for rl in m["run_level"].values():
        assert rl["ci_low"] <= rl["mean_delta"] <= rl["ci_high"] or rl["ci_low"] == rl["ci_high"]
    assert {"vae", "diffusion"} == set(m["shortcut"]) and "GroupKFold" in m["shortcut"]["vae"]["measured_on"]
    # pre-declared primary contrasts: each family vs real_only and vs both cheap baselines (E3)
    assert (
        set(m["primary_family"])
        == set(m["contrasts"])
        == {
            f"real_plus_{f}_vs_{b}"
            for f in ("diffusion", "vae")
            for b in ("real_only", "real_plus_copypaste", "real_plus_augment")
        }
    )
    assert set(m["holm"]) <= set(m["contrasts"])
    for c in m["contrasts"].values():
        assert 0 < c["p_two_sided"] <= 1
    d = m["design"]
    assert d["test_n_neg"] == 6 and d["n_boot"] == 50 and d["shortcut_limit"] == 0.7
    sizes = {
        k: v["n_train"]["synthetic"] for k, v in n.items() if k.startswith("real_plus_") and "ctrl" not in k
    }
    assert len(set(sizes.values())) == 1  # equal-n comparison
    assert m["margin"] == 0.05 and m["served_scenario"] in SCENARIOS
    assert len(m["meta"]["git_sha"]) >= 7


def test_selection_and_thresholds_ignore_test_labels(run, tmp_path):  # D3
    """Permuting test labels must not change selection, thresholds or the served model."""
    _prepare(tmp_path)
    perm = np.random.default_rng(1).permutation(len(run["feats"]["test_y"]))
    other = _run(tmp_path, test_y_perm=perm)
    a = json.loads((run["paths"].results / "metrics.json").read_text())
    b = json.loads((other["paths"].results / "metrics.json").read_text())
    assert a["selection"] == b["selection"] and a["served_scenario"] == b["served_scenario"]
    assert {k: v["threshold"] for k, v in a["scenarios"].items()} == {
        k: v["threshold"] for k, v in b["scenarios"].items()
    }


def test_study_never_sees_test_arrays(run, monkeypatch):  # D3
    seen = {}
    real_fit = P._fit

    def spy(feats, *a, **kw):
        seen.update(dict.fromkeys(feats))
        return real_fit(feats, *a, **kw)

    monkeypatch.setattr(P, "_fit", spy)
    P.stage_study(run["paths"], run["feats"], run["items"], run["grid"])
    assert seen and not any(k.startswith("test_") for k in seen)


def test_study_averages_over_seeds(run):  # G3
    s = run["study"]
    assert all(st["n_seeds"] == 2 for st in s["settings"])
    for fam, sel in s["selection"].items():
        best = max(
            (st for st in s["settings"] if st["family"] == fam),
            key=lambda st: (st["val_auroc_mean"], st["val_ap_mean"]),
        )
        assert sel["run_keys"] == best["run_keys"]


def test_test_set_is_evaluated_once(run):  # D3
    with pytest.raises(RuntimeError, match="already evaluated"):
        P.stage_evaluate(run["paths"], run["splits"], run["feats"], run["study"], run["grid"], n_boot=10)


def test_study_resumes_from_disk(run):
    assert P.load_study(run["paths"])["groups"] == run["study"]["groups"]


def test_quality_covers_selected_sets_and_baselines(run):  # Q1 Q2 Q3
    for name in ("vae", "diffusion", "copypaste", "augment"):
        q = run["quality"][name]
        assert {"n", "fidelity_mean", "diversity", "memorization_frac", "source_similarity_mean"} <= set(q)
        assert 0.0 <= q["memorization_frac"] <= 1.0


def test_no_synthetic_source_comes_from_test(run):  # D3
    by_path = {r["path"]: r["split"] for r in run["splits"]["records"]}
    for it in run["items"]:
        for key in ("source_normal", "source_defect"):
            rel = it[key].split("data/fake/", 1)[1]
            assert by_path[rel] in {"train", "train_defect"}, (key, it[key])


@pytest.mark.parametrize("stage", ["diffusion", "vae"])
def test_leakage_guard_fires_inside_stage(run, monkeypatch, stage):  # D3 mutation check
    test_rec = next(r for r in P.records(run["splits"], split="test") if r.label == 0)
    real_records = P.records

    def poisoned(splits, split=None, **kw):
        out = real_records(splits, split=split, **kw)
        return [test_rec, *out] if split == "train" else out

    monkeypatch.setattr(P, "records", poisoned)
    with pytest.raises(LeakageError):
        if stage == "diffusion":
            P.stage_generate_diffusion(run["paths"], run["splits"], run["grid"], "cpu", pipe=FakePipe())
        else:
            P.stage_generate_vae(
                run["paths"], run["splits"], run["grid"], "cpu", VAEConfig(size=32, epochs=1)
            )


def test_splits_on_disk_still_verify(run):  # D1
    load_splits(run["paths"].splits, run["paths"].category_root, verify_files=True)


def test_report_from_pipeline_results_is_fully_traceable(run):  # R1 R2
    from src.report_assistant import build_report, verify_report

    md = build_report(run["paths"].results)
    assert verify_report(md, run["paths"].results) == []
    for name in ("real_plus_copypaste", "real_plus_diffusion_ctrl"):
        assert name in md


def test_generation_resumes_without_regenerating(run, monkeypatch):  # resume after disconnect
    import src.augment as A

    def boom(*a, **k):
        raise AssertionError("a completed run was regenerated")

    monkeypatch.setattr(A, "generate_copypaste_defects", boom)
    monkeypatch.setattr(A, "generate_augment_defects", boom)
    again = P.stage_generate_baselines(run["paths"], run["splits"], run["grid"])
    assert [it["path"] for it in again] == [
        it["path"] for it in run["items"] if it["family"] in ("copypaste", "augment")
    ]


def test_lock_is_written_before_scoring(run):  # D3
    lock = json.loads((run["paths"].results / ".test_lock.json").read_text())
    assert lock["state"] == "completed" and lock["selection_sha256"]
