"""Test-side stages: final evaluation (once), primary contrasts, run-level analysis, shortcut
diagnostic, quality of synthetic sets, examples and bench.

Pre-declared primary analysis (spec E3, ADR-008): for each generative family f, the contrasts
``real_plus_f`` vs ``real_only``, vs ``real_plus_copypaste`` and vs ``real_plus_augment`` (Holm over
these 6). A gain is attributable to the generative model only if f beats both cheap baselines.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import (
    FEATURE_SIZE,
    NON_INFERIORITY_MARGIN,
    SEED,
    ProjectPaths,
    env_info,
    read_json,
    write_json,
)
from src.data import records

LOCK_NAME = ".test_lock.json"
SHORTCUT_LIMIT = 0.7  # declared before any run: control AUROC above this = probable shortcut


def _pipeline():
    from src import pipeline

    return pipeline


def _selected_sets(study: dict, grid) -> dict[str, dict]:
    """Positive (and control) index sets per scenario; all positive sets have the same size."""
    P, groups, out = _pipeline(), study["groups"], {}
    for fam, sel in study["selection"].items():
        if fam not in grid.families:
            continue
        pos = [i for k in sel["run_keys"] for i in groups[k]]
        setting = (
            {k: sel[k] for k in ("steps", "strength") if sel.get(k) is not None} if fam == "diffusion" else {}
        )
        ctrl = groups.get(P.control_key(fam, setting), [])
        out[f"real_plus_{fam}"] = {"pos": pos}
        out[f"synth_only_{fam}"] = {"pos": pos, "use_real": False}
        if ctrl:
            out[f"real_plus_{fam}_ctrl"] = {"pos": pos, "neg": ctrl, "ctrl_setting": setting}
    for base in P.BASELINES:
        pos = [i for p in grid.runs(base) for i in groups.get(P.run_key(base, p), [])]
        if pos:
            out[f"real_plus_{base}"] = {"pos": pos}
    sizes = {
        k: len(v["pos"]) for k, v in out.items() if k.startswith("real_plus_") and not k.endswith("_ctrl")
    }
    if len(set(sizes.values())) > 1:
        raise ValueError(f"Synthetic and baseline sets must have equal size, got {sizes}")
    return out


def _shortcut(feats: dict, items: list[dict], ctrl: list[int], paths: ProjectPaths, splits: dict) -> float:
    """CV AUROC of synthetic normals vs real train normals; folds grouped by source image, so a
    synthetic image and its source never sit on both sides. ~0.5 = no shortcut."""
    from sklearn.model_selection import GroupKFold, cross_val_predict

    from src.detect import SupervisedDetector

    train_paths = [r.path for r in records(splits, split="train")]
    cat = paths.category_root.resolve()
    src_rel = [
        Path(paths.root / items[i]["source_normal"]).resolve().relative_to(cat).as_posix() for i in ctrl
    ]
    names = {p: g for g, p in enumerate(train_paths)}
    groups = np.r_[np.arange(len(train_paths)), [names.get(s, len(names) + j) for j, s in enumerate(src_rel)]]
    x = np.concatenate([feats["train_global"], feats["synth_global"][ctrl]])
    y = np.r_[np.zeros(len(train_paths), int), np.ones(len(ctrl), int)]
    proba = cross_val_predict(
        SupervisedDetector(seed=SEED).pipe,
        x,
        y,
        cv=GroupKFold(n_splits=5),
        groups=groups,
        method="predict_proba",
    )[:, 1]
    return _pipeline().auroc(y, proba)


def _run_level(feats: dict, study: dict, grid, base_scores: np.ndarray, n_boot: int) -> dict:
    """Test delta of EVERY run vs real_only, with a joint stratified bootstrap CI of the family mean."""
    from src.evaluate import stratified_indices

    P, y = _pipeline(), feats["test_y"]
    idx_boot = stratified_indices(y, n_boot, SEED)
    out = {}
    for fam in P.all_families(grid):
        keys = [P.run_key(fam, p) for p in grid.runs(fam) if P.run_key(fam, p) in study["groups"]]
        if not keys:
            continue
        scores = [P.fit_supervised(feats, study["groups"][k])[0].score(feats["test_global"]) for k in keys]
        ds = np.array([P.auroc(y, s) for s in scores]) - P.auroc(y, base_scores)
        boot = [
            np.mean([P.auroc(y[i], s[i]) for s in scores]) - P.auroc(y[i], base_scores[i]) for i in idx_boot
        ]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sel_keys = study["selection"].get(fam, {}).get("run_keys", [])
        sel = [d for k, d in zip(keys, ds, strict=True) if k in sel_keys]
        out[fam] = {
            "n_runs": len(ds),
            "mean_delta": float(ds.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "sd_delta": float(ds.std(ddof=1)) if len(ds) > 1 else 0.0,
            "min_delta": float(ds.min()),
            "max_delta": float(ds.max()),
            "frac_runs_positive": float((ds > 0).mean()),
            "selected_setting_delta": float(np.mean(sel)) if sel else None,
        }
    return out


def stage_evaluate(
    paths: ProjectPaths,
    splits: dict,
    feats: dict,
    study: dict,
    grid,
    n_boot: int = 1000,
    device: str = "cpu",
    force: bool = False,
    items: list[dict] | None = None,
) -> dict:
    """Fit every scenario, fix thresholds on val, evaluate ONCE on test, save the served model."""
    from src.detect import PatchCoreLite, save_bundle
    from src.evaluate import (
        Bench,
        bootstrap_ci,
        choose_threshold,
        compute_metrics,
        holm,
        paired_bootstrap_delta,
    )

    P = _pipeline()
    lock = paths.results / LOCK_NAME
    previous = read_json(lock) if lock.exists() else None
    if previous and not force:
        raise RuntimeError(f"Test set already evaluated ({lock}). Re-running would allow test-set tuning.")
    write_json(lock, {"state": "started", "forced": force, "previous": previous})  # before any test score

    sets = _selected_sets(study, grid)
    fitted, stages = {}, {}
    with Bench("patchcore") as b:
        pc = PatchCoreLite(seed=SEED, device=device).fit(feats["train_patch"])
        fitted["patchcore"] = (
            pc,
            "patchcore",
            {"normal": len(feats["train_patch"]), "real_defect": 0, "synthetic": 0, "synthetic_normal": 0},
        )
    stages["fit_patchcore"] = b.result
    with Bench("supervised") as b:
        base_model, base_n = P.fit_supervised(feats)
        fitted[P.SCENARIO_BASE] = (base_model, "supervised", base_n)
        for name, spec in sets.items():
            model, n_train = P.fit_supervised(
                feats, spec.get("pos"), spec.get("neg"), spec.get("use_real", True)
            )
            fitted[name] = (model, "supervised", n_train)
    stages["fit_supervised"] = b.result

    def score(model, kind: str, split: str) -> np.ndarray:
        return model.score(feats[f"{split}_patch"] if kind == "patchcore" else feats[f"{split}_global"])

    y_val, y_test = feats["val_y"], feats["test_y"]
    scenarios, test_scores = {}, {}
    for name, (model, kind, n_train) in fitted.items():
        s_val, s_test = score(model, kind, "val"), score(model, kind, "test")
        thr = choose_threshold(y_val, s_val)
        test_m = compute_metrics(y_test, s_test, thr)
        test_m["auroc_ci"] = list(bootstrap_ci(y_test, s_test, "auroc", n_boot, SEED))
        scenarios[name] = {
            "kind": kind,
            "n_train": n_train,
            "threshold": thr,
            "val": compute_metrics(y_val, s_val, thr),
            "test": test_m,
        }
        test_scores[name] = s_test

    with Bench("statistics") as b:
        base = test_scores[P.SCENARIO_BASE]
        deltas = {
            n: paired_bootstrap_delta(y_test, base, s, n_boot, SEED)
            for n, s in test_scores.items()
            if n != P.SCENARIO_BASE
        }
        contrasts = {}
        for fam in grid.families:
            a = f"real_plus_{fam}"
            for bname in (P.SCENARIO_BASE, "real_plus_copypaste", "real_plus_augment"):
                if a in test_scores and bname in test_scores:
                    d = paired_bootstrap_delta(y_test, test_scores[bname], test_scores[a], n_boot, SEED)
                    contrasts[f"{a}_vs_{bname}"] = {"a": a, "b": bname, **d}
        pvals = {k: c["p_two_sided"] for k, c in contrasts.items() if c["p_two_sided"] == c["p_two_sided"]}
        run_level = _run_level(feats, study, grid, base, n_boot)
        shortcut = {}
        if items is not None:
            for fam in grid.families:
                ctrl = sets.get(f"real_plus_{fam}_ctrl")
                if ctrl:
                    where = ctrl["ctrl_setting"] or "z=mu"
                    shortcut[fam] = {
                        "auroc": _shortcut(feats, items, ctrl["neg"], paths, splits),
                        "measured_on": f"control normals at {where}, GroupKFold(5) by source image",
                    }
    stages["statistics"] = b.result

    served = max(
        scenarios,
        key=lambda k: tuple(float(np.nan_to_num(scenarios[k]["val"][m] or 0.0)) for m in ("auroc", "ap")),
    )
    model, kind, _ = fitted[served]
    paths.models.mkdir(parents=True, exist_ok=True)
    bundle = save_bundle(
        paths.models / "detector.joblib",
        kind=kind,
        model=model,
        threshold=scenarios[served]["threshold"],
        scenario=served,
        feature_size=FEATURE_SIZE,
        meta={"selected_on": "val", "val_auroc": scenarios[served]["val"]["auroc"]},
    )
    Path(str(bundle) + ".sha256").write_text(hashlib.sha256(Path(bundle).read_bytes()).hexdigest() + "\n")
    write_json(
        paths.results / "examples.json",
        {"scenario": served, **_examples(splits, test_scores[served], scenarios[served]["threshold"])},
    )

    public_sel = {f: {k: v for k, v in s.items() if k != "run_keys"} for f, s in study["selection"].items()}
    design = {
        "n_boot": n_boot,
        "bootstrap_seed": SEED,
        "val_n_pos": int(y_val.sum()),
        "val_n_neg": int((y_val == 0).sum()),
        "test_n_pos": int(y_test.sum()),
        "test_n_neg": int((y_test == 0).sum()),
        "shortcut_limit": SHORTCUT_LIMIT,
        "device": device,
        "ctrl_setting": {
            k[len("real_plus_") : -len("_ctrl")]: v["ctrl_setting"]
            for k, v in sets.items()
            if k.endswith("_ctrl")
        },
        "primary_family_definition": "real_plus_<f> vs real_only / real_plus_copypaste / real_plus_augment",
    }
    metrics = {
        "scenarios": scenarios,
        "deltas": deltas,
        "contrasts": contrasts,
        "primary_family": list(contrasts),
        "holm": holm(pvals) if pvals else {},
        "run_level": run_level,
        "shortcut": shortcut,
        "margin": NON_INFERIORITY_MARGIN,
        "threshold_rule": "youden_midpoint_on_val",
        "design": design,
        "selection": public_sel,
        "served_scenario": served,
        "split_fingerprint": splits["meta"]["fingerprint"],
        "n_by_split": splits["meta"]["n_by_split"],
    }
    write_json(paths.results / "metrics.json", metrics)
    sel_hash = hashlib.sha256(json.dumps(public_sel, sort_keys=True, default=str).encode()).hexdigest()
    write_json(
        lock, {"state": "completed", "forced": force, "previous": previous, "selection_sha256": sel_hash}
    )
    return {"metrics": metrics, "stages": stages}


def _examples(splits: dict, s_test: np.ndarray, thr: float, k: int = 4) -> dict:
    """Highest-scoring false positives, lowest-scoring false negatives, best true positives."""
    recs = records(splits, split="test")
    y = np.array([r.label for r in recs])
    pred = s_test >= thr

    def rows(order, keep) -> list[dict]:
        idx = [i for i in order if keep(i)][:k]
        return [{"path": recs[i].path, "defect": recs[i].defect, "score": float(s_test[i])} for i in idx]

    return {
        "false_positives": rows(np.argsort(-s_test), lambda i: pred[i] and y[i] == 0),
        "false_negatives": rows(np.argsort(s_test), lambda i: not pred[i] and y[i] == 1),
        "true_positives": rows(np.argsort(-s_test), lambda i: pred[i] and y[i] == 1),
    }


def stage_quality(paths: ProjectPaths, feats: dict, study: dict, grid=None) -> dict:
    """Quality of each selected synthetic set and of the baselines (spec Q1-Q3), centred embeddings."""
    from src.quality import calibrated_threshold, quality_report

    P = _pipeline()
    grid = grid or P.StudyGrid()
    center = feats["train_global"].mean(0)
    thr = calibrated_threshold(feats["train_global"], feats["train_global"], center=center, q=0.99)
    groups = study["groups"]
    sets = {
        fam: [i for k in sel["run_keys"] for i in groups[k]]
        for fam, sel in study["selection"].items()
        if fam in grid.families
    }
    for base in P.BASELINES:
        idx = [i for p in grid.runs(base) for i in groups.get(P.run_key(base, p), [])]
        if idx:
            sets[base] = idx
    out = {
        name: {
            **quality_report(
                feats["synth_global"][idx],
                feats["train_defect_global"],
                feats["synth_source_global"][idx],
                center=center,
                thr=thr,
            ),
            "memorization_threshold": thr,
        }
        for name, idx in sets.items()
    }
    write_json(paths.results / "quality.json", out)
    return out


def save_bench(paths: ProjectPaths, stages: dict) -> Path:
    bench_path = paths.results / "bench.json"
    old = read_json(bench_path).get("stages", {}) if bench_path.exists() else {}
    return write_json(bench_path, {"env": env_info(), "stages": {**old, **stages}})
