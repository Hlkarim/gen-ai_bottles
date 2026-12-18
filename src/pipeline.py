"""End-to-end experiment: splits -> generation -> features -> study (val) -> test -> report inputs.

Called step by step from the Colab notebook. Every stage writes JSON under ``results/``.
Selection (generation setting, threshold, served model) uses ``val`` only: :func:`stage_study`
receives a view of the features without any ``test_*`` array. ``test`` is read once, in
:func:`stage_evaluate`, which writes a lock file and refuses a second run unless ``force=True``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.config import (
    FEATURE_SIZE,
    NON_INFERIORITY_MARGIN,
    SEED,
    ProjectPaths,
    env_info,
    read_json,
    set_seed,
    write_json,
)
from src.data import Record, load_image, load_splits, make_splits, records, save_splits

SCENARIO_BASE = "real_only"
RUN_SEED_STRIDE = 10_000  # per-image seeds of run s are s*stride + i: no overlap between runs
CONTROL_SEED = 900_000  # synthetic-normal controls and copy-paste/augment baselines
LOCK_NAME = ".test_lock.json"


@dataclass
class StudyGrid:
    """Generation parameters explored on ``val`` (spec G3): every setting at every seed."""

    n_per_run: int = 20
    diffusion_steps: tuple[int, ...] = (15, 30, 50)
    diffusion_strengths: tuple[float, ...] = (0.6, 0.8, 1.0)
    vae_temperatures: tuple[float, ...] = (0.5, 1.0, 1.5)
    seeds: tuple[int, ...] = (0, 1, 2)
    families: tuple[str, ...] = ("diffusion", "vae")

    def settings(self, family: str) -> list[dict]:
        if family == "diffusion":
            return [
                {"steps": s, "strength": f}
                for s, f in itertools.product(self.diffusion_steps, self.diffusion_strengths)
            ]
        return [{"temperature": t} for t in self.vae_temperatures]

    def runs(self, family: str) -> list[dict]:
        return [{**s, "seed": seed} for s in self.settings(family) for seed in self.seeds]

    def control_setting(self, family: str) -> dict:
        """Middle setting, used for the synthetic-normal control set."""
        settings = self.settings(family)
        return settings[len(settings) // 2]

    @property
    def n_baseline(self) -> int:
        """Size of one selected synthetic set (all seeds of a setting) and of each baseline set."""
        return self.n_per_run * len(self.seeds)


def run_key(family: str, params: dict) -> str:
    return family + "|" + "|".join(f"{k}={params[k]}" for k in sorted(params))


def _folder(key: str) -> str:
    return key.replace("|", "_")


def _out(paths: ProjectPaths, key: str) -> Path:
    return paths.synthetic / key.split("|")[0] / _folder(key)


# ---------------------------------------------------------------- stage 1: splits
def stage_splits(paths: ProjectPaths, force: bool = False) -> dict:
    """Create the split once (frozen), or load and verify the existing one."""
    if paths.splits.exists() and not force:
        return load_splits(paths.splits, paths.category_root, verify_files=True)
    splits = make_splits(paths.category_root, seed=SEED)
    save_splits(splits, paths.splits, force=force)
    return splits


# ---------------------------------------------------------------- stage 2: generation
def stage_generate_vae(
    paths: ProjectPaths, splits: dict, grid: StudyGrid, device: str, vae_cfg=None
) -> tuple[list[dict], list[float]]:
    from src.generate_vae import VAEConfig, generate_vae_defects, generate_vae_normals, train_vae

    cfg = vae_cfg or VAEConfig()
    normals, defects = records(splits, split="train"), records(splits, split="train_defect")
    vae, history = train_vae(normals, defects, paths.category_root, cfg, splits, device, SEED)
    items: list[dict] = []
    for params in grid.runs("vae"):
        key = run_key("vae", params)
        items += generate_vae_defects(
            vae,
            normals,
            defects,
            paths.category_root,
            grid.n_per_run,
            params["temperature"],
            RUN_SEED_STRIDE * params["seed"],
            _out(paths, key),
            splits,
            device,
        )
    items += generate_vae_normals(
        vae,
        normals,
        defects,
        paths.category_root,
        grid.n_baseline,
        CONTROL_SEED,
        _out(paths, "vae|control"),
        splits,
        device,
    )
    return items, history


def stage_generate_diffusion(
    paths: ProjectPaths, splits: dict, grid: StudyGrid, device: str, base_cfg=None, pipe=None
) -> list[dict]:
    from src.generate_diffusion import (
        DiffusionConfig,
        generate_diffusion_defects,
        generate_diffusion_normals,
        load_pipeline,
    )

    base = base_cfg or DiffusionConfig()
    pipe = pipe or load_pipeline(base.model_id, device)
    normals, defects = records(splits, split="train"), records(splits, split="train_defect")
    items: list[dict] = []
    for params in grid.runs("diffusion"):
        cfg = DiffusionConfig(**{**asdict(base), "steps": params["steps"], "strength": params["strength"]})
        key = run_key("diffusion", params)
        items += generate_diffusion_defects(
            pipe,
            normals,
            defects,
            paths.category_root,
            grid.n_per_run,
            cfg,
            RUN_SEED_STRIDE * params["seed"],
            _out(paths, key),
            splits,
            device=device,
        )
    mid = grid.control_setting("diffusion")
    cfg = DiffusionConfig(**{**asdict(base), **mid})
    items += generate_diffusion_normals(
        pipe,
        normals,
        defects,
        paths.category_root,
        grid.n_baseline,
        cfg,
        CONTROL_SEED,
        _out(paths, "diffusion|control"),
        splits,
        device=device,
    )
    return items


def stage_generate_baselines(paths: ProjectPaths, splits: dict, grid: StudyGrid) -> list[dict]:
    """Cheap, non-generative baselines of the same size as a selected synthetic set."""
    from src.augment import generate_augment_defects, generate_copypaste_defects

    normals, defects = records(splits, split="train"), records(splits, split="train_defect")
    cat, n = paths.category_root, grid.n_baseline
    return generate_copypaste_defects(
        normals, defects, cat, n, CONTROL_SEED, _out(paths, "copypaste|main"), splits
    ) + generate_augment_defects(defects, cat, n, CONTROL_SEED, _out(paths, "augment|main"), splits)


def save_manifest(paths: ProjectPaths, items: list[dict]) -> Path:
    return write_json(paths.results / "synthetic_manifest.json", {"items": items})


def group_runs(items: list[dict], grid: StudyGrid) -> dict[str, list[int]]:
    """Map run key -> item indices, from the folder each run was written to."""
    keys = [run_key(f, p) for f in grid.families for p in grid.runs(f)]
    keys += [f"{f}|control" for f in grid.families] + ["copypaste|main", "augment|main"]
    groups: dict[str, list[int]] = {}
    for key in keys:
        tag = f"/{_folder(key)}/"
        idx = [i for i, it in enumerate(items) if tag in "/" + it["path"]]
        if idx:
            groups[key] = idx
    return groups


# ---------------------------------------------------------------- stage 3: features
def stage_features(
    paths: ProjectPaths, splits: dict, items: list[dict], device: str, extractor=None
) -> dict[str, np.ndarray]:
    """Global embeddings for every split and synthetic image; patch features for train/val/test."""
    from src.features import FeatureExtractor

    ext = extractor or FeatureExtractor(device=device, pretrained=True, image_size=FEATURE_SIZE)
    feats: dict[str, np.ndarray] = {}
    for split in ("train", "train_defect", "val", "test"):
        recs = records(splits, split=split)
        images = [load_image(paths.category_root / r.path) for r in recs]
        feats[f"{split}_global"] = ext.global_features(images)
        feats[f"{split}_y"] = np.array([r.label for r in recs])
        if split != "train_defect":
            feats[f"{split}_patch"] = ext.patch_features(images)
    empty = np.zeros((0, feats["train_global"].shape[1]), np.float32)
    synth = [load_image(paths.root / it["path"]) for it in items]
    sources = [load_image(paths.root / it["source_normal"]) for it in items]  # SYNTH paths are root-relative
    feats["synth_global"] = ext.global_features(synth) if items else empty
    feats["synth_source_global"] = ext.global_features(sources) if items else empty
    feats["synth_y"] = np.array([it.get("label", 1) for it in items], int)
    paths.results.mkdir(parents=True, exist_ok=True)
    np.savez(paths.results / "features_cache.npz", **{k: v for k, v in feats.items() if "patch" not in k})
    return feats


def val_view(feats: dict) -> dict:
    """Features without any test array: the only input the study is allowed to see."""
    return {k: v for k, v in feats.items() if not k.startswith("test_")}


# ---------------------------------------------------------------- training helpers
def _fit(feats: dict, pos: list[int] | None = None, neg: list[int] | None = None, use_real: bool = True):
    """Logistic regression on train normals (+ real k-shot defects) (+ synthetic pos/neg)."""
    from src.detect import SupervisedDetector

    xs, ys = [feats["train_global"]], [np.zeros(len(feats["train_global"]), int)]
    if use_real:
        xs.append(feats["train_defect_global"])
        ys.append(np.ones(len(feats["train_defect_global"]), int))
    for idx, label in ((pos, 1), (neg, 0)):
        if idx:
            xs.append(feats["synth_global"][idx])
            ys.append(np.full(len(idx), label))
    n_train = {
        "normal": len(feats["train_global"]),
        "real_defect": len(feats["train_defect_global"]) if use_real else 0,
        "synthetic": len(pos or []),
        "synthetic_normal": len(neg or []),
    }
    return SupervisedDetector(seed=SEED).fit(np.concatenate(xs), np.concatenate(ys)), n_train


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


# ---------------------------------------------------------------- stage 4: study on val
def stage_study(paths: ProjectPaths, feats: dict, items: list[dict], grid: StudyGrid) -> dict:
    """Score every run on val, average over seeds per setting, select one setting per family."""
    from sklearn.metrics import average_precision_score

    fv = val_view(feats)
    groups = group_runs(items, grid)
    base_val = _auroc(fv["val_y"], _fit(fv)[0].score(fv["val_global"]))
    runs = []
    for fam in grid.families:
        for params in grid.runs(fam):
            key = run_key(fam, params)
            if key not in groups:
                continue
            s_val = _fit(fv, groups[key])[0].score(fv["val_global"])
            auroc = _auroc(fv["val_y"], s_val)
            runs.append(
                {
                    "family": fam,
                    "steps": params.get("steps"),
                    "strength": params.get("strength"),
                    "temperature": params.get("temperature"),
                    "seed": params["seed"],
                    "effective_steps": int(params["steps"] * params["strength"])
                    if fam == "diffusion"
                    else None,
                    "val_auroc": auroc,
                    "val_ap": float(average_precision_score(fv["val_y"], s_val)),
                    "val_delta": auroc - base_val,
                    "n": len(groups[key]),
                    "run_key": key,
                }
            )
    settings, selection = [], {}
    for fam in grid.families:
        for setting in grid.settings(fam):
            rs = [r for r in runs if r["family"] == fam and all(r[k] == v for k, v in setting.items())]
            if not rs:
                continue
            aucs = np.array([r["val_auroc"] for r in rs])
            settings.append(
                {
                    "family": fam,
                    "steps": setting.get("steps"),
                    "strength": setting.get("strength"),
                    "temperature": setting.get("temperature"),
                    "effective_steps": rs[0]["effective_steps"],
                    "val_auroc_mean": float(aucs.mean()),
                    "val_auroc_sd": float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0,
                    "val_ap_mean": float(np.mean([r["val_ap"] for r in rs])),
                    "val_delta_mean": float(aucs.mean() - base_val),
                    "n_seeds": len(rs),
                    "run_keys": [r["run_key"] for r in rs],
                }
            )
        fam_settings = [s for s in settings if s["family"] == fam]
        if fam_settings:
            selection[fam] = max(fam_settings, key=lambda s: (s["val_auroc_mean"], s["val_ap_mean"]))
    study = {
        "runs": runs,
        "settings": settings,
        "selection": selection,
        "baseline_val_auroc": base_val,
        "groups": groups,
    }
    write_json(paths.results / "study.json", study)
    return study


def load_study(paths: ProjectPaths) -> dict:
    """Reload study.json after a Colab restart (groups are persisted)."""
    return read_json(paths.results / "study.json")


# ---------------------------------------------------------------- stage 5: final test (once)
def _scenario_sets(study: dict) -> dict[str, dict]:
    groups, out = study["groups"], {}
    for fam, sel in study["selection"].items():
        pos = [i for k in sel["run_keys"] for i in groups[k]]
        out[f"real_plus_{fam}"] = {"pos": pos}
        out[f"synth_only_{fam}"] = {"pos": pos, "use_real": False}
        if f"{fam}|control" in groups:
            out[f"real_plus_{fam}_ctrl"] = {"pos": pos, "neg": groups[f"{fam}|control"]}
    for base in ("copypaste", "augment"):
        if f"{base}|main" in groups:
            out[f"real_plus_{base}"] = {"pos": groups[f"{base}|main"]}
    return out


def _shortcut(feats: dict, ctrl: list[int], seed: int = SEED) -> float:
    """CV AUROC of synthetic normals vs real train normals (train side only); ~0.5 = no shortcut."""
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from src.detect import SupervisedDetector

    x = np.concatenate([feats["train_global"], feats["synth_global"][ctrl]])
    y = np.r_[np.zeros(len(feats["train_global"]), int), np.ones(len(ctrl), int)]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    proba = cross_val_predict(SupervisedDetector(seed=seed).pipe, x, y, cv=cv, method="predict_proba")[:, 1]
    return _auroc(y, proba)


def stage_evaluate(
    paths: ProjectPaths,
    splits: dict,
    feats: dict,
    study: dict,
    grid: StudyGrid,
    n_boot: int = 1000,
    device: str = "cpu",
    force: bool = False,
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

    lock = paths.results / LOCK_NAME
    if lock.exists() and not force:
        raise RuntimeError(f"Test set already evaluated ({lock}). Re-running would allow test-set tuning.")
    fitted, stages = {}, {}
    with Bench("patchcore") as b:
        fitted["patchcore"] = (
            PatchCoreLite(seed=SEED, device=device).fit(feats["train_patch"]),
            "patchcore",
            {"normal": len(feats["train_patch"]), "real_defect": 0, "synthetic": 0, "synthetic_normal": 0},
        )
    stages["fit_patchcore"] = b.result
    with Bench("supervised") as b:
        base_model, base_n = _fit(feats)
        fitted[SCENARIO_BASE] = (base_model, "supervised", base_n)
        for name, spec in _scenario_sets(study).items():
            model, n_train = _fit(feats, spec.get("pos"), spec.get("neg"), spec.get("use_real", True))
            fitted[name] = (model, "supervised", n_train)
    stages["fit_supervised"] = b.result

    def score(model, kind: str, split: str) -> np.ndarray:
        return model.score(feats[f"{split}_patch"] if kind == "patchcore" else feats[f"{split}_global"])

    scenarios, test_scores = {}, {}
    y_val, y_test = feats["val_y"], feats["test_y"]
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
    deltas = {
        n: paired_bootstrap_delta(y_test, test_scores[SCENARIO_BASE], s, n_boot, SEED)
        for n, s in test_scores.items()
        if n != SCENARIO_BASE
    }
    two_sided = {
        n: min(1.0, 2 * min(d["p_le_0"], 1 - d["p_le_0"]))
        for n, d in deltas.items()
        if d.get("p_le_0") is not None and d["p_le_0"] == d["p_le_0"]
    }

    # pre-declared primary analysis: test delta of EVERY generation run (not only the selected one)
    base_test = _auroc(y_test, test_scores[SCENARIO_BASE])
    run_level = {}
    for fam in grid.families:
        ds = np.array(
            [
                _auroc(y_test, _fit(feats, study["groups"][k])[0].score(feats["test_global"])) - base_test
                for k in (run_key(fam, p) for p in grid.runs(fam))
                if k in study["groups"]
            ]
        )
        if len(ds):
            run_level[fam] = {
                "n_runs": len(ds),
                "mean_delta": float(ds.mean()),
                "sd_delta": float(ds.std(ddof=1)) if len(ds) > 1 else 0.0,
                "min_delta": float(ds.min()),
                "max_delta": float(ds.max()),
                "frac_runs_positive": float((ds > 0).mean()),
            }
    shortcut = {
        fam: {"auroc": _shortcut(feats, study["groups"][f"{fam}|control"])}
        for fam in grid.families
        if f"{fam}|control" in study["groups"]
    }

    served = max(scenarios, key=lambda k: (scenarios[k]["val"]["auroc"] or 0, scenarios[k]["val"]["ap"] or 0))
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
    metrics = {
        "scenarios": scenarios,
        "deltas": deltas,
        "holm": holm(two_sided) if two_sided else {},
        "run_level": run_level,
        "shortcut": shortcut,
        "margin": NON_INFERIORITY_MARGIN,
        "threshold_rule": "youden_midpoint_on_val",
        "selection": public_sel,
        "served_scenario": served,
        "split_fingerprint": splits["meta"]["fingerprint"],
        "n_by_split": splits["meta"]["n_by_split"],
    }
    write_json(paths.results / "metrics.json", metrics)
    selection_hash = hashlib.sha256(json.dumps(public_sel, sort_keys=True, default=str).encode()).hexdigest()
    write_json(lock, {"selection_sha256": selection_hash, "forced": force})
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


# ---------------------------------------------------------------- stage 6: quality + bench
def stage_quality(paths: ProjectPaths, feats: dict, study: dict) -> dict:
    """Quality of each selected synthetic set and of the baselines (spec Q1-Q3), centred embeddings."""
    from src.quality import calibrated_threshold, quality_report

    center = feats["train_global"].mean(0)
    thr = calibrated_threshold(feats["train_global"], feats["train_global"], center=center, q=0.99)
    sets = {
        fam: [i for k in sel["run_keys"] for i in study["groups"][k]]
        for fam, sel in study["selection"].items()
    }
    sets.update(
        {b: study["groups"][f"{b}|main"] for b in ("copypaste", "augment") if f"{b}|main" in study["groups"]}
    )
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


def seed_everything() -> None:
    set_seed(SEED)


__all__ = [
    "Record",
    "StudyGrid",
    "group_runs",
    "load_study",
    "run_key",
    "save_bench",
    "save_manifest",
    "stage_evaluate",
    "stage_features",
    "stage_generate_baselines",
    "stage_generate_diffusion",
    "stage_generate_vae",
    "stage_quality",
    "stage_splits",
    "stage_study",
    "val_view",
]
