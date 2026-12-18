"""End-to-end experiment: splits -> generation -> features -> study (val) -> test -> report inputs.

Called step by step from the Colab notebook. Every stage writes JSON under ``results/``.
Selection (generation parameters, threshold, served model) uses ``val`` only; ``test`` is
touched once, in :func:`stage_evaluate`.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.config import FEATURE_SIZE, SEED, ProjectPaths, env_info, read_json, set_seed, write_json
from src.data import Record, load_image, load_splits, make_splits, records, save_splits

SCENARIO_BASE = "real_only"
RUN_SEED_STRIDE = 10_000  # per-image seeds of run s are s*stride + i: no overlap between runs


@dataclass
class StudyGrid:
    """Generation parameters explored on ``val`` (spec G3)."""

    n_per_run: int = 30
    diffusion_steps: tuple[int, ...] = (15, 30, 50)
    diffusion_strengths: tuple[float, ...] = (0.6, 0.8, 1.0)
    vae_temperatures: tuple[float, ...] = (0.5, 1.0, 1.5)
    seeds: tuple[int, ...] = (0, 1, 2)
    families: tuple[str, ...] = ("diffusion", "vae")
    extra: dict = field(default_factory=dict)

    def runs(self, family: str) -> list[dict]:
        """Param grid at seed 0, plus seeds 1..k at the middle setting (seed effect)."""
        if family == "diffusion":
            grid = [{"steps": s, "strength": f, "seed": self.seeds[0]}
                    for s, f in itertools.product(self.diffusion_steps, self.diffusion_strengths)]
            mid = {"steps": self.diffusion_steps[len(self.diffusion_steps) // 2],
                   "strength": self.diffusion_strengths[len(self.diffusion_strengths) // 2]}
        else:
            grid = [{"temperature": t, "seed": self.seeds[0]} for t in self.vae_temperatures]
            mid = {"temperature": self.vae_temperatures[len(self.vae_temperatures) // 2]}
        grid += [{**mid, "seed": s} for s in self.seeds[1:]]
        return grid


def run_key(family: str, params: dict) -> str:
    return family + "|" + "|".join(f"{k}={params[k]}" for k in sorted(params))


# ---------------------------------------------------------------- stage 1: splits
def stage_splits(paths: ProjectPaths, force: bool = False) -> dict:
    """Create the split once (frozen), or load and verify the existing one."""
    if paths.splits.exists() and not force:
        return load_splits(paths.splits, paths.category_root, verify_files=True)
    splits = make_splits(paths.category_root, seed=SEED)
    save_splits(splits, paths.splits, force=force)
    return splits


# ---------------------------------------------------------------- stage 2: generation
def stage_generate_vae(paths: ProjectPaths, splits: dict, grid: StudyGrid, device: str,
                       vae_cfg=None) -> tuple[list[dict], list[float]]:
    from src.generate_vae import VAEConfig, generate_vae_defects, train_vae

    cfg = vae_cfg or VAEConfig()
    normals = records(splits, split="train")
    defects = records(splits, split="train_defect")
    vae, history = train_vae(normals, defects, paths.category_root, cfg, splits, device, SEED)
    items: list[dict] = []
    for params in grid.runs("vae"):
        out = paths.synthetic / "vae" / run_key("vae", params).replace("|", "_")
        items += generate_vae_defects(vae, normals, defects, paths.category_root, grid.n_per_run,
                                      params["temperature"], RUN_SEED_STRIDE * params["seed"], out, splits,
                                      device)
    return items, history


def stage_generate_diffusion(paths: ProjectPaths, splits: dict, grid: StudyGrid, device: str,
                             base_cfg=None, pipe=None) -> list[dict]:
    from src.generate_diffusion import DiffusionConfig, generate_diffusion_defects, load_pipeline

    base = base_cfg or DiffusionConfig()
    pipe = pipe or load_pipeline(base.model_id, device)
    normals = records(splits, split="train")
    defects = records(splits, split="train_defect")
    items: list[dict] = []
    for params in grid.runs("diffusion"):
        cfg = DiffusionConfig(**{**asdict(base), "steps": params["steps"], "strength": params["strength"]})
        out = paths.synthetic / "diffusion" / run_key("diffusion", params).replace("|", "_")
        items += generate_diffusion_defects(pipe, normals, defects, paths.category_root, grid.n_per_run,
                                            cfg, RUN_SEED_STRIDE * params["seed"], out, splits, device=device)
    return items


def save_manifest(paths: ProjectPaths, items: list[dict]) -> Path:
    return write_json(paths.results / "synthetic_manifest.json", {"items": items})


def group_runs(items: list[dict], grid: StudyGrid) -> dict[str, list[int]]:
    """Map run_key -> indices of items, using the folder each run was written to."""
    groups: dict[str, list[int]] = {}
    for fam in grid.families:
        for params in grid.runs(fam):
            folder = run_key(fam, params).replace("|", "_")
            idx = [i for i, it in enumerate(items) if f"/{folder}/" in "/" + it["path"]]
            if idx:
                groups[run_key(fam, params)] = idx
    return groups


# ---------------------------------------------------------------- stage 3: features
def stage_features(paths: ProjectPaths, splits: dict, items: list[dict], device: str,
                   extractor=None) -> dict[str, np.ndarray]:
    """Global embeddings for every split and synthetic image; patch features for train/val/test."""
    from src.features import FeatureExtractor

    ext = extractor or FeatureExtractor(device=device, pretrained=True, image_size=FEATURE_SIZE)

    def imgs(recs: list[Record]):
        return [load_image(paths.category_root / r.path) for r in recs]

    feats: dict[str, np.ndarray] = {}
    for split in ("train", "train_defect", "val", "test"):
        recs = records(splits, split=split)
        images = imgs(recs)
        feats[f"{split}_global"] = ext.global_features(images)
        feats[f"{split}_y"] = np.array([r.label for r in recs])
        if split != "train_defect":
            feats[f"{split}_patch"] = ext.patch_features(images)
    synth_imgs = [load_image(paths.root / it["path"]) for it in items]
    src_imgs = [load_image(paths.root / it["source_normal"]) for it in items]  # SYNTH paths are root-relative
    feats["synth_global"] = ext.global_features(synth_imgs) if items else np.zeros((0, 384), np.float32)
    feats["synth_source_global"] = ext.global_features(src_imgs) if items else np.zeros((0, 384), np.float32)
    paths.results.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(paths.results / "features_cache.npz", **feats)
    return feats


# ---------------------------------------------------------------- training helpers
def _train_set(feats: dict, synth_idx: list[int] | None,
               use_real: bool = True) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [feats["train_global"]], [np.zeros(len(feats["train_global"]), int)]
    if use_real:
        xs.append(feats["train_defect_global"])
        ys.append(np.ones(len(feats["train_defect_global"]), int))
    if synth_idx:
        xs.append(feats["synth_global"][synth_idx])
        ys.append(np.ones(len(synth_idx), int))
    return np.concatenate(xs), np.concatenate(ys)


def _fit_supervised(feats: dict, synth_idx: list[int] | None, use_real: bool = True):
    from src.detect import SupervisedDetector

    x, y = _train_set(feats, synth_idx, use_real)
    n_train = {"normal": int((y == 0).sum()),
               "real_defect": len(feats["train_defect_global"]) if use_real else 0,
               "synthetic": len(synth_idx or [])}
    return SupervisedDetector(seed=SEED).fit(x, y), n_train


# ---------------------------------------------------------------- stage 4: study on val
def stage_study(paths: ProjectPaths, feats: dict, items: list[dict], grid: StudyGrid) -> dict:
    """Score every generation run on val (never test) and select one setting per family."""
    from src.evaluate import compute_metrics

    groups = group_runs(items, grid)
    runs, selection = [], {}
    for key, idx in groups.items():
        fam, *kv = key.split("|")
        params = {k: float(v) if "." in v else int(v) for k, v in (p.split("=") for p in kv)}
        model, _ = _fit_supervised(feats, idx)
        s_val = model.score(feats["val_global"])
        m = compute_metrics(feats["val_y"], s_val, 0.5)
        runs.append({"family": fam, "steps": params.get("steps"), "strength": params.get("strength"),
                     "temperature": params.get("temperature"), "seed": params["seed"],
                     "val_auroc": m["auroc"], "val_ap": m["ap"], "n": len(idx), "run_key": key})
    for fam in grid.families:
        fam_runs = [r for r in runs if r["family"] == fam]
        if fam_runs:
            best = max(fam_runs, key=lambda r: (r["val_auroc"], r["val_ap"]))
            selection[fam] = {k: best[k] for k in ("run_key", "steps", "strength", "temperature", "seed",
                                                   "val_auroc")}
    write_json(paths.results / "study.json", {"runs": runs, "selection": selection})
    return {"runs": runs, "selection": selection, "groups": groups}


# ---------------------------------------------------------------- stage 5: final test
def stage_evaluate(paths: ProjectPaths, splits: dict, feats: dict, study: dict,
                   n_boot: int = 1000) -> dict:
    """Fit every scenario, fix thresholds on val, evaluate ONCE on test, save the served model."""
    from src.detect import PatchCoreLite, save_bundle
    from src.evaluate import Bench, bootstrap_ci, choose_threshold, compute_metrics, paired_bootstrap_delta

    groups, selection = study["groups"], study["selection"]
    fitted: dict[str, tuple] = {}
    stages: dict[str, dict] = {}

    with Bench("patchcore") as b:
        pc = PatchCoreLite(seed=SEED).fit(feats["train_patch"])
        fitted["patchcore"] = (pc, "patchcore", {"normal": len(feats["train_patch"]), "real_defect": 0,
                                                 "synthetic": 0})
    stages["fit_patchcore"] = b.result
    with Bench("real_only") as b:
        m, n = _fit_supervised(feats, None)
        fitted[SCENARIO_BASE] = (m, "supervised", n)
    stages["fit_real_only"] = b.result
    for fam, sel in selection.items():
        idx = groups[sel["run_key"]]
        with Bench(fam) as b:
            m, n = _fit_supervised(feats, idx)
            fitted[f"real_plus_{fam}"] = (m, "supervised", n)
            m2, n2 = _fit_supervised(feats, idx, use_real=False)
            fitted[f"synth_only_{fam}"] = (m2, "supervised", n2)
        stages[f"fit_{fam}"] = b.result

    def scores(model, kind: str, split: str) -> np.ndarray:
        return model.score(feats[f"{split}_patch"] if kind == "patchcore" else feats[f"{split}_global"])

    scenarios, test_scores = {}, {}
    for name, (model, kind, n_train) in fitted.items():
        s_val, s_test = scores(model, kind, "val"), scores(model, kind, "test")
        thr = choose_threshold(feats["val_y"], s_val)
        test_m = compute_metrics(feats["test_y"], s_test, thr)
        test_m["auroc_ci"] = list(bootstrap_ci(feats["test_y"], s_test, "auroc", n_boot, SEED))
        scenarios[name] = {"kind": kind, "n_train": n_train, "threshold": thr,
                           "val": compute_metrics(feats["val_y"], s_val, thr), "test": test_m}
        test_scores[name] = s_test

    deltas = {name: paired_bootstrap_delta(feats["test_y"], test_scores[SCENARIO_BASE], s, n_boot, SEED)
              for name, s in test_scores.items() if name != SCENARIO_BASE}

    served = max(scenarios, key=lambda k: (scenarios[k]["val"]["auroc"], scenarios[k]["val"]["ap"]))
    model, kind, _ = fitted[served]
    paths.models.mkdir(parents=True, exist_ok=True)
    save_bundle(paths.models / "detector.joblib", kind=kind, model=model,
                threshold=scenarios[served]["threshold"], scenario=served, feature_size=FEATURE_SIZE,
                meta={"selected_on": "val", "val_auroc": scenarios[served]["val"]["auroc"]})

    examples = _examples(splits, test_scores[served], scenarios[served]["threshold"])
    write_json(paths.results / "examples.json", {"scenario": served, **examples})
    public_sel = {k: {kk: v for kk, v in s.items() if kk != "run_key"} for k, s in selection.items()}
    metrics = {"scenarios": scenarios, "deltas": deltas, "selection": public_sel,
               "served_scenario": served, "split_fingerprint": splits["meta"]["fingerprint"],
               "n_by_split": splits["meta"]["n_by_split"]}
    write_json(paths.results / "metrics.json", metrics)
    return {"metrics": metrics, "stages": stages}


def _examples(splits: dict, s_test: np.ndarray, thr: float, k: int = 4) -> dict:
    """Highest-scoring false positives and lowest-scoring false negatives (for figures)."""
    recs = records(splits, split="test")
    y = np.array([r.label for r in recs])
    pred = s_test >= thr
    fp = [i for i in np.argsort(-s_test) if pred[i] and y[i] == 0][:k]
    fn = [i for i in np.argsort(s_test) if not pred[i] and y[i] == 1][:k]
    tp = [i for i in np.argsort(-s_test) if pred[i] and y[i] == 1][:k]
    row = lambda i: {"path": recs[i].path, "defect": recs[i].defect, "score": float(s_test[i])}  # noqa: E731
    return {"false_positives": [row(i) for i in fp], "false_negatives": [row(i) for i in fn],
            "true_positives": [row(i) for i in tp]}


# ---------------------------------------------------------------- stage 6: quality + bench
def stage_quality(paths: ProjectPaths, feats: dict, items: list[dict], study: dict) -> dict:
    """Quality of the selected synthetic set of each family (spec Q1-Q3)."""
    from src.quality import quality_report

    out = {}
    for fam, sel in study["selection"].items():
        idx = study["groups"][sel["run_key"]]
        out[fam] = quality_report(feats["synth_global"][idx], feats["train_defect_global"],
                                  feats["synth_source_global"][idx])
    write_json(paths.results / "quality.json", out)
    return out


def save_bench(paths: ProjectPaths, stages: dict) -> Path:
    bench_path = paths.results / "bench.json"
    old = read_json(bench_path).get("stages", {}) if bench_path.exists() else {}
    return write_json(bench_path, {"env": env_info(), "stages": {**old, **stages}})


def seed_everything() -> None:
    set_seed(SEED)
