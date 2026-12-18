"""End-to-end experiment: splits -> generation -> features -> study (val). Test-side stages live in
:mod:`src.analysis` and are re-exported here, so the notebook only imports ``src.pipeline``.

Every generation run is cached in ``results/runs/<run>.json`` as soon as it finishes: after a Colab
disconnect, calling the same stage again skips completed runs. Selection (setting, threshold, served
model) uses ``val`` only; :func:`stage_study` receives a view of the features without any ``test_*``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.config import FEATURE_SIZE, SEED, ProjectPaths, read_json, set_seed, write_json
from src.data import Record, assert_no_test, load_image, load_splits, make_splits, records, save_splits

SCENARIO_BASE = "real_only"
RUN_SEED_STRIDE = 10_000  # per-image seeds of run s are s*stride + i: no overlap between runs
CONTROL_SEED = 900_000  # synthetic-normal controls
BASELINES = ("copypaste", "augment")


@dataclass
class StudyGrid:
    """Generation parameters explored on ``val`` (spec G3): every setting at every seed."""

    n_per_run: int = 15
    diffusion_steps: tuple[int, ...] = (10, 20, 40)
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
        if family == "vae":
            return [{"temperature": t} for t in self.vae_temperatures]
        return [{}]  # baselines have no parameter

    def runs(self, family: str) -> list[dict]:
        return [{**s, "seed": seed} for s in self.settings(family) for seed in self.seeds]

    @property
    def n_baseline(self) -> int:
        """Size of one selected synthetic set (all seeds of a setting) = size of each baseline set."""
        return self.n_per_run * len(self.seeds)


def run_key(family: str, params: dict) -> str:
    return family + "|" + "|".join(f"{k}={params[k]}" for k in sorted(params))


def control_key(family: str, setting: dict) -> str:
    return run_key(family, {**setting, "control": 1})


def _folder(key: str) -> str:
    return key.replace("|", "_")


def _out(paths: ProjectPaths, key: str) -> Path:
    return paths.synthetic / key.split("|")[0] / _folder(key)


def _inputs(paths: ProjectPaths, splits: dict) -> tuple[list[Record], list[Record]]:
    """Generation inputs (train normals, train_defect + masks), checked by the leakage guard (D3)
    at stage level, so the guard also runs when every run is restored from the cache."""
    normals, defects = records(splits, split="train"), records(splits, split="train_defect")
    files = [r.path for r in normals] + [r.path for r in defects] + [r.mask for r in defects if r.mask]
    assert_no_test(files, splits, paths.category_root)
    return normals, defects


def _cached(
    paths: ProjectPaths, key: str, n: int, make: Callable[[], list[dict]], splits: dict | None = None
) -> list[dict]:
    """Return the run's items from ``results/runs/`` when complete on disk, else generate and cache.
    Cached items are re-checked: none of their sources may be a test image (D3)."""
    cache = paths.results / "runs" / f"{_folder(key)}.json"
    config = _config_tag(paths, key)
    if cache.exists():
        data = read_json(cache)
        items = data["items"]
        same_cfg = data.get("config", config) == config
        if same_cfg and len(items) == n and all((paths.root / it["path"]).exists() for it in items):
            if splits is not None:
                srcs = {paths.root / it[k] for it in items for k in ("source_normal", "source_defect")}
                assert_no_test(sorted(srcs), splits, paths.category_root)
            return items
    items = make()
    write_json(cache, {"run_key": key, "config": config, "items": items})
    return items


def _config_tag(paths: ProjectPaths, key: str) -> str:
    """What a cached run depends on beyond its key: the generator code and, for VAE runs, the weights."""
    import hashlib

    parts = [key]
    for mod in ("generate_diffusion", "generate_vae", "augment"):
        src = Path(__file__).with_name(f"{mod}.py")
        parts.append(hashlib.sha256(src.read_bytes()).hexdigest()[:12] if src.exists() else "-")
    if key.startswith("vae|") and (paths.models / "vae.pt").exists():
        parts.append(hashlib.sha256((paths.models / "vae.pt").read_bytes()).hexdigest()[:12])
    return "|".join(parts)


# ---------------------------------------------------------------- stage 1: splits
def stage_splits(paths: ProjectPaths, force: bool = False) -> dict:
    """Create the split once (frozen), or load and verify the existing one."""
    if paths.splits.exists() and not force:
        return load_splits(paths.splits, paths.category_root, verify_files=True)
    splits = make_splits(paths.category_root, seed=SEED)
    save_splits(splits, paths.splits, force=force)
    return splits


# ---------------------------------------------------------------- stage 2: generation
def _load_or_train_vae(paths: ProjectPaths, splits: dict, cfg, device: str):
    import torch

    from src.generate_vae import ConvVAE, train_vae

    weights = paths.models / "vae.pt"
    if weights.exists():
        state = torch.load(weights, map_location=device, weights_only=True)
        vae = ConvVAE(size=cfg.size, latent_dim=cfg.latent_dim).to(device)
        vae.load_state_dict(state["state_dict"])
        return vae.eval(), state["history"]
    vae, history = train_vae(
        records(splits, split="train"),
        records(splits, split="train_defect"),
        paths.category_root,
        cfg,
        splits,
        device,
        SEED,
    )
    weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": vae.state_dict(), "history": [float(h) for h in history]}, weights)
    return vae, history


def stage_generate_vae(
    paths: ProjectPaths, splits: dict, grid: StudyGrid, device: str, vae_cfg=None
) -> tuple[list[dict], list[float]]:
    from src.generate_vae import VAEConfig, generate_vae_defects, generate_vae_normals

    cfg = vae_cfg or VAEConfig()
    vae, history = _load_or_train_vae(paths, splits, cfg, device)
    normals, defects = _inputs(paths, splits)
    cat = paths.category_root
    items: list[dict] = []
    for p in grid.runs("vae"):
        key = run_key("vae", p)
        items += _cached(
            paths,
            key,
            grid.n_per_run,
            splits=splits,
            make=lambda p=p, key=key: generate_vae_defects(
                vae,
                normals,
                defects,
                cat,
                grid.n_per_run,
                p["temperature"],
                RUN_SEED_STRIDE * p["seed"],
                _out(paths, key),
                splits,
                device,
            ),
        )
    # VAE normals use z = mu: independent of the temperature, so one control set serves every setting
    key = control_key("vae", {})
    items += _cached(
        paths,
        key,
        grid.n_baseline,
        splits=splits,
        make=lambda: generate_vae_normals(
            vae, normals, defects, cat, grid.n_baseline, CONTROL_SEED, _out(paths, key), splits, device
        ),
    )
    return items, history


def stage_generate_diffusion(
    paths: ProjectPaths, splits: dict, grid: StudyGrid, device: str, base_cfg=None, pipe=None
) -> list[dict]:
    """Every setting x seed, plus one synthetic-normal control set per setting (same artefacts)."""
    from src.generate_diffusion import (
        DiffusionConfig,
        generate_diffusion_defects,
        generate_diffusion_normals,
        load_pipeline,
    )

    base = base_cfg or DiffusionConfig()
    normals, defects = _inputs(paths, splits)
    cat = paths.category_root
    holder = {"pipe": pipe}

    def get_pipe():  # loaded only if at least one run is missing
        if holder["pipe"] is None:
            holder["pipe"] = load_pipeline(base.model_id, device)
        return holder["pipe"]

    def cfg_for(s: dict):
        return DiffusionConfig(**{**asdict(base), "steps": s["steps"], "strength": s["strength"]})

    items: list[dict] = []
    for p in grid.runs("diffusion"):
        key = run_key("diffusion", p)
        items += _cached(
            paths,
            key,
            grid.n_per_run,
            splits=splits,
            make=lambda p=p, key=key: generate_diffusion_defects(
                get_pipe(),
                normals,
                defects,
                cat,
                grid.n_per_run,
                cfg_for(p),
                RUN_SEED_STRIDE * p["seed"],
                _out(paths, key),
                splits,
                device=device,
            ),
        )
    for s in grid.settings("diffusion"):
        key = control_key("diffusion", s)
        items += _cached(
            paths,
            key,
            grid.n_per_run,
            splits=splits,
            make=lambda s=s, key=key: generate_diffusion_normals(
                get_pipe(),
                normals,
                defects,
                cat,
                grid.n_per_run,
                cfg_for(s),
                CONTROL_SEED,
                _out(paths, key),
                splits,
                device=device,
            ),
        )
    return items


def stage_generate_baselines(paths: ProjectPaths, splits: dict, grid: StudyGrid) -> list[dict]:
    """Copy-paste and augmentation, with the same seeds and run sizes as the generative families."""
    from src.augment import generate_augment_defects, generate_copypaste_defects

    normals, defects = _inputs(paths, splits)
    cat = paths.category_root
    items: list[dict] = []
    for p in grid.runs("copypaste"):
        key = run_key("copypaste", p)
        items += _cached(
            paths,
            key,
            grid.n_per_run,
            splits=splits,
            make=lambda p=p, key=key: generate_copypaste_defects(
                normals, defects, cat, grid.n_per_run, RUN_SEED_STRIDE * p["seed"], _out(paths, key), splits
            ),
        )
    for p in grid.runs("augment"):
        key = run_key("augment", p)
        items += _cached(
            paths,
            key,
            grid.n_per_run,
            splits=splits,
            make=lambda p=p, key=key: generate_augment_defects(
                defects, cat, grid.n_per_run, RUN_SEED_STRIDE * p["seed"], _out(paths, key), splits
            ),
        )
    return items


def save_manifest(paths: ProjectPaths, items: list[dict]) -> Path:
    return write_json(paths.results / "synthetic_manifest.json", {"items": items})


def all_families(grid: StudyGrid) -> tuple[str, ...]:
    return (*grid.families, *BASELINES)


def group_runs(items: list[dict], grid: StudyGrid) -> dict[str, list[int]]:
    """Map run key -> item indices, from the folder each run was written to."""
    keys = [run_key(f, p) for f in all_families(grid) for p in grid.runs(f)]
    keys += [control_key("diffusion", s) for s in grid.settings("diffusion")] + [control_key("vae", {})]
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


# ---------------------------------------------------------------- training helper
def fit_supervised(
    feats: dict, pos: list[int] | None = None, neg: list[int] | None = None, use_real: bool = True
):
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


def _fit(feats: dict, *args, **kwargs):
    """Indirection kept so tests can spy on every fit made by the study."""
    return fit_supervised(feats, *args, **kwargs)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, s)) if len(set(np.asarray(y).tolist())) == 2 else float("nan")


# ---------------------------------------------------------------- stage 4: study on val
def stage_study(paths: ProjectPaths, feats: dict, items: list[dict], grid: StudyGrid) -> dict:
    """Score every run on val, average over seeds per setting, select one setting per family."""
    from sklearn.metrics import average_precision_score

    fv = val_view(feats)
    groups = group_runs(items, grid)
    base_val = auroc(fv["val_y"], _fit(fv)[0].score(fv["val_global"]))
    runs = []
    for fam in all_families(grid):
        for params in grid.runs(fam):
            key = run_key(fam, params)
            if key not in groups:
                continue
            s_val = _fit(fv, groups[key])[0].score(fv["val_global"])
            auc = auroc(fv["val_y"], s_val)
            eff = int(params["steps"] * params["strength"]) if fam == "diffusion" else None
            runs.append(
                {
                    "family": fam,
                    "steps": params.get("steps"),
                    "strength": params.get("strength"),
                    "temperature": params.get("temperature"),
                    "seed": params["seed"],
                    "effective_steps": eff,
                    "val_auroc": auc,
                    "val_ap": float(average_precision_score(fv["val_y"], s_val)),
                    "val_delta": auc - base_val,
                    "n": len(groups[key]),
                    "run_key": key,
                }
            )
    settings, selection = [], {}
    for fam in all_families(grid):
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
            best = max(fam_settings, key=lambda s: (s["val_auroc_mean"], s["val_ap_mean"]))
            n_tied = sum(
                (s["val_auroc_mean"], s["val_ap_mean"]) == (best["val_auroc_mean"], best["val_ap_mean"])
                for s in fam_settings
            )
            selection[fam] = {**best, "n_tied": n_tied}  # n_tied > 1: val could not separate settings
    study = {
        "runs": runs,
        "settings": settings,
        "selection": selection,
        "baseline_val_auroc": base_val,
        "val_n_pos": int(fv["val_y"].sum()),
        "val_n_neg": int((fv["val_y"] == 0).sum()),
        "groups": groups,
    }
    write_json(paths.results / "study.json", study)
    return study


def load_study(paths: ProjectPaths) -> dict:
    """Reload study.json after a Colab restart (groups are persisted)."""
    return read_json(paths.results / "study.json")


def seed_everything() -> None:
    set_seed(SEED)


# test-side stages (kept in a separate module for size); re-exported for the notebook
from src.analysis import save_bench, stage_evaluate, stage_quality  # noqa: E402

__all__ = [
    "Record",
    "StudyGrid",
    "all_families",
    "auroc",
    "control_key",
    "fit_supervised",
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
