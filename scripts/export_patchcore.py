"""Fit PatchCore-lite on the frozen train split and export models/detector.joblib (+ .sha256).

Uses only `train` and `val` (never touches `test` or results/.test_lock.json).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.config import FEATURE_SIZE, IMAGE_SIZE, SEED, project_paths  # noqa: E402
from src.data import load_image, load_splits, make_splits, records, save_splits  # noqa: E402
from src.detect import PatchCoreLite, save_bundle  # noqa: E402
from src.evaluate import choose_threshold, compute_metrics  # noqa: E402
from src.features import FeatureExtractor  # noqa: E402


def main() -> None:
    paths = project_paths(ROOT)
    cat_root = paths.data / "bottle"
    if not cat_root.is_dir():
        raise FileNotFoundError(f"MVTec AD bottle dataset not found at {cat_root}")

    splits_path = paths.data / "splits.json"
    if splits_path.is_file():
        splits = load_splits(splits_path)
    else:
        splits = make_splits(cat_root, seed=SEED)
        save_splits(splits, splits_path)

    train_recs = records(splits, split="train")
    val_recs = records(splits, split="val")
    y_val = np.array([int(r.label) for r in val_recs], dtype=int)

    print(
        f"Splits fingerprint: {splits['meta']['fingerprint']}\n"
        f"train={len(train_recs)} normals, val={len(val_recs)} ({int(y_val.sum())} defects)."
    )

    train_imgs = [load_image(cat_root / r.path, size=IMAGE_SIZE) for r in train_recs]
    val_imgs = [load_image(cat_root / r.path, size=IMAGE_SIZE) for r in val_recs]

    extractor = FeatureExtractor(device="cpu", pretrained=True)
    train_patch = extractor.patch_features(train_imgs)
    val_patch = extractor.patch_features(val_imgs)

    model = PatchCoreLite(seed=SEED, device="cpu").fit(train_patch)
    val_scores = model.score(val_patch)
    threshold = choose_threshold(y_val, val_scores)
    val_metrics = compute_metrics(y_val, val_scores, threshold)
    print(
        f"Val metrics: AUROC={val_metrics['auroc']:.3f}, AP={val_metrics['ap']:.3f}, "
        f"F1={val_metrics['f1']:.3f}, threshold={threshold:.3f}"
    )

    out_path = paths.models / "detector.joblib"
    save_bundle(
        out_path,
        kind="patchcore",
        model=model,
        threshold=threshold,
        scenario="patchcore",
        feature_size=FEATURE_SIZE,
        meta={"selected_on": "val", "val_auroc": float(val_metrics["auroc"])},
    )
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    sidecar = Path(str(out_path) + ".sha256")
    sidecar.write_text(f"{digest}\n", encoding="utf-8")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {out_path} ({size_mb:.2f} MB) and {sidecar} (sha256={digest[:12]}...)")


if __name__ == "__main__":
    main()
