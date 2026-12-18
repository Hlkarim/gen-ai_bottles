"""Manifest, frozen train/val/test splits, and the anti-leakage guard."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import (
    IMAGE_EXTS,
    IMAGE_SIZE,
    K_SHOT,
    SEED,
    VAL_FRAC_DEFECT,
    VAL_FRAC_TEST_GOOD,
    VAL_FRAC_TRAIN_GOOD,
)

SPLITS = ("train", "train_defect", "val", "test")


class LeakageError(RuntimeError):
    """A test-set image reached a generation or training step."""


class SplitsFrozenError(RuntimeError):
    """Refused to overwrite frozen splits."""


@dataclass(frozen=True)
class Record:
    path: str
    label: int
    defect: str
    split: str
    mask: str | None
    sha256: str
    mask_sha256: str | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(category_root: Path) -> list[dict]:
    """List every train/test image of an MVTec category with label, mask and hash."""
    root = Path(category_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Category folder not found: {root}")
    rows = []
    for source in ("train", "test"):
        for p in sorted((root / source).glob("*/*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            defect = p.parent.name
            mask = root / "ground_truth" / defect / f"{p.stem}_mask.png"
            rows.append(
                {
                    "path": p.relative_to(root).as_posix(),
                    "source_split": source,
                    "defect": defect,
                    "label": 0 if defect == "good" else 1,
                    "mask": mask.relative_to(root).as_posix() if mask.is_file() else None,
                    "sha256": sha256_file(p),
                    "mask_sha256": sha256_file(mask) if mask.is_file() else None,
                }
            )
    if not rows:
        raise ValueError(f"No images under {root}/train or {root}/test")
    return sorted(rows, key=lambda r: r["path"])


def _cut(items: list[dict], frac: float, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """Shuffle and return (first ``round(frac*n)`` items, rest)."""
    idx = rng.permutation(len(items))
    n = round(frac * len(items))
    return [items[i] for i in idx[:n]], [items[i] for i in idx[n:]]


def _fingerprint(recs: list[dict]) -> str:
    """Hash of the full records (every field), order independent."""
    payload = sorted(json.dumps(r, sort_keys=True) for r in recs)
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def make_splits(
    category_root: Path,
    seed: int = SEED,
    k_shot: int = K_SHOT,
    val_frac_train_good: float = VAL_FRAC_TRAIN_GOOD,
    val_frac_test_good: float = VAL_FRAC_TEST_GOOD,
    val_frac_defect: float = VAL_FRAC_DEFECT,
) -> dict:
    """Build the frozen split. Must run once, before any generation."""
    rng = np.random.default_rng(seed)
    manifest = build_manifest(category_root)
    out: list[dict] = []

    def put(rows: list[dict], split: str) -> None:
        for r in rows:
            has_mask = bool(r["label"])
            out.append(asdict(Record(
                r["path"], r["label"], r["defect"], split,
                r["mask"] if has_mask else None, r["sha256"],
                r.get("mask_sha256") if has_mask else None)))

    train_good = [r for r in manifest if r["source_split"] == "train" and r["label"] == 0]
    test_good = [r for r in manifest if r["source_split"] == "test" and r["label"] == 0]
    val_a, train = _cut(train_good, val_frac_train_good, rng)
    val_b, test_g = _cut(test_good, val_frac_test_good, rng)
    put(train, "train")
    put(val_a + val_b, "val")
    put(test_g, "test")

    defect_types = sorted({r["defect"] for r in manifest if r["label"] == 1})
    for d in defect_types:
        rows = [r for r in manifest if r["defect"] == d]
        shot, rest = _cut(rows, min(1.0, k_shot / len(rows)), rng)
        val_d, test_d = _cut(rest, val_frac_defect, rng)
        put(shot, "train_defect")
        put(val_d, "val")
        put(test_d, "test")

    out.sort(key=lambda r: r["path"])
    n_by_split = {s: sum(r["split"] == s for r in out) for s in SPLITS}
    meta = {
        "category": Path(category_root).name,
        "seed": seed,
        "k_shot": k_shot,
        "fractions": {
            "val_frac_train_good": val_frac_train_good,
            "val_frac_test_good": val_frac_test_good,
            "val_frac_defect": val_frac_defect,
        },
        "defect_types": defect_types,
        "n_by_split": n_by_split,
        "fingerprint": _fingerprint(out),
    }
    return {"meta": meta, "records": out}


def save_splits(splits: dict, path: Path, force: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not force:
        raise SplitsFrozenError(f"{path} exists: splits are frozen (pass force=True to override)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2))
    return path


def load_splits(path: Path, category_root: Path | None = None, verify_files: bool = False) -> dict:
    """Load splits and check the fingerprint (and, optionally, every file hash)."""
    splits = json.loads(Path(path).read_text())
    if _fingerprint(splits["records"]) != splits["meta"]["fingerprint"]:
        raise ValueError("splits.json fingerprint mismatch: the split file was altered")
    if verify_files:
        if category_root is None:
            raise ValueError("verify_files=True needs category_root")
        for r in splits["records"]:
            _verify_record(Path(category_root), r)
    return splits


def _verify_record(root: Path, r: dict) -> None:
    if sha256_file(root / r["path"]) != r["sha256"]:
        raise ValueError(f"File changed since split was frozen: {r['path']}")
    if r.get("mask") and r.get("mask_sha256") and sha256_file(root / r["mask"]) != r["mask_sha256"]:
        raise ValueError(f"Mask changed since split was frozen: {r['mask']}")


def records(
    splits: dict, split: str | None = None, label: int | None = None, defect: str | None = None
) -> list[Record]:
    out = []
    for r in splits["records"]:
        if split is not None and r["split"] != split:
            continue
        if label is not None and r["label"] != label:
            continue
        if defect is not None and r["defect"] != defect:
            continue
        out.append(Record(**r))
    return out


def assert_no_test(paths: Iterable[Path | str], splits: dict, category_root: Path) -> None:
    """Raise LeakageError if any path is a test image or test mask (by path or content hash).

    Relative paths are checked both against ``category_root`` and the current directory.
    """
    root = Path(category_root).resolve()
    test = [r for r in splits["records"] if r["split"] == "test"]
    files = [(r["path"], r["sha256"]) for r in test]
    files += [(r["mask"], r["mask_sha256"]) for r in test if r.get("mask")]
    test_rel = {f for f, _ in files}
    test_abs = {str((root / f).resolve()) for f in test_rel}
    test_sha = {h for _, h in files if h}
    for p in paths:
        p = Path(p)
        cands = [p] if p.is_absolute() else [root / p, Path.cwd() / p]
        if p.as_posix() in test_rel:
            raise LeakageError(f"Test image used as input: {p}")
        for c in cands:
            c = c.resolve()
            if str(c) in test_abs:
                raise LeakageError(f"Test image used as input: {p}")
            if c.is_file() and sha256_file(c) in test_sha:
                raise LeakageError(f"Input has the same content as a test image: {p}")


def load_image(path: Path, size: int | None = IMAGE_SIZE) -> Image.Image:
    with Image.open(path) as im:
        img = im.convert("RGB")
    if size:
        img = img.resize((size, size), Image.BICUBIC)
    return img


def load_mask(path: Path, size: int | None = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as im:
        m = im.convert("L")
    if size:
        m = m.resize((size, size), Image.NEAREST)
    return np.asarray(m) > 127
