"""Shared geometry/compositing helpers and cheap non-generative baselines (copy-paste, augmentation)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.config import IMAGE_SIZE
from src.data import Record, assert_no_test, load_image, load_mask, sha256_file

FEATHER_RADIUS = 2.0


def rel_path(path: Path, root: Path) -> str:
    return Path(os.path.relpath(Path(path).resolve(), Path(root).resolve())).as_posix()


def check_inputs(normals: list[Record], defects: list[Record], root: Path, splits: dict,
                 need_normals: bool = True) -> None:
    """Enforce D3 (no test source) and D4 (masks only from train_defect)."""
    if (need_normals and not normals) or not defects:
        raise ValueError("Need at least one normal and one defect record")
    for r in defects:
        if r.split != "train_defect" or not r.mask:
            raise ValueError(f"Defect record must be train_defect with a mask: {r.path}")
    paths = [r.path for r in normals] + [r.path for r in defects] + [r.mask for r in defects]
    assert_no_test(paths, splits, root)


def feather(mask: np.ndarray, radius: float = FEATHER_RADIUS) -> np.ndarray:
    """Blur a binary mask into a soft alpha in [0, 1]."""
    img = Image.fromarray(np.asarray(mask).astype(np.uint8) * 255)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255.0


def foreground_region(size: int, radius_frac: float = 0.40) -> np.ndarray:
    """Central disc (bool, size x size): the bottle area of top-down bottle images."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    return (yy - c) ** 2 + (xx - c) ** 2 <= (radius_frac * size) ** 2


def _place(crop: np.ndarray, size: int, rng: np.random.Generator,
           region: np.ndarray | None) -> tuple[int, int]:
    """Pick (top, left) so the crop centroid lies inside region (50 tries, else centered)."""
    nh, nw = crop.shape
    ys, xs = np.where(crop)
    cy, cx = float(ys.mean()), float(xs.mean())
    for _ in range(50):
        top = int(rng.integers(0, size - nh + 1))
        left = int(rng.integers(0, size - nw + 1))
        y, x = min(size - 1, int(top + cy)), min(size - 1, int(left + cx))
        if region is None or region[y, x]:
            return top, left
    return (size - nh) // 2, (size - nw) // 2


def transform_pair(img: np.ndarray | None, mask: np.ndarray, rng: np.random.Generator, size: int,
                   region: np.ndarray | None = None, fill: np.ndarray | None = None
                   ) -> tuple[np.ndarray | None, np.ndarray]:
    """Apply one random rot90/flip/scale/translate to a mask and (optionally) a uint8 HxWx3 image.

    The image is cropped to the mask bounding box, transformed and put on ``fill`` (or black).
    """
    m = np.asarray(mask).astype(bool)
    if not m.any():
        raise ValueError("Cannot transform an empty mask")
    ys, xs = np.where(m)
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    k, flip = int(rng.integers(0, 4)), int(rng.integers(0, 2))
    scale = float(rng.uniform(0.7, 1.3))
    arrs = [m[sl]] + ([np.asarray(img)[sl]] if img is not None else [])
    arrs = [np.rot90(a, k) for a in arrs]
    arrs = [np.fliplr(a) if flip else a for a in arrs]
    h, w = arrs[0].shape
    fit = min(1.0, size / max(h, w))
    nh, nw = max(1, round(h * scale * fit)), max(1, round(w * scale * fit))
    crop = np.asarray(Image.fromarray(arrs[0].astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)) > 127
    if not crop.any():
        crop = np.ones((nh, nw), bool)
    top, left = _place(crop, size, rng, region)
    out = np.zeros((size, size), bool)
    out[top : top + nh, left : left + nw] = crop
    if img is None:
        return None, out
    pic = np.asarray(Image.fromarray(np.ascontiguousarray(arrs[1])).resize((nw, nh), Image.BICUBIC))
    canvas = np.array(fill, np.uint8) if fill is not None else np.zeros((size, size, 3), np.uint8)
    canvas[top : top + nh, left : left + nw] = pic
    return canvas, out


def transform_mask(mask: np.ndarray, rng: np.random.Generator, size: int,
                   region: np.ndarray | None = None) -> np.ndarray:
    """Randomly rotate/flip/scale/translate a mask; non-empty, inside the frame, centroid in region."""
    return transform_pair(None, mask, rng, size, region)[1]


def paste(base: np.ndarray, patch: np.ndarray, mask: np.ndarray, radius: float = FEATHER_RADIUS
          ) -> np.ndarray:
    """Blend uint8 ``patch`` onto uint8 ``base`` inside ``mask`` with a feathered edge."""
    a = feather(mask, radius)[..., None]
    out = base.astype(np.float32) * (1 - a) + patch.astype(np.float32) * a
    return np.clip(out.round(), 0, 255).astype(np.uint8)


def synth_entry(**kw) -> dict:
    """SYNTH manifest entry with defaults for the optional keys."""
    base = {"steps": None, "strength": None, "guidance": None, "temperature": None,
            "effective_steps": None}
    return {**base, **kw}


def _save(arr: np.ndarray, mask: np.ndarray, out_dir: Path, name: str) -> tuple[Path, Path]:
    img_path, mask_path = Path(out_dir) / name, Path(out_dir) / "masks" / name
    Image.fromarray(arr).save(img_path)
    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
    return img_path, mask_path


def _entry(img_path: Path, mask_path: Path, root: Path, **kw) -> dict:
    return synth_entry(path=rel_path(img_path, root), mask_path=rel_path(mask_path, root),
                       sha256=sha256_file(img_path), label=1, **kw)


def generate_copypaste_defects(normal_records: list[Record], defect_records: list[Record],
                               category_root: Path, n: int, seed: int, out_dir: Path,
                               splits: dict) -> list[dict]:
    """Paste real (transformed) defect pixels onto random normals; baseline without generative model."""
    cat = Path(category_root)
    root = cat.parent.parent
    check_inputs(normal_records, defect_records, cat, splits)
    (Path(out_dir) / "masks").mkdir(parents=True, exist_ok=True)
    region = foreground_region(IMAGE_SIZE)
    entries = []
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 0]))
        normal = normal_records[int(rng.integers(len(normal_records)))]
        defect = defect_records[int(rng.integers(len(defect_records)))]
        base = np.asarray(load_image(cat / normal.path, IMAGE_SIZE))
        d_img = np.asarray(load_image(cat / defect.path, IMAGE_SIZE))
        d_mask = load_mask(cat / defect.mask, IMAGE_SIZE)
        geo = np.random.default_rng(np.random.SeedSequence([seed, i, 1]))
        patch, mask = transform_pair(d_img, d_mask, geo, IMAGE_SIZE, region, fill=base)
        name = f"copypaste_{defect.defect}_s{seed}_{i:04d}.png"
        img_path, mask_path = _save(paste(base, patch, mask), mask, out_dir, name)
        entries.append(_entry(img_path, mask_path, root, family="copypaste", defect=defect.defect,
                              seed=seed + i, source_normal=rel_path(cat / normal.path, root),
                              source_defect=rel_path(cat / defect.path, root)))
    return entries


def _jitter(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mild brightness/contrast jitter (+-10%)."""
    b, c = float(rng.uniform(0.9, 1.1)), float(rng.uniform(0.9, 1.1))
    x = arr.astype(np.float32)
    mean = x.mean()
    return np.clip(((x - mean) * c + mean * b).round(), 0, 255).astype(np.uint8)


def generate_augment_defects(defect_records: list[Record], category_root: Path, n: int, seed: int,
                             out_dir: Path, splits: dict) -> list[dict]:
    """Flip/rot90 + brightness/contrast jitter of real train_defect images (no generative model)."""
    cat = Path(category_root)
    root = cat.parent.parent
    check_inputs([], defect_records, cat, splits, need_normals=False)
    (Path(out_dir) / "masks").mkdir(parents=True, exist_ok=True)
    entries = []
    for i in range(n):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 0]))
        defect = defect_records[int(rng.integers(len(defect_records)))]
        img = np.asarray(load_image(cat / defect.path, IMAGE_SIZE))
        mask = load_mask(cat / defect.mask, IMAGE_SIZE)
        k, flip = int(rng.integers(0, 4)), int(rng.integers(0, 2))
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        if flip:
            img, mask = np.fliplr(img), np.fliplr(mask)
        img = _jitter(np.ascontiguousarray(img), rng)
        name = f"augment_{defect.defect}_s{seed}_{i:04d}.png"
        img_path, mask_path = _save(img, np.ascontiguousarray(mask), out_dir, name)
        src = rel_path(cat / defect.path, root)
        entries.append(_entry(img_path, mask_path, root, family="augment", defect=defect.defect,
                              seed=seed + i, source_normal=src, source_defect=src))
    return entries
