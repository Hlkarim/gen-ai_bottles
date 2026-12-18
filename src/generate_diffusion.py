"""Defect synthesis by diffusion inpainting (Stable Diffusion inpainting, injected pipeline)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE
from src.data import Record, assert_no_test, load_image, load_mask, sha256_file


@dataclass
class DiffusionConfig:
    model_id: str = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    steps: int = 30
    strength: float = 0.9
    guidance: float = 7.5
    size: int = 512
    prompt: str = (
        "a glass bottle seen from above with a {defect}, industrial inspection photo, sharp, realistic"
    )
    negative_prompt: str = "blurry, cartoon, text, watermark"


DEFECT_PROMPTS: dict[str, str] = {
    "broken_large": "a large break in the glass",
    "broken_small": "a small chip in the glass",
    "contamination": "dark contamination stain",
}


def transform_mask(mask: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """Randomly rotate/flip/scale/translate a defect mask; result is non-empty and inside the frame."""
    m = np.asarray(mask).astype(bool)
    if not m.any():
        raise ValueError("Cannot transform an empty mask")
    ys, xs = np.where(m)
    crop = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    crop = np.rot90(crop, int(rng.integers(0, 4)))
    if rng.integers(0, 2):
        crop = np.fliplr(crop)
    scale = float(rng.uniform(0.7, 1.3))
    h, w = crop.shape
    fit = min(1.0, size / max(h, w))  # never exceed the frame
    nh, nw = max(1, round(h * scale * fit)), max(1, round(w * scale * fit))
    img = Image.fromarray(crop.astype(np.uint8) * 255).resize((nw, nh), Image.NEAREST)
    crop = np.asarray(img) > 127
    if not crop.any():
        crop = np.ones((nh, nw), bool)
    top = int(rng.integers(0, size - nh + 1))
    left = int(rng.integers(0, size - nw + 1))
    out = np.zeros((size, size), bool)
    out[top : top + nh, left : left + nw] = crop
    return out


def load_pipeline(model_id: str, device: str, dtype: str = "float16"):
    """Load a diffusers inpainting pipeline (diffusers imported lazily)."""
    import torch
    from diffusers import AutoPipelineForInpainting

    torch_dtype = getattr(torch, dtype)
    pipe = AutoPipelineForInpainting.from_pretrained(model_id, torch_dtype=torch_dtype)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _rel(path: Path, root: Path) -> str:
    return Path(os.path.relpath(Path(path).resolve(), Path(root).resolve())).as_posix()


def _check_inputs(normals: list[Record], defects: list[Record], root: Path, splits: dict) -> None:
    """Enforce D3 (no test source) and D4 (masks only from train_defect)."""
    if not normals or not defects:
        raise ValueError("Need at least one normal and one defect record")
    for r in defects:
        if r.split != "train_defect" or not r.mask:
            raise ValueError(f"Defect record must be train_defect with a mask: {r.path}")
    paths = [r.path for r in normals] + [r.path for r in defects] + [r.mask for r in defects]
    assert_no_test(paths, splits, root)


def _prompt(cfg: DiffusionConfig, defect: str) -> str:
    desc = DEFECT_PROMPTS.get(defect, defect.replace("_", " "))
    return cfg.prompt.format(defect=desc)


def _synth_one(pipe: Any, i: int, normal: Record, defect: Record, root_cat: Path,
               cfg: DiffusionConfig, seed: int, device: str) -> tuple[Image.Image, np.ndarray]:
    import torch

    rng = np.random.default_rng(seed + i)
    mask = transform_mask(load_mask(root_cat / defect.mask, cfg.size), rng, cfg.size)
    image = load_image(root_cat / normal.path, cfg.size)
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    gen = torch.Generator(device=device).manual_seed(seed + i)
    res = pipe(prompt=_prompt(cfg, defect.defect), negative_prompt=cfg.negative_prompt, image=image,
               mask_image=mask_img, num_inference_steps=cfg.steps, strength=cfg.strength,
               guidance_scale=cfg.guidance, generator=gen, height=cfg.size, width=cfg.size)
    out = res.images[0].convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    small = mask_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
    return out, np.asarray(small) > 127


def generate_diffusion_defects(pipe: Any, normal_records: list[Record], defect_records: list[Record],
                               category_root: Path, n: int, cfg: DiffusionConfig, seed: int,
                               out_dir: Path, splits: dict, device: str = "cpu") -> list[dict]:
    """Inpaint n synthetic defects on normal images; return SYNTH manifest entries."""
    cat = Path(category_root)
    root = cat.parent.parent
    _check_inputs(normal_records, defect_records, cat, splits)
    out_dir = Path(out_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    entries = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        normal = normal_records[int(rng.integers(len(normal_records)))]
        defect = defect_records[int(rng.integers(len(defect_records)))]
        img, mask = _synth_one(pipe, i, normal, defect, cat, cfg, seed, device)
        name = f"diffusion_{defect.defect}_s{seed}_st{cfg.steps}_str{cfg.strength}_{i:04d}.png"
        img_path, mask_path = out_dir / name, out_dir / "masks" / name
        img.save(img_path)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        entries.append({
            "path": _rel(img_path, root), "family": "diffusion", "defect": defect.defect,
            "seed": seed + i, "steps": cfg.steps, "strength": cfg.strength, "guidance": cfg.guidance,
            "temperature": None, "source_normal": _rel(cat / normal.path, root),
            "source_defect": _rel(cat / defect.path, root), "mask_path": _rel(mask_path, root),
            "sha256": sha256_file(img_path),
        })
    return entries
