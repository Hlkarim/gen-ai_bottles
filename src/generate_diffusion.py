"""Defect synthesis by diffusion inpainting (Stable Diffusion inpainting, injected pipeline)."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.augment import (
    check_inputs,
    feather,
    foreground_region,
    rel_path,
    synth_entry,
    transform_mask,
)
from src.config import IMAGE_SIZE
from src.data import Record, load_image, load_mask, sha256_file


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
NORMAL_PROMPT = "a flawless clean glass bottle seen from above, industrial inspection photo, sharp, realistic"
FEATHER_RADIUS = 3.0
MIN_STD = 3.0
MAX_TRIES = 3


def load_pipeline(model_id: str, device: str, dtype: str | None = None, revision: str | None = None):
    """Load a diffusers inpainting pipeline (diffusers imported lazily); fp16 only on CUDA."""
    import torch
    from diffusers import AutoPipelineForInpainting, StableDiffusionInpaintPipeline

    torch_dtype = getattr(torch, dtype or "float16") if device == "cuda" else torch.float32
    kw: dict[str, Any] = {"torch_dtype": torch_dtype, "revision": revision}
    accepted = inspect.signature(StableDiffusionInpaintPipeline.__init__).parameters
    cls = AutoPipelineForInpainting
    if "safety_checker" in accepted and "requires_safety_checker" in accepted and "xl" not in model_id:
        cls = StableDiffusionInpaintPipeline
        kw.update(safety_checker=None, requires_safety_checker=False)
    pipe = cls.from_pretrained(model_id, **kw)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _prompt(cfg: DiffusionConfig, defect: str) -> str:
    desc = DEFECT_PROMPTS.get(defect, defect.replace("_", " "))
    return cfg.prompt.format(defect=desc)


def _gen_seed(seed: int, i: int, attempt: int) -> int:
    if attempt == 0:
        return seed + i
    return int(np.random.SeedSequence([seed, i, 10 + attempt]).generate_state(1)[0])


def _is_degenerate(res: Any, arr: np.ndarray) -> bool:
    nsfw = getattr(res, "nsfw_content_detected", None)
    return bool(np.std(arr) < MIN_STD or (nsfw is not None and any(nsfw)))


def _run_pipe(pipe: Any, prompt: str, orig: Image.Image, mask: np.ndarray, cfg: DiffusionConfig,
              seed: int, i: int, device: str) -> np.ndarray:
    """Call the pipeline, retrying on degenerate output; return the uint8 RGB output at cfg.size."""
    import torch

    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    for attempt in range(MAX_TRIES):
        gen = torch.Generator(device=device).manual_seed(_gen_seed(seed, i, attempt))
        res = pipe(prompt=prompt, negative_prompt=cfg.negative_prompt, image=orig, mask_image=mask_img,
                   num_inference_steps=cfg.steps, strength=cfg.strength, guidance_scale=cfg.guidance,
                   generator=gen, height=cfg.size, width=cfg.size)
        out = res.images[0].convert("RGB")
        if out.size != (cfg.size, cfg.size):
            out = out.resize((cfg.size, cfg.size), Image.BICUBIC)
        arr = np.asarray(out)
        if not _is_degenerate(res, arr):
            return arr
    raise RuntimeError(f"Degenerate diffusion output for image index {i} after {MAX_TRIES} tries")


def _composite(out: np.ndarray, orig: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Feathered composite at cfg.size, then a single resize to IMAGE_SIZE (shortcut fix)."""
    soft = feather(mask, FEATHER_RADIUS)[..., None]
    comp = out.astype(np.float32) * soft + orig.astype(np.float32) * (1 - soft)
    comp = np.clip(comp.round(), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(comp).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC))


def _generate(pipe: Any, normal_records: list[Record], defect_records: list[Record], category_root: Path,
              n: int, cfg: DiffusionConfig, seed: int, out_dir: Path, splits: dict, device: str,
              control: bool) -> list[dict]:
    cat = Path(category_root)
    root = cat.parent.parent
    check_inputs(normal_records, defect_records, cat, splits)
    out_dir = Path(out_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    region = foreground_region(cfg.size)
    prefix = "diffusion-normal" if control else "diffusion"
    entries = []
    for i in range(n):
        sel = np.random.default_rng(np.random.SeedSequence([seed, i, 0]))
        geo = np.random.default_rng(np.random.SeedSequence([seed, i, 1]))
        normal = normal_records[int(sel.integers(len(normal_records)))]
        defect = defect_records[int(sel.integers(len(defect_records)))]
        mask = transform_mask(load_mask(cat / defect.mask, cfg.size), geo, cfg.size, region)
        orig = load_image(cat / normal.path, cfg.size)
        prompt = NORMAL_PROMPT if control else _prompt(cfg, defect.defect)
        out = _run_pipe(pipe, prompt, orig, mask, cfg, seed, i, device)
        comp = _composite(out, np.asarray(orig), mask)
        small = Image.fromarray(mask.astype(np.uint8) * 255).resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
        name = f"{prefix}_{defect.defect}_s{seed}_st{cfg.steps}_str{cfg.strength}_{i:04d}.png"
        img_path, mask_path = out_dir / name, out_dir / "masks" / name
        Image.fromarray(comp).save(img_path)
        small.save(mask_path)
        entries.append(synth_entry(
            path=rel_path(img_path, root), family="diffusion", defect="good" if control else defect.defect,
            seed=seed + i, steps=cfg.steps, strength=cfg.strength, guidance=cfg.guidance,
            effective_steps=int(cfg.steps * cfg.strength), source_normal=rel_path(cat / normal.path, root),
            source_defect=rel_path(cat / defect.path, root), mask_path=rel_path(mask_path, root),
            sha256=sha256_file(img_path), label=0 if control else 1))
    return entries


def generate_diffusion_defects(pipe: Any, normal_records: list[Record], defect_records: list[Record],
                               category_root: Path, n: int, cfg: DiffusionConfig, seed: int,
                               out_dir: Path, splits: dict, device: str = "cpu") -> list[dict]:
    """Inpaint n synthetic defects on normal images (label 1); return SYNTH manifest entries."""
    return _generate(pipe, normal_records, defect_records, category_root, n, cfg, seed, out_dir, splits,
                     device, control=False)


def generate_diffusion_normals(pipe: Any, normal_records: list[Record], defect_records: list[Record],
                               category_root: Path, n: int, cfg: DiffusionConfig, seed: int,
                               out_dir: Path, splits: dict, device: str = "cpu") -> list[dict]:
    """Negative control: same masks and compositing, normal prompt, label 0."""
    return _generate(pipe, normal_records, defect_records, category_root, n, cfg, seed, out_dir, splits,
                     device, control=True)
