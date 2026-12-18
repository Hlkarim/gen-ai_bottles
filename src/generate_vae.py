"""Defect synthesis with a small convolutional VAE trained on normal + few real defect images."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from src.augment import (
    FEATHER_RADIUS,
    check_inputs,
    foreground_region,
    paste,
    rel_path,
    synth_entry,
    transform_pair,
)
from src.config import IMAGE_SIZE, VAE_SIZE, set_seed
from src.data import Record, load_image, load_mask, sha256_file


@dataclass
class VAEConfig:
    size: int = VAE_SIZE
    latent_dim: int = 64
    epochs: int = 150
    batch_size: int = 16
    lr: float = 1e-3
    beta: float = 1.0
    defect_weight: float = 5.0


def _block(cin: int, cout: int, transpose: bool = False) -> nn.Sequential:
    conv = nn.ConvTranspose2d(cin, cout, 4, 2, 1) if transpose else nn.Conv2d(cin, cout, 4, 2, 1)
    return nn.Sequential(conv, nn.BatchNorm2d(cout), nn.LeakyReLU(0.2))


class ConvVAE(nn.Module):
    """4 stride-2 conv blocks encoder / decoder; input size must be divisible by 16."""

    def __init__(self, size: int = VAE_SIZE, latent_dim: int = 64) -> None:
        super().__init__()
        if size % 16:
            raise ValueError("size must be divisible by 16")
        self.size, self.latent_dim, self.fmap = size, latent_dim, size // 16
        ch = [3, 32, 64, 128, 256]
        self.enc = nn.Sequential(*[_block(ch[i], ch[i + 1]) for i in range(4)])
        flat = ch[-1] * self.fmap**2
        self.fc_mu, self.fc_logvar = nn.Linear(flat, latent_dim), nn.Linear(flat, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, flat)
        self.dec = nn.Sequential(*[_block(ch[i], ch[i - 1], True) for i in range(4, 1, -1)],
                                 nn.ConvTranspose2d(ch[1], 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 256, self.fmap, self.fmap)
        return self.dec(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor,
             beta: float) -> torch.Tensor:
    """Per-sample summed squared error + beta * KL, averaged over the batch."""
    rec = F.mse_loss(recon, x, reduction="none").flatten(1).sum(1)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)
    return (rec + beta * kl).mean()


def _to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


def train_vae(normal_records: list[Record], defect_records: list[Record], category_root: Path,
              cfg: VAEConfig, splits: dict, device: str, seed: int) -> tuple[ConvVAE, list[float]]:
    """Train the VAE (defects oversampled by cfg.defect_weight); return model and loss per epoch."""
    cat = Path(category_root)
    check_inputs(normal_records, defect_records, cat, splits)
    set_seed(seed)
    recs = list(normal_records) + list(defect_records)
    data = torch.stack([_to_tensor(load_image(cat / r.path, cfg.size)) for r in recs])
    w = torch.tensor([1.0] * len(normal_records) + [cfg.defect_weight] * len(defect_records))
    gen = torch.Generator().manual_seed(seed)
    model = ConvVAE(cfg.size, cfg.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: list[float] = []
    for _ in range(cfg.epochs):
        idx = torch.multinomial(w, len(recs), replacement=True, generator=gen)
        history.append(_epoch(model, opt, data[idx], cfg, gen, device))
    return model.eval(), history


def _epoch(model: ConvVAE, opt: torch.optim.Optimizer, data: torch.Tensor, cfg: VAEConfig,
           gen: torch.Generator, device: str) -> float:
    model.train()
    total, count = 0.0, 0
    for s in range(0, len(data), cfg.batch_size):
        x = data[s : s + cfg.batch_size]
        flip = torch.rand(len(x), generator=gen) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x).to(device)
        recon, mu, logvar = model(x)
        loss = vae_loss(recon, x, mu, logvar, cfg.beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += float(loss.detach()) * len(x)
        count += len(x)
    return total / count


@torch.no_grad()
def _decode_variant(vae: ConvVAE, img: Image.Image, temperature: float, seed: int,
                    device: str) -> np.ndarray:
    """Encode at VAE size, decode (z=mu at temperature 0), upsample to IMAGE_SIZE; uint8 HxWx3."""
    gen = torch.Generator().manual_seed(seed)
    x = _to_tensor(img.resize((vae.size, vae.size), Image.BICUBIC)).unsqueeze(0).to(device)
    mu, logvar = vae.encode(x)
    eps = torch.randn(mu.shape, generator=gen).to(device)
    out = vae.decode(mu + temperature * torch.exp(0.5 * logvar) * eps)
    out = F.interpolate(out, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bicubic", align_corners=False)
    arr = out.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return (arr * 255).round().astype(np.uint8)


def _generate(vae: ConvVAE, normal_records: list[Record], defect_records: list[Record],
              category_root: Path, n: int, temperature: float, seed: int, out_dir: Path, splits: dict,
              device: str, control: bool) -> list[dict]:
    cat = Path(category_root)
    root = cat.parent.parent
    check_inputs(normal_records, defect_records, cat, splits)
    out_dir = Path(out_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    vae = vae.to(device).eval()
    region = foreground_region(IMAGE_SIZE)
    prefix = "vae-normal" if control else "vae"
    entries = []
    for i in range(n):
        sel = np.random.default_rng(np.random.SeedSequence([seed, i, 0]))
        geo = np.random.default_rng(np.random.SeedSequence([seed, i, 1]))
        defect = defect_records[int(sel.integers(len(defect_records)))]
        normal = normal_records[int(sel.integers(len(normal_records)))]
        # decoded content comes from a real defect (label 1) or from another normal (control)
        src = normal_records[int(sel.integers(len(normal_records)))] if control else defect
        d_img = load_image(cat / src.path, IMAGE_SIZE)
        mask = load_mask(cat / defect.mask, IMAGE_SIZE)
        dec = _decode_variant(vae, d_img, 0.0 if control else temperature, seed + i, device)
        base = np.asarray(load_image(cat / normal.path, IMAGE_SIZE))
        patch, mask_t = transform_pair(dec, mask, geo, IMAGE_SIZE, region, fill=base)
        comp = paste(base, patch, mask_t, FEATHER_RADIUS)
        name = f"{prefix}_{defect.defect}_s{seed}_t{temperature}_{i:04d}.png"
        img_path, mask_path = out_dir / name, out_dir / "masks" / name
        Image.fromarray(comp).save(img_path)
        Image.fromarray(mask_t.astype(np.uint8) * 255).save(mask_path)
        entries.append(synth_entry(
            path=rel_path(img_path, root), family="vae", defect="good" if control else defect.defect,
            seed=seed + i, temperature=0.0 if control else temperature,
            source_normal=rel_path(cat / normal.path, root), source_defect=rel_path(cat / defect.path, root),
            mask_path=rel_path(mask_path, root), sha256=sha256_file(img_path), label=0 if control else 1))
    return entries


def generate_vae_defects(vae: ConvVAE, normal_records: list[Record], defect_records: list[Record],
                         category_root: Path, n: int, temperature: float, seed: int, out_dir: Path,
                         splits: dict, device: str) -> list[dict]:
    """Decode perturbed latents of real defects, paste inside a transformed mask on normals."""
    return _generate(vae, normal_records, defect_records, category_root, n, temperature, seed, out_dir,
                     splits, device, control=False)


def generate_vae_normals(vae: ConvVAE, normal_records: list[Record], defect_records: list[Record],
                         category_root: Path, n: int, seed: int, out_dir: Path, splits: dict,
                         device: str) -> list[dict]:
    """Negative control: VAE reconstruction of a normal pasted in a real-defect-shaped mask (label 0)."""
    return _generate(vae, normal_records, defect_records, category_root, n, 0.0, seed, out_dir, splits,
                     device, control=True)
