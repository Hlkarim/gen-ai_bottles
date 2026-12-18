"""Frozen ResNet-18 feature extraction (global embeddings and PatchCore-style patch features)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models

from src.config import FEATURE_SIZE

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class FeatureExtractor:
    """ResNet-18 (layers 2 and 3) used as a frozen feature extractor."""

    def __init__(self, device: str = "cpu", pretrained: bool = True, image_size: int = FEATURE_SIZE):
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet18(weights=weights)
        self.device = device
        self.backbone_name = "resnet18"
        self.dim = 384
        self.image_size = image_size
        self.net = net.eval().to(device)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor(_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def _to_tensor(self, images: list[Image.Image]) -> torch.Tensor:
        size = (self.image_size, self.image_size)
        arrs = [
            np.asarray(im.convert("RGB").resize(size, Image.BICUBIC), dtype=np.float32) / 255.0
            for im in images
        ]
        x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)
        return ((x - self.mean) / self.std).to(self.device)

    def _layers(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        f2 = n.layer2(n.layer1(x))
        return f2, n.layer3(f2)

    @torch.no_grad()
    def global_features(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        """(N, 384): global-average-pooled layer2 and layer3 concatenated."""
        out = []
        for i in range(0, len(images), batch_size):
            f2, f3 = self._layers(self._to_tensor(images[i : i + batch_size]))
            feat = torch.cat([f2.mean(dim=(2, 3)), f3.mean(dim=(2, 3))], dim=1)
            out.append(feat.float().cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 384), np.float32)

    @torch.no_grad()
    def patch_features(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        """(N, H*W, 384): locally averaged layer2 + upsampled layer3 on the layer2 grid."""
        out = []
        for i in range(0, len(images), batch_size):
            f2, f3 = self._layers(self._to_tensor(images[i : i + batch_size]))
            f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
            f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
            f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            feat = torch.cat([f2, f3], dim=1).flatten(2).transpose(1, 2)
            out.append(feat.float().cpu().numpy())
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 0, 384), np.float32)
