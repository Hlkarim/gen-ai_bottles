"""Importable fakes (joblib needs the model class to be picklable by reference)."""
from __future__ import annotations

import numpy as np


class FakeModel:
    """Scores each sample as the mean of its features."""

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X.reshape(len(X), -1).mean(axis=1)


class FakeExtractor:
    """Constant features; records which method was called."""

    def __init__(self, value: float = 0.8, image_size: int | None = None) -> None:
        self.value = value
        self.calls: list[str] = []
        self.sizes: list[tuple[int, int]] = []
        if image_size is not None:  # the real extractor exposes it; the default fake does not
            self.image_size = image_size

    def global_features(self, images: list, batch_size: int = 32) -> np.ndarray:
        self.calls.append("global")
        self.sizes += [im.size for im in images]
        return np.full((len(images), 4), self.value)

    def patch_features(self, images: list, batch_size: int = 16) -> np.ndarray:
        self.calls.append("patch")
        self.sizes += [im.size for im in images]
        return np.full((len(images), 3, 4), self.value)
