"""Global settings, seeds, paths and run metadata."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import random
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED: int = 42
IMAGE_SIZE: int = 256
FEATURE_SIZE: int = 224
VAE_SIZE: int = 128
K_SHOT: int = 4
VAL_FRAC_TRAIN_GOOD: float = 0.3
VAL_FRAC_TEST_GOOD: float = 0.0
VAL_FRAC_DEFECT: float = 0.3
NON_INFERIORITY_MARGIN: float = 0.05  # AUROC margin used by the report conclusion rule
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data: Path
    category_root: Path
    splits: Path
    results: Path
    models: Path
    synthetic: Path
    report: Path


def project_paths(root: Path | None = None, category: str = "bottle") -> ProjectPaths:
    """Standard project layout rooted at ``root`` (default: the MiniProjet folder)."""
    root = Path(root) if root is not None else PROJECT_ROOT
    data = root / "data"
    results = root / "results"
    return ProjectPaths(
        root=root,
        data=data,
        category_root=data / category,
        splits=data / "splits.json",
        results=results,
        models=root / "models",
        synthetic=results / "synthetic",
        report=root / "report",
    )


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (if installed) and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch"):
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def git_sha(root: Path | None = None) -> str:
    """Current commit SHA, or 'unknown' outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root or PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def get_device(prefer: str | None = None) -> str:
    """Pick 'cuda' > 'mps' > 'cpu', or honour ``prefer`` when it is available."""
    if not importlib.util.find_spec("torch"):
        return "cpu"
    import torch

    available = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if prefer and available.get(prefer):
        return prefer
    for dev in ("cuda", "mps"):
        if available[dev]:
            return dev
    return "cpu"


def _version(module: str) -> str | None:
    if not importlib.util.find_spec(module):
        return None
    mod = __import__(module)
    return getattr(mod, "__version__", "unknown")


def env_info() -> dict:
    """Hardware and library versions, for the report's resource section."""
    info: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "ram_total_gb": None,
        "gpu_name": None,
        "vram_total_gb": None,
        "versions": {m: _version(m) for m in ("torch", "torchvision", "diffusers", "sklearn", "numpy")},
    }
    if importlib.util.find_spec("psutil"):
        import psutil

        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1024**3, 2)
    if importlib.util.find_spec("torch"):
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_total_gb"] = round(props.total_memory / 1024**3, 2)
        elif torch.backends.mps.is_available():
            info["gpu_name"] = "Apple MPS (unified memory)"
    return info


def sanitize(obj):
    """Recursively convert to strict-JSON types (numpy -> Python, NaN/inf -> None, Path -> str)."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    if isinstance(obj, np.generic):
        return sanitize(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: Path, obj: dict, meta: dict | None = None) -> Path:
    """Atomically write ``obj`` plus a ``meta`` block (UTC time, git SHA, seed) as strict JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "seed": SEED,
        **(meta or {}),
    }
    body = {k: v for k, v in obj.items() if k != "meta"}
    payload = sanitize({"meta": {**obj.get("meta", {}), **head}, **body})
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())
