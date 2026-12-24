"""Download MVTec AD `bottle` from the pinned Hugging Face mirror into data/bottle/.

Licence: CC BY-NC-SA 4.0 (academic / non-commercial use; data is not tracked in git).
The deployed model (models/detector.joblib) is already included in the repository, so this
script is only needed for the preselected sample image or to reproduce experiments.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BOTTLE_DIR = DATA_DIR / "bottle"

HF_REPO = "foersben/mvtec-ad"
HF_REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"
EXPECTED_COUNTS = {"train": 209, "test": 83, "ground_truth": 63}


def _check_counts(bottle_dir: Path) -> dict[str, int]:
    return {k: len(list((bottle_dir / k).glob("*/*.png"))) for k in EXPECTED_COUNTS}


def main() -> None:
    if BOTTLE_DIR.is_dir():
        counts = _check_counts(BOTTLE_DIR)
        if counts == EXPECTED_COUNTS:
            print(f"Dataset already present at {BOTTLE_DIR} ({counts}). Nothing to download.")
            return
        raise RuntimeError(
            f"{BOTTLE_DIR} exists but has unexpected counts {counts} (expected {EXPECTED_COUNTS})."
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "Missing dependency: huggingface_hub\n"
            "Install it with:\n"
            "  pip install huggingface_hub\n"
            "  (or: uv pip install --python .venv/bin/python huggingface_hub)",
            file=sys.stderr,
        )
        raise SystemExit(1) from None

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = DATA_DIR / "_hf"
    print(f"Downloading MVTec AD 'bottle' from {HF_REPO} (revision {HF_REVISION[:8]})...")
    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        revision=HF_REVISION,
        allow_patterns=[
            "bottle/train/**",
            "bottle/test/**",
            "bottle/ground_truth/**",
            "bottle/license.txt",
        ],
        local_dir=tmp_dir,
    )
    shutil.move(str(tmp_dir / "bottle"), str(BOTTLE_DIR))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    counts = _check_counts(BOTTLE_DIR)
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected dataset counts: {counts} (expected {EXPECTED_COUNTS})")
    print(f"Done! Saved MVTec AD 'bottle' to {BOTTLE_DIR} ({counts}).")


if __name__ == "__main__":
    main()
