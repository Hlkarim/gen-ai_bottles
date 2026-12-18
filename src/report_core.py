"""Shared helpers of the report assistant: JSON loading, key resolution, tagged numbers (ADR-005)."""
from __future__ import annotations

import math
import re
from pathlib import Path

from src.config import read_json

STEMS = ("metrics", "study", "quality", "bench", "synthetic_manifest")
NA = "non disponible"
ND = "n/d"
TAG_RE = re.compile(r"(-?\d+(?:\.\d+)?|-?nan|-?inf)⟦([^⟧]+)⟧", re.IGNORECASE)
ANY_TAG_RE = re.compile(r"⟦[^⟧]*⟧")


def load_results(results_dir: Path) -> dict[str, dict | None]:
    """Load each known results file; missing or unreadable files map to None."""
    data: dict[str, dict | None] = {}
    for stem in STEMS:
        try:
            data[stem] = read_json(Path(results_dir) / f"{stem}.json")
        except (OSError, ValueError):
            data[stem] = None
    return data


def resolve(data: dict, key: str):
    """Resolve ``file.dotted.key`` in loaded results; KeyError when unknown."""
    stem, *parts = key.split(".")
    obj = data.get(stem)
    if obj is None:
        raise KeyError(key)
    for part in parts:
        try:
            obj = obj[int(part)] if isinstance(obj, list) else obj[part]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise KeyError(key) from exc
    return obj


def is_num(v) -> bool:
    """Finite real number (bool, NaN, inf and None are not numbers)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def get(data: dict, key: str):
    """Resolved value or None when the key is unknown."""
    try:
        return resolve(data, key)
    except KeyError:
        return None


def tag(data: dict, key: str) -> str:
    """Tagged number ``value⟦key⟧`` (3 decimals for floats), or 'n/d' when missing, null or NaN."""
    v = get(data, key)
    if not is_num(v):
        return ND
    return f"{v if isinstance(v, int) else f'{v:.3f}'}⟦{key}⟧"


def code(value) -> str:
    """Strings are written in code spans (ignored by the bare-number check)."""
    return f"`{value}`" if value not in (None, "") else ND


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def section(n: int, title: str, body: str) -> str:
    return f"## {n}. {title}\n\n{body}\n"
