"""Upload and bundle hardening helpers for the local app (trusted 127.0.0.1 use only)."""
from __future__ import annotations

import hashlib
import hmac
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import IMAGE_SIZE

MAX_BYTES = 10 * 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024
MAX_PIXELS = 16_000_000
FORMATS = ("PNG", "JPEG")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
BOMB_ERRORS = (Image.DecompressionBombError, Image.DecompressionBombWarning)
DECODE_ERRORS = (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError)


class BundleIntegrityError(RuntimeError):
    """The detector bundle does not match its sha256 sidecar."""


def too_large_declared(content_length: str | None, max_bytes: int) -> bool:
    """True when the Content-Length header already exceeds the limit plus multipart overhead."""
    try:
        return content_length is not None and int(content_length) > max_bytes + MULTIPART_OVERHEAD
    except ValueError:
        return False


def read_limited(file: UploadFile, limit: int) -> bytes:
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Fichier trop volumineux (maximum {limit // (1024 * 1024)} Mo).")
    if not data:
        raise HTTPException(400, "Fichier vide.")
    return data


def check_magic(data: bytes) -> None:
    """Only PNG or JPEG magic bytes count; the declared content-type is advisory."""
    if not (data.startswith(PNG_MAGIC) or data.startswith(JPEG_MAGIC)):
        raise HTTPException(415, "Type non supporté : PNG ou JPEG attendu.")


def decode_image(data: bytes, max_pixels: int) -> Image.Image:
    """Decode to RGB at IMAGE_SIZE (training parity); 413 for huge images, 400 for corrupt ones."""
    try:
        with Image.open(BytesIO(data), formats=FORMATS) as probe:
            if probe.width * probe.height > max_pixels:
                raise Image.DecompressionBombError("too many pixels")
        with Image.open(BytesIO(data), formats=FORMATS) as img:
            img.load()
            rgb = ImageOps.exif_transpose(img).convert("RGB")
    except BOMB_ERRORS as exc:
        raise HTTPException(413, f"Image trop grande (maximum {max_pixels // 1_000_000} Mpx).") from exc
    except DECODE_ERRORS as exc:
        raise HTTPException(400, "Image corrompue ou illisible.") from exc
    return rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)


def verify_sidecar(model_path: Path) -> None:
    """If ``<model>.sha256`` exists, the model file must hash to the value it holds."""
    sidecar = model_path.with_name(model_path.name + ".sha256")
    if not sidecar.is_file():
        return
    words = sidecar.read_text(encoding="utf-8").split()
    expected = words[0].lower() if words else ""
    digest = hashlib.sha256()
    with model_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    if not hmac.compare_digest(digest.hexdigest(), expected):
        raise BundleIntegrityError(f"sha256 mismatch for {model_path.name}")
