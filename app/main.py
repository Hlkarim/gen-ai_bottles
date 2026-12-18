"""FastAPI app: defect prediction, results, and the reviewable report (ADR-006)."""
from __future__ import annotations

import time
import warnings
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from src.config import project_paths, read_json
from src.report_assistant import build_report, report_status, validate_report

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
ALLOWED_TYPES = {"image/png", "image/jpeg"}
REPORT_NAME = "rapport_genai_quality_lab.md"
BOMB_ERRORS = (Image.DecompressionBombError, Image.DecompressionBombWarning)

PAGE = """<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>GenAI Quality Lab</title>
<style>body{font-family:sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem}
pre{background:#f4f4f4;padding:.75rem;overflow:auto}</style></head><body>
<h1>GenAI Quality Lab</h1>
<p>Détection de défauts sur une image de bouteille (PNG ou JPEG, 10 Mo maximum).</p>
<form id="f"><input type="file" name="file" accept="image/png,image/jpeg" required>
<button type="submit">Analyser</button></form>
<pre id="out">Aucun résultat.</pre>
<p><a href="/results">Résultats (JSON)</a> | <a href="/report">Rapport (Markdown)</a> |
<a href="/docs">API</a></p>
<script>
document.getElementById("f").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = document.getElementById("out");
  out.textContent = "Analyse en cours...";
  try {
    const r = await fetch("/predict", {method: "POST", body: new FormData(e.target)});
    out.textContent = JSON.stringify(await r.json(), null, 2);
  } catch (err) { out.textContent = "Erreur : " + err; }
});
</script></body></html>"""


class Validation(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    decision: Literal["approved", "rejected"]
    comment: str = Field(default="", max_length=2000)


def _load_bundle(path: Path) -> dict:
    """Load the detector bundle (lazy import: src.detect may heavy-import torch/sklearn)."""
    from src.detect import load_bundle

    return load_bundle(path)


def _read_limited(file: UploadFile, limit: int) -> bytes:
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Fichier trop volumineux (maximum {limit // (1024 * 1024)} Mo).")
    if not data:
        raise HTTPException(400, "Fichier vide.")
    return data


def _check_type(data: bytes, content_type: str | None) -> None:
    magic_ok = data.startswith(PNG_MAGIC) or data.startswith(JPEG_MAGIC)
    if (content_type or "").lower() not in ALLOWED_TYPES and not magic_ok:
        raise HTTPException(415, "Type non supporté : PNG ou JPEG attendu.")


def _decode_image(data: bytes, max_pixels: int) -> Image.Image:
    """Open with decompression-bomb guards; 413 for huge images, 400 for corrupt ones."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            probe = Image.open(BytesIO(data))
            if probe.width * probe.height > max_pixels:
                raise Image.DecompressionBombError("too many pixels")
            probe.verify()
            img = Image.open(BytesIO(data))
            img.load()
    except BOMB_ERRORS as exc:
        raise HTTPException(413, f"Image trop grande (maximum {max_pixels // 1_000_000} Mpx).") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise HTTPException(400, "Image corrompue ou illisible.") from exc
    return img.convert("RGB")


def _score(app: FastAPI, bundle: dict, img: Image.Image) -> float:
    extractor = app.state.extractor
    if extractor is None:
        from src.features import FeatureExtractor

        extractor = app.state.extractor = FeatureExtractor(device="cpu", pretrained=True)
    if bundle["kind"] == "patchcore":
        feats = extractor.patch_features([img])
    else:
        feats = extractor.global_features([img])
    return float(bundle["model"].score(feats)[0])


def create_app(root: Path | None = None) -> FastAPI:
    """Build the app for project ``root`` (default: the MiniProjet folder)."""
    paths = project_paths(root)
    app = FastAPI(title="GenAI Quality Lab")
    app.state.paths = paths
    app.state.extractor = None
    app.state.bundle = None
    app.state.max_pixels = MAX_PIXELS
    app.state.max_bytes = MAX_BYTES
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS

    def get_bundle() -> dict | None:
        if app.state.bundle is None:
            model_path = paths.models / "detector.joblib"
            if not model_path.exists():
                return None
            app.state.bundle = _load_bundle(model_path)
        return app.state.bundle

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": (paths.models / "detector.joblib").exists()}

    @app.post("/predict")
    def predict(file: UploadFile = File(...)) -> dict:  # noqa: B008
        bundle = get_bundle()
        if bundle is None:
            raise HTTPException(503, "Modèle absent : exportez models/detector.joblib.")
        data = _read_limited(file, app.state.max_bytes)
        _check_type(data, file.content_type)
        img = _decode_image(data, app.state.max_pixels)
        start = time.perf_counter()
        score = _score(app, bundle, img)
        return {
            "score": score,
            "is_defect": bool(score >= bundle["threshold"]),
            "threshold": float(bundle["threshold"]),
            "scenario": bundle["scenario"],
            "latency_ms": (time.perf_counter() - start) * 1000,
        }

    @app.get("/results")
    def results() -> JSONResponse:
        path = paths.results / "metrics.json"
        if not path.exists():
            raise HTTPException(404, "results/metrics.json absent.")
        return JSONResponse(read_json(path))

    @app.get("/report")
    def report() -> Response:
        md = build_report(paths.results)
        status = report_status(paths.report, md)
        headers = {
            "Content-Disposition": f'attachment; filename="{REPORT_NAME}"',
            "X-Report-Status": status,
        }
        body = f"> Statut de validation : {status}\n\n{md}"
        return Response(body, media_type="text/markdown; charset=utf-8", headers=headers)

    @app.post("/report/validate")
    def validate(body: Validation) -> dict:
        md = build_report(paths.results)
        try:
            return validate_report(paths.report, body.reviewer, body.decision, body.comment, report_md=md)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


app = create_app()
