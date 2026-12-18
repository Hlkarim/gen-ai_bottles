"""FastAPI app: defect prediction, results, and the reviewable report (ADR-006).

Trusted local use only: run it on 127.0.0.1 (the detector bundle is a pickle).
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from app import security
from app.security import MAX_BYTES, MAX_PIXELS
from src.config import project_paths, read_json
from src.report_assistant import build_report, report_status, validate_report, verify_report

log = logging.getLogger("app")
REPORT_NAME = "rapport_genai_quality_lab.md"
MAX_CONCURRENT = 2
BUSY_TIMEOUT_S = 0.5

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
<footer><small>Usage local de confiance uniquement : lancez l'application sur 127.0.0.1
(le modèle est un fichier joblib, donc à ne charger que s'il est de confiance).</small></footer>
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
    """Verify the optional sha256 sidecar, then load (lazy import: src.detect pulls torch/sklearn)."""
    from src.detect import load_bundle

    security.verify_sidecar(path)
    return load_bundle(path)


def _bundle(app: FastAPI) -> dict | None:
    """Lazily load the bundle under a lock; None when absent, 503 when unusable."""
    with app.state.load_lock:
        if app.state.bundle is None:
            path = app.state.paths.models / "detector.joblib"
            if not path.exists():
                return None
            try:
                app.state.bundle = _load_bundle(path)
            except Exception as exc:  # corrupt pickle, bad keys, hash mismatch
                log.exception("detector bundle unusable: %s", path)
                raise HTTPException(503, f"Modèle invalide ou corrompu : {type(exc).__name__}.") from exc
        return app.state.bundle


def _extractor(app: FastAPI):
    with app.state.load_lock:
        if app.state.extractor is None:
            from src.features import FeatureExtractor

            app.state.extractor = FeatureExtractor(device="cpu", pretrained=True)
        return app.state.extractor


def _check_parity(bundle: dict, extractor) -> None:
    size = getattr(extractor, "image_size", None)
    if size is not None and bundle.get("feature_size") != size:
        log.error("feature_size mismatch: bundle=%s extractor=%s", bundle.get("feature_size"), size)
        raise HTTPException(500, "Configuration incohérente : feature_size du modèle et de l'extracteur.")


def _score(app: FastAPI, bundle: dict, img: Image.Image) -> float:
    extractor = _extractor(app)
    _check_parity(bundle, extractor)
    extract = extractor.patch_features if bundle["kind"] == "patchcore" else extractor.global_features
    feats = extract([img])
    return float(bundle["model"].score(feats)[0])


def _prepare_upload(app: FastAPI, file: UploadFile) -> Image.Image:
    data = security.read_limited(file, app.state.max_bytes)
    security.check_magic(data)
    return security.decode_image(data, app.state.max_pixels)


def create_app(root: Path | None = None) -> FastAPI:
    """Build the app for project ``root`` (default: the MiniProjet folder)."""
    app = FastAPI(title="GenAI Quality Lab")
    app.state.paths = project_paths(root)
    app.state.extractor = None
    app.state.bundle = None
    app.state.max_pixels = MAX_PIXELS
    app.state.max_bytes = MAX_BYTES
    app.state.busy_timeout = BUSY_TIMEOUT_S
    app.state.load_lock = threading.Lock()
    app.state.report_lock = threading.Lock()
    app.state.infer_sem = threading.BoundedSemaphore(MAX_CONCURRENT)
    paths = app.state.paths

    @app.middleware("http")
    async def reject_oversized(request: Request, call_next):
        if request.url.path == "/predict" and security.too_large_declared(
            request.headers.get("content-length"), app.state.max_bytes
        ):
            log.info("upload rejected reason=content-length size=%s", request.headers.get("content-length"))
            return JSONResponse({"detail": "Fichier trop volumineux."}, status_code=413)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/health")
    def health() -> dict:
        try:
            loaded = _bundle(app) is not None
        except HTTPException:
            loaded = False
        return {"status": "ok", "model_loaded": loaded}

    @app.post("/predict")
    def predict(file: UploadFile = File(...)) -> dict:  # noqa: B008
        try:
            img = _prepare_upload(app, file)
        except HTTPException as exc:
            log.info("upload rejected status=%s reason=%s size=%s", exc.status_code, exc.detail, file.size)
            raise
        bundle = _bundle(app)
        if bundle is None:
            raise HTTPException(503, "Modèle absent : exportez models/detector.joblib.")
        if not app.state.infer_sem.acquire(timeout=app.state.busy_timeout):
            raise HTTPException(503, "Serveur occupé : réessayez dans un instant.")
        try:
            start = time.perf_counter()
            score = _score(app, bundle, img)
            latency = (time.perf_counter() - start) * 1000
        finally:
            app.state.infer_sem.release()
        return {
            "score": score,
            "is_defect": bool(score >= bundle["threshold"]),
            "threshold": float(bundle["threshold"]),
            "scenario": bundle["scenario"],
            "latency_ms": latency,
        }

    @app.get("/results")
    def results() -> JSONResponse:
        path = paths.results / "metrics.json"
        if not path.exists():
            raise HTTPException(404, "results/metrics.json absent.")
        return JSONResponse(read_json(path))

    @app.get("/report")
    def report() -> Response:
        if not (paths.results / "metrics.json").exists():
            raise HTTPException(404, "results/metrics.json absent : aucun rapport à générer.")
        md = build_report(paths.results)
        status = report_status(paths.report, md)
        headers = {
            "Content-Disposition": f'attachment; filename="{REPORT_NAME}"',
            "X-Report-Status": status,
        }
        body = f"> Statut de validation : {status}\n\n{md}"
        return Response(body, media_type="text/markdown; charset=utf-8", headers=headers)

    @app.post("/report/validate")
    def validate(body: Validation, request: Request) -> dict:
        if not (paths.results / "metrics.json").exists():
            raise HTTPException(409, "results/metrics.json absent : rien à valider.")
        md = build_report(paths.results)
        issues = verify_report(md, paths.results)
        if issues and body.decision == "approved":
            raise HTTPException(409, {"message": "Le rapport comporte des problèmes de vérification.",
                                      "issues": issues})
        client = request.client.host if request.client else "?"
        log.info("validation reviewer=%r decision=%s client=%s", body.reviewer, body.decision, client)
        try:
            with app.state.report_lock:
                return validate_report(paths.report, body.reviewer, body.decision, body.comment, report_md=md)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


app = create_app()
