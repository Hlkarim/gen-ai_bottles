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
from app.chat import ChatUpstreamError, build_context, call_llm, resolve_endpoint
from app.security import MAX_BYTES, MAX_PIXELS
from src.config import project_paths, read_json
from src.report_assistant import build_report, report_status, validate_report, verify_report

log = logging.getLogger("app")
REPORT_NAME = "rapport_genai_quality_lab.md"
MAX_CONCURRENT = 2
BUSY_TIMEOUT_S = 0.5
INDEX_HTML = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class LastPrediction(BaseModel):
    filename: str | None = Field(default=None, max_length=255)
    score: float
    is_defect: bool
    threshold: float
    scenario: str = Field(max_length=100)
    latency_ms: float | None = None


class ChatRequest(BaseModel):
    provider: Literal["openai", "gemini", "groq", "openrouter", "custom"] = "openai"
    api_key: str = Field(min_length=1, max_length=500)
    model: str | None = Field(default=None, max_length=200)
    base_url: str | None = Field(default=None, max_length=500)
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    last_prediction: LastPrediction | None = None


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
        return INDEX_HTML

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

    @app.get("/sample-image")
    def sample_image() -> Response:
        candidates = [
            paths.data / "bottle" / "test" / "broken_large" / "000.png",
            *sorted((paths.data / "bottle" / "test").glob("*/*.png")),
        ]
        sample = next((p for p in candidates if p.is_file()), None)
        if sample is None:
            raise HTTPException(404, "Aucune image de test locale disponible.")
        label = f"{sample.parent.name}_{sample.name}"
        return Response(
            sample.read_bytes(),
            media_type="image/png",
            headers={"X-Sample-Filename": label},
        )

    @app.get("/chat/context")
    def chat_context() -> dict:
        ctx = build_context(paths)
        return {"context": ctx, "chars": len(ctx)}

    @app.post("/chat")
    def chat(body: ChatRequest) -> dict:
        api_key = body.api_key.strip()
        if not api_key:
            raise HTTPException(422, "Clé API requise.")
        try:
            endpoint, model = resolve_endpoint(body.provider, body.base_url, body.model)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        last_pred = body.last_prediction.model_dump() if body.last_prediction else None
        system_msg = {"role": "system", "content": build_context(paths, last_prediction=last_pred)}
        convo = [system_msg, *[{"role": m.role, "content": m.content} for m in body.messages]]
        log.info("chat provider=%s model=%s turns=%d", body.provider, model, len(body.messages))
        try:
            reply = call_llm(api_key=api_key, endpoint=endpoint, model=model, messages=convo)
        except ChatUpstreamError as exc:
            raise HTTPException(exc.status_code, exc.message) from exc
        return {"reply": reply, "provider": body.provider, "model": model}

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
