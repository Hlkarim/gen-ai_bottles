"""FastAPI app tests with fake bundle and extractor (no torch, no network)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from tests._fakes import FakeExtractor, FakeModel
from tests.test_report_assistant import make_results


def png_bytes(size=(16, 16)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (120, 130, 140)).save(buf, "PNG")
    return buf.getvalue()


def write_bundle(root: Path, kind: str = "supervised") -> None:
    (root / "models").mkdir(parents=True, exist_ok=True)
    bundle = {"kind": kind, "model": FakeModel(), "threshold": 0.5, "scenario": "real_only",
              "feature_size": 224, "meta": {}}
    joblib.dump(bundle, root / "models" / "detector.joblib")


@pytest.fixture()
def client(tmp_path):
    write_bundle(tmp_path)
    app = create_app(tmp_path)
    app.state.extractor = FakeExtractor(0.8)
    return TestClient(app)


def post(client, content: bytes, ctype="image/png", name="a.png"):
    return client.post("/predict", files={"file": (name, content, ctype)})


def test_health_and_index_without_model(tmp_path):
    c = TestClient(create_app(tmp_path))
    assert c.get("/health").json() == {"status": "ok", "model_loaded": False}
    page = c.get("/")
    assert page.status_code == 200
    assert "/predict" in page.text and "https://" not in page.text


def test_predict_503_without_model(tmp_path):
    c = TestClient(create_app(tmp_path))
    r = post(c, png_bytes())
    assert r.status_code == 503
    assert "modèle" in r.json()["detail"].lower()


def test_predict_ok(client):
    r = post(client, png_bytes())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"score", "is_defect", "threshold", "scenario", "latency_ms"}
    assert body["score"] == pytest.approx(0.8)
    assert body["is_defect"] is True
    assert body["scenario"] == "real_only"
    assert client.get("/health").json()["model_loaded"] is True


def test_predict_patchcore_uses_patch_features(tmp_path):
    write_bundle(tmp_path, kind="patchcore")
    app = create_app(tmp_path)
    app.state.extractor = FakeExtractor(0.2)
    r = post(TestClient(app), png_bytes())
    assert r.status_code == 200 and r.json()["is_defect"] is False
    assert app.state.extractor.calls == ["patch"]


def test_predict_empty_400(client):
    assert post(client, b"").status_code == 400


def test_predict_text_415(client):
    assert post(client, b"hello world", "text/plain", "a.txt").status_code == 415


def test_predict_png_with_wrong_content_type_accepted(client):
    assert post(client, png_bytes(), "application/octet-stream").status_code == 200


def test_predict_too_big_413(client):
    big = png_bytes() + b"\0" * (10 * 1024 * 1024)
    assert post(client, big).status_code == 413


def test_predict_corrupt_400(client):
    assert post(client, b"\x89PNG\r\n\x1a\n" + b"garbage" * 20).status_code == 400


def test_predict_truncated_png_400(client):
    assert post(client, png_bytes((64, 64))[:80]).status_code == 400


def test_predict_too_many_pixels_413(client):
    client.app.state.max_pixels = 100
    assert post(client, png_bytes((16, 16))).status_code == 413


def test_results(tmp_path, client):
    assert client.get("/results").status_code == 404
    make_results(tmp_path)
    r = client.get("/results")
    assert r.status_code == 200 and "scenarios" in r.json()


def test_report_download_and_validation(tmp_path, client):
    make_results(tmp_path)
    r = client.get("/report")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/markdown")
    assert 'filename="rapport_genai_quality_lab.md"' in r.headers["content-disposition"]
    assert "Statut de validation : draft" in r.text
    v = client.post("/report/validate", json={"reviewer": "Alice", "decision": "approved", "comment": "ok"})
    assert v.status_code == 200 and v.json()["decision"] == "approved"
    assert json.loads((tmp_path / "report" / "validation.json").read_text())["reviewer"] == "Alice"
    assert "Statut de validation : approved" in client.get("/report").text


def test_validate_bad_inputs_422(tmp_path, client):
    make_results(tmp_path)
    assert client.post("/report/validate", json={"reviewer": "A", "decision": "maybe"}).status_code == 422
    assert client.post("/report/validate", json={"reviewer": "  ", "decision": "approved"}).status_code == 422
    assert client.post("/report/validate", json={"reviewer": "", "decision": "approved"}).status_code == 422
