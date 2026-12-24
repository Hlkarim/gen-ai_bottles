"""FastAPI app tests with fake bundle and extractor (no torch, no network)."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from tests._fakes import FakeExtractor, FakeModel
from tests.test_report_assistant import make_results


def png_bytes(size=(16, 16), mode="RGB", fmt="PNG") -> bytes:
    buf = io.BytesIO()
    color = {"RGB": (120, 130, 140), "RGBA": (120, 130, 140, 200), "L": 120, "P": 3, "1": 1}[mode]
    Image.new(mode, size, color).save(buf, fmt)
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


def tree(root: Path) -> list[tuple[str, int]]:
    return sorted((str(p.relative_to(root)), p.stat().st_size) for p in root.rglob("*"))


def test_jpeg_accepted(client):  # A1
    assert post(client, png_bytes(fmt="JPEG"), "image/jpeg", "a.jpg").status_code == 200


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "1"])
def test_other_png_modes_accepted(client, mode):  # A1
    assert post(client, png_bytes(mode=mode)).status_code == 200


def test_size_boundary_exact_and_over(client):  # A2
    data = png_bytes()
    client.app.state.max_bytes = len(data)
    assert post(client, data).status_code == 200
    assert post(client, data + b"\0").status_code == 413  # max_bytes + 1, inside multipart slack


def test_declared_content_length_rejected_before_form(client, caplog):  # A2
    with caplog.at_level(logging.INFO, logger="app"):
        headers = {"content-length": str(10 * 1024 * 1024 + 70 * 1024),
                   "content-type": "multipart/form-data; boundary=b"}
        r = client.post("/predict", content=b"x", headers=headers)
    assert r.status_code == 413
    assert "upload rejected" in caplog.text


def test_missing_file_field_422(client):  # A2
    assert client.post("/predict", files={"other": ("a.png", png_bytes(), "image/png")}).status_code == 422


def test_png_content_type_with_gif_bytes_415(client):  # A2
    gif = io.BytesIO()
    Image.new("P", (8, 8)).save(gif, "GIF")
    assert post(client, gif.getvalue(), "image/png").status_code == 415


def test_png_magic_with_garbage_400(client):  # A2
    assert post(client, b"\x89PNG\r\n\x1a\n" + b"garbage" * 30).status_code == 400


def test_jpeg_magic_with_garbage_400(client):  # A2
    assert post(client, b"\xff\xd8\xff" + b"garbage" * 30, "image/jpeg").status_code == 400


def test_hostile_filename_writes_nothing(tmp_path, client):  # A4
    before = tree(tmp_path)
    r = post(client, png_bytes(), name="../../evil.png")
    assert r.status_code == 200
    assert tree(tmp_path) == before
    assert not (tmp_path.parent / "evil.png").exists()


def test_decompression_bomb_header_413(client):  # A2
    bomb = png_bytes((20000, 20000), mode="1")  # tiny file, declares 400 Mpx
    assert len(bomb) < 1024 * 1024
    assert post(client, bomb).status_code == 413


def test_default_pixel_limit_413(client):  # A2
    assert client.app.state.max_pixels == 16_000_000
    assert post(client, png_bytes((5000, 4000), mode="1")).status_code == 413  # 20 Mpx, below Pillow default


def test_train_serve_parity_resize_256(client):  # A1
    assert post(client, png_bytes((40, 20))).status_code == 200
    assert client.app.state.extractor.sizes == [(256, 256)]


def test_exif_orientation_accepted(client):  # A1
    buf = io.BytesIO()
    img = Image.new("RGB", (40, 20), (200, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(buf, "JPEG", exif=exif)
    assert post(client, buf.getvalue(), "image/jpeg").status_code == 200


def test_feature_size_mismatch_500(tmp_path, caplog):  # A1
    write_bundle(tmp_path)
    app = create_app(tmp_path)
    app.state.extractor = FakeExtractor(0.8, image_size=112)
    with caplog.at_level(logging.ERROR, logger="app"):
        r = post(TestClient(app), png_bytes())
    assert r.status_code == 500 and "feature_size" in r.json()["detail"]
    assert "mismatch" in caplog.text


def test_feature_size_match_ok(tmp_path):  # A1
    write_bundle(tmp_path)
    app = create_app(tmp_path)
    app.state.extractor = FakeExtractor(0.8, image_size=224)
    assert post(TestClient(app), png_bytes()).status_code == 200


def test_corrupt_bundle_503(tmp_path, caplog):  # A1
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "detector.joblib").write_bytes(b"not a joblib file")
    c = TestClient(create_app(tmp_path))
    with caplog.at_level(logging.ERROR, logger="app"):
        r = post(c, png_bytes())
    assert r.status_code == 503 and "invalide" in r.json()["detail"]
    assert "detector bundle unusable" in caplog.text
    assert c.get("/health").json() == {"status": "ok", "model_loaded": False}


def test_sha256_sidecar(tmp_path):  # A1
    write_bundle(tmp_path)
    model = tmp_path / "models" / "detector.joblib"
    side = tmp_path / "models" / "detector.joblib.sha256"
    side.write_text("0" * 64 + "  detector.joblib\n")
    app = create_app(tmp_path)
    app.state.extractor = FakeExtractor(0.8)
    c = TestClient(app)
    assert post(c, png_bytes()).status_code == 503
    assert c.get("/health").json()["model_loaded"] is False
    side.write_text(hashlib.sha256(model.read_bytes()).hexdigest() + "  detector.joblib\n")
    assert post(c, png_bytes()).status_code == 200
    assert c.get("/health").json()["model_loaded"] is True


def test_busy_semaphore_503(client):  # A1
    sem = threading.BoundedSemaphore(1)
    sem.acquire()
    client.app.state.infer_sem = sem
    client.app.state.busy_timeout = 0.01
    r = post(client, png_bytes())
    assert r.status_code == 503 and "occup" in r.json()["detail"]
    sem.release()
    assert post(client, png_bytes()).status_code == 200


def test_semaphore_released_after_error(client):  # A1
    client.app.state.extractor = FakeExtractor(0.8, image_size=1)
    for _ in range(4):  # more than the 2 permits
        assert post(client, png_bytes()).status_code == 500


def test_report_without_results_defined(tmp_path, client):  # A3
    assert client.get("/report").status_code == 404
    v = client.post("/report/validate", json={"reviewer": "A", "decision": "approved"})
    assert v.status_code == 409
    assert not (tmp_path / "report").exists()


def test_validate_length_limits_422(tmp_path, client):  # A3
    make_results(tmp_path)
    long_name = {"reviewer": "A" * 101, "decision": "approved"}
    assert client.post("/report/validate", json=long_name).status_code == 422
    body = {"reviewer": "A", "decision": "approved", "comment": "c" * 2001}
    assert client.post("/report/validate", json=body).status_code == 422
    body["comment"] = "c" * 2000
    assert client.post("/report/validate", json=body).status_code == 200


def test_approve_with_verify_issues_409(tmp_path, client, monkeypatch):  # R2 R3
    make_results(tmp_path)
    monkeypatch.setattr("app.main.verify_report", lambda md, res: ["écart pour metrics.x"])
    r = client.post("/report/validate", json={"reviewer": "A", "decision": "approved"})
    assert r.status_code == 409 and r.json()["detail"]["issues"] == ["écart pour metrics.x"]
    assert not (tmp_path / "report" / "validation.json").exists()
    assert client.post("/report/validate", json={"reviewer": "A", "decision": "rejected"}).status_code == 200


def test_validation_logged(tmp_path, client, caplog):  # R3
    make_results(tmp_path)
    with caplog.at_level(logging.INFO, logger="app"):
        client.post("/report/validate", json={"reviewer": "Alice", "decision": "rejected"})
    for part in ("reviewer='Alice'", "decision=rejected", "client="):
        assert part in caplog.text


def test_footer_mentions_localhost(client):  # A4
    assert "127.0.0.1" in client.get("/").text


def test_chat_context_and_reply(tmp_path, client, monkeypatch):
    make_results(tmp_path)
    ctx_resp = client.get("/chat/context")
    assert ctx_resp.status_code == 200
    ctx = ctx_resp.json()["context"]
    assert "MVTec AD" in ctx and "RÉSULTATS MESURÉS" in ctx

    captured = {}

    def fake_call_llm(*, api_key, endpoint, model, messages, timeout=30.0):
        captured["api_key"] = api_key
        captured["endpoint"] = endpoint
        captured["model"] = model
        captured["messages"] = messages
        return "Réponse de test."

    monkeypatch.setattr("app.main.call_llm", fake_call_llm)
    r = client.post(
        "/chat",
        json={
            "provider": "openai",
            "api_key": "sk-test-123",
            "messages": [{"role": "user", "content": "Résume la méthodologie"}],
        },
    )
    assert r.status_code == 200
    assert r.json() == {"reply": "Réponse de test.", "provider": "openai", "model": "gpt-4o-mini"}
    assert captured["messages"][0]["role"] == "system"
    assert "MVTec AD" in captured["messages"][0]["content"]
    assert captured["messages"][1]["content"] == "Résume la méthodologie"


def test_chat_validation_and_upstream_error(client, monkeypatch):
    from app.chat import ChatUpstreamError

    msg = [{"role": "user", "content": "hi"}]
    assert client.post("/chat", json={"api_key": "  ", "messages": msg}).status_code == 422
    bad_custom = {"provider": "custom", "api_key": "k", "messages": msg}
    assert client.post("/chat", json=bad_custom).status_code == 422

    def fail_llm(**kwargs):
        raise ChatUpstreamError(401, "Erreur fournisseur (401) : unauthorized")

    monkeypatch.setattr("app.main.call_llm", fail_llm)
    r = client.post("/chat", json={"provider": "openai", "api_key": "bad", "messages": msg})
    assert r.status_code == 401
    assert "401" in r.json()["detail"]


def test_sample_image_and_last_prediction_in_chat(tmp_path, client, monkeypatch):
    assert client.get("/sample-image").status_code == 404
    sample_dir = tmp_path / "data" / "bottle" / "test" / "broken_large"
    sample_dir.mkdir(parents=True)
    (sample_dir / "000.png").write_bytes(png_bytes())
    sr = client.get("/sample-image")
    assert sr.status_code == 200 and sr.headers["x-sample-filename"] == "broken_large_000.png"

    captured = {}

    def fake_call_llm(*, api_key, endpoint, model, messages, timeout=30.0):
        captured["model"] = model
        captured["system"] = messages[0]["content"]
        return "Analyse OK."

    monkeypatch.setattr("app.main.call_llm", fake_call_llm)
    r = client.post(
        "/chat",
        json={
            "provider": "gemini",
            "api_key": "gk-test",
            "messages": [{"role": "user", "content": "Interprète ce résultat"}],
            "last_prediction": {
                "filename": "broken_large_000.png",
                "score": 3.276,
                "is_defect": True,
                "threshold": 1.872,
                "scenario": "patchcore",
                "latency_ms": 120.5,
            },
        },
    )
    assert r.status_code == 200
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert "DERNIÈRE IMAGE ANALYSÉE" in captured["system"]
    assert "broken_large_000.png" in captured["system"]
    assert "3.276" in captured["system"]
