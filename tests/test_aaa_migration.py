import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from core import telemetry
from shared.inference_timing import predict_results
from shared.contracts import response_meta, ModelAPIError
from shared import upstream
from clients.model_service_client import HTTPModelClient


def test_predict_timer_consumes_generator_and_sums_calls(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(telemetry.time, "perf_counter", lambda: clock[0])
    class Model:
        def predict(self, **kwargs):
            clock[0] += 0.025
            yield {"text": "one"}
            clock[0] += 0.075
            yield {"text": "two"}
    timings = {}
    token = telemetry.request_timings.set(timings)
    try:
        assert len(predict_results(Model(), input="x")) == 2
        assert timings["inference_ms"] == pytest.approx(100)
        predict_results(Model(), input="y")
        assert timings["inference_ms"] == pytest.approx(200)
        request = SimpleNamespace(state=SimpleNamespace(started_at=-0.05, request_id="test"))
        meta = response_meta(request, service="test", model="det")
        assert meta == {"request_id": "test", "duration_ms": 250.0, "inference_ms": 200.0}
        assert request.state.model_info == {"model": "det"}
    finally:
        telemetry.request_timings.reset(token)


def test_unmeasured_inference_is_null():
    token = telemetry.request_timings.set({})
    try:
        request = SimpleNamespace(state=SimpleNamespace(request_id="test"))
        assert response_meta(request, service="test")["inference_ms"] is None
    finally:
        telemetry.request_timings.reset(token)


@pytest.mark.parametrize("batch", [False, True])
def test_gateway_preserves_leaf_timing_and_identity(monkeypatch, batch):
    from services.gateway import main as gateway
    monkeypatch.delenv("MODEL_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "0")
    image = io.BytesIO()
    Image.new("RGB", (3, 3)).save(image, format="PNG")
    encoded = base64.b64encode(image.getvalue()).decode()
    def post(*args, **kwargs):
        assert kwargs["return_envelope"] is True
        return {"data": [{"rec_text": "hello"}],
                "meta": {"duration_ms": 900000, "inference_ms": 7.25},
                "_model_info": {"model": "real-rec", "model_version": "v6"}}
    monkeypatch.setattr(gateway, "post_images", post)
    route = "text-recognition-batches" if batch else "text-recognitions"
    data = {"images": [encoded]} if batch else {"image": encoded}
    response = TestClient(gateway.app).post("/paddle/api/v1/" + route, json=data)
    assert response.status_code == 200
    body = response.json()
    assert body["data"] == [{"rec_text": "hello"}]
    assert body["meta"]["inference_ms"] == 7.25
    assert body["meta"]["duration_ms"] != 900000
    assert json.loads(response.headers["X-Model-Info"]) == {"model": "real-rec", "model_version": "v6"}


@pytest.mark.parametrize("header", [None, '{"model":"det"}', '[]', 'broken'])
def test_upstream_envelope_and_header_validation(monkeypatch, tmp_path, header):
    image = tmp_path / "image.png"
    image.write_bytes(b"test")
    response = SimpleNamespace(ok=True, status_code=200,
        headers={} if header is None else {"X-Model-Info": header},
        json=lambda: {"data": [], "meta": {"inference_ms": 3}})
    monkeypatch.setattr(upstream.requests, "post", lambda *a, **kw: response)
    if header in {"[]", "broken"}:
        with pytest.raises(ModelAPIError, match="Invalid model identity"):
            upstream.post_images("http://leaf", "/predict", [image], request_id="x", return_envelope=True)
    else:
        body = upstream.post_images("http://leaf", "/predict", [image], request_id="x", return_envelope=True)
        assert body["meta"]["inference_ms"] == 3
        assert body.get("_model_info") == ({"model": "det"} if header else None)
        assert upstream.post_images("http://leaf", "/predict", [image], request_id="x") == []


@pytest.mark.parametrize("endpoint", ["text-detections", "text-recognition-batches", "layout-predictions"])
def test_pipeline_client_adapts_raw_lists_and_accepts_old_leaf(monkeypatch, endpoint):
    payload = [{"text": "one"}, {"text": "two"}]
    monkeypatch.setattr(upstream, "post_images", lambda *a, **kw: {"data": payload})
    client = HTTPModelClient()
    result = client.infer("http://leaf", "/paddle/api/v1/" + endpoint, [], request_id="x")
    assert result["raw_output"] == payload
    assert result["count"] == 2
    legacy = {"raw_output": payload}
    monkeypatch.setattr(upstream, "post_images", lambda *a, **kw: {"data": legacy})
    assert client.infer("http://leaf", "/paddle/api/v1/" + endpoint, [], request_id="x") is legacy


def test_verification_pipeline_works_with_raw_siglip(monkeypatch):
    from pipelines.verification.orchestrator import verify_image
    from pipelines.verification.scoring import normalize_categories
    monkeypatch.setattr(upstream, "post_images", lambda *a, **kw: {"data": [{"logits_per_image": [3, -2]}]})
    categories = normalize_categories([{"value": "qr", "prompt": "QR"}, {"value": "bar", "prompt": "BAR"}])
    result = verify_image(Path("unused.png"), targets=["qr"], categories=categories,
                          classifier_url="http://siglip", request_id="x", client=HTTPModelClient())
    assert result["passed"] is True
    assert result["labels"][0]["raw_logit"] == 3


def test_layout_pipeline_works_with_raw_leaf_results(monkeypatch):
    import numpy as np
    from pipelines.layout import orchestrator
    monkeypatch.setattr(orchestrator.cv2, "imread", lambda _: np.zeros((100, 100, 3)))
    def post(url, endpoint, paths, **kwargs):
        if endpoint.endswith("layout-predictions"):
            return {"data": [{"boxes": [{"coordinate": [10, 10, 50, 50], "label": "table", "score": 0.9}]}]}
        return {"data": [{"dt_polys": [], "dt_scores": []}]}
    monkeypatch.setattr(upstream, "post_images", post)
    result = orchestrator.analyze_document_layout(Path("unused.png"), layout_url="layout", detector_url="det",
        request_id="x", client=HTTPModelClient(), expand_text_rois=False, auto_roi_mode="layout", padding=(0, 0, 0, 0))
    assert result["regions"][0]["label"] == "table"


def test_model_registry_additions_keep_target_root():
    registry = json.loads((Path(__file__).parents[1] / "model_variants.json").read_text())
    assert registry["detection"]["v6"]["thai_ft_v3"]["model_dir"] == "/workspace/API_service/weights/det-v6/test"
    assert registry["recognition"]["v5"]["thai_ft_v6"]["model_dir"] == "/workspace/API_service/weights/rec-th/Last"


def test_pipeline_client_preserves_model_selection_header(monkeypatch):
    selection = {"version": "v6", "variant": "thai_ft_v1", "model_name": "recognizer"}
    monkeypatch.setattr(upstream, "post_images", lambda *a, **kw: {
        "data": [{"rec_text": "hello"}], "_model_info": {"model_selection": selection}})
    result = HTTPModelClient().infer("http://rec", "/paddle/api/v1/text-recognition-batches", [], request_id="x", multiple=True)
    assert result["model_selection"] == selection
    assert result["raw_output"] == [{"rec_text": "hello"}]


def test_browser_can_read_model_info_header(monkeypatch):
    from core.app_factory import create_app
    from fastapi import Request
    from shared.contracts import success_response
    monkeypatch.setenv("CORS_ORIGINS", "http://frontend")
    monkeypatch.setenv("INTERNAL_API_TOKEN", "test-token")
    app = create_app("test", "model")
    @app.get("/result")
    def result(request: Request):
        return success_response(request, [], service="test", model="actual")
    response = TestClient(app).get("/result", headers={"Origin": "http://frontend", "X-API-Key": "test-token"})
    assert response.status_code == 200
    assert "X-Model-Info" in response.headers["Access-Control-Expose-Headers"]
