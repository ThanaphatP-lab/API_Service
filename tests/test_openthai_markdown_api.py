import json
import base64
import io
import threading
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from inference.openthai_markdown.settings import Settings
from services.ocr_openthai_markdown.main import ENDPOINT, create_app
from services.gateway import main as gateway

class Reader:
    def parse(self, image, *, mode):
        assert mode == "single"
        return {"markdown": "hello", "blocks": []}

def png():
    out = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(out, format="PNG")
    return out.getvalue()

@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("INTERNAL_API_TOKEN", "test-openthai-internal")
    monkeypatch.setenv("INTERNAL_API_TOKEN_PREVIOUS", "")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "10000")

@pytest.mark.parametrize("multipart", [True, False])
def test_success(multipart):
    with TestClient(create_app(Settings(), loader=Reader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        kwargs = ({"files": {"image": ("a.png", png(), "image/png")}} if multipart
                  else {"json": {"image": base64.b64encode(png()).decode()}})
        response = client.post(ENDPOINT, headers={"X-Request-ID": "req_openthai"}, **kwargs)
        assert response.status_code == 200
        body = response.json()
        assert body["data"]["markdown"] == "hello"
        assert body["data"]["image"] == {"width": 4, "height": 4}
        assert body["meta"]["request_id"] == "req_openthai"
        assert body["meta"]["inference_ms"] is None
        from inference.openthai_markdown.settings import MODEL_REPOSITORY, MODEL_REVISION
        assert json.loads(response.headers["X-Model-Info"])["model"] == MODEL_REPOSITORY
        assert json.loads(response.headers["X-Model-Info"])["model_version"] == MODEL_REVISION
        assert client.get("/paddle/api/v1/readiness").status_code == 200

def test_load_failure():
    def fail():
        raise ValueError("checksum mismatch")
    with TestClient(create_app(Settings(), loader=fail), headers={"X-API-Key": "test-openthai-internal"}) as client:
        assert client.get("/paddle/api/v1/health").status_code == 200
        assert client.get("/paddle/api/v1/readiness").status_code == 503
        assert client.post(ENDPOINT).json()["error"]["code"] == "MODEL_NOT_READY"

@pytest.mark.parametrize("batch", [False, True])
def test_timeout_does_not_release_native_job(batch):
    release = threading.Event()
    started = threading.Event()
    calls = []
    class SlowReader(Reader):
        def parse(self, image, *, mode):
            calls.append(1)
            started.set()
            release.wait(5)
            return super().parse(image, mode=mode)
    app = create_app(Settings(request_timeout_seconds=0.1), loader=SlowReader)
    with TestClient(app, headers={"X-API-Key": "test-openthai-internal"}) as client:
        try:
            files = ([("images", ("a.png", png(), "image/png")),
                      ("images", ("b.png", png(), "image/png"))] if batch
                     else {"image": ("a.png", png(), "image/png")})
            first = client.post(ENDPOINT, files=files)
            assert started.is_set()
            assert first.status_code == 504
            assert not app.state.inference.pending.done()
            second = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")})
            assert second.status_code == 503
            assert second.json()["error"]["code"] == "SERVICE_BUSY"
        finally:
            release.set()
        if batch:
            from shared.contracts import ModelAPIError
            with pytest.raises(ModelAPIError):
                app.state.inference.pending.result(timeout=5)
        else:
            app.state.inference.pending.result(timeout=5)
        assert len(calls) == 1

def test_gateway_forwards_and_wraps_once(monkeypatch):
    def post(base_url, endpoint, paths, **kwargs):
        assert base_url == gateway.OCR_OPENTHAI_MARKDOWN_URL
        assert endpoint == ENDPOINT
        assert paths[0].exists()
        assert kwargs["request_id"] == "req_forward"
        return {"markdown": "hello", "blocks": []}
    monkeypatch.setattr(gateway, "post_images", post)
    with TestClient(gateway.app) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")},
                               headers={"X-Request-ID": "req_forward"})
    assert response.status_code == 200
    assert response.json()["data"] == {"markdown": "hello", "blocks": []}
    assert set(response.json()["meta"]) == {"request_id", "duration_ms", "inference_ms"}

def test_limits_and_bad_model_output():
    with TestClient(create_app(Settings(max_pixels=1), loader=Reader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")})
        assert response.status_code == 413
    class BadReader:
        def parse(self, image, *, mode):
            return {"markdown": "bad", "blocks": [{"confidence": float("nan")}]}
    with TestClient(create_app(Settings(), loader=BadReader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")})
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "MODEL_INFERENCE_FAILED"

def test_internal_auth(monkeypatch):
    monkeypatch.setenv("INTERNAL_API_TOKEN", "test-internal-token")
    with TestClient(create_app(Settings(), loader=Reader)) as client:
        assert client.post(ENDPOINT).status_code == 401
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")},
                               headers={"Authorization": "Bearer test-internal-token"})
        assert response.status_code == 200


def test_output_size_limit():
    class LargeReader:
        def parse(self, image, *, mode):
            return {"markdown": "x" * 2000, "blocks": []}
    with TestClient(create_app(Settings(max_response_bytes=1024), loader=LargeReader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "OUTPUT_TOO_LARGE"



@pytest.mark.parametrize("multipart", [True, False])
def test_batch_markdown(multipart):
    with TestClient(create_app(Settings(), loader=Reader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        kwargs = {"files": [("images", ("a.png", png(), "image/png"))] * 2} if multipart else {"json": {"images": [base64.b64encode(png()).decode()] * 2}}
        response = client.post(ENDPOINT, **kwargs)
        assert response.status_code == 200
        assert response.json()["data"]["count"] == 2
        assert [x["markdown"] for x in response.json()["data"]["results"]] == ["hello", "hello"]


def test_parser_closed():
    closed = []
    class Parser(Reader):
        def close(self):
            closed.append(True)
    with TestClient(create_app(Settings(), loader=Parser)):
        pass
    assert closed == [True]

@pytest.mark.parametrize("model_id, succeeds", [("nemotron-parse", True), ("wrong-model", False)])
def test_backend_model_readiness(monkeypatch, model_id, succeeds):
    import httpx
    from inference.openthai_markdown.engine import Inference
    real_client = httpx.Client
    def respond(request):
        assert str(request.url) == "http://localhost:8093/v1/models"
        assert request.headers["Authorization"] == "Bearer backend-secret"
        return httpx.Response(200, json={"data": [{"id": model_id}]})
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs))
    inference = Inference(Settings(api_key="backend-secret"))
    try:
        if succeeds:
            inference.check_backend()
        else:
            with pytest.raises(ValueError, match="not served"):
                inference.check_backend()
    finally:
        inference.executor.shutdown()
