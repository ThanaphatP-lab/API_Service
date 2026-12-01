import json
import base64
import io
import threading
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from inference.openthai.settings import Settings
from services.ocr_openthai.main import ENDPOINT, create_app
from services.gateway import main as gateway

class Reader:
    def read(self, image):
        return {"text": "hello", "lines": [
            {"text": "hello", "confidence": 0.9, "row": 0,
             "box": [[0, 0], [3, 0], [3, 3], [0, 3]]}]}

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
        assert body["data"]["text"] == "hello"
        assert body["data"]["image"] == {"width": 4, "height": 4}
        assert body["meta"]["request_id"] == "req_openthai"
        assert body["meta"]["inference_ms"] is None
        from inference.openthai.settings import MODEL_REPOSITORY, MODEL_REVISION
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
        def read(self, image):
            calls.append(1)
            started.set()
            release.wait(5)
            return super().read(image)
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
        assert base_url == gateway.OCR_OPENTHAI_URL
        assert endpoint == ENDPOINT
        assert paths[0].exists()
        assert kwargs["request_id"] == "req_forward"
        return {"text": "hello", "lines": []}
    monkeypatch.setattr(gateway, "post_images", post)
    with TestClient(gateway.app) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")},
                               headers={"X-Request-ID": "req_forward"})
    assert response.status_code == 200
    assert response.json()["data"] == {"text": "hello", "lines": []}
    assert set(response.json()["meta"]) == {"request_id", "duration_ms", "inference_ms"}

def test_limits_and_bad_model_output():
    with TestClient(create_app(Settings(max_pixels=1), loader=Reader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")})
        assert response.status_code == 413
    class BadReader:
        def read(self, image):
            return {"text": "bad", "lines": [{"confidence": float("nan")}]}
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
        def read(self, image):
            return {"text": "x" * 2000, "lines": []}
    with TestClient(create_app(Settings(max_response_bytes=1024), loader=LargeReader), headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files={"image": ("a.png", png(), "image/png")})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "OUTPUT_TOO_LARGE"


def test_checksum_rejected_before_import(tmp_path):
    from inference.openthai.engine import Inference
    import json
    from pathlib import Path
    manifest = json.loads((Path(__file__).resolve().parents[1] /
                           "inference/openthai/model-manifest.json").read_text())
    first_file = tmp_path / next(iter(manifest["sha256"]))
    first_file.parent.mkdir(parents=True, exist_ok=True)
    first_file.write_bytes(b"invalid")
    inference = Inference(Settings(model_dir=tmp_path))
    try:
        with pytest.raises(ValueError, match="checksum mismatch"):
            inference.load()
        assert inference.reader is None
    finally:
        inference.executor.shutdown()


def sized_png(width):
    out = io.BytesIO()
    Image.new("RGB", (width, 4), "white").save(out, format="PNG")
    return out.getvalue()


@pytest.mark.parametrize("mode,count", [("multipart", 2), ("json", 2), ("multipart", 1),
                                       ("json", 1), ("repeated_image", 2), ("image_array", 2)])
def test_batch_order_and_gateway_roundtrip(monkeypatch, mode, count):
    from core import request_parsing
    paths = []
    original = request_parsing._write_verified_image
    def capture(data):
        path = original(data)
        paths.append(path)
        return path
    monkeypatch.setattr(request_parsing, "_write_verified_image", capture)
    class SizeReader:
        def read(self, image):
            return {"text": str(image.width), "lines": []}
    with TestClient(create_app(Settings(), loader=SizeReader),
                    headers={"X-API-Key": "test-openthai-internal"}) as leaf:
        def forward(base_url, endpoint, image_paths, **kwargs):
            assert kwargs["multiple"] is True
            assert len(image_paths) == count
            response = leaf.post(endpoint, files=[
                ("images", (path.name, path.read_bytes(), "image/png")) for path in image_paths
            ])
            assert response.status_code == 200, response.text
            return response.json()["data"]
        monkeypatch.setattr(gateway, "post_images", forward)
        widths = list(range(5, 5 + count))
        if mode in ("json", "image_array"):
            kwargs = {"json": {"images" if mode == "json" else "image": [
                base64.b64encode(sized_png(width)).decode() for width in widths]}}
        else:
            key = "image" if mode == "repeated_image" else "images"
            kwargs = {"files": [(key, (str(w)+".png", sized_png(w), "image/png")) for w in widths]}
        response = TestClient(gateway.app).post(ENDPOINT, **kwargs)
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["count"] == count
        assert [result["text"] for result in data["results"]] == [str(w) for w in widths]
        assert all(not path.exists() for path in paths)


def test_batch_limits_and_empty_input(monkeypatch):
    monkeypatch.setenv("MAX_BATCH_IMAGES", "1")
    class NoCalls:
        def read(self, image):
            pytest.fail("Over-limit batches must not reach the model")
    with TestClient(create_app(Settings(), loader=NoCalls),
                    headers={"X-API-Key": "test-openthai-internal"}) as leaf:
        body = {"images": [base64.b64encode(png()).decode()] * 2}
        for client in (leaf, TestClient(gateway.app)):
            response = client.post(ENDPOINT, json=body)
            assert response.status_code == 413
            assert response.json()["error"]["code"] == "BATCH_TOO_LARGE"
            assert client.post(ENDPOINT, json={"images": []}).status_code == 422
            assert client.post(ENDPOINT, json={"images": [], "image": "bad"}).status_code == 422


def test_invalid_second_image_cleans_first(monkeypatch):
    from core import request_parsing
    paths = []
    original = request_parsing._write_verified_image
    def capture(data):
        path = original(data)
        paths.append(path)
        return path
    monkeypatch.setattr(request_parsing, "_write_verified_image", capture)
    with TestClient(create_app(Settings(), loader=Reader),
                    headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files=[
            ("images", ("a.png", png(), "image/png")),
            ("images", ("bad.png", b"not-image", "image/png")),
        ])
        assert response.status_code == 422
        assert paths and all(not path.exists() for path in paths)


def test_batch_output_limit_applies_to_total():
    class LargeReader:
        def read(self, image):
            return {"text": "x" * 600, "lines": []}
    with TestClient(create_app(Settings(max_response_bytes=1024), loader=LargeReader),
                    headers={"X-API-Key": "test-openthai-internal"}) as client:
        response = client.post(ENDPOINT, files=[
            ("images", ("a.png", png(), "image/png")),
            ("images", ("b.png", png(), "image/png")),
        ])
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "OUTPUT_TOO_LARGE"
