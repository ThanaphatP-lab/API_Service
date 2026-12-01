import base64
import io

import httpx
import pytest
from PIL import Image

from inference.dots_mocr.engine import Backend
from inference.dots_mocr.settings import Settings
from shared.contracts import ModelAPIError


def backend(monkeypatch, respond, **settings):
    real_client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: real_client(
        transport=httpx.MockTransport(respond), **kwargs))
    return Backend(Settings(api_key='secret', **settings))


def test_completion_request(monkeypatch):
    import json
    def respond(request):
        assert str(request.url) == 'http://localhost:8095/v1/chat/completions'
        assert request.headers['Authorization'] == 'Bearer secret'
        payload = json.loads(request.content)
        assert payload['model'] == 'dots-mocr'
        assert payload['max_completion_tokens'] == 1234
        content = payload['messages'][0]['content']
        assert content[1]['text'].startswith('<|img|><|imgpad|><|endofimg|>')
        with Image.open(io.BytesIO(base64.b64decode(content[0]['image_url']['url'].split(',')[1]))) as image:
            assert image.size == (4, 6)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': 'สวัสดี'}}]})
    reader = backend(monkeypatch, respond, max_tokens=1234)
    try:
        assert reader.parse(Image.new('RGB', (4, 6))) == 'สวัสดี'
    finally:
        reader.close()


@pytest.mark.parametrize('body', [
    {}, {'choices': []},
    {'choices': [{'finish_reason': 'length', 'message': {'content': 'partial'}}]},
    {'choices': [{'finish_reason': 'stop', 'message': {'content': None}}]},
])
def test_bad_completions(monkeypatch, body):
    reader = backend(monkeypatch, lambda request: httpx.Response(200, json=body))
    try:
        with pytest.raises(ModelAPIError) as error:
            reader.parse(Image.new('RGB', (4, 4)))
        assert error.value.code == 'UPSTREAM_ERROR'
    finally:
        reader.close()


def test_backend_response_limit(monkeypatch):
    reader = backend(monkeypatch, lambda request: httpx.Response(200, content=b'x' * 2048), max_response_bytes=1024)
    try:
        with pytest.raises(ModelAPIError) as error:
            reader.parse(Image.new('RGB', (4, 4)))
        assert error.value.code == 'OUTPUT_TOO_LARGE'
    finally:
        reader.close()


def test_backend_timeout(monkeypatch):
    def respond(request):
        raise httpx.ReadTimeout('timeout', request=request)
    reader = backend(monkeypatch, respond)
    try:
        with pytest.raises(ModelAPIError) as error:
            reader.parse(Image.new('RGB', (4, 4)))
        assert error.value.code == 'REQUEST_TIMEOUT'
    finally:
        reader.close()
