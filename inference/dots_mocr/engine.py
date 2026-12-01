"""Text OCR through an operator-managed dots.mocr vLLM backend."""
import base64
import io
import json

import httpx

from inference.openthai.engine import Inference as BaseInference, decode_image
from shared.contracts import ModelAPIError


class Backend:
    def __init__(self, settings):
        self.settings = settings
        self.client = httpx.Client(
            base_url=settings.base_url.rstrip('/') + '/',
            headers={'Authorization': 'Bearer ' + settings.api_key},
            timeout=settings.request_timeout_seconds,
        )

    def close(self):
        self.client.close()

    def parse(self, image):
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        uri = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
        payload = {
            'model': self.settings.served_model,
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': uri}},
                {'type': 'text', 'text': '<|img|><|imgpad|><|endofimg|>Extract the text content from this image.'},
            ]}],
            'max_completion_tokens': self.settings.max_tokens,
            'temperature': 0.1, 'top_p': 0.9,
        }
        try:
            with self.client.stream('POST', 'chat/completions', json=payload) as response:
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > self.settings.max_response_bytes:
                        raise ModelAPIError(503, 'OUTPUT_TOO_LARGE', 'Backend output exceeds the response limit.')
            choice = json.loads(body)['choices'][0]
            if choice.get('finish_reason') != 'stop':
                raise ValueError('Backend did not finish OCR successfully')
            text = choice['message']['content']
            if not isinstance(text, str):
                raise ValueError('Backend text must be a string')
            return text
        except httpx.TimeoutException as exc:
            raise ModelAPIError(504, 'REQUEST_TIMEOUT', 'Dots MOCR backend timed out.') from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelAPIError(502, 'UPSTREAM_ERROR', 'Dots MOCR backend returned an invalid response.') from exc


class Inference(BaseInference):
    def check_backend(self):
        with httpx.Client(timeout=min(10, self.settings.request_timeout_seconds)) as client:
            response = client.get(
                self.settings.base_url.rstrip('/') + '/models',
                headers={'Authorization': 'Bearer ' + self.settings.api_key},
            )
            response.raise_for_status()
            if self.settings.served_model not in {item['id'] for item in response.json()['data']}:
                raise ValueError('Configured dots.mocr model is not served by the backend')

    def load(self):
        self.check_backend()
        return Backend(self.settings)

    def read(self, content):
        with decode_image(content, self.settings) as image:
            text = self.reader.parse(image)
            if not isinstance(text, str):
                raise ValueError('Invalid OCR text')
            return {'text': text, 'image': {'width': image.width, 'height': image.height}}
