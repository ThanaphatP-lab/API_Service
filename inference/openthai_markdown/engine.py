"""Upstream DocumentParser against an operator-managed vLLM server."""
import json
import httpx
from inference.openthai.engine import Inference as BaseInference, decode_image

class Inference(BaseInference):
    def check_backend(self):
        with httpx.Client(timeout=min(10, self.settings.request_timeout_seconds)) as client:
            response = client.get(
                self.settings.base_url.rstrip("/") + "/models",
                headers={"Authorization": "Bearer " + self.settings.api_key},
            )
            response.raise_for_status()
            if self.settings.served_model not in {item["id"] for item in response.json()["data"]}:
                raise ValueError("Configured Markdown model is not served by the backend")

    def load(self):
        from nemotron_parse.inference import DocumentParser
        self.check_backend()
        return DocumentParser(
            base_url=self.settings.base_url, model=self.settings.served_model,
            api_key=self.settings.api_key, timeout=self.settings.request_timeout_seconds,
        )

    def read(self, content):
        with decode_image(content, self.settings) as image:
            result = self.reader.parse(image, mode="single")
            if not isinstance(result, dict) or not isinstance(result.get("markdown"), str) or not isinstance(result.get("blocks"), list):
                raise ValueError("Invalid Markdown parser response")
            output = {"markdown": result["markdown"], "blocks": result["blocks"],
                      "image": {"width": image.width, "height": image.height}}
            json.dumps(output, allow_nan=False)
            return output
