"""Typed, injectable transport boundary for pipeline-to-model calls."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

from shared import upstream

ModelEndpoint = Literal[
    "/paddle/api/v1/layout-predictions",
    "/paddle/api/v1/layout-prediction-batches",
    "/paddle/api/v1/image-classification-batches",
    "/paddle/api/v1/text-detections",
    "/paddle/api/v1/text-detection-batches",
    "/paddle/api/v1/text-recognitions",
    "/paddle/api/v1/text-recognition-batches",
    "/paddle/api/v1/table-structures",
    "/paddle/api/v1/table-structure-batches",
    "/paddle/api/v1/ocr-results",
    "/paddle/api/v1/image-classifications",
]


class ModelClient(Protocol):
    def infer(
        self, base_url: str, endpoint: ModelEndpoint, image_paths: list[Path],
        *, request_id: str, fields: dict[str, Any] | None = None,
        multiple: bool = False,
    ) -> dict[str, Any]: ...


class HTTPModelClient:
    """Reuse existing authentication, timeouts, and upstream error translation.

    The client has no shared requests.Session, so concurrent pipeline calls do
    not share mutable transport state. A fake ModelClient can be injected in tests.
    """

    def infer(
        self, base_url: str, endpoint: ModelEndpoint, image_paths: list[Path],
        *, request_id: str, fields: dict[str, Any] | None = None,
        multiple: bool = False,
    ) -> dict[str, Any]:
        envelope = upstream.post_images(
            base_url, endpoint, image_paths, request_id=request_id,
            fields=fields, multiple=multiple, return_envelope=True,
        )
        payload = envelope["data"]
        info = envelope.get("_model_info", {})
        # Preserve identity used by OCR composition while keeping public leaf
        # responses as raw arrays. Legacy leaf objects remain supported.
        if not isinstance(payload, list):
            return {**payload, "model_selection": info["model_selection"]} if "model_selection" in info else payload
        if endpoint in {"/paddle/api/v1/image-classifications", "/paddle/api/v1/image-classification-batches"}:
            from shared.siglip_categories import siglip_prompts
            from shared.inference_adapters import adapt_siglip
            values = fields or {}
            prompts = info.get("categories") or siglip_prompts(values.get("categories", values.get("labels")))
            results = [adapt_siglip(logits=item.get("logits_per_image", []),
                                   categories=prompts, device=info.get("device", "")) for item in payload]
            if multiple:
                return {"results": results, "count": len(results)}
            return results[0] if results else {"raw_output": [], "categories": prompts}
        if endpoint == "/paddle/api/v1/layout-prediction-batches":
            return {"results": [{"raw_output": [item]} for item in payload], "count": len(payload)}
        result = {"raw_output": payload, "count": len(payload)}
        if "model_selection" in info:
            result["model_selection"] = info["model_selection"]
        return result

    def readiness(self, base_url: str, *, request_id: str, timeout: float = 10.0) -> None:
        upstream.get_readiness(base_url, request_id=request_id, timeout=timeout)
