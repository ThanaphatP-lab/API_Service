from __future__ import annotations

import os
import time
from typing import Any

from fastapi import Request
from core.telemetry import request_timings


API_VERSION = "v1"


class ModelAPIError(RuntimeError):
    """An expected API failure with a stable, machine-readable error code."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: list[dict[str, Any]] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or []
        self.headers = headers or {}


def request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", "unknown"))


def elapsed_ms(request: Request) -> float:
    started = float(getattr(request.state, "started_at", time.perf_counter()))
    return round((time.perf_counter() - started) * 1000, 2)


def response_meta(
    request: Request,
    *,
    service: str,
    model: str | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    # Runtime identity belongs to transport headers, not public timing metadata.
    version = model_version or os.getenv("MODEL_VERSION", "").strip()
    if hasattr(request, "state"):
        info = dict(getattr(request.state, "model_info", {}))
        if model:
            info.setdefault("model", model)
        if version:
            info.setdefault("model_version", version)
        request.state.model_info = info
    timings = request_timings.get()
    measured = timings.get("inference_ms") if timings is not None else None
    meta: dict[str, Any] = {
        "request_id": request_id(request),
        "duration_ms": elapsed_ms(request),
        "inference_ms": round(measured, 2) if measured is not None else None,
    }
    return meta


def record_model_info(request: Request, **values: Any) -> None:
    info = dict(getattr(request.state, "model_info", {}))
    info.update(values)
    request.state.model_info = info


def success_response(
    request: Request,
    data: Any,
    *,
    service: str,
    model: str | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    return {
        "data": data,
        "meta": response_meta(
            request,
            service=service,
            model=model,
            model_version=model_version,
        ),
    }

