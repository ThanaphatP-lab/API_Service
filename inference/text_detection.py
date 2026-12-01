from __future__ import annotations

import os
from typing import Any

from paddleocr import TextDetection

from core.cache import singleflight_lru_cache
from shared.inference_adapters import _text_detection_result
from shared.serialization import prediction_list
from shared.inference_timing import predict_results
from shared.model_variants import ModelVariantSpec, resolve_model_variant
from shared.settings import device


def selection_from_settings(
    version: str | None = None,
    model: str = "baseline",
) -> ModelVariantSpec:
    return resolve_model_variant("detection", version, model)


@singleflight_lru_cache(maxsize=8)
def get_model(selection: ModelVariantSpec) -> TextDetection:
    options: dict[str, Any] = {
        "model_name": selection.model_name,
        "device": device(),
        "enable_mkldnn": False,
        "thresh": float(os.getenv("DET_THRESH", "0.3")),
        "box_thresh": float(os.getenv("DET_BOX_THRESH", "0.6")),
        "unclip_ratio": float(os.getenv("DET_UNCLIP_RATIO", "1.9")),
    }
    if selection.model_dir is not None:
        options["model_dir"] = str(selection.model_dir)
    return TextDetection(**options)


def infer(image_path: str, selection: ModelVariantSpec) -> list[Any]:
    return infer_batch([image_path], selection)


def infer_batch(image_paths: list[str], selection: ModelVariantSpec) -> list[Any]:
    if not image_paths:
        return []
    try:
        configured_batch_size = int(os.getenv("DET_BATCH_SIZE", "1"))
    except ValueError:
        configured_batch_size = 8
    batch_size = max(1, min(len(image_paths), configured_batch_size))
    model = get_model(selection)
    output = predict_results(model, input=image_paths, batch_size=batch_size)
    predictions = prediction_list(output, exclude_keys=frozenset({"input_img", "output_img"}))
    if len(predictions) != len(image_paths):
        raise RuntimeError("TextDetection result count does not match input count")
    return predictions


# Compatibility API retained while callers migrate from ``models.det_model``.
def get_detector(version: str | None = None, model: str = "baseline") -> TextDetection:
    return get_model(selection_from_settings(version, model))


get_detector.cache_clear = get_model.cache_clear  # type: ignore[attr-defined]
get_detector.cache_info = get_model.cache_info  # type: ignore[attr-defined]


def infer_detection(
    image_path: str,
    version: str | None = None,
    model: str = "baseline",
) -> list[Any]:
    return infer(image_path, selection_from_settings(version, model))


def infer_detection_batch(
    image_paths: list[str],
    version: str | None = None,
    model: str = "baseline",
) -> list[Any]:
    return infer_batch(image_paths, selection_from_settings(version, model))


def predict_detection(
    image_path: str,
    version: str | None = None,
    model: str = "baseline",
) -> list[dict[str, Any]]:
    payload = infer_detection(image_path, version, model)
    return [_text_detection_result(payload)]


def predict_detection_batch(
    image_paths: list[str],
    version: str | None = None,
    model: str = "baseline",
) -> list[dict[str, Any]]:
    return [_text_detection_result([item]) for item in infer_detection_batch(image_paths, version, model)]

