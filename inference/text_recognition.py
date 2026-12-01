from __future__ import annotations

import logging
import os
from typing import Any

from paddleocr import TextRecognition

from core.cache import singleflight_lru_cache
from shared.inference_adapters import recognition_result
from shared.serialization import prediction_list
from shared.inference_timing import predict_results
from shared.model_variants import ModelVariantSpec, resolve_model_variant
from shared.settings import device


logger = logging.getLogger("uvicorn.error")


def selection_from_settings(
    version: str | None = None,
    model: str = "baseline",
) -> ModelVariantSpec:
    return resolve_model_variant("recognition", version, model)


@singleflight_lru_cache(maxsize=8)
def get_model(selection: ModelVariantSpec) -> TextRecognition:
    selected_device = device()
    options: dict[str, Any] = {
        "model_name": selection.model_name,
        "device": selected_device,
        "enable_mkldnn": False,
    }
    if selection.model_dir is not None:
        options["model_dir"] = str(selection.model_dir)
    if selection.input_shape is not None:
        options["input_shape"] = selection.input_shape
    logger.debug("Recognition input_shape version=%s variant=%s input_shape=%s",
                 selection.version, selection.variant, selection.input_shape or "<model-default>")
    logger.info(
        "Loading recognition model version=%s variant=%s model_name=%s model_dir=%s device=%s",
        selection.version,
        selection.variant,
        selection.model_name,
        str(selection.model_dir) if selection.model_dir is not None else "<official-model-cache>",
        selected_device,
    )
    recognizer = TextRecognition(**options)
    logger.info(
        "Recognition model loaded version=%s variant=%s model_name=%s local_weights=%s",
        selection.version,
        selection.variant,
        selection.model_name,
        selection.model_dir is not None,
    )
    return recognizer


def infer(image_path: str, selection: ModelVariantSpec) -> list[Any]:
    return infer_batch([image_path], selection)


def infer_batch(image_paths: list[str], selection: ModelVariantSpec) -> list[Any]:
    if not image_paths:
        return []
    try:
        configured_batch_size = int(os.getenv("REC_BATCH_SIZE", "1"))
    except ValueError:
        configured_batch_size = 8
    batch_size = max(1, min(len(image_paths), configured_batch_size))
    model = get_model(selection)
    output = predict_results(model, input=image_paths, batch_size=batch_size)
    predictions = prediction_list(output, exclude_keys=frozenset({"input_img", "output_img"}))
    if len(predictions) != len(image_paths):
        raise RuntimeError("TextRecognition result count does not match input count")
    return predictions


# Compatibility API retained while callers migrate from ``models.rec_model``.
def get_recognizer(version: str | None = None, model: str = "baseline") -> TextRecognition:
    return get_model(selection_from_settings(version, model))


get_recognizer.cache_clear = get_model.cache_clear  # type: ignore[attr-defined]
get_recognizer.cache_info = get_model.cache_info  # type: ignore[attr-defined]


def infer_recognition(
    image_path: str,
    version: str | None = None,
    model: str = "baseline",
) -> list[Any]:
    return infer(image_path, selection_from_settings(version, model))


def infer_recognition_batch(
    image_paths: list[str],
    version: str | None = None,
    model: str = "baseline",
) -> list[Any]:
    return infer_batch(image_paths, selection_from_settings(version, model))


def predict_recognition(
    image_path: str,
    version: str | None = None,
    model: str = "baseline",
) -> list[dict[str, Any]]:
    payload = infer_recognition(image_path, version, model)
    raw = payload
    return [recognition_result(raw[0] if raw else {})]


def predict_recognition_batch(
    image_paths: list[str],
    version: str | None = None,
    model: str = "baseline",
) -> list[dict[str, Any]]:
    return [recognition_result(item) for item in infer_recognition_batch(image_paths, version, model)]

