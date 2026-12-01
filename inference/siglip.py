from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from transformers import SiglipModel, SiglipProcessor

from core.cache import singleflight_lru_cache
from core.telemetry import timed_stage
from shared.settings import model_dir
from core.settings import _positive_int_env


@dataclass(frozen=True)
class SiglipSelection:
    model_name: str
    model_dir: str | None
    device: str


@dataclass(frozen=True)
class SiglipRuntime:
    processor: Any
    model: Any
    device: str


def _torch_device() -> str:
    configured = os.getenv("MODEL_DEVICE", "gpu:0")
    if configured.startswith(("gpu", "cuda")):
        if not torch.cuda.is_available():
            raise RuntimeError("MODEL_DEVICE requests GPU but CUDA is not available")
        index = configured.split(":", 1)[1] if ":" in configured else "0"
        return f"cuda:{index}"
    return "cpu"


def selection_from_settings() -> SiglipSelection:
    return SiglipSelection(
        model_name=os.getenv(
            "SIGLIP_MODEL_NAME",
            "google/siglip-so400m-patch14-384",
        ),
        model_dir=model_dir("SIGLIP_MODEL_DIR"),
        device=_torch_device(),
    )


@singleflight_lru_cache(maxsize=1)
def _load_model(selection: SiglipSelection) -> SiglipRuntime:
    source = selection.model_dir or selection.model_name
    processor = SiglipProcessor.from_pretrained(source)
    model = SiglipModel.from_pretrained(source).eval().to(selection.device)
    return SiglipRuntime(processor=processor, model=model, device=selection.device)


def get_model(selection: SiglipSelection | None = None) -> SiglipRuntime:
    return _load_model(selection or selection_from_settings())


def infer(image_path: str, candidates: list[str],
          selection: SiglipSelection | None = None) -> list[dict[str, Any]]:
    return infer_batch([image_path], candidates, selection)


@timed_stage("inference_ms")
def _predict_images(runtime: SiglipRuntime, images: list[Any], candidates: list[str]) -> list[Any]:
    inputs = runtime.processor(text=candidates, images=images,
                               padding="max_length", return_tensors="pt")
    inputs = {key: value.to(runtime.device) for key, value in inputs.items()}
    with torch.inference_mode():
        # Copy to CPU before stopping the timer so pending GPU work is included.
        return runtime.model(**inputs).logits_per_image.detach().cpu().tolist()


def infer_batch(image_paths: list[str], candidates: list[str],
                selection: SiglipSelection | None = None) -> list[dict[str, Any]]:
    results = []
    if not image_paths:
        return results
    runtime = get_model(selection or selection_from_settings())
    size = _positive_int_env("SIGLIP_BATCH_SIZE", 4)
    for start in range(0, len(image_paths), size):
        images = []
        try:
            for path in image_paths[start:start + size]:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            raw = _predict_images(runtime, images, candidates)
            if len(raw) != len(images):
                raise RuntimeError("SigLIP result count does not match input count")
            results.extend({"logits_per_image": row} for row in raw)
        finally:
            for image in images:
                image.close()
    return results

