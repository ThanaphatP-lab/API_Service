"""OpenThai Markdown OCR using shared API infrastructure."""
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from fastapi import Request
from fastapi.responses import Response
from core.app_factory import create_app as create_model_app
from core.request_parsing import FLEXIBLE_IMAGE_REQUEST_OPENAPI, parse_image_request
from inference.openthai_markdown.engine import Inference
from inference.openthai_markdown.settings import MODEL_REPOSITORY, MODEL_REVISION, Settings
from shared.contracts import ModelAPIError, success_response

SERVICE_NAME = "leaf-openthai-markdown"
MODEL_NAME = MODEL_REPOSITORY
ENDPOINT = "/paddle/api/v1/openthai-markdown"


def create_app(settings=None, loader=None):
    settings = settings or Settings()
    inference = Inference(settings, loader)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await asyncio.get_running_loop().run_in_executor(inference.executor, inference.initialize)
        except Exception:
            logging.getLogger(__name__).exception("OpenThai Markdown initialization failed")
        try:
            yield
        finally:
            inference.executor.shutdown(wait=True, cancel_futures=True)
            if inference.reader is not None and hasattr(inference.reader, "close"):
                inference.reader.close()

    app = create_model_app("OpenThai Markdown OCR", MODEL_NAME, service_name=SERVICE_NAME,
                           auth_token_env="INTERNAL_API_TOKEN",
                           max_concurrent_requests=1, lifespan=lifespan)
    app.state.inference = inference

    def ensure_ready():
        if inference.reader is None:
            raise ModelAPIError(503, "MODEL_NOT_READY", "The OpenThai Markdown model is unavailable.")

    @app.get("/paddle/api/v1/readiness", tags=["Operations"])
    async def readiness(request: Request):
        ensure_ready()
        if loader is None:
            try:
                await asyncio.to_thread(inference.check_backend)
            except Exception as exc:
                raise ModelAPIError(503, "MODEL_NOT_READY", "Markdown backend is unavailable.") from exc
        return success_response(request, {"status": "ready"}, service=SERVICE_NAME,
                                model=MODEL_NAME, model_version=MODEL_REVISION)

    @app.post(ENDPOINT, tags=["Model inference"], openapi_extra=FLEXIBLE_IMAGE_REQUEST_OPENAPI)
    async def predict(request: Request):
        ensure_ready()
        image = await parse_image_request(request, multiple=None)
        try:
            # Retain a concurrent Future so HTTP cancellation cannot release
            # the native inference slot or enqueue additional model work.
            if inference.pending is not None and not inference.pending.done():
                raise ModelAPIError(503, "SERVICE_BUSY", "OpenThai Markdown is still processing a previous request.")
            if any(path.stat().st_size > settings.max_upload_bytes for path in image.paths):
                raise ModelAPIError(413, "PAYLOAD_TOO_LARGE", "Image exceeds the OpenThai Markdown upload limit.")
            # Read before submission so temporary files can be cleaned safely on timeout.
            contents = [path.read_bytes() for path in image.paths]
            worker = inference.read_batch if image.is_batch else inference.read
            argument = contents if image.is_batch else contents[0]
            inference.pending = inference.executor.submit(worker, argument)
            future = asyncio.wrap_future(inference.pending)
            future.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
            try:
                data = await asyncio.wait_for(asyncio.shield(future), settings.request_timeout_seconds)
            except TimeoutError as exc:
                raise ModelAPIError(504, "REQUEST_TIMEOUT", "OpenThai Markdown processing deadline exceeded.") from exc
            except ModelAPIError:
                raise
            except Exception as exc:
                raise ModelAPIError(500, "MODEL_INFERENCE_FAILED", "OpenThai Markdown could not complete inference.") from exc
            payload = success_response(request, data, service=SERVICE_NAME,
                                       model=MODEL_NAME, model_version=MODEL_REVISION)
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(body) > settings.max_response_bytes:
                raise ModelAPIError(503, "OUTPUT_TOO_LARGE", "Model output exceeds the response limit.")
            return Response(body, media_type="application/json")
        finally:
            image.cleanup()

    return app


app = create_app()
