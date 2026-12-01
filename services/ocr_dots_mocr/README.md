# dots.mocr OCR API

Model: https://huggingface.co/dots-studio/dots.mocr
Endpoint (direct or Gateway): `POST /paddle/api/v1/dots-mocr`.
Uses the upstream text OCR prompt and OpenAI-compatible vLLM API.

## Start the model backend (Linux / WSL2 with NVIDIA GPU)

Use a separate Python 3.12 environment for vLLM. From `models/`:

```bash
python3.12 -m venv .venv-dots-backend
source .venv-dots-backend/bin/activate
python -m pip install vllm==0.11.0 huggingface-hub
hf download dots-studio/dots.mocr --local-dir weights/DotsMOCR
export DOTS_MOCR_API_KEY='replace-with-backend-secret'
vllm serve ./weights/DotsMOCR --served-model-name dots-mocr --trust-remote-code --chat-template-content-format string --tensor-parallel-size 1 --gpu-memory-utilization 0.9 --host 127.0.0.1 --port 8095 --api-key "$DOTS_MOCR_API_KEY"
```

The model card recommends vLLM 0.11.0 and a local directory without periods.
For reproducible deployments, add `--revision <commit>` to `hf download` and
set `DOTS_MOCR_MODEL_REVISION` to that commit on the adapter. Its default is
`main`, an unpinned deployment label. Readiness verifies the served model name,
not the backend's weight revision. Model weights are downloaded only by the
explicit command above, never by API startup.

## Start the API adapter (Windows or Linux)

Create a separate environment and install `requirements/dots-mocr.txt`.
On Windows PowerShell, from `models/`:

```powershell
python -m venv .venv-dots-api
.venv-dots-api/Scripts/python -m pip install -r requirements/dots-mocr.txt
$env:INTERNAL_API_TOKEN = 'replace-with-shared-internal-secret'
$env:DOTS_MOCR_API_KEY = 'replace-with-backend-secret'
$env:DOTS_MOCR_BASE_URL = 'http://127.0.0.1:8095/v1'
.venv-dots-api/Scripts/python -m uvicorn services.ocr_dots_mocr.main:app --host 127.0.0.1 --port 8094 --workers 1
```

On Linux use `python3 -m venv`, `bin/python` and `export NAME=value`.
For a remote backend, set its reachable URL and bind/configure that backend
appropriately. The adapter needs no Torch, vLLM, or GPU on Windows.
This service uses manual launch; it is not added to the existing Compose stack.

## Requests and Gateway

```powershell
curl.exe http://localhost:8094/paddle/api/v1/dots-mocr -H "Authorization: Bearer replace-with-shared-internal-secret" -F "image=@page.png"
```

Accepts PNG/JPEG as multipart `image`, repeated multipart `images`, JSON
`{"image":"<base64>"}`, or `{"images":["<base64>","<base64>"]}`.
PDF input must first be rendered to page images.
Single response: `{data: {text, image: {width, height}}, meta}`.
Batch response: `{data: {results: [...], count: N}, meta}` in input order.
Text is returned as generated; this endpoint does not produce layout boxes or SVG.
Truncated generation is an upstream error rather than successful partial OCR.

Set `OCR_DOTS_MOCR_URL=http://localhost:8094` on Gateway and add `dots-mocr`
to the existing `GATEWAY_ENABLED_SERVICES` list. Optionally add it to
`GATEWAY_REQUIRED_SERVICES` to require it for readiness. Restart Gateway.
Gateway uses `MODEL_GATEWAY_API_KEY` for clients and the shared
`INTERNAL_API_TOKEN` for forwarding. Call the same endpoint on port 8080.

Health: `/paddle/api/v1/health`. Authenticated readiness:
`/paddle/api/v1/readiness`. Start the backend before the adapter; if startup
fails, fix the backend and restart the adapter.

Settings use the `DOTS_MOCR_` prefix: `BASE_URL`, `API_KEY`, `SERVED_MODEL`
(`dots-mocr`), `MODEL_REVISION` (`main`), `MAX_TOKENS` (24000),
`REQUEST_TIMEOUT_SECONDS` (180), `MAX_UPLOAD_BYTES` (10 MiB/image),
`MAX_PIXELS` (40 million), `MAX_DIMENSION` (12000), `MAX_RESPONSE_BYTES`
(8 MiB). Shared request/batch limits also apply. Use one API worker.
Timed-out work retains its execution slot until completion; subsequent requests
receive `SERVICE_BUSY`. Keep the deadline below Gateway's upstream timeout.

## Tests without GPU / weights

```bash
python -m pytest tests/test_dots_mocr_api.py tests/test_dots_mocr_backend.py tests/test_public_api_contract.py
```
