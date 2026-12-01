# OpenThai 2.2 OCR Markdown API

Separate leaf service and Gateway route: `POST /paddle/api/v1/openthai-markdown`.
Model: https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127
Pinned revision: `a9357989091e4d70310d6fb29de5527b9febe825` (2.2.2).
The existing `/openthai-text` service is independent.

## Install and run (Linux / WSL2, from models/)

Use Python 3.12 and an NVIDIA GPU for vLLM. The upstream model card estimates
about 8 GB GPU memory. Install into a separate environment because the upstream
package requires newer Torch/Transformers/Pillow than the other services.

```bash
python3.12 -m venv .venv-openthai-markdown
source .venv-openthai-markdown/bin/activate
python -m pip install --upgrade pip huggingface-hub
hf download iapp/OpenThai2.2-OCR-Markdown-20261127 --revision a9357989091e4d70310d6fb29de5527b9febe825 --local-dir weights/openthai2.2-markdown
python -m pip install -r requirements/openthai-markdown.txt './weights/openthai2.2-markdown[vllm,client]'
export OPENTHAI_MARKDOWN_API_KEY='replace-with-backend-secret'
vllm serve ./weights/openthai2.2-markdown --served-model-name nemotron-parse --trust-remote-code --host 127.0.0.1 --port 8093 --api-key "$OPENTHAI_MARKDOWN_API_KEY"
```

In another terminal, activate the same environment and start the API adapter:

```bash
source .venv-openthai-markdown/bin/activate
export INTERNAL_API_TOKEN='replace-with-shared-internal-secret'
export OPENTHAI_MARKDOWN_API_KEY='replace-with-backend-secret'
export OPENTHAI_MARKDOWN_BASE_URL=http://127.0.0.1:8093/v1
python -m uvicorn services.ocr_openthai_markdown.main:app --host 127.0.0.1 --port 8092 --workers 1
```

The adapter can run on Windows with a remote Linux/WSL vLLM backend. Install
`[client]` instead of `[vllm,client]` in its environment in that case.
Use the pinned snapshot for both the installed parser package and model server.
No download occurs when the API starts. This service uses manual uvicorn launch;
the existing `model-stack.sh` targets and Docker Compose profiles are unchanged.

## Gateway

Set `OCR_OPENTHAI_MARKDOWN_URL=http://localhost:8092`, use the same
`INTERNAL_API_TOKEN`, and add `openthai-markdown` to `GATEWAY_ENABLED_SERVICES`.
Add it to `GATEWAY_REQUIRED_SERVICES` only if it should gate Gateway readiness.
Restart Gateway after configuration changes. Gateway clients authenticate using
`MODEL_GATEWAY_API_KEY`; direct leaf clients use `INTERNAL_API_TOKEN`.

```bash
curl http://localhost:8080/paddle/api/v1/openthai-markdown \
  -H 'Authorization: Bearer YOUR_GATEWAY_KEY' -F 'image=@page.png'
```

Accepts PNG/JPEG: multipart `image`, repeated multipart `images`, JSON
`{"image":"<base64>"}` or `{"images":["<base64>","<base64>"]}`.
PDF files are not accepted: render each page to an image first.
Single response: `{data: {markdown, blocks, image: {width, height}}, meta}`.
Batch response: `{data: {results: [...], count: N}, meta}` in input order.
Blocks preserve the upstream layout fields; tables in Markdown use HTML.
The parser uses `mode="single"`; orientation/dewarping are off.

Health: `/paddle/api/v1/health`; authenticated readiness:
`/paddle/api/v1/readiness`. Readiness checks the configured model is listed by
vLLM. If startup fails, fix the backend/package and restart the adapter.
`OPENTHAI_MARKDOWN_SERVED_MODEL` defaults to `nemotron-parse`.
The reported revision is the expected deployment revision; the remote backend's
weights cannot be verified through `/v1/models`.

Limits: `OPENTHAI_MARKDOWN_MAX_UPLOAD_BYTES` (10 MiB/image), `MAX_PIXELS`
(40 million), `MAX_DIMENSION` (12000), `MAX_RESPONSE_BYTES` (8 MiB),
`REQUEST_TIMEOUT_SECONDS` (180), each with the `OPENTHAI_MARKDOWN_` prefix.
Shared request and batch limits also apply. Use one worker; batches run
sequentially. After timeout, the active parser retains its slot until completion;
new work gets `SERVICE_BUSY`. No partial batch success is returned.
Gateway's default upstream timeout is 240 seconds; keep the leaf deadline below it.

## Tests without weights/GPU

```bash
python -m pytest tests/test_openthai_markdown_api.py
```
