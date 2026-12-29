# Multi-stage Dockerfile for Token Saver 5000 MCP Server
# Builder: full deps + torch (CPU) to export + quantize ONNX
# Runtime: ONNX-only venv (no torch / sentence-transformers / transformers)
# Target image size: <600MB (VAL-DOCKER-003)

# ==============================================================================
# Builder Stage: export + quantize ONNX (needs torch + optimum)
# ==============================================================================
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m venv /opt/venv-build
ENV PATH="/opt/venv-build/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE '^torch([>=<]|$)' requirements.txt > /tmp/requirements-no-torch.txt && \
    pip install --no-cache-dir -r /tmp/requirements-no-torch.txt "optimum-onnx[onnxruntime]>=0.1.0,<1" && \
    pip check

COPY src/ /app/src/
COPY pyproject.toml /app/
ENV HF_HOME=/root/.cache/huggingface \
    PYTHONPATH=/app

# Export DEFAULT_TEXT_MODEL, then dynamic-quantize weights for a smaller runtime cache.
RUN python - <<'PY'
from pathlib import Path
from src.embeddings_onnx import ONNXEmbeddingManager
from onnxruntime.quantization import QuantType, quantize_dynamic

mgr = ONNXEmbeddingManager()
print("warmup", mgr.encode(["warmup"]).shape)
model_dir = Path.home() / ".cache" / "token-saver-5000" / "BAAI_bge-small-en-v1.5"
onnx_path = model_dir / "model.onnx"
quant_path = model_dir / "model.quant.onnx"
quantize_dynamic(str(onnx_path), str(quant_path), weight_type=QuantType.QInt8)
onnx_path.unlink()
quant_path.rename(onnx_path)
print("quantized_bytes", onnx_path.stat().st_size)
# Prove torch-free path still loads the quantized file.
mgr2 = ONNXEmbeddingManager.__new__(ONNXEmbeddingManager)
mgr2.__init__()
print("requant_ok", mgr2.encode(["warmup"]).shape)
PY

# Stage only the exported model dir (not the HF hub blob mirror).
RUN mkdir -p /opt/onnx-export && \
    cp -a /root/.cache/token-saver-5000/BAAI_bge-small-en-v1.5 /opt/onnx-export/

# ==============================================================================
# Install wheels on the same Python and libc that will run the server.
# Keep the model exporter and its Debian toolchain out of the shipped image.
# ==============================================================================
FROM cgr.dev/chainguard/wolfi-base@sha256:0832f44406b8c9adac5783a829e2cae1daa7a7f32f56e61135f13151995385fc AS python-base
RUN apk upgrade --no-cache && \
    apk add --no-cache python-3.12-base libstdc++ libgomp

FROM python-base AS dependencies
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements-docker-runtime.txt /tmp/requirements-docker-runtime.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements-docker-runtime.txt && \
    pip check && \
    pip uninstall -y pip && \
    find /opt/venv -type d -name '__pycache__' -exec rm -rf {} + && \
    find /opt/venv -type d -name 'tests' -path '*/site-packages/*' -exec rm -rf {} +

# Cache the vocabulary for offline, read-only deployments.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

FROM python-base AS runtime
LABEL org.opencontainers.image.licenses="BUSL-1.1"
RUN addgroup -g 1000 mcp && adduser -D -u 1000 -G mcp mcp && \
    mkdir -p /data /home/mcp/.cache/huggingface /home/mcp/.cache/token-saver-5000 && \
    chown -R mcp:mcp /data /home/mcp

WORKDIR /app
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=dependencies /opt/tiktoken-cache /opt/tiktoken-cache
COPY --chown=mcp:mcp src/ /app/src/
COPY --chown=mcp:mcp pyproject.toml LICENSE NOTICE COMMERCIAL.md /app/
COPY --chown=mcp:mcp --from=builder /opt/onnx-export/BAAI_bge-small-en-v1.5 \
    /home/mcp/.cache/token-saver-5000/BAAI_bge-small-en-v1.5

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/mcp/.cache/huggingface \
    EMBEDDING_TIER=onnx \
    HTTP_ENABLED=false \
    HTTP_HOST=0.0.0.0 \
    HTTP_PORT=8080 \
    MCP_HTTP_HOST=0.0.0.0 \
    GOTCONTEXT_DATA_DIR=/data \
    PYTHONPATH=/app

USER mcp

# Check both interpreters. A clean venv alone can hide a system pip installation.
RUN for interpreter in /usr/bin/python3.12 /opt/venv/bin/python; do \
        "$interpreter" -c "from importlib.util import find_spec; assert not any(map(find_spec, ('pip', 'orjson')))" || exit 1; \
    done

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD if [ "$HTTP_ENABLED" = "true" ]; then python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:'+__import__('os').environ.get('HTTP_PORT','8080')+'/health/liveness')" || exit 1; else exit 0; fi

EXPOSE 8000 8080
VOLUME ["/data"]

CMD ["python", "-m", "src.server"]

# Build: docker build -t gotcontext:test .
# Size:  docker images gotcontext:test --format "{{.Size}}"   # must be <600MB
