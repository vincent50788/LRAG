# The LRAG API server. It runs on linux/amd64 and linux/arm64, on the CPU.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

# Tesseract is only for the OCR command. For more languages: --build-arg OCR_PACKAGES="tesseract-ocr tesseract-ocr-chi-tra"
ARG OCR_PACKAGES="tesseract-ocr"
RUN apt-get update \
    && apt-get install -y --no-install-recommends $OCR_PACKAGES \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install torch first, from the CPU index. On amd64, the default torch package includes CUDA and adds several GB.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.14.1
RUN pip install "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"

COPY requirements.txt .
RUN pip install -r requirements.txt

# A normal user, not root. These folders must exist with this owner: a new Docker volume copies the owner.
RUN useradd --create-home --uid 1000 lrag \
    && mkdir -p /models /app/chroma_db \
    && chown lrag:lrag /models /app/chroma_db
USER lrag

# PRELOAD_MODELS=1 puts the models (about 2.5 GB) in the image. Use it for a computer with no network access.
# Without it, the first start downloads them to /models.
ARG PRELOAD_MODELS=0
COPY lrag/config.py /tmp/config.py
RUN if [ "$PRELOAD_MODELS" = "1" ]; then \
        cd /tmp && python -c "import config; from huggingface_hub import snapshot_download; [snapshot_download(m) for m in (config.EMBED_MODEL, config.RERANK_MODEL)]"; \
    fi

COPY --chown=lrag:lrag lrag ./lrag
COPY --chown=lrag:lrag eval ./eval
COPY --chown=lrag:lrag scans ./scans
COPY --chown=lrag:lrag data ./data
COPY rag.py .

# In a container, the server must listen on all interfaces. The `docker run -p` option controls who can connect.
ENV LRAG_HOST=0.0.0.0 \
    LRAG_PORT=8000
EXPOSE 8000

# The long start period is for the model download on the first start.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['LRAG_PORT'] + '/health', timeout=4)"

CMD ["python", "rag.py", "serve"]
