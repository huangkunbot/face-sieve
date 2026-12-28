FROM python:3.11-slim AS builder

ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""

RUN if [ -n "${APT_MIRROR}" ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list 2>/dev/null || true; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends build-essential g++ \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
COPY requirements.txt .
RUN PIP_ARGS=""; \
    if [ -n "${PIP_INDEX_URL}" ]; then PIP_ARGS="-i ${PIP_INDEX_URL}"; fi; \
    pip install --no-cache-dir --upgrade ${PIP_ARGS} pip setuptools wheel cython "numpy>=1.24,<2" \
    && pip install --no-cache-dir ${PIP_ARGS} -r requirements.txt


FROM python:3.11-slim

ARG APT_MIRROR=""

RUN if [ -n "${APT_MIRROR}" ]; then \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
        sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list 2>/dev/null || true; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY app ./app
COPY collectors ./collectors
COPY run.py config.yaml ./

# Models are mounted at runtime (./models:/models). If empty, InsightFace downloads buffalo_l on first use.
ENV INSIGHTFACE_MODEL_ROOT=/models \
    INCOMING_DIR=/data/incoming \
    OUT_DIR=/data/out \
    DATA_DIR=/data/db \
    NO_ALBUMENTATIONS_UPDATE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 8765
VOLUME ["/data/incoming", "/data/out", "/data/db", "/models"]

CMD ["python", "run.py", "serve", "--host", "0.0.0.0", "--port", "8765"]
