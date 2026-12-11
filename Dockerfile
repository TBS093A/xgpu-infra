# xgpu-plugin-infra: the out-of-process plugin service the xgpu backend calls (base_url :8000).
# Needs XGPU_DELEGATION_SECRET (the backend's); XGPU_INFRA_DB keeps the inventory in /data.
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/TBS093A/xgpu-plugin-infra" \
      org.opencontainers.image.description="xgpu infrastructure plugin service"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XGPU_INFRA_DB=/data/infra.db

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin plugin \
    && mkdir /data && chown plugin /data
COPY plugin.manifest.json .
COPY xgpu_infra ./xgpu_infra

USER 10001
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "xgpu_infra.app:app", "--host", "0.0.0.0", "--port", "8000"]
