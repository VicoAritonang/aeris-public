# Aeris server image: API + web UI on port 8765, workspace in /data.
#   docker build -t aeris .
#   docker run -p 8765:8765 -v aeris-data:/data -e AERIS_API_TOKEN=change-me -e OPENAI_API_KEY=... aeris
# The server binds to 0.0.0.0 inside the container, so AERIS_API_TOKEN is required (docs/15).
# NVIDIA GPUs: run with `--gpus all`; XGBoost/CatBoost use CUDA automatically on large data (ADR-0011).

FROM node:22-slim AS web
WORKDIR /src/frontend
RUN corepack enable
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build

FROM python:3.12-slim AS app
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 \
    AERIS_HOST=0.0.0.0 AERIS_WORKSPACE=/data
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /bin/uv
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
COPY backend/native ./native
RUN uv sync --frozen --no-dev --extra dl --no-install-project
COPY backend/ ./
COPY --from=web /src/backend/aeris/web/static ./aeris/web/static
RUN uv sync --frozen --no-dev --extra dl \
    && useradd --uid 10001 --create-home aeris && mkdir -p /data && chown aeris /data
USER aeris
EXPOSE 8765
VOLUME /data
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health')"
CMD ["uv", "run", "--no-sync", "aeris", "serve", "--host", "0.0.0.0", "--port", "8765"]
