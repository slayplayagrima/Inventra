# Inventra image: the API and the web app it serves. Platform-neutral (reads PORT and
# INVENTRA_* from the environment), non-root (uid 1000, as Hugging Face Spaces expects), no data
# baked in.

# The web app (React + Vite + TypeScript): type-checked and built to static files.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS build
RUN pip install --no-cache-dir uv==0.11.21
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim
# LightGBM (a runtime dependency, not served) needs the OpenMP runtime to import.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /app/var \
    && chown app:app /app/var
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app docker/entrypoint.sh /app/entrypoint.sh
COPY --from=web --chown=app:app /web/dist /app/web
ARG INVENTRA_BUILD_SHA=unknown
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    INVENTRA_BUILD_SHA=${INVENTRA_BUILD_SHA} \
    INVENTRA_DATABASE_URL=sqlite:////app/var/inventra.db \
    INVENTRA_WEB_DIST=/app/web
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
ENTRYPOINT ["/app/entrypoint.sh"]
