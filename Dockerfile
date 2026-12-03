FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy MLFLOW_DISABLE_AGENT_HINT=1
# libgomp: requerida por LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /usr/local/bin/uv

WORKDIR /app
# Capa de dependencias (se reutiliza mientras no cambien pyproject.toml / uv.lock)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev
COPY core ./core
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH"

# Los datos y artefactos se montan como volumen (./data -> /app/data); no van en la imagen.
CMD ["python", "-m", "core.simulation"]
