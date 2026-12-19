FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-editable --no-cache --extra cpu

COPY src/ src/
RUN uv sync --frozen --no-editable --no-cache --extra cpu

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/best_model.pt \
    TORCH_HOME=/tmp/torch \
    ROOT_DIR=/app

WORKDIR /app
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser

COPY --from=builder /app/.venv /app/.venv
COPY models/best_model.pt /app/models/best_model.pt

USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "svic.api.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--no-server-header", "--proxy-headers", "--forwarded-allow-ips", "*"]