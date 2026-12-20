FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-editable --no-cache --extra cpu

COPY src/ src/
RUN uv sync --frozen --no-editable --no-cache --extra cpu

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/best_model.pt \
    TORCH_HOME=/tmp/torch \
    ROOT_DIR=/app

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY models/best_model.pt /app/models/best_model.pt

EXPOSE 8080
CMD ["uvicorn", "svic.api.main:app", "--host", "0.0.0.0", "--port", "8080"]