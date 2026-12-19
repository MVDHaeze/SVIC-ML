FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/best_model.pt

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-cache --extra cpu

COPY src/ src/
RUN uv sync --frozen --no-cache --extra cpu

COPY models/best_model.pt models/best_model.pt
RUN useradd -m appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "svic.api.api:app", "--host", "0.0.0.0", "--port", "8000"]