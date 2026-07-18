# Sentinel Gateway — container image for ECS Fargate deployment.
FROM python:3.12-slim

# Install uv (fast, reproducible dependency resolution).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Install dependencies first for better layer caching.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy the application source.
COPY src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Fargate healthcheck targets GET /health.
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
