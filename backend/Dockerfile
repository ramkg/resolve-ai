FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend:/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/resolveai /app/backend/resolveai
COPY seed_data /app/seed_data
COPY evals /app/evals

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e /app/backend

EXPOSE 8000

CMD ["uvicorn", "resolveai.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
