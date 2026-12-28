# API image: FastAPI + hybrid retrieval. Ingestion is not included (it runs separately).
# Build:  docker build -t hybrid-rag-api .
# Run:    docker run --rm -p 8000:8000 --env-file .env hybrid-rag-api
#         (or: docker compose up --build)
# Keys are passed in when the container starts; they are never stored in the image.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LOG_DIR=/app/logs

WORKDIR /app

# Dependencies first, so code changes don't re-install packages on every build
COPY requirements.lock .
RUN pip install -r requirements.lock

# Run as a normal user, not root
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/logs && chown appuser /app/logs
COPY app/ app/
USER appuser

EXPOSE 8000

# Docker marks the container unhealthy if /health stops answering
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8)"

# One process is enough: requests run in a thread pool, and the heavy work
# (OpenAI, Supabase) happens over the network.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
