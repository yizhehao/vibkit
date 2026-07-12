# VibKit Dockerfile — multi-stage build for a slim runtime image.
# Stage 1: builder — install build deps and build the wheel.
FROM python:3.11-slim AS builder

# Set working directory.
WORKDIR /build

# Install build dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only pyproject.toml + README first to leverage Docker layer caching.
# README.md is required by pyproject.toml (readme = "README.md").
COPY pyproject.toml README.md ./
COPY vibkit/ ./vibkit/

# Build the wheel.
RUN pip install --no-cache-dir build && python -m build --wheel

# Stage 2: final — slim runtime image based on python:3.11-slim.
FROM python:3.11-slim

# Set working directory.
WORKDIR /app

# Install the built wheel with the [web] extra (Flask).
COPY --from=builder /build/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl[web] && rm /tmp/*.whl

# Create data directory for mounted volumes.
RUN mkdir -p /app/data

# Expose Flask port.
EXPOSE 5000

# Environment variables for the web app (VIBKIT_PORT / VIBKIT_DEBUG are read by vibkit.web.__main__).
ENV VIBKIT_PORT=5000
ENV VIBKIT_DEBUG=0
ENV PYTHONUNBUFFERED=1

# Healthcheck — hit the /api/health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/api/health')" || exit 1

# Run the web dashboard.
CMD ["python", "-m", "vibkit.web.app"]
