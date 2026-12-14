# Stage 1: Build virtual environment with production dependencies only
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt


# Stage 2: Minimal non-root runtime image
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME="/home/nexora" \
    PORT="8000"

RUN groupadd -g 10001 -r nexora \
    && useradd -u 10001 -r -g nexora -m -d /home/nexora -s /sbin/nologin nexora

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=nexora:nexora app ./app
COPY --chown=nexora:nexora migrations ./migrations
COPY --chown=nexora:nexora alembic.ini ./alembic.ini

RUN mkdir -p /app/qdrant_data /home/nexora/.cache \
    && chown -R nexora:nexora /app/qdrant_data /home/nexora

USER nexora

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
