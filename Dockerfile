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


# Stage 2: Minimal non-root runtime image (FastAPI + Streamlit + Nginx)
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME="/home/nexora" \
    PORT="8000"

RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 -r nexora \
    && useradd -u 10001 -r -g nexora -m -d /home/nexora -s /sbin/nologin nexora

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=nexora:nexora app ./app
COPY --chown=nexora:nexora migrations ./migrations
COPY --chown=nexora:nexora alembic.ini ./alembic.ini
COPY --chown=nexora:nexora frontend ./frontend
COPY --chown=nexora:nexora eval/eval_results.json ./eval/eval_results.json
COPY --chown=nexora:nexora deploy ./deploy

RUN sed -i 's/\r$//' /app/deploy/start.sh /app/deploy/nginx.conf.template \
    && chmod +x /app/deploy/start.sh \
    && mkdir -p /app/qdrant_data /home/nexora/.cache \
    && chown -R nexora:nexora /app/qdrant_data /home/nexora

USER nexora

EXPOSE 8000

CMD ["/app/deploy/start.sh"]
