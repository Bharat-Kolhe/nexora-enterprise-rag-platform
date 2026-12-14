#!/usr/bin/env bash
set -euo pipefail

LISTEN_PORT="${PORT:-8000}"

python -c "
from pathlib import Path
tmpl = Path('/app/deploy/nginx.conf.template').read_text(encoding='utf-8')
Path('/tmp/nginx.conf').write_text(tmpl.replace('__PORT__', '${LISTEN_PORT}'), encoding='utf-8')
"

mkdir -p /tmp/nginx_client_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi

cleanup() {
    kill "${UVICORN_PID:-}" "${STREAMLIT_PID:-}" "${NGINX_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

uvicorn app.main:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

streamlit run frontend/app.py \
    --server.address 127.0.0.1 \
    --server.port 8501 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &
STREAMLIT_PID=$!

nginx -e /dev/stderr -c /tmp/nginx.conf -g "daemon off;" &
NGINX_PID=$!

wait -n "$UVICORN_PID" "$STREAMLIT_PID" "$NGINX_PID"
exit $?
