#!/usr/bin/env bash
set -euo pipefail

# Constrain glibc/ONNX thread arenas for 512 MB Render Free instances
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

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

# Wait until both upstreams accept HTTP before opening $PORT via Nginx
python -c "
import os, sys, time, urllib.request
api_pid = int(sys.argv[1])
ui_pid = int(sys.argv[2])
deadline = time.time() + 120
api_ok = False
ui_ok = False

def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        with open(f'/proc/{pid}/status', 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('State:') and '\tZ' in line:
                    return False
        return True
    except OSError:
        return False

while time.time() < deadline:
    if not pid_alive(api_pid):
        print('uvicorn exited during startup', file=sys.stderr)
        sys.exit(1)
    if not pid_alive(ui_pid):
        print('streamlit exited during startup', file=sys.stderr)
        sys.exit(1)
    if not ui_ok:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2) as r:
                ui_ok = r.status == 200
        except Exception:
            pass
    if not api_ok:
        try:
            with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2) as r:
                api_ok = r.status in (200, 503)
        except Exception:
            pass
    if ui_ok and api_ok:
        print('Both uvicorn and streamlit are ready; starting nginx')
        sys.exit(0)
    time.sleep(1)

print('Timed out waiting for uvicorn/streamlit startup', file=sys.stderr)
sys.exit(1)
" "$UVICORN_PID" "$STREAMLIT_PID"

nginx -e /dev/stderr -c /tmp/nginx.conf -g "daemon off;" &
NGINX_PID=$!

wait -n "$UVICORN_PID" "$STREAMLIT_PID" "$NGINX_PID"
exit $?
