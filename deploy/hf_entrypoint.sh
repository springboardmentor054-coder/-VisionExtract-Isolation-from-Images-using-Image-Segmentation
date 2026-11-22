#!/usr/bin/env bash
set -euo pipefail

export TORCH_HOME="${TORCH_HOME:-/app/.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/app/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/app/.cache/matplotlib}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-/app/.cache/ultralytics}"
export NO_ALBUMENTATIONS_UPDATE=1

mkdir -p /tmp/nginx_client_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi
mkdir -p /app/storage/videos /app/storage/frames /app/storage/crops /app/storage/cutouts_rgba /app/storage/masks /app/storage/verifications /app/storage/exports /app/outputs/verification /app/.cache/easyocr/user_network /app/logs

echo "[VisionExtract HF] Verifying V3 model checkpoints and EasyOCR cache..."
if ! python backend/scripts/prepare_v3_checkpoints.py --verify-only --include-easyocr; then
    echo "[VisionExtract HF] Fetching missing checkpoints/caches..."
    python backend/scripts/prepare_v3_checkpoints.py --download-missing --include-easyocr
fi

echo "[VisionExtract HF] Running Alembic database migrations..."
python -m alembic upgrade head

echo "[VisionExtract HF] Starting FastAPI + PersistentVideoWorker on 127.0.0.1:8000..."
uvicorn backend.app.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --proxy-headers \
    --forwarded-allow-ips="*" &
BACKEND_PID=$!

cleanup() {
    echo "[VisionExtract HF] Shutting down backend (${BACKEND_PID})..."
    kill -TERM "${BACKEND_PID}" 2>/dev/null || true
    wait "${BACKEND_PID}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

READY=0
for _ in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:8000/api/v1/system/health >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 0.5
done

if [ "${READY}" -ne 1 ]; then
    echo "[VisionExtract HF] ERROR: FastAPI backend did not pass /api/v1/system/health within 30s." >&2
    exit 1
fi

echo "[VisionExtract HF] Starting Nginx reverse proxy on port 7860..."
nginx -c /etc/nginx/nginx.hf.conf -g "daemon off;" &
NGINX_PID=$!
wait -n "${BACKEND_PID}" "${NGINX_PID}"
