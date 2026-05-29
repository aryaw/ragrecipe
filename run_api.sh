#!/bin/bash

set -euo pipefail

APP_DIR="$HOME/Desktop/WORK/Maxsol/DU/rag-pipeline"
APP_MODULE="${APP_MODULE:-newApp.api.main:app}"
VENV_DIR="$APP_DIR/venv"
REQ_FILE="${REQ_FILE:-requirementsNewApp.txt}"
LOG_DIR="$APP_DIR/logs"
API_PID_FILE="$APP_DIR/api.pid"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-1}"
TIMEOUT="${TIMEOUT:-30}"

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

APP_LOG="$LOG_DIR/app_$TIMESTAMP.log"
UVICORN_LOG="$LOG_DIR/api_$TIMESTAMP.log"

mkdir -p "$LOG_DIR"
cd "$APP_DIR"

if [ ! -d "$VENV_DIR" ]; then
    python3.11 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

pip install --upgrade pip setuptools wheel >> "$APP_LOG" 2>&1
pip install -r "$REQ_FILE" >> "$APP_LOG" 2>&1

export PYTHONPATH="$APP_DIR"

if [ -f "$API_PID_FILE" ]; then
    kill "$(cat "$API_PID_FILE")" 2>/dev/null || true
    rm -f "$API_PID_FILE"
fi

pkill -f "uvicorn $APP_MODULE" 2>/dev/null || true

nohup uvicorn "$APP_MODULE" \
  --host "$HOST" \
  --port "$PORT" \
  --workers "$WORKERS" \
  --timeout-keep-alive "$TIMEOUT" \
  --log-level info \
  >> "$UVICORN_LOG" 2>&1 &

API_PID=$!
echo "$API_PID" > "$API_PID_FILE"

sleep 5

if ps -p "$API_PID" > /dev/null 2>&1; then
    echo "API started"
    echo "PID: $API_PID"
    echo "URL: http://$HOST:$PORT"
    echo "Docs: http://$HOST:$PORT/docs"
    echo "Log: $UVICORN_LOG"
else
    echo "API failed to start"
    echo "Check log: $UVICORN_LOG"
    exit 1
fi