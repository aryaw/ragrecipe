#!/bin/bash

set -euo pipefail

APP_DIR="$HOME/Desktop/WORK/Maxsol/DU/rag-pipeline"
APP_MODULE="${APP_MODULE:-newApp.api.main:app}"
API_PID_FILE="$APP_DIR/api.pid"

if [ -f "$API_PID_FILE" ]; then
    PID=$(cat "$API_PID_FILE")
    kill "$PID" 2>/dev/null || true
    sleep 2
    if ps -p "$PID" > /dev/null 2>&1; then
        kill -9 "$PID" 2>/dev/null || true
    fi
    rm -f "$API_PID_FILE"
fi

UVI_PIDS=$(pgrep -f "uvicorn $APP_MODULE" || true)

if [ -n "$UVI_PIDS" ]; then
    for pid in $UVI_PIDS; do
        kill "$pid" 2>/dev/null || true
    done
    sleep 2
    for pid in $UVI_PIDS; do
        if ps -p "$pid" > /dev/null 2>&1; then
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
fi

ORPHANS=$(pgrep -f "$APP_MODULE" || true)

if [ -n "$ORPHANS" ]; then
    for pid in $ORPHANS; do
        kill "$pid" 2>/dev/null || true
    done
fi