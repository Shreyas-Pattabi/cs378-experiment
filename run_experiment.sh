#!/usr/bin/env bash
set -euo pipefail

RATE="$1"
BATCH_SIZE="$2"
WAIT_MS="$3"
DURATION="$4"

RUN_NAME="rate${RATE}_batch${BATCH_SIZE}"
RESULTS_DIR="results/${RUN_NAME}"
PIDFILE="${RESULTS_DIR}/powermetrics.pid"

mkdir -p "$RESULTS_DIR"

export MAX_BATCH_SIZE="$BATCH_SIZE"
export MAX_WAIT_MS="$WAIT_MS"
export RESULTS_DIR="$RESULTS_DIR"

echo "Checking sudo for powermetrics..."
sudo -v

cleanup() {
  if [[ -f "$PIDFILE" ]]; then
    PM_PID=$(cat "$PIDFILE" || true)
    sudo kill "$PM_PID" 2>/dev/null || true
  fi
  kill "${GPU_PID:-}" 2>/dev/null || true
  kill "${SERVER_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

cat > "${RESULTS_DIR}/metadata.txt" <<EOF
rate=$RATE
batch_size=$BATCH_SIZE
wait_ms=$WAIT_MS
duration=$DURATION
EOF

echo "Starting server..."
uvicorn server:app --host 127.0.0.1 --port 8000 > "${RESULTS_DIR}/server.log" 2>&1 &
SERVER_PID=$!

sleep 5

echo "Starting power logger..."
./gpu_logger.sh "${RESULTS_DIR}/power_metrics.log" "$PIDFILE" &
GPU_PID=$!

sleep 2

echo "Running workload..."
python loadgen.py \
  --url http://127.0.0.1:8000/predict \
  --rate "$RATE" \
  --duration "$DURATION" \
  --workers 64 \
  > "${RESULTS_DIR}/loadgen.log" 2>&1

echo "Done: $RESULTS_DIR"