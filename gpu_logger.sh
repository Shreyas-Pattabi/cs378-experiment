#!/usr/bin/env bash
set -euo pipefail

OUTFILE="$1"
PIDFILE="$2"

mkdir -p "$(dirname "$OUTFILE")"

sudo powermetrics --samplers gpu_power,cpu_power -i 1000 > "$OUTFILE" &
PM_PID=$!

echo "$PM_PID" > "$PIDFILE"
wait "$PM_PID"