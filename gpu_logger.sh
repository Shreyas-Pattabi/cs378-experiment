#!/usr/bin/env bash
set -e

OUTFILE="$1"
mkdir -p "$(dirname "$OUTFILE")"

nvidia-smi \
  --query-gpu=timestamp,power.draw,utilization.gpu \
  --format=csv \
  -l 1 > "$OUTFILE"