#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p local
pids=()
for gpu in 0 1; do
 /home/zn/anaconda3/envs/flap-train-gpu/bin/python -u train.py "$gpu" "${1:-40}" >>local/"$gpu".log 2>&1 &
 pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
