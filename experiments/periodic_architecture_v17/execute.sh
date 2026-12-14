#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/home/zn/anaconda3/envs/flap-train-gpu/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run.py prepare
mkdir -p local/members
python -u run.py 0 >>local/gpu0.log 2>&1 & a=$!
python -u run.py 1 >>local/gpu1.log 2>&1 & b=$!
while [ "$(find local/members -name stage_144.json -path '*_C2_*' 2>/dev/null | wc -l)" -lt 15 ]; do
    if ! kill -0 "$a" 2>/dev/null; then wait "$a"; fi
    if ! kill -0 "$b" 2>/dev/null; then wait "$b"; fi
    sleep 10
done
python c2.py
wait "$a"
wait "$b"
python freeze.py
for population in development historical_holdout; do
    python replay.py "$population"
    python analyze.py "$population"
done
python plot.py
