#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
group=$1
if [[ $group != historical_holdout ]]; then
    "$py" -u run.py launch "$group"
fi
"$py" -u replay.py "$group"
"$py" -u stats.py "$group"
echo "completed $group"
