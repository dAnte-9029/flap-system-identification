#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
finish_seed() {
    local model="$1"
    "$p" -u recover.py "$model" > "logs/${model}_FU_43_resume.log" 2>&1 || return 1
    for variant in RC FC; do
        "$p" -u training.py "$model" "$variant" 43 > "logs/${model}_${variant}_43.log" 2>&1 || return 1
    done
}
finish_seed gru & gru_pid=$!
finish_seed lstm & lstm_pid=$!
wait "$gru_pid"
wait "$lstm_pid"
"$p" -u run.py inventory > logs/inventory.log 2>&1
"$p" -u run.py predict > logs/predict.log 2>&1
"$p" -u run.py matrix > logs/matrix.log 2>&1
"$p" -u independent.py development > logs/check_dev.log 2>&1
