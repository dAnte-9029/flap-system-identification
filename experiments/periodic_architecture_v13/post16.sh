#!/bin/bash
set -eu
cd "$(dirname "$0")"
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
while tmux has-session -t phase13_remaining16 2>/dev/null; do sleep 5; done
test "$(grep -c '^E16,.*done,' results/jobs.csv)" = 18
for stage in score16 verify16 figures16; do
    "$P" -Bu run.py "$stage"
done
