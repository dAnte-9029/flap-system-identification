#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p local
for i in 0 1; do
  (export CUDA_VISIBLE_DEVICES=$i; P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python; while true; do "$P" idle.py; rc=0; "$P" -u fit21.py "$@" || rc=$?; if [[ $rc != 75 ]]; then exit $rc; fi; done) >>local/"$1_$2_$i.log" 2>&1 &
  pid[$i]=$!
done
status=0
for p in "${pid[@]}";do wait "$p" || status=1; done
exit "$status"
