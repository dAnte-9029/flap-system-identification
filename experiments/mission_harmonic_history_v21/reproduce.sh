#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
P=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
core=(M4_T2 M5_T2 M2_T2 M3_T2 M6_T2 M7_T2 M4_T1 M5_T1)
extra=(M4_T3 M5_T3 M8_T2 M9_T2 M10_T2 M11_T2 M12H_T2 M12L_T2 M6_T1 M7_T1 M2_T1 M3_T1)
gate=(M13_T1 M13_T3 M14_T1 M14_T3 M14M10_T1 M14M10_T3)
controls=(M14M4_T3 M14Reverse_T3 M14M7_T3 M14FixedDelta_T3 M14FixedRead_T3 M14M2_T3)
folds=(M14M10_T3 M14M4_T3 M14Reverse_T3 M14M7_T3 M14_T3 M14FixedDelta_T3 M14FixedRead_T3 M14M2_T3)
models=("${core[@]}" "${extra[@]}" "${gate[@]}" "${controls[@]}")
final=M14M10_T3
if [[ ${1:-all} == all ]]; then
    "$P" check_contract.py
    "$P" mission21.py
    "$P" ridge.py
    bash dual.sh dev "${core[@]}"
    bash dual.sh dev "${extra[@]}"
    bash dual.sh dev "${gate[@]}"
    bash dual.sh dev "${controls[@]}"
    bash dual.sh fold "${folds[@]}"
fi
for m in "${folds[@]}";do
    for s in 17 23 42;do
        for f in 0 1 2;do test -s "local/${m}_${s}_fold${f}.npy"; done
    done
done
"$P" scores.py "$final" "${models[@]}"
"$P" independent.py
"$P" replay_final.py
"$P" frozen_cost.py
"$P" inventory.py B0 B1 "${models[@]}"
"$P" verify.py B0 B1 "${models[@]}"
"$P" strata.py B0 B1 B2 B3 B4 "${models[@]}"
"$P" application.py B0 B1 "$final"
"$P" paper.py "$final"
"$P" tables.py
