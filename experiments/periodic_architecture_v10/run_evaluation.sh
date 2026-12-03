#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/flap-phase-x-mpl
test -f results/convergence.json
"$py" score_middle.py development
"$py" audit.py matrix
"$py" audit.py replay
"$py" analyze.py development
"$py" score_middle.py historical_holdout
"$py" analyze.py historical_holdout
"$py" report.py
(cd paper && pdflatex -interaction=batchmode -halt-on-error supplement.tex)
"$py" verify_matrix.py
