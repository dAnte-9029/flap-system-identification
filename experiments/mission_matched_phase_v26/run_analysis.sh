set -eu
P="$HOME/anaconda3/envs/flap-train-gpu/bin/python"
"$P" -u analysis26.py effects >local/effects.log & a=$!
"$P" -u analysis26.py beats >local/beats.log & b=$!
wait "$a"
wait "$b"
"$P" -u verify26.py >local/verify.log
