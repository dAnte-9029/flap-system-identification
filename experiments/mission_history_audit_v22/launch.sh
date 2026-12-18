set -eu
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
worker(){
    export CUDA_VISIBLE_DEVICES=$1
    while true; do
        "$py" -B train22.py train && return 0 || code=$?
        if [ "$code" != 75 ]; then return "$code"; fi
        sleep 10
    done
}
worker 0 & p0=$!
worker 1 & p1=$!
wait "$p0"
wait "$p1"
