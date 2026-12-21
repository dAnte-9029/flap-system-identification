set -eu
py=/home/zn/anaconda3/envs/flap-train-gpu/bin/python
worker(){
    export CUDA_VISIBLE_DEVICES=$1
    while true; do
        "$py" -B train25.py train && return 0 || code=$?
        if [ "$code" != 75 ]; then return "$code"; fi
        sleep 10
    done
}
worker 0 >>local/gpu0.log 2>&1 & p0=$!
worker 1 >>local/gpu1.log 2>&1 & p1=$!
wait "$p0"
wait "$p1"
