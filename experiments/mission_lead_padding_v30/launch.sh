set -eu
py="$HOME"/anaconda3/envs/flap-train-gpu/bin/python
worker(){
    export CUDA_VISIBLE_DEVICES=$1
    while true; do
        "$py" -B train30.py train && return 0 || code=$?
        if [ "$code" != 75 ]; then return "$code"; fi
        sleep 10
    done
}
worker 0 >>local/gpu0.log 2>&1
