"""Run the 27 long-supervision additions with the original physical GPU assignments."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "periodic_architecture_v3"
BASE = HERE.parents[2] / "periodic-dynamics-architecture-comparison-v3/experiments/periodic_architecture_v3/results"
OUTPUT = HERE / "results"
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(OUTPUT), FLAP_PERIODIC_NATIVE_CACHE=str(BASE / "native"))
sys.path.insert(0, str(SOURCE))
from study import physical_gpu

def worker(gpu, end=144, steps=100, output=OUTPUT):
    for seed in (17, 29, 43):
        for model in ("mlp", "lstm", "transformer"):
            if physical_gpu(model, seed) != gpu:
                continue
            for arm in ("C1", "C2", "C3"):
                with (output / f"{model}_{arm}_{seed}.log").open("a") as log:
                    subprocess.run([sys.executable, "-u", str(SOURCE / "train.py"), model, arm, str(seed),
                                    str(steps), str(gpu), str(end)], env=dict(os.environ, FLAP_PERIODIC_RUN_DIR=str(output)), stdout=log, stderr=subprocess.STDOUT, check=True)

def run(output=OUTPUT, steps=100):
    output.mkdir(parents=True, exist_ok=True)
    for receipt in ("data_ready.json", "interface_check.json"):
        if not (output / receipt).exists():
            (output / receipt).write_bytes((BASE / receipt).read_bytes())
    end = 144
    while True:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(worker, (0, 1), (end, end), (steps, steps), (output, output)))
        stages = list((output / "members").glob(f"*/stage_{end}.json"))
        assert len(stages) == 27
        if all(json.loads(f.read_text())["plateau"] for f in stages):
            (output / "convergence.json").write_text(json.dumps({"budget_epoch": 144, "plateau_epoch": end, "members": 27})+"\n")
            break
        end += 16

if __name__ == "__main__":
    run()
