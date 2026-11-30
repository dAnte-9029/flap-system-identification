"""Run the 27 long-supervision additions with the original physical GPU assignments."""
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

def worker(gpu):
    for seed in (17, 29, 43):
        for model in ("mlp", "lstm", "transformer"):
            if physical_gpu(model, seed) != gpu:
                continue
            for arm in ("C1", "C2", "C3"):
                with (OUTPUT / f"{model}_{arm}_{seed}.log").open("a") as log:
                    subprocess.run([sys.executable, "-u", str(SOURCE / "train.py"), model, arm, str(seed),
                                    "100", str(gpu), "144"], stdout=log, stderr=subprocess.STDOUT, check=True)

if __name__ == "__main__":
    for receipt in ("data_ready.json", "interface_check.json"):
        if not (OUTPUT / receipt).exists():
            (OUTPUT / receipt).write_bytes((BASE / receipt).read_bytes())
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, (0, 1)))
