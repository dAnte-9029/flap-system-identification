"""Schedule whole seeds on idle devices. Exit 75 means retry after checkpoint."""
import os
import subprocess
import sys
import time
from pathlib import Path

pending = [s for s in (17, 23, 42) if not all(
    Path(f"local/V31-{n}_{s}.{ext}").exists() for n in "ABC" for ext in ("pt", "npy")
)]
running = {}
while pending or running:
    for gpu in ("0", "1"):
        if gpu in running:
            s, p = running[gpu]
            if p.poll() is None:
                continue
            del running[gpu]
            if p.returncode == 75:
                pending.append(s)
            elif p.returncode:
                raise SystemExit(f"seed {s} failed, see local/gpu{gpu}.log")
        if pending and not subprocess.check_output([
            "nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"
        ]).strip():
            s = pending.pop(0)
            with open(f"local/gpu{gpu}.log", "a") as log:
                running[gpu] = (s, subprocess.Popen(
                    [sys.executable, "-B", "train31.py", str(s)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=log, stderr=subprocess.STDOUT))
            print("seed", s, "GPU", gpu, flush=True)
    time.sleep(2)
