"""Synchronized wall time, measured sequentially, no training."""
import csv
import time

import numpy as np
import torch

from checks import setup, build, fixture


def measure(fn):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(100):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1e3)
    return np.percentile(times, [50, 95]), np.mean(times), torch.cuda.max_memory_allocated()


@torch.inference_mode()
def run(name, n):
    start = time.perf_counter()
    net = build(name, "cuda")
    raw = fixture(n)
    features = net.features(*raw)
    pre, _, _ = measure(lambda: net.features(*raw))
    pred, _, _ = measure(lambda: net.predict(features))
    del features
    total, avg, peak = measure(lambda: net(*raw))
    out = net(*raw)
    assert out.shape == (n, 50, 6) and out.isfinite().all()
    serial = dict(TCN=0, SUBNET=50, POEM=0, CT=200)[name]
    row = dict(model=name, batch=n, params=sum(p.numel() for p in net.parameters()),
               forwards=1, serial_transition_or_field=serial)
    for part, values in zip(("pre", "predict", "total"), (pre, pred, total)):
        row.update({f"{part}_{stat}_ms": round(x, 5) for stat, x in zip(("p50", "p95"), values)})
    row.update(windows_s=round(1000*n/avg, 2), peak_MiB=round(peak/2**20, 3),
               elapsed_s=round(time.perf_counter()-start, 3))
    return row


if __name__ == "__main__":
    setup()
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, np.__version__)
    with open("cost.csv", "x", newline="") as f:
        for name in ("TCN", "SUBNET", "POEM", "CT"):
            for n in (1, 8):
                row = run(name, n)
                if name == "TCN" and n == 1:
                    writer = csv.DictWriter(f, row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
