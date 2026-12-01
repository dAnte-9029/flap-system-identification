"""Verify the combined checkpoint and measure dependence on its phase features."""
import time

import numpy as np
import pandas as pd
import torch

from phase_combination import COMBINED, HERE, combined_model, data, fit
from train_history import HistoryModel

OUT = HERE / "results"


@torch.inference_mode()
def run():
    fit.gpu()
    OUT.mkdir(exist_ok=True)
    b, r = data("dev")
    args = fit.input_args(b)
    measured = b["y"][:, 26:]
    rows, checks = [], []
    for seed in fit.SEEDS:
        ck = torch.load(HERE / "weights" / f"{COMBINED}_{seed}_8000.pt", map_location="cpu", weights_only=False)
        model = combined_model().cuda().eval()
        model.net.load_state_dict(ck["network"])
        arch = np.load(HERE / "predictions" / f"{COMBINED}_{seed}.npy", mmap_mode="r")
        h, tape = model.encode_inputs(*args)
        sample = [x[:8].clone() for x in args]
        sample[2][:, 26+13:] += .35
        np.testing.assert_allclose(model(*sample).cpu()[:, :13], arch[:8,:13], rtol=2e-6, atol=2e-6)
        masked = tape.clone()
        masked[:, :, 3:] = 0
        shifted = tape.clone()
        shifted[:, :, 3:5] *= -1
        for name, branch in (("phase_zero", masked), ("phase_pi_shift", shifted)):
            prediction = torch.cat([model.net(x,t)*model.ys+model.ym
                                    for x,t in zip(h.split(256), branch.split(256))]).cpu().numpy()
            for (scope, day, flight), ii in r.groupby(["scope", "date", "flight"]).indices.items():
                raw = np.mean((measured[ii]-arch[ii])**2, axis=(0, 1), dtype="f8")**.5
                changed = np.mean((measured[ii]-prediction[ii])**2, axis=(0, 1), dtype="f8")**.5
                for axis, j in zip("pqr", (5,6,7)):
                    rows.append((seed, scope, day, flight, name, axis, len(ii), raw[j], changed[j]))
        v1 = HistoryModel("full").cuda().eval()
        zero_tape = tape[:1].clone()
        zero_tape[:, :, 3:] = 0
        functions = {
            "V1_normalized_forward": lambda: v1(h[:1], zero_tape),
            "A_Phase_end_to_end": lambda: model(*[x[:1] for x in args]),
            "innovation_base_10_step_forward": lambda: v1.base(h[:1], zero_tape[:, :10]),
        }
        for label, forward in functions.items():
            for _ in range(20):
                forward()
            torch.cuda.synchronize()
            ms = []
            for _ in range(100):
                t0 = time.perf_counter_ns()
                forward()
                torch.cuda.synchronize()
                ms.append((time.perf_counter_ns()-t0)/1e6)
            checks.append((seed, label, np.median(ms), np.quantile(ms, .9)))
    pd.DataFrame(rows, columns="seed scope date flight intervention axis n trained_rmse intervened_rmse".split()
                 ).to_csv(OUT / "phase_intervention.csv.gz", index=False)
    pd.DataFrame(checks, columns="seed function median_ms p90_ms".split()).to_csv(OUT / "runtime.csv", index=False)
    print("CUDA prefix perturbation passed for all three seeds", flush=True)


if __name__ == "__main__":
    run()
