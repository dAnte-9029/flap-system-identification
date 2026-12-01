"""Measure the trained head's own correction and remove its dense history input."""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from dense_head import AB, AB_PHASE, B, CONTROL, LEADS, build
from phase_combination import HERE, Predictor, data, fit
from analyze import FIG, OUT, plt, select_window, strata


@torch.inference_mode()
def inspect(phase):
    fit.gpu()
    b, frame = data("dev")
    args = fit.input_args(b)
    obs = b["y"][:, 26:26+LEADS, 5:]
    tags, amplitude, jump = strata(frame, b["y"][:, :26], b["y"][:, 26:])
    primary = np.flatnonzero(frame.scope.eq("new_mission"))
    coarse = build(CONTROL).cuda().eval()
    results, costs = [], []
    models = (AB_PHASE,) if phase else (B, AB, CONTROL)
    for arm in models:
        for seed in fit.SEEDS:
            path = HERE / "weights" / f"{arm}_{seed}_8000.pt"
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model = Predictor(build(arm), "P2" if phase else "P0").cuda().eval()
            model.net.load_state_dict(ck["network"])
            h, tape = model.encode_inputs(*args)
            base = torch.cat([model.net.baseline(x,u) for x,u in zip(h.split(256),tape.split(256))])
            raw = base[:, :LEADS, 5:]*model.ys[5:]+model.ym[5:]
            delta = model.net.correction(model.net.waveform(h), base)*model.ys[5:]
            tapped = model.net.correction(coarse.waveform(h), base)*model.ys[5:]
            if arm == CONTROL:
                torch.testing.assert_close(delta, tapped, rtol=0, atol=0)
            pred = np.load(HERE / "predictions" / f"{arm}_{seed}.npy", mmap_mode="r")
            np.testing.assert_allclose((raw+delta).cpu(), pred[:, :LEADS, 5:], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose((base[:, LEADS:]*model.ys+model.ym).cpu(), pred[:, LEADS:], atol=1e-5, rtol=1e-5)
            altered = [x[:8].clone() for x in args]
            altered[2][:, 26+5:] += .35
            np.testing.assert_allclose(model(*altered).cpu()[:, :5], pred[:8,:5], rtol=2e-6, atol=2e-6)
            raw, delta, tapped = [x.cpu().numpy() for x in (raw, delta, tapped)]
            np.savez_compressed(HERE / "predictions" / f"{arm}_{seed}_correction.npz",
                                base=raw, delta=delta, with_taps=tapped)
            groups = frame.groupby(["scope", "date", "flight"]).indices
            for (scope, day, flight), j in groups.items():
                for label in ("all", "ordinary", "large", "abrupt"):
                    ii = j if label=="all" else j[tags[j]==label]
                    if not len(ii):
                        continue
                    target, corr = obs[ii]-raw[ii], delta[ii]
                    for lead, axis in np.ndindex(LEADS,3):
                        e = target[:, lead, axis]
                        d = corr[:, lead, axis]
                        made_coarse = tapped[ii, lead, axis]
                        results.append((arm, seed, scope, day, flight, label, (lead+1)*20, "pqr"[axis], len(ii),
                                        np.sum(e**2), np.sum((e-d)**2), np.sum((e-made_coarse)**2),
                                        np.sum(e*d), np.sum(d**2)))
            if seed == 17 and arm in (AB, AB_PHASE):
                fig, axes = plt.subplots(3, 3, figsize=(11, 7), sharex=True, layout="constrained")
                ms = np.arange(1,LEADS+1)*20
                for panel, tag in zip(axes, ("ordinary", "large", "abrupt")):
                    j = primary[select_window(tags[primary], amplitude[primary], jump[primary], tag)]
                    for k, axis in enumerate("pqr"):
                        ax = panel[k]
                        ax.plot(ms, obs[j,:,k]-raw[j,:,k], marker="o", label="Residual of internal TCN")
                        ax.plot(ms, delta[j,:,k], marker="o", label="Learned correction")
                        ax.plot(ms, tapped[j,:,k], label="Same weights with tap interpolation")
                        ax.set(title=f"{tag}  {axis}", xlabel="Lead (ms)", ylabel="rad/s")
                axes[0,2].legend(fontsize=7)
                fig.savefig(FIG / f"{arm}_direct_correction.png", dpi=160)
                plt.close(fig)
            for _ in range(20):
                model(*[x[:1] for x in args])
            torch.cuda.synchronize()
            elapsed = []
            for _ in range(100):
                start = time.perf_counter_ns()
                model(*[x[:1] for x in args])
                torch.cuda.synchronize()
                elapsed.append((time.perf_counter_ns()-start)/1e6)
            costs.append((arm,seed,sum(v.numel() for v in model.net.parameters()),
                          np.median(elapsed),np.quantile(elapsed,.9)))
    prefix = "dense_phase" if phase else "dense"
    pd.DataFrame(results, columns=("model seed scope date flight stratum ms axis n raw_sse corrected_sse "
                                   "tapped_sse residual_dot delta_sse").split()).to_csv(
        OUT / f"{prefix}_direct_correction.csv.gz", index=False)
    pd.DataFrame(costs, columns="model seed parameters median_ms p90_ms".split()).to_csv(
        OUT / f"{prefix}_runtime.csv", index=False)
    print("checkpoint reconstruction, output scope and prefix checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", action="store_true")
    inspect(parser.parse_args().phase)
