"""Fold-local leave-date-out angular residual probes on frozen V1 archives."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCH = ROOT.parent / "mission_output/archive"
frame = pd.read_csv(ARCH / "train.csv.gz")
motion = np.load(ARCH / "train_y.npy", mmap_mode="r")
rows = []
for fold, held in frame.groupby("fold"):
    history = motion[held.index, :26]
    pred = np.load(ROOT.parent / f"mission_history_v13/predictions/full_17_fold{fold}.npy")
    residual = motion[held.index, 26:, 5:] - pred[:, :, 5:]
    for name, features in [
        ("four_rate", history[:, [0, 10, 20, 24], 5:]),
        ("dense_rate", history[:, :, 5:]),
        ("dense_motion", history),
    ]:
        x = features.reshape(len(held), -1)
        for day, val in held.groupby("date").indices.items():
            fit = held.date.to_numpy() != day
            mu, scale = x[fit].mean(0), x[fit].std(0).clip(1e-4)
            a = (x[fit] - mu) / scale
            b = residual[fit].reshape(fit.sum(), -1)
            offset = b.mean(0)
            coef = np.linalg.solve(a.T @ a + .001 * len(a) * np.eye(a.shape[1]), a.T @ (b-offset))
            correction = (((x[val]-mu)/scale) @ coef + offset).reshape(-1,50,3)
            for flight, idx in held.iloc[val].groupby("flight").indices.items():
                raw = residual[val[idx]]
                error = raw - correction[idx]
                for k in range(50):
                    for axis, letter in enumerate("pqr"):
                        target = raw[:, k, axis].astype(float)
                        rows.append((fold,day,flight,name,k+1,letter,len(idx),target.sum(),
                                     target @ target,np.square(error[:,k,axis]).sum()))
df = pd.DataFrame(rows,columns="fold date flight model lead axis n residual_sum raw_sse corrected_sse".split())
df.to_csv(ROOT/"ridge_by_flight.csv.gz",index=False)
g = df.groupby(["model","axis"])[["raw_sse","corrected_sse","n"]].sum()
print(1-g.corrected_sse/g.raw_sse)
