from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parents[2] / "mission-model-finalization-v20/experiments"
V20 = OLD / "mission_final_v20"
L = ROOT / "local"
L.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT.parent / "mission_nearfield_v19/e0"))
from run import evaluate, METRICS, AXES, SEEDS, roster, array

bands = {
    "20-100": (0, 5),
    "120-200": (5, 10),
    "near": (0, 10),
    "220-500": (10, 25),
    "520-1000": (25, 50),
    "all": (0, 50),
    "1000": (49, 50),
}
leads = {str(i * 20): (i - 1, i) for i in range(1, 51)}
metrics = METRICS + ["integrated_velocity_error"]
z = np.clip((np.arange(1, 51) * 20 - 120) / 200, 0, 1)
w = (3 * z * z - 2 * z**3).astype("f4")


class Data:
    def __init__(self, split):
        self.split = split
        r = roster(split)
        if split == "dev":
            r = r.query("scope=='new_mission'")
        assert (len(r), r.date.nunique(), r.flight.nunique()) == (
            (15727, 5, 34) if split == "dev" else (32086, 12, 73)
        )
        self.r = r.reset_index(drop=True)
        for k in ("y", "u", "head", "phase", "pos", "psi"):
            setattr(self, k, array(split + "_" + k)[r.index])
        self.groups = self.r.groupby(["date", "flight"]).indices
        if split == "train":
            assert r.groupby("date").fold.nunique().max() == 1

    def pred(self, name, s):
        frozen = name in ("B0", "B1")
        prefix = V20 / "predictions" if frozen else L
        arm = {"B0": "Full", "B1": "wide"}.get(name, name)
        p = np.empty_like(self.y[:, 26:])
        for f, ii in (
            self.r.groupby("fold").indices.items() if self.split == "train" else [("", slice(None))]
        ):
            suffix = "" if f == "" else f"_fold{f}"
            x = np.load(prefix / f"{arm}_{s}{suffix}.npy")
            assert x.shape == p[ii].shape
            p[ii] = x
        assert np.isfinite(p).all()
        return p

    def score(self, p, name, s, ranges={**bands, **leads}, mask=None):
        rows = []
        for (date, flight), i in self.groups.items():
            if mask is not None:
                i = i[mask[i]]
            if not len(i):
                continue
            m = evaluate(p[i], self.y[i, 25:], self.pos[i], self.psi[i], ranges)
            e = (0.02 * (p[i, :, 2:5] - self.y[i, 26:, 2:5])).cumsum(1)
            for b, (lo, hi) in ranges.items():
                rows.append(
                    (
                        self.split,
                        name,
                        s,
                        date,
                        flight,
                        b,
                        len(i),
                        *m[b],
                        np.sqrt((e[:, lo:hi] ** 2).sum(-1).mean()),
                    )
                )
        return pd.DataFrame(
            rows, columns=["split", "model", "seed", "date", "flight", "band", "n", *metrics]
        )


def reduce(df):
    k = ["split", "model", "band"]
    dates = df.groupby(k + ["seed", "date"])[metrics].mean()
    seeds = dates.groupby(k + ["seed"]).mean()
    return dates, seeds, seeds.groupby(k).mean()


def blends(a, b):
    return (
        a,
        b,
        np.concatenate([a[:, :10], b[:, 10:]], 1),
        a * (1 - w[None, :, None]) + b * w[None, :, None],
        (a + b) / 2,
    )


if __name__ == "__main__":
    rows = []
    corr = []
    for split in ("dev", "train"):
        d = Data(split)
        for s in SEEDS:
            a, b = [d.pred(n, s) for n in ("B0", "B1")]
            for j, p in enumerate(blends(a, b)):
                rows.append(d.score(p, "B" + str(j), s))
            for (date, f), ii in d.groups.items():
                for key, (lo, hi) in bands.items():
                    for ax, sl in [("speed", slice(2, 5)), ("rate", slice(5, 8))]:
                        x, y = [
                            (p[ii, lo:hi, sl] - d.y[ii, 26 + lo : 26 + hi, sl]).astype(float)
                            for p in (a, b)
                        ]
                        q = w[None, lo:hi, None]
                        corr.append(
                            [
                                split,
                                s,
                                date,
                                f,
                                key,
                                ax,
                                np.corrcoef(x.ravel(), y.ravel())[0, 1],
                                *((t * (1 - t) * (x - y) ** 2).sum(-1).mean() for t in (q, 0.5)),
                            ]
                        )
            print(split, s, flush=True)
    df = pd.concat(rows)
    out = reduce(df)[2].xs("all", level="band")[["speed", "rate"]]
    print(out)
    for k, upper in [("dev", [0.33519582, 0.46294316]), ("train", [0.36790651, 0.54020903])]:
        assert (out.loc[k, "B3"].values <= upper).all()
    df.to_parquet(L / "E0.parquet")
    pd.DataFrame(
        corr, columns="split seed date flight band axis corr B3_mse_discount B4_mse_discount".split()
    ).to_csv("complement.csv", index=False)
