"""Recompute vector scores directly in float64 without the V20 metric implementation."""
from mission21 import *


def independent():
    out = []
    summary = pd.read_csv("summary.csv")
    for split in ["dev", "train"]:
        d = Data(split)
        assert not d.r.duplicated(["key", "idx"]).any()
        truth = d.y[:, 26:]
        for s in SEEDS:
            a, b = d.pred("B0", s), d.pred("B1", s)
            for n in summary[summary.split == split].model.unique():
                if n.startswith("B"):
                    z = np.clip((np.arange(1, 51) - 6) / 10, 0, 1)
                    g = [
                        0,
                        1,
                        (np.arange(50) >= 10)[None, :, None],
                        (z * z * (3 - 2 * z))[None, :, None],
                        0.5,
                    ][int(n[1])]
                    p = a.astype(float) + (b.astype(float) - a) * g
                else:
                    p = d.pred(n, s)
                err = (p.astype(float) - truth) ** 2
                for band, (i, j) in bands.items():
                    mse = err[:, i:j].mean(1)
                    val = np.column_stack([mse, mse[:, 2:5].sum(1), mse[:, 5:].sum(1)])
                    byday = {}
                    for (day, flight), idx in d.groups.items():
                        byday.setdefault(day, []).append(np.sqrt(val[idx].mean(0)))
                    out.append([split, n, s, band, *np.mean([np.mean(g, 0) for g in byday.values()], 0)])
    cols = AXES + ["speed", "rate"]
    keys = ["split", "model", "band"]
    result = pd.DataFrame(out, columns=["split", "model", "seed", "band", *cols])
    ref = pd.read_csv("seeds.csv")
    idx = keys + ["seed"]
    diff = result.set_index(idx)[cols] - ref[ref.band.isin(bands)].set_index(idx)[cols]
    assert diff.notna().all().all() and diff.abs().max().max() < 2e-6
    diff.abs().groupby(["split", "model"]).max().to_csv("independent_max.csv")
    print("Maximum absolute RMSE difference", diff.abs().max().max())


if __name__ == "__main__":
    independent()
