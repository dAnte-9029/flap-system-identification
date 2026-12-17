from application import metadata
from mission21 import *


def conditions(d, f0):
    _, phase = metadata(d)
    freq = phase[:, :26, 1]
    y = d.y[:, :26]
    x = y[:, :, 5:8].astype(float)
    h = x - x.mean(1, keepdims=True)
    q = np.exp(0.04j * np.pi * freq[:, -1:] * np.arange(26))
    return pd.DataFrame(
        dict(
            hz=freq[:, -1],
            deviation=abs(freq[:, -1] - f0),
            frequency_change=np.sqrt(np.mean(np.diff(freq, axis=1) ** 2, 1)),
            harmonic=np.linalg.norm((h * q[:, :, None]).mean(1), axis=1),
            angular_change=np.linalg.norm(np.diff(x, axis=1), axis=2).mean(1),
            roll=abs(y[:, -1, 0]),
            reference=np.linalg.norm(np.ptp(d.u[:, 26:], 1), axis=1),
            maneuver=np.linalg.norm(x, axis=2).mean(1),
        )
    )


def run(names):
    t, d = Data("train"), Data("dev")
    f0 = t.phase[:, 1].mean(dtype=float)
    limits = conditions(t, f0).quantile([1 / 3, 2 / 3])
    limits.to_csv("limits.csv")
    a = conditions(d, f0)
    a.to_csv(L / "features.csv", index=False)
    groups = {}
    for col in a:
        levels = np.searchsorted(limits[col], a[col])
        for j in range(3):
            groups[col, j] = [i[levels[i] == j] for i in d.groups.values() if (levels[i] == j).any()]
    results = []
    for s in SEEDS:
        p0, p1 = d.pred("B0", s), d.pred("B1", s)
        for name in names:
            p = blends(p0, p1)[int(name[1])] if name.startswith("B") else d.pred(name, s)
            e = (p - d.y[:, 26:]) ** 2
            e = np.concatenate(
                [e, e[:, :, 2:5].sum(2, keepdims=True), e[:, :, 5:].sum(2, keepdims=True)], 2
            )
            for b, (lo, hi) in bands.items():
                mse = e[:, lo:hi].mean(1, dtype=float)
                for (col, j), groupset in groups.items():
                    vals = np.stack([np.sqrt(mse[i].mean(0)) for i in groupset])
                    dates = d.r.date.to_numpy()[[i[0] for i in groupset]]
                    m = np.mean([vals[dates == v].mean(0) for v in np.unique(dates)], 0)
                    results.append(
                        [name, s, b, col, j, sum(map(len, groupset)), len(dates), len(set(dates)), *m]
                    )
    pd.DataFrame(
        results,
        columns=[
            "model",
            "seed",
            "band",
            "factor",
            "level",
            "n",
            "flights",
            "dates",
            *AXES,
            "speed",
            "rate",
        ],
    ).to_csv("conditions.csv.gz", index=False)


if __name__ == "__main__":
    run(sys.argv[1:])
