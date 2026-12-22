"""Table 1 only. Never consumes projection outputs."""
from inputs import np, pd, A, SEEDS


def daily(d, pred, y):
    e = ((pred - y) ** 2).mean(1)
    byflight = pd.DataFrame(e, columns=["p", "q"]).groupby([d.date, d.flight]).mean()
    return byflight.groupby(level=0).mean()


def score():
    d = pd.read_csv("local/d.csv")
    y = np.load("local/labels.npy")
    w = dict(np.load("local/wave.npz"))
    simple = {k: daily(d, w[k] if k != "K" else w[k][:, :, 3:5], y) for k in "TSMK"}
    old = (
        pd.read_csv(A / "summary.csv")
        .query("group=='TS' and part=='fixed'")
        .set_index(["metric", "axis"])
    )
    check = max(abs(simple[k][a].mean() - old.loc[(k, a), "mean"]) for k in "TS" for a in "pq")
    assert check < 1e-8
    print("2A fixed max error", check)
    network = {}
    for s in SEEDS:
        p = {k: np.empty_like(y) for k in ["WD", "F"]}
        for f in range(3):
            with np.load(f"local/{f}_{s}.npz") as arr:
                for k in p:
                    p[k][d.fold == f] = arr[k]
        network[s] = {k: daily(d, v, y) for k, v in p.items()}
    tables = {s: pd.concat(v, axis=1) for s, v in network.items()}
    avg = sum(tables.values()) / 3
    pred = pd.concat([pd.concat(simple, axis=1), avg], axis=1)
    pairs = ["WD-F", "T-M", "S-M", "M-F", "K-F"]

    def differences(p, keys):
        return pd.concat({k: p[k.split("-")[0]] - p[k.split("-")[1]] for k in keys}, axis=1)

    dif = differences(pred, pairs)
    dates = pd.concat([pred, dif], axis=1)
    dates.columns = ["_".join(k) for k in dates.columns]
    dates.insert(0, "fold", d.groupby("date").fold.first())
    dates.to_csv("forecast_days.csv")
    dates.groupby("fold").mean().to_csv("forecast_folds.csv")
    seed = []
    for s, n in tables.items():
        h = pd.concat([pd.concat(simple, axis=1), n], axis=1)
        difs = differences(h, ["WD-F", "M-F", "K-F"])
        for k, v in pd.concat([n, difs], axis=1).items():
            seed.append([s, *k, v.mean()])
    pd.DataFrame(seed, columns=["seed", "metric", "axis", "mean"]).to_csv(
        "forecast_seeds.csv", index=False
    )
    draws = np.random.default_rng(20261222).integers(12, size=(4000, 12))
    rows = []
    for (k, a), v in pred.items():
        rows.append([a, k, v.mean(), np.sqrt(v.mean())])
    pd.DataFrame(rows, columns=["axis", "arm", "mse", "rmse"]).to_csv("forecasts.csv", index=False)
    contrasts = []
    for (k, a), v in dif.items():
        omit = (v.sum() - v) / 11
        contrasts.append(
            [
                a,
                k,
                v.mean(),
                *np.percentile(v.values[draws].mean(1), [2.5, 97.5]),
                (v > 0).sum(),
                omit.min(),
                omit.max(),
            ]
        )
    pd.DataFrame(
        contrasts, columns="axis pair mean lo hi positive_days omit_min omit_max".split()
    ).to_csv("forecast_contrasts.csv", index=False)


if __name__ == "__main__":
    score()
