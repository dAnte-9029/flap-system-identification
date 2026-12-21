from core26 import *

d = Data("dev")
codes = flight_codes(d)
files = []
learning = []
for i, (s, n) in enumerate(jobs):
    p = path(n, s)
    c = checkpoint(p)
    g = c["norms"].numpy()
    assert (
        np.isfinite(g).all()
        and g[:2].min() > 0
        and g[2, 0] == 0
        and g[2, 1:].max() > 0
        and g.shape == (3, 8000)
    )
    log = pd.read_csv(p.with_suffix(".csv"))[["step", "l2", "seconds", "lr"]].copy()
    assert log.step.tolist() == list(range(800, 8001, 800))
    log["model"] = n
    log["seed"] = s
    for key, row in zip(["base", "local"], g[:2].reshape(2, 10, 800)):
        log[key + "_mean"] = row.mean(1)
        log[key + "_max"] = row.max(1)
        log[key + "_clips"] = (row > 1).sum(1)
    log["psi_grad_mean"] = g[2].reshape(10, 800).mean(1)
    log["psi_grad_max"] = g[2].reshape(10, 800).max(1)
    log["psi_nonzero"] = (g[2].reshape(10, 800) > 0).sum(1)
    learning.append(log)
    files.append(
        [
            n,
            float(c["network"]["read.0.weight"][:, 71:].norm()),
            s,
            i % 2,
            c["step"],
            c["resumed"],
            log.seconds.iloc[-1],
            c["sample_sha"],
            digest(p),
            digest(pred(n, s)),
        ]
    )
pd.concat(learning).to_csv("learning.csv", index=False)
pd.DataFrame(
    files, columns="model psi_norm seed gpu steps resumed seconds sampler weight prediction".split()
).to_csv("artifacts.csv", index=False)
cols = m.AXES + ["speed", "rate", "closure_roll", "closure_pitch", "p2", "q2"]
tab = (
    pd.read_csv("effects_groups.csv.gz", dtype={"band": str})
    .set_index(["model", "seed", "date", "flight", "band"])[cols]
    .sort_index()
)
ranges = {**m.bands, **m.leads}
rows = []
for s in SEEDS:
    for n in models:
        y = np.load(pred(n, s))
        maxerr = np.zeros(len(cols))
        for (date, flight), ix in d.groups.items():
            whole = np.concatenate([d.y[ix, 25:26], y[ix]], 1).astype(float)
            phi, theta, _, _, _, p, q, r = whole.transpose(2, 0, 1)
            rates = np.stack(
                [
                    p + (q * np.sin(phi) + r * np.cos(phi)) * np.sin(theta) / np.cos(theta),
                    q * np.cos(phi) - r * np.sin(phi),
                ],
                2,
            )
            residual = np.diff(whole[:, :, :2], axis=1) - 0.01 * (rates[:, 1:] + rates[:, :-1])
            err = ((whole[:, 1:] - d.y[ix, 26:]) ** 2).mean(0)
            a = np.column_stack(
                [err, err[:, 2:5].sum(1), err[:, 5:].sum(1), (residual**2).mean(0)]
            )
            v = np.stack([a[i:j].mean(0) for i, j in ranges.values()])
            measured = np.column_stack([np.sqrt(v), v[:, 5:7]])
            ref = tab.loc[(n, s, date, codes[flight])].loc[list(ranges)].values
            maxerr = np.maximum(maxerr, abs(ref - measured).max(0))
        print(n, s, maxerr.max(), flush=True)
        assert maxerr[:10].max() < 2e-6 and maxerr[10:12].max() < 1e-6 and maxerr[12:].max() < 1e-9
        rows.append([n, s, *maxerr])
pd.DataFrame(rows, columns=["model", "seed", *cols]).to_csv("independent.csv", index=False)
for stem, k in [("effects", ["band"]), ("beats", ["beat", "axis"])]:
    a = pd.read_csv(stem + "_groups.csv.gz").set_index(["model", "date", "flight", "seed", *k])
    t = pd.read_csv(stem + ".csv.gz").set_index(["term", *k, "metric"])["mean"]
    b = (a.loc["S4d"] - a.loc["S24d"]) - (a.loc["F4d"] - a.loc["F24d"])
    v = b.groupby(["date", *k]).mean().groupby(k).mean()
    delta = abs(v - t.loc["J_matched"].unstack()).values.max()
    print(stem, delta)
    assert delta < 1e-8
