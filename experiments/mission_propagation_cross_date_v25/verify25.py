from core25 import *
import platform, matplotlib, fit21, beats, scores, final_model, baselines

d = Data("train")
files = []
learning = []
for i, (f, s, n) in enumerate(jobs):
    p = path(n, s, f)
    c = checkpoint(p)
    g = c["norms"].numpy()
    assert np.isfinite(g).all() and g.min() > 0 and g.shape == (2, 8000)
    log = pd.read_csv(p.with_suffix(".csv"))[["step", "l2", "seconds", "lr"]].copy()
    assert log.step.tolist() == list(range(800, 8001, 800))
    log["model"] = n
    log["fold"] = f
    log["seed"] = s
    for key, row in zip(["base", "local"], g.reshape(2, 10, 800)):
        log[key + "_mean"] = row.mean(1)
        log[key + "_max"] = row.max(1)
        log[key + "_clips"] = (row > 1).sum(1)
    learning.append(log)
    files.append(
        [
            n,
            f,
            s,
            i % 2,
            c["step"],
            c["resumed"],
            log.seconds.iloc[-1],
            c["sample_sha"],
            digest(p),
            digest(pred(n, s, f)),
        ]
    )
pd.concat(learning).to_csv("learning.csv", index=False)
pd.DataFrame(
    files, columns="model fold seed gpu steps resumed seconds sampler weight prediction".split()
).to_csv("artifacts.csv", index=False)
with open("environment.txt", "w") as out:
    print(
        sys.executable,
        platform.python_version(),
        "torch",
        torch.__version__,
        "numpy",
        np.__version__,
        "pandas",
        pd.__version__,
        "matplotlib",
        matplotlib.__version__,
        file=out,
    )
    for mod in (net, m, old, prev, v24, fit21, beats, scores, final_model, baselines):
        print(Path(mod.__file__).relative_to(ROOT.parent), file=out)
    for gpu in [0, 1]:
        print((L / f"gpu{gpu}.log").read_text().splitlines()[0], file=out)

# Reconstruct by ordered held-date keys, independently of the fold scatter.
cols = m.AXES + ["speed", "rate", "closure_roll", "closure_pitch", "p2", "q2"]
tab = (
    pd.read_csv("effects_groups.csv.gz", dtype={"band": str})
    .set_index(["model", "seed", "date", "flight", "band"])[cols]
    .sort_index()
)
keys = ["key", "idx", "t_us", "date", "flight"]
order = pd.MultiIndex.from_frame(d.r[keys])
ranges = {**m.bands, **m.leads}
rows = []
for s in SEEDS:
    for n in models:
        chunks = []
        idx = []
        for f, a in folds.iterrows():
            idx.append(d.r[d.r.date.isin(a.held_dates.split())][keys])
            chunks.append(np.load(pred(n, s, f)))
        lookup = pd.MultiIndex.from_frame(pd.concat(idx))
        assert lookup.is_unique and len(lookup) == len(order)
        loc = lookup.get_indexer(order)
        assert (loc >= 0).all()
        y = np.concatenate(chunks)[loc]
        assert np.array_equal(y, scatter(d, n, s))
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
            ref = tab.loc[(n, s, date, flight)].loc[list(ranges)].values
            maxerr = np.maximum(maxerr, abs(ref - measured).max(0))
        print(n, s, maxerr.max(), flush=True)
        assert maxerr[:10].max() < 2e-6 and maxerr[10:12].max() < 1e-6 and maxerr[12:].max() < 1e-9
        rows.append([n, s, *maxerr])
pd.DataFrame(rows, columns=["model", "seed", *cols]).to_csv("independent.csv", index=False)
for stem, k in [("effects", ["band"]), ("beats", ["beat", "axis"])]:
    a = pd.read_csv(stem + "_groups.csv.gz").set_index(["model", "date", "flight", "seed", *k])
    t = pd.read_csv(stem + ".csv.gz").set_index(["term", *k, "metric"])["mean"]
    b = (a.loc["S4"] - a.loc["S24"]) - (a.loc["F4"] - a.loc["F"])
    v = b.groupby(["date", *k]).mean().groupby(k).mean()
    delta = abs(v - t.loc["J_advance"].unstack()).values.max()
    print(stem, delta)
    assert delta < 1e-8
