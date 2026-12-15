from probes import *

paired.CFG["bootstrap"]["draws"] = 2000
paired.weights.cache_clear()
W, FL, _ = paired.weights(DEV)
assert len(W[-2000:]) == 2000 and len(FL) == 27
COMP = ["vN", "vE", "vD", "q"]


def inference(groups):
    tabs = []
    for family, items in groups.items():
        meta, tensors = zip(*items)
        arr = np.stack(tensors, axis=1)
        tab = paired.describe(DEV, arr.mean(2), arr[0], family)
        tab["consistent"] = (arr[0] * tab.estimate.to_numpy()[:, None] > 0).sum(1)
        tab["stable"] = ((tab.sim_lo > 0) | (tab.sim_hi < 0)) & (tab.consistent == 3)
        tabs.append(
            pd.concat(
                [
                    pd.DataFrame(meta),
                    tab[
                        [
                            "family",
                            "estimate",
                            "lo",
                            "hi",
                            "sim_lo",
                            "sim_hi",
                            "seed17",
                            "seed29",
                            "seed43",
                            "consistent",
                            "stable",
                        ]
                    ],
                ],
                axis=1,
            )
        )
    return pd.concat(tabs, ignore_index=True)


def retention(method):
    a = pd.read_parquet(WORK / (method + ".parquet"))
    assert list(a.columns[7:]) == list(FL)
    y = np.load(WORK / "validation.npy")
    f = windows("validation").flight
    var = {}
    for j, t in enumerate(NAMES):
        df = (
            pd.DataFrame(dict(y=y[:, j], square=y[:, j] ** 2)).groupby(f).mean().loc[FL]
        )
        var[t] = W @ df.square - (W @ df.y) ** 2
        assert min(var[t]) > 0
    # Export individual targets and seed-level R2. Keep flight arrays local.
    v = np.array([var[t][0] for t in a.target])
    res = a.iloc[:, :7].copy()
    res["R2"] = 1 - a.iloc[:, 7:].mean(axis=1) / v
    keys = ["model", "seed", "step", "target"]
    p0 = res.query("probe=='P0'").set_index(keys).R2
    res["extra_R2"] = np.where(
        res.probe == "P2",
        res.R2 - p0.reindex(pd.MultiIndex.from_frame(res[keys])).values,
        np.nan,
    )
    res.to_parquet(OUT / (method + "_seed.parquet"), index=False)
    pool = defaultdict(list)
    vals = {}
    points = []
    for (m, k, feat, p), g in a[a.target.isin(NAMES[:6]) & (a.model != "raw")].groupby(
        ["model", "step", "feature", "probe"]
    ):
        for c, ts in zip(COMP, [["vN"], ["vE"], ["vDc", "vDs"], ["qc", "qs"]]):
            z = np.mean(
                [
                    1
                    - (
                        W
                        @ g[g.target == t].set_index("seed").loc[SEEDS, FL].to_numpy().T
                    )
                    / var[t][:, None]
                    for t in ts
                ],
                0,
            )
            vals[m, k, feat, p, c] = z
    for (m, k, feat, p, c), x in list(vals.items()):
        if p == "P2":
            vals[m, k, feat, "extra", c] = x - vals[m, k, "input", "P0", c]
    for (m, k, feat, p, c), x in vals.items():
        points.append(
            dict(
                model=m,
                step=k,
                feature=feat,
                probe=p,
                axis=c,
                R2=x[0].mean(),
                lo=np.quantile(x[-2000:].mean(1), 0.025),
                hi=np.quantile(x[-2000:].mean(1), 0.975),
            )
        )
        if k != 99 or p not in ["P1", "extra"]:
            continue
        desc = dict(model=m, feature=feat, probe=p, axis=c)
        pool["head" if feat == "head" else "internal"].append(
            (dict(desc, effect="end-start"), x - vals[m, 0, feat, p, c])
        )
        if m.endswith("RC") and feat == "head":
            pool["RC"].append(
                (dict(desc, effect="RC-RU end"), x - vals[m[:-2], 99, feat, p, c])
            )
    pd.DataFrame(points).to_csv(OUT / (method + "_points.csv"), index=False)
    inference(pool).to_csv(OUT / (method + "_tests.csv"), index=False)


if __name__ == "__main__":
    for method in ["ridge", "nl"]:
        retention(method)
