from model27 import *
import time

d = Data("dev")
cols = m.metrics
names = prior + list(widths)


def short(n):
    return n[-1] if n in widths else n


def table(df):
    t = df.set_index(["date", "flight", "seed", "band"])[cols].astype(float).sort_index()
    assert t.index.is_unique and len(t) == 34 * 3 * 56 and np.isfinite(t.values).all()
    assert set(t.index.droplevel(["seed", "band"])) == set(d.groups)
    return t


def fold_up(t):
    return t.groupby(["date", "seed", "band"]).mean().groupby(["seed", "band"]).mean()


def previous():
    df = pd.read_csv(v23 / "effects_groups.csv.gz", dtype={"band": str})
    result = {n: table(df[df.model == n]) for n in prior}
    for n, g in result.items():
        y = np.load(path(n, 17).with_suffix(".npy"), mmap_mode="r")
        assert y.shape == d.y[:, 26:].shape
        key, ix = next(iter(d.groups.items()))
        mask = np.zeros(len(y), bool)
        mask[ix] = True
        z = d.score(y, n, 17, mask=mask).set_index("band")[cols]
        err = (z - g.loc[(*key, 17)]).abs().values.max()
        assert err < 1e-8
        print("V23 spot check", n, err)
    return result


@torch.inference_mode()
def measure(n, s):
    r = restore(n, s)
    params = sum(p.numel() for p in r.net.parameters())
    assert params == counts[n]
    x = raw(d, np.linspace(0, len(d.r) - 1, 50, dtype=int), "cpu")
    err = prefix(r, x)
    args = encode(r, x)
    y = r.net(*args)
    assert torch.equal(y[:, 24:], r.net.base(*args[:2])[:, 24:])
    one = [a[:1] for a in x]
    timing = []
    for _ in range(120):
        start = time.perf_counter_ns()
        physical(r, one)
        timing.append((time.perf_counter_ns() - start) / 1e6)
    p = path(n, s)
    log = pd.read_csv(p.with_suffix(".csv")) if p.with_suffix(".csv").exists() else None
    seconds = None if log is None else log.seconds.iloc[-1]
    if n in widths:
        assert log.step.iloc[-1] == 8000 and np.isfinite(log.l2).all()
        assert checkpoint(p)["sample_sha"] == checkpoint(path("W", s))["sample_sha"]
    return [
        short(n),
        s,
        p.relative_to(old.trees),
        8000,
        params,
        seconds,
        *np.percentile(timing[20:], [50, 95]),
        err,
        0,
    ]


def main():
    data = previous()
    for n in widths:
        scores = []
        for s in SEEDS:
            y = np.load(path(n, s).with_suffix(".npy"))
            assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
            scores.append(d.score(y, n, s))
        data[short(n)] = table(pd.concat(scores))
    assert all(t.index.equals(data["F"].index) for t in data.values())
    stats = {n: fold_up(t).groupby("band").mean() for n, t in data.items()}
    curves = pd.concat(stats, names=["model"])
    curves.to_csv("curves.csv", float_format="%.10g")
    pairs = "A-F B-F C-F A-F4 B-A C-B C-WH".split()
    diffs = []
    for pair in pairs:
        a, b = pair.split("-")
        seed = fold_up(data[a] - data[b])
        avg = seed.groupby("band").mean()
        assert np.max(abs(avg - (stats[a] - stats[b])).values) < 1e-12
        for k in [
            "20-100",
            "120-200",
            "220-500",
            "all",
            "20",
            "100",
            "180",
            "340",
            "480",
            "500",
            "520",
        ]:
            for col in cols:
                v = seed.xs(k, level="band")[col].loc[list(SEEDS)]
                diffs.append(
                    [
                        pair,
                        k,
                        col,
                        avg.loc[k, col],
                        100 * avg.loc[k, col] / stats[b].loc[k, col],
                        *v,
                        int((v > 0).sum()),
                    ]
                )
    pd.DataFrame(
        diffs, columns="pair band metric delta percent seed17 seed23 seed42 positive".split()
    ).to_csv("deltas.csv", index=False, float_format="%.10g")
    members = pd.DataFrame(
        [measure(n, s) for i, s in enumerate(SEEDS) for n in names[i:] + names[:i]],
        columns="model seed weights steps parameters training_s median_ms p95_ms prefix tail".split(),
    )
    members.to_csv("members.csv", index=False)
    rows = []
    for n, t in stats.items():
        cost = members[members.model == n]
        rows.append(
            [
                n,
                cost.parameters.iloc[0],
                *t.loc["20-100", ["speed", "rate", "vD"]],
                *t.loc["120-200", ["p", "q", "r"]],
                *t.loc["all", ["speed", "rate", "position"]],
                cost.median_ms.median(),
                cost.p95_ms.median(),
            ]
        )
    out = pd.DataFrame(
        rows,
        columns="model parameters speed_20 rate_20 vD_20 p_120 q_120 r_120 speed_all rate_all position_all median_ms p95_ms".split(),
    )
    out.to_csv("main.csv", index=False, float_format="%.10g")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
