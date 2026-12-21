from model28 import *
import time

d = Data("dev")
cols = m.metrics
names = prior + list(sizes)


def table(df):
    t = df.set_index(["date", "flight", "seed", "band"])[cols].astype(float).sort_index()
    assert t.index.is_unique and len(t) == 34 * 3 * 56 and np.isfinite(t.values).all()
    assert set(t.index.droplevel(["seed", "band"])) == set(d.groups)
    return t


def fold_up(t):
    return t.groupby(["date", "seed", "band"]).mean().groupby(["seed", "band"]).mean()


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
    if n in sizes:
        assert log.step.iloc[-1] == 8000 and np.isfinite(log.l2).all()
        assert checkpoint(p)["sample_sha"] == checkpoint(path("W", s))["sample_sha"]
    return [
        n,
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
    data = {}
    for n in names:
        scores = []
        for s in SEEDS:
            y = np.load(path(n, s).with_suffix(".npy"))
            assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
            scores.append(d.score(y, n, s))
        data[n] = table(pd.concat(scores))
    assert all(t.index.equals(data["F"].index) for t in data.values())
    stats = {n: fold_up(t).groupby("band").mean() for n, t in data.items()}
    curves = pd.concat(stats, names=["model"])
    curves.to_csv("curves.csv", float_format="%.10g")
    for n, target in zip(prior, [.131633, .144238, .146168]):
        assert abs(stats[n].loc["20-100", "speed"] - target) < 1e-6
    pairs = [(n, ref) for n in sizes for ref in prior] + [("B-V4", "B-V24")]
    diffs = []
    for a, b in pairs:
        pair = f"{a} - {b}"
        seed = fold_up(data[a] - data[b])
        avg = seed.groupby("band").mean()
        assert np.max(abs(avg - (stats[a] - stats[b])).values) < 1e-12
        for k in [
            "20-100",
            "120-200",
            "220-500",
            "all",
            "20",
            "40",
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
                t.loc["20", "speed"],
                t.loc["40", "speed"],
                *t.loc["20-100", ["speed", "v_frame_x", "v_frame_y", "vD", "rate"]],
                t.loc["120-200", "speed"],
                t.loc["220-500", "speed"],
                *t.loc["120-200", ["p", "q", "r"]],
                *t.loc["all", ["speed", "rate", "position"]],
                cost.training_s.mean(),
                cost.median_ms.median(),
                cost.p95_ms.median(),
            ]
        )
    out = pd.DataFrame(
        rows,
        columns="model parameters speed_20ms speed_40ms speed_20 x_20 y_20 vD_20 rate_20 speed_120 speed_220 p_120 q_120 r_120 speed_all rate_all position_all training_s median_ms p95_ms".split(),
    )
    out.to_csv("main.csv", index=False, float_format="%.10g")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
