from model29 import *
import time

d = Data("dev")
cols = m.metrics
names = prior + list(narrow)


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
    assert sum(p.numel() for p in r.net.base.parameters()) == (24211 if n in narrow else 61171)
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
    if n in narrow:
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
    scores = {n: [] for n in names}
    tails = {}
    for s in SEEDS:
        preds = {}
        for n in names:
            y = np.load(path(n, s).with_suffix(".npy"))
            assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
            scores[n].append(d.score(y, n, s))
            preds[n] = y[:, 24:]
        for a, b in (prior, narrow):
            diff = np.abs(preds[a] - preds[b]).max()
            tails[a, s] = tails[b, s] = diff
            print(a, b, s, diff, flush=True)

    tables = {n: table(pd.concat(rows)) for n, rows in scores.items()}
    assert all(t.index.equals(tables["F"].index) for t in tables.values())
    data = {}
    for n, t in tables.items():
        by_seed = fold_up(t)
        avg = by_seed.groupby("band").mean()
        data[n] = pd.concat([by_seed, pd.concat({"mean": avg}, names=["seed"])])
    for n, target in zip(prior, [.131633, .132164]):
        assert abs(data[n].loc[("mean", "20-100"), "speed"] - target) < 1e-6
        np.testing.assert_allclose(data[n].loc[("mean", "520-1000"), ["speed", "rate"]],
                                   [.421373, .487892], atol=1e-6, rtol=0)
    results = pd.concat(data, names=["model"])
    results.xs("mean", level="seed").to_csv("curves.csv", float_format="%.10g")
    bands = ["520-1000", "1000", "20-100", "120-200", "220-500", "all"]
    results.loc[results.index.get_level_values("band").isin(bands)].to_csv(
        "main.csv", float_format="%.10g"
    )
    pairs = [("F-32", "F"), ("B-V24-32", "B-V24"), ("B-V24", "F"),
             ("B-V24-32", "F-32"), ("F-32", "B-V24"), ("B-V24-32", "F")]
    keep = bands + "100 180 340 480 500 520 660".split()
    diffs = {}
    for a, b in pairs:
        df = pd.concat([data[a].stack(), data[b].stack()], axis=1, keys=["left", "right"])
        df.index.names = ["seed", "band", "metric"]
        df = df.loc[df.index.get_level_values("band").isin(keep)].copy()
        df["delta"] = df.left - df.right
        df["percent"] = 100 * df.delta / df.right
        df["direction"] = np.sign(df.delta).astype(int)
        diffs[f"{a} - {b}"] = df
    pd.concat(diffs, names=["pair"]).to_csv("deltas.csv", float_format="%.10g")
    members = pd.DataFrame(
        [measure(n, s) for i, s in enumerate(SEEDS) for n in names[i:] + names[:i]],
        columns="model seed weights steps parameters training_s median_ms p95_ms prefix tail".split(),
    )
    members["same_width_max"] = [tails[r.model, r.seed] for r in members.itertuples()]
    members.to_csv("members.csv", index=False)


if __name__ == "__main__":
    main()
