from model30 import *
import time

d = Data("dev")
cols = m.metrics
names = ["WH", *new, "B-V24", "F"]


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
    assert sum(p.numel() for p in r.net.base.parameters()) == (61224 if n in new else 61171)
    x = raw(d, np.linspace(0, len(d.r) - 1, 50, dtype=int), "cpu")
    err = prefix(r, x)
    args = encode(r, x)
    y = r.net(*args)
    assert torch.equal(y[:, 24:], r.net.base(*args[:2])[:, 24:])
    replay = norm = None
    if n in new:
        b, c = r.net.parts(*args)
        assert torch.equal(b, r.net.base(*args[:2]))
        assert not c[:, :, [0, 1, 2, 3, 4, 7]].count_nonzero()
        assert c[:, :, 5:7].count_nonzero()
        norm = r.net.base.base.layers.a.norm().item()
        assert np.isfinite(norm) and norm > 0
        # Compare the restored predictor to the physical predictions saved by fit21.
        ids = np.linspace(0, len(d.r) - 1, 50, dtype=int)
        saved = np.load(path(n, s).with_suffix(".npy"), mmap_mode="r")[ids]
        replay = np.abs(physical(r, x).numpy() - saved).max()
        assert replay < 1e-4
    one = [a[:1] for a in x]
    timing = []
    for _ in range(120):
        start = time.perf_counter_ns()
        physical(r, one)
        timing.append((time.perf_counter_ns() - start) / 1e6)
    p = path(n, s)
    log = pd.read_csv(p.with_suffix(".csv")) if p.with_suffix(".csv").exists() else None
    seconds = None if log is None else log.seconds.iloc[-1]
    if n in new:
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
        err, 0, norm, replay,
    ]


def main():
    scores = {n: [] for n in names}
    for s in SEEDS:
        for n in names:
            y = np.load(path(n, s).with_suffix(".npy"))
            assert y.shape == d.y[:, 26:].shape and np.isfinite(y).all()
            scores[n].append(d.score(y, n, s))
    tables = {n: table(pd.concat(rows)) for n, rows in scores.items()}
    assert all(t.index.equals(tables["F"].index) for t in tables.values())
    data = {}
    for n, t in tables.items():
        by_seed = fold_up(t)
        avg = by_seed.groupby("band").mean()
        data[n] = pd.concat([by_seed, pd.concat({"mean": avg}, names=["seed"])])
    for n, target in zip(prior, [.178218, .132164, .131633]):
        assert abs(data[n].loc[("mean", "20-100"), "speed"] - target) < 1e-6
    results = pd.concat(data, names=["model"])
    results.xs("mean", level="seed").to_csv("curves.csv", float_format="%.10g")
    bands = ["20", "20-100", "120-200", "220-500", "520-1000", "1000", "all"]
    results.loc[results.index.get_level_values("band").isin(bands)].to_csv(
        "main.csv", float_format="%.10g"
    )
    for metric in ("speed", "rate"):
        errors = results.xs(("mean", "20-100"), level=("seed", "band"))[metric]
        for name in new:
            delta = errors[name] - errors["WH"]
            print(name, metric, delta, -100 * delta / (errors["WH"] - errors["B-V24"]))
    pairs = [("WH-T", "WH"), ("WH-TR", "WH-T"), ("WH-TR", "WH")]
    pairs += [(a, b) for a in new for b in ("B-V24", "F")]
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
    measure_all()


def measure_all():
    members = pd.DataFrame(
        [measure(n, s) for i, s in enumerate(SEEDS) for n in names[i:] + names[:i]],
        columns="model seed weights steps parameters training_s median_ms p95_ms prefix tail lead_norm replay_max".split(),
    )
    members.to_csv("members.csv", index=False)


if __name__ == "__main__":
    main()
