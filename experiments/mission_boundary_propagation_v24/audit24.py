from core24 import *
from factorial import contrast
from data import fit_stats
import platform, matplotlib, fit21
import baselines, final_model

print(
    platform.python_version(),
    torch.__version__,
    np.__version__,
    pd.__version__,
    matplotlib.__version__,
)
for module in (net, fit21, baselines, final_model, prev, old, m):
    print(module.__file__)
    assert Path(module.__file__).resolve().is_relative_to(ROOT24.parent)
rows = []
for split in ["dev", "train"]:
    d = Data(split)
    if split == "train":
        b = dict(y=d.y, u=d.u, phase=v16.grid_phase(d.r), extra=np.zeros((len(d.r), 76, 2), "f4"))
        stats = fit_stats(b)
        clock, _ = v16.fit_clock(b, d.r)
        ref = checkpoint(path("W", 17))
        print(
            "stats/clock",
            max(np.max(abs(np.array(stats[k]) - ref["stats"][k])) for k in stats),
            max(abs(clock[k] - ref["clock"][k]) for k in clock),
        )
    rawtable = pd.concat([pd.read_parquet(L / f"{split}{s}.parquet") for s in SEEDS])
    if split == "train":
        groups = rawtable.merge(d.r[["date", "flight", "fold"]].drop_duplicates(), validate="m:1")
        groups.groupby(["fold", "model", "ms", "date"])[["RC", "TC"]].mean().groupby(
            ["fold", "model", "ms"]
        ).mean().to_csv("folds.csv")
    else:
        q = rawtable.query("model in ['F','F4']").set_index(
            ["model", "date", "flight", "seed", "ms"]
        )
        cols = ["Rstep", "Rint", "RC", "RD", "Rcross", "Tstep", "Tint", "TC", "TD", "Tcross"]
        change = q.loc["F4", cols] - q.loc["F", cols]
        contrast(change, ["ms"], "F4_minus_F")
    for s in SEEDS:
        for n in ["W", "F", "F4", "truth"] if split == "dev" else ["W", "truth"]:
            if n == "truth" and s != 17:
                continue
            y = (
                d.y[:, 26:]
                if n == "truth"
                else d.pred("B1", s)
                if n == "W"
                else np.load(pred(n, s))
            )
            y = np.concatenate([d.y[:, 25:26], y], 1).astype(float)
            phi, theta, _, _, _, p, q, r = y.transpose(2, 0, 1)
            rates = np.stack(
                [
                    p + (q * np.sin(phi) + r * np.cos(phi)) * np.sin(theta) / np.cos(theta),
                    q * np.cos(phi) - r * np.sin(phi),
                ],
                2,
            )
            step = (y[:, 1:, :2] - y[:, :-1, :2]) * 1000
            integ = 10 * (rates[:, 1:] + rates[:, :-1])
            signed = step - integ
            np.savez(L / f"{split}_{n}_{s}_signed.npz", step=step, integral=integ, residual=signed)
            df = (
                rawtable[(rawtable.seed == s) & (rawtable.model == ("W" if n == "truth" else n))]
                .set_index(["date", "flight", "ms"])
                .sort_index()
            )
            cols = ["trueR", "trueT"] if n == "truth" else ["RC", "TC"]
            err = max(
                abs(np.sqrt(np.mean(signed[ix] ** 2, 0)) - df.loc[key, cols].values).max()
                for key, ix in d.groups.items()
            )
            assert err < 0.001
            rows.append([split, s, n, err])
pd.DataFrame(rows, columns="split seed model closure_mrad".split()).to_csv(
    "kinematic.csv", index=False
)
pd.concat([pd.read_csv(L / f"{split}{s}.csv") for split in ["dev", "train"] for s in SEEDS]).to_csv(
    "boundary_checks.csv", index=False
)
for name, keys in [("effects", ["band"]), ("beats", ["beat", "axis"])]:
    raw = pd.read_csv(name + "_groups.csv.gz").set_index(["model", "date", "flight", "seed", *keys])
    group = lambda x: x.groupby(["date", *keys]).mean().groupby(keys).mean()
    a = group(raw.loc["S4"] - raw.loc["S24"]) - group(raw.loc["F4"] - raw.loc["F"])
    b = group(raw.loc["WD4"] - raw.loc["WD"]) - group(raw.loc["S4"] - raw.loc["S24"])
    table = pd.read_csv(name + ".csv.gz").set_index(["term", *keys, "metric"])["mean"]
    for key, z in (("J_advance", a), ("J_static", b), ("J_total", a + b)):
        error = (z - table.loc[key].unstack()).abs().values.max()
        assert error < 1e-8
        print(name, key, error)
