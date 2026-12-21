from boundary import *
from factorial import contrast


def read(tag):
    return pd.concat([pd.read_parquet(L / f"{tag}{s}.parquet") for s in SEEDS], ignore_index=True)


def macro(df, keys):
    return (
        df.groupby(["date", *keys])
        .mean(numeric_only=True)
        .groupby(keys)
        .mean()
        .drop(columns=["seed"], errors="ignore")
    )


def summarize(split):
    x = read(split)
    for a in ["R", "T"]:
        z = x[a + "C"]
        x[a + "P"] = (z - (z.shift() + z.shift(-1)) / 2).where(x.ms.between(40, 980))
    avg = macro(x, ["model", "ms"])
    avg.to_csv(split + "_curve.csv", float_format="%.9g")
    print(
        split,
        avg.RP.unstack()
        .loc[:, [40, 60, 80, 100, 140, 160, 180, 300, 320, 340, 500, 620, 640, 660]]
        .round(2),
    )

    def paired(df, cols, key, tag):
        groups = {
            n: g.set_index(["date", "flight", "seed", key])[cols] for n, g in df.groupby("model")
        }
        diff = {n: q - groups["W"] for n, q in groups.items() if n != "W"}
        contrast(pd.concat(diff, names=["model"]), ["model", key], split + tag)

    paired(x[x.ms.between(40, 980)], ["RP", "TP"], "ms", "_peak")
    paired(x, ["RC", "TC", "speed", "p", "q", "rate"], "ms", "_change")
    cols = ["speed", "rate", "p", "q", "RC", "TC", "Ratt", "Tatt"]
    bands = []
    for k, (lo, hi) in m.bands.items():
        t = x[x.ms.between((lo + 1) * 20, hi * 20)].set_index(["model", "date", "flight", "seed"])[
            cols
        ]
        bands.append(
            np.sqrt(t.pow(2).groupby(level=[0, 1, 2, 3]).mean()).reset_index().assign(band=k)
        )
    band = pd.concat(bands)
    macro(band, ["model", "band"]).to_csv(split + "_bands.csv")
    paired(band, cols, "band", "_band")
    # Per-flight seed values preserve the signed decomposition before averaging.
    x.to_csv(split + "_raw.csv.gz", index=False, float_format="%.8g")
    peaks = []
    for n in prefixes[1:]:
        for k in [40, 60, 100, 180, 340, 660]:
            target = k - 20 * int(n[-1])
            for j in [k, target]:
                if j < 20:
                    continue
                for a in "RT":
                    v = avg.loc[n][a + "C"]
                    b = avg.loc["W"][a + "C"]
                    peaks.append(
                        [
                            n,
                            a,
                            k,
                            target,
                            j,
                            v[j],
                            b[j],
                            v.loc[j - 20 : j + 20].idxmax(),
                            b.loc[j - 20 : j + 20].idxmax(),
                            avg.loc[(n, j), a + "P"],
                            avg.loc[("W", j), a + "P"],
                        ]
                    )
    pd.DataFrame(
        peaks,
        columns="model axis origin target at C baseline localMax baselineMax P baselineP".split(),
    ).to_csv(split + "_location.csv", index=False)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        summarize(split)
    if "dev" in sys.argv:
        z = read("layers")
        macro(z, ["dilation", "ms"]).to_csv("layers.csv")
        z.to_csv("layers_raw.csv.gz", index=False, float_format="%.8g")
