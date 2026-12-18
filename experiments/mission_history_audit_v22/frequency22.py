from audit22 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def peak(x, y):
    j = y.argmax()
    a = b = j
    while a > 0 and y[a - 1] >= 0.9 * y[j]:
        a -= 1
    while b + 1 < len(x) and y[b + 1] >= 0.9 * y[j]:
        b += 1
    return x[j], y[j], x[a], x[b]


def curves():
    d = Data("dev")
    cuts = pd.read_csv(V / "limits.csv").hz.to_numpy()
    np.testing.assert_allclose(cuts, np.quantile(Data("train").phase[:, 1], [1 / 3, 2 / 3]))
    group = np.searchsorted(cuts, d.phase[:, 1])
    cyc = np.load(L22 / "cycles.npy")
    grid = np.arange(5, 96) / 40
    assert grid[0] >= cyc[:, 0].max() and grid[-1] <= cyc[:, -1].min()
    ms = np.arange(20, 1001, 20)
    i = np.arange(len(group))[:, None]
    hi = np.stack([(cyc < x).sum(1) for x in grid], 1)
    w = (grid - cyc[i, hi - 1]) / (cyc[i, hi] - cyc[i, hi - 1])

    def interp(v):
        return v[i, hi - 1] * (1 - w) + v[i, hi] * w

    time = ms[hi - 1] * (1 - w) + ms[hi] * w

    def gate(t):
        z = np.clip((t - 200) / 300, 0, 1)
        return 1 - 3 * z * z + 2 * z**3

    records = []
    for n in ("S", "F"):
        for s in SEEDS:
            err = (np.load(pred(n, s))[:, :, 5:].astype(float) - d.y[:, 26:, 5:]) ** 2
            e = np.concatenate([err, err.sum(2, keepdims=True)], 2)
            for axis, x, v in [
                ("ms", ms, e),
                ("cycles", grid, np.stack([interp(a) for a in e.transpose(2, 0, 1)], 2)),
            ]:
                for (day, flight), idx in d.groups.items():
                    for g in range(3):
                        ids = idx[group[idx] == g]
                        if not len(ids):
                            continue
                        rms = np.sqrt(v[ids].mean(0))
                        records.append(
                            pd.DataFrame(
                                dict(
                                    day=day,
                                    flight=flight,
                                    seed=s,
                                    model=n,
                                    group=g,
                                    axis=axis,
                                    x=x,
                                    p=rms[:, 0],
                                    q=rms[:, 1],
                                    r=rms[:, 2],
                                    rate=rms[:, 3],
                                )
                            )
                        )
    cols = ["p", "q", "r", "rate"]
    day = pd.concat(records).groupby(["model", "day", "group", "axis", "x"])[cols].mean()
    delta = day.loc["S"] - day.loc["F"]
    avg = delta.groupby(["group", "axis", "x"]).mean()
    delta.to_csv("curves_date.csv.gz", float_format="%.8g")
    fig, axs = plt.subplots(4, 2, figsize=(11, 10), layout="constrained")
    out = []
    peaks = []
    for (g, axis), z in avg.groupby(level=[0, 1]):
        x = z.index.get_level_values("x").values
        ids = group == g
        t = time[ids] if axis == "cycles" else np.tile(ms, (ids.sum(), 1))
        label = ["Low", "Mid", "High"][g] + f"  n={ids.sum()}"
        out.append(
            pd.DataFrame(
                dict(
                    group=g,
                    axis=axis,
                    x=x,
                    n=ids.sum(),
                    hz=d.phase[ids, 1].mean(),
                    gate=gate(t).mean(0),
                    off=(t >= 500).mean(0),
                    **{c: z[c].values for c in cols},
                )
            )
        )
        for j, c in enumerate(cols):
            ax = axs[j, int(axis == "cycles")]
            ax.plot(x, z[c], label=label)
            for dayname, v in [("all", z)] + list(
                delta.xs((g, axis), level=("group", "axis")).groupby("day")
            ):
                peaks.append([g, axis, c, dayname, *peak(x, v[c].values)])
    for j, c in enumerate(cols):
        for k, ax in enumerate(axs[j]):
            ax.set_ylabel(c + " gain (rad/s)")
            ax.axhline(0, color="0.5", lw=0.6)
            ax.grid(alpha=0.15)
            for step in (9, 24):
                if k:
                    ax.axvspan(*np.quantile(cyc[:, step], [0.1, 0.9]), alpha=0.1, color="k")
                else:
                    ax.axvline(ms[step], ls=":", color="0.4")
    axs[0, 0].legend(fontsize=8)
    axs[-1, 0].set_xlabel("Lead (ms) | gate bends at 200 and exits at 500")
    axs[-1, 1].set_xlabel("P2 cycles | shading = 10–90% at each gate boundary")
    fig.suptitle("Static minus forward P2   /   development RMSE")
    fig.savefig("frequency.png", dpi=155)
    pd.concat(out).to_csv("curves.csv", index=False)
    pd.DataFrame(peaks, columns="group axis metric date peak gain left right".split()).to_csv(
        "peaks.csv", index=False
    )


if __name__ == "__main__":
    curves()
