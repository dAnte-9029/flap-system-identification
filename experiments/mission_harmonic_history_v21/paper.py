from mission21 import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "pdf.fonttype": 42,
        "font.size": 9,
    }
)


def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def application(names):
    for key in ["app", "resp"]:
        df = pd.concat(
            [pd.read_parquet(L / f"{key}_{name}_{s}.parquet") for s in SEEDS for name in names]
        )
        df.to_csv(
            key + ".csv.gz",
            index=False,
            float_format="%.8g",
            compression={"method": "gzip", "compresslevel": 2},
        )
        keys = ["model", "mode", "band"] if key == "app" else ["model", "control", "sd", "ms"]
        cols = metrics if key == "app" else df.columns[7:].tolist()
        df.groupby(keys + ["seed", "date"])[cols].mean().groupby(keys).mean().to_csv(key + "_mean.csv")


def main(final):
    application(["B0", "B1", final])
    table = pd.read_csv("summary.csv")
    dev = table.query('split=="dev"')
    names = list(dev.model.unique())
    palette = [
        "#546682",
        "#924378",
        "#856551",
        "#3286b1",
        "#35714d",
        "#2c4f94",
        "#498b8b",
        "#b45781",
        "#6845a6",
        "#178db9",
        "#9c423f",
        "#7c749d",
        "#536a27",
        "#93245d",
        "#244253",
        "#457cbd",
        "#835041",
        "#98386c",
        "#61686c",
        "#257567",
        "#404898",
        "#cc5771",
        "#347444",
        "#774d6d",
    ]
    colors = dict(zip(names, palette))
    for i, name in enumerate(names[len(palette) :]):
        colors[name] = plt.cm.cool(0.08 + 0.85 * i / max(1, len(names) - len(palette)))
    colors.update(
        B0="#424c63",
        B1="#893877",
        B3="#008472",
        B4="#527b33",
        M4_T2="#3564b9",
        M5_T2="#39a3c6",
        M5_T3="#643d96",
        M5_T1="#177573",
        M2_T2="#343c58",
    )
    colors[final] = "#db332e"

    def unit(col):
        axis = col.removeprefix("inc_")
        if axis == "position":
            return "m"
        if "roll" in axis or "pitch" in axis:
            return "rad"
        if axis in ("vD", "speed", "v_frame_x", "v_frame_y"):
            return "m/s"
        return "rad/s"

    key = list(dict.fromkeys(["B0", "B1", "B3", "B4", "M4_T2", "M5_T2", final]))
    for split, g in table.groupby("split"):
        for tag, cols, models in [
            ("leads", ["speed", "rate", "p", "q", "position", "vD"], key),
            (
                "transition",
                ["closure_roll", "closure_pitch", "inc_p", "inc_q"],
                ["B0", "B1", "B2", "B3", final],
            ),
        ]:
            fig, axs = plt.subplots(len(cols) // 2, 2, figsize=(10, len(cols) * 1.25))
            for ax, col in zip(axs.flat, cols):
                for n in models:
                    if n not in g.model.values:
                        continue
                    y = g[g.model == n].set_index("band").loc[list(leads), col]
                    ax.plot(
                        np.arange(20, 1001, 20),
                        y,
                        color=colors[n],
                        label=n,
                        lw=1.6 if n == final else 1.1,
                    )
                if tag == "transition":
                    ax.set_xlim(120, 340)
                ax.set(title=col + " RMSE (" + unit(col) + ")", xlabel="Lead (ms)")
            axs[0, 0].legend(ncol=2, fontsize=7)
            save(fig, tag + "_" + split)
    fig, axs = plt.subplots(1, 4, figsize=(11, 0.33 * len(names) + 1), sharey=True)
    for ax, (b, c) in zip(axs, [("120-200", "p"), ("120-200", "q"), ("all", "speed"), ("all", "rate")]):
        data = pd.read_csv("seeds.csv").query('split=="dev" and band==@b')
        for i, n in enumerate(names):
            y = data.loc[data.model == n, c]
            ax.plot(y, [i] * 3, "|", color=colors[n], ms=10)
            ax.scatter(y.mean(), i, color=colors[n], s=18)
        ax.set(yticks=range(len(names)), yticklabels=names, title=b + " / " + c)
    save(fig, "ablation")
    logs = pd.concat([pd.read_csv(p).assign(tag=p.stem) for p in L.glob("M*.csv")])
    logs.to_csv("learning.csv", index=False)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for ax, col in zip(
        axs.flat,
        ["eval_near_v", "eval_near_w", "eval_520-1000_v", "eval_520-1000_w", "cos", "near_norm"],
    ):
        for n in dict.fromkeys(["M4_T2", "M5_T2", "M5_T1", "M5_T3", final]):
            values = logs[logs.tag.isin([n + "_" + str(s) for s in SEEDS])].groupby("step")[col].mean()
            if values.count():
                ax.plot(values, color=colors[n], label=n)
        ax.set(title=col, xlabel="Update")
    axs[0, 0].legend(fontsize=7)
    save(fig, "training")
    d = Data("dev")
    features = pd.read_csv(L / "features.csv")
    rows = []
    for case, frac in [("maneuver", 0.5), ("harmonic", 0.9)]:
        i = (features[case] - features[case].quantile(frac)).abs().idxmin()
        rows.append(d.r.iloc[[i]].assign(case=case))
        fig, axs = plt.subplots(4, 2, figsize=(11, 8))
        for j, ax in enumerate(axs.flat):
            ax.plot(np.arange(-500, 1001, 20), d.y[i, :, j], color="#222222", label="Measured", lw=1.5)
            ax.axvline(0, color="#777777", ls=":")
            ax.set(title=AXES[j] + " (" + unit(AXES[j]) + ")", xlabel="Time (ms)")
        for n in ["B0", "B1", final]:
            p = d.pred(n, 17)[i]
            for j, ax in enumerate(axs.flat):
                ax.plot(np.arange(20, 1001, 20), p[:, j], color=colors[n], label=n, lw=1.15)
        axs[0, 0].legend(ncol=2, fontsize=7)
        save(fig, "flight_" + case)
    pd.concat(rows).to_csv("examples.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    for ax, c in zip(axs, ["roll", "q", "effective_roll"]):
        df = pd.read_csv("corrections.csv")
        for n in dict.fromkeys(["M5_T1", "M5_T3", "M13_T3", "M14_T3", final]):
            y = df[df.model == n].groupby("ms")[c].mean()
            ax.plot(y, label=n, color=colors[n])
        ax.set(title=c + " correction RMS", xlabel="Lead (ms)")
    axs[0].legend(fontsize=7)
    save(fig, "mechanism")
    paired = pd.read_csv("paired.csv.gz")
    refs = [
        "M14M2_T3",
        "M14M4_T3",
        "M14M7_T3",
        "M14Reverse_T3",
        "M14FixedRead_T3",
        "M14FixedDelta_T3",
        "M14_T3",
    ]
    labels = [
        "No branch",
        "Static",
        "Time bins",
        "Reverse P2",
        "Fixed analysis",
        "Fixed advance",
        "Origin frequency",
    ]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharey=True)
    for row, split in enumerate(["dev", "train"]):
        for col, metric in enumerate(["p", "q"]):
            a = paired[
                (paired.split == split)
                & (paired.model == final)
                & (paired.metric == metric)
                & (paired.band == "120-200")
            ].set_index("reference")
            ax = axs[row, col]
            for j, n in enumerate(refs):
                if n not in a.index:
                    continue
                v = a.loc[n]
                ax.plot([v.low, v.high], [j, j], color=colors[n], lw=2)
                ax.scatter(v.gain, j, color=colors[n], s=28)
            ax.axvline(0, ls=":", lw=1, color="#333333")
            ax.set(
                yticks=range(len(refs)),
                yticklabels=labels,
                title=("Development" if split == "dev" else "Held dates") + "  /  " + metric,
                xlabel="RMSE reduction at 120–200 ms (rad/s)",
            )
    save(fig, "propagation")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    app = pd.read_csv("app_mean.csv")
    modes = ["recorded", "measured200", "measured500", "self200", "self500"]
    for ax, col in zip(axs, ["speed", "rate"]):
        for j, n in enumerate(["B0", "B1", final]):
            y = app[(app.model == n) & (app.band == "all")].set_index("mode").loc[modes, col]
            ax.bar(np.arange(5) + 0.25 * (j - 1), y, 0.24, label=n, color=colors[n])
        ax.set(
            title=col + " RMSE",
            xticks=range(5),
            xticklabels=["1 s", "Obs 200", "Obs 500", "Self 200", "Self 500"],
        )
    axs[0].legend(fontsize=7)
    save(fig, "restart")
    resp = pd.read_csv("resp_mean.csv")
    fig, axs = plt.subplots(2, 3, figsize=(11, 5))
    for i, c in enumerate(["rms_p", "rms_q"]):
        for j in range(3):
            ax = axs[i, j]
            for n in ["B0", "B1", final]:
                tab = resp[(resp.model == n) & (resp.control == j) & (resp.sd == 0.1)]
                ax.plot(tab.ms, tab[c], color=colors[n], label=n)
            ax.set(title=f"Reference {j+1} / {c[-1]} (rad/s)", xlabel="Lead (ms)")
    axs[0, 0].legend(fontsize=7)
    save(fig, "sensitivity")


if __name__ == "__main__":
    main(sys.argv[1])
