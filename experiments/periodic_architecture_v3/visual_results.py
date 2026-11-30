"""Plot paired development-set effects and publish compact human-readable comparison tables."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from study import OUT

COLORS = {"gru": "#007a73", "tcn": "#b44b24"}
HORIZONS = [.2, .5, 1., 2.]
METRICS = ["vN", "vE", "vD", "p", "q", "r", "velocity", "rate", "relative_score"]


def tables(stage, epoch):
    folder = OUT / f"{stage}_{epoch}"
    all_stats = pd.read_parquet(folder / "statistics.parquet")
    all_seeds = pd.read_parquet(folder / "seeds.parquet")
    keys = list(all_seeds.columns[:-2])
    subset = all_stats[(all_stats.kind != "rmse") & (all_stats.variant == "moving")]
    seeds = all_seeds[(all_seeds.kind != "rmse") & (all_seeds.variant == "moving")]
    wide = seeds.pivot(index=keys, columns="seed", values="value").add_prefix("seed_")
    subset.join(wide, on=keys, validate="one_to_one").to_csv(folder / "comparisons.csv.gz", index=False,
                       compression={"method":"gzip","mtime":0})
    return all_stats, all_seeds


def select(data, **fields):
    for column, value in fields.items():
        data = data[data[column] == value]
    return data


def gains(ax, records, seeds, xcol, xvals, xlabels):
    for shift, (m, color) in zip([-.09,.09], COLORS.items()):
        g = records[records.model == m].set_index(xcol).loc[xvals]
        x = np.arange(len(xvals)) + shift
        y = g.value.to_numpy()
        ax.errorbar(x, y, yerr=np.array([y-g.lo, g.hi-y]), fmt="o-", ms=4, capsize=3,
                    color=color, label=m.upper(), linewidth=1.5)
        for i,(_, z) in enumerate(seeds[seeds.model == m].groupby("seed")):
            z = z.set_index(xcol).loc[xvals]
            ax.scatter(x+(i-1)*.024, z.value, s=11, color=color, alpha=.45, marker="x")
    ax.axhline(0, color="#58616b", linewidth=.8)
    ax.set_xticks(np.arange(len(xvals)), xlabels)
    ax.grid(axis="y", linewidth=.45, alpha=.4)
    ax.spines[["top","right"]].set_visible(False)


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    stages = {}
    for stage in ("C", "D"):
        end = json.loads((OUT / f"{stage}_done.json").read_text())["epoch"]
        for epoch in sorted({144, end}):
            stages[stage] = tables(stage, epoch)
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    base = dict(variant="moving", scope="full", horizon=2., kind="paired_gain", metric="vD")
    c, cs = stages["C"]
    fig, axs = plt.subplots(1, 3, figsize=(11.5,3.45), constrained_layout=True, sharey=True)
    for ax, (name,title) in zip(axs, [("C2_over_C3","RAW history vs AVG history"),
                           ("C1_over_C3","Filtered RAW path vs direct AVG"),
                           ("C1_over_C2","Filtered RAW vs RAW-history AVG")]):
        kw = dict(**base, name=name)
        gains(ax, select(c,**kw), select(cs,**kw), "train_steps", [25,50,100], ["0.5","1","2"])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Training horizon (s)")
    axs[0].set_ylabel("2 s slow vD RMSE reduction (m/s)")
    axs[-1].legend(frameon=False)
    save(fig, dest/"c_vd.png")
    d, ds = stages["D"]
    fig, axs = plt.subplots(2, 3, figsize=(11.3,6), constrained_layout=True)
    for ax, met in zip(axs.flat,METRICS[:6]):
        kw = dict(variant="moving",kind="paired_gain",scope="interval",metric=met,name="D2_over_D1")
        gains(ax, select(d,**kw), select(ds,**kw), "horizon", HORIZONS, ["0–0.2","0.2–0.5","0.5–1","1–2"])
        ax.set_title(f"{met}  ({'m/s' if met.startswith('v') else 'rad/s'})")
        if ax in axs[-1]:ax.set_xlabel("Forecast interval (s)")
    for ax in axs[:,0]:ax.set_ylabel("RMSE reduction with residual")
    axs[0,-1].legend(frameon=False)
    save(fig, dest/"d_axes.png")
    cache = pd.read_csv(OUT/"tcn_direct_support.csv").query("seed==17 and step<=32")
    fig, axs = plt.subplots(1, 2, figsize=(8.8,3.5), constrained_layout=True)
    axs[0].step(cache.time_s, cache.measured_nodes, where="post", color=COLORS["tcn"])
    axs[0].axvline(.62, color="#666", linestyle=":")
    axs[0].set(xlabel="Forecast time (s)", ylabel="Accessible observed history nodes", title="TCN direct history")
    ax=axs[1]
    for n,label,color in [(25,"0.5 s training","#7f778d"),(50,"1 s training","#b44b24"),(100,"2 s training","#007a73")]:
        z=select(c,variant="moving",model="tcn",name="C2_over_C3",train_steps=n,metric="vD",scope="cache_boundary",kind="paired_gain").sort_values("horizon")
        y=z.value.to_numpy()
        offset={25:-.10,50:0.,100:.10}[n]
        ax.errorbar(np.arange(2)+offset,y,yerr=np.array([y-z.lo,z.hi-y]),fmt="o",capsize=3,color=color,label=label)
    ax.axhline(0,color="#666",linewidth=.8)
    ax.set_xticks([0,1],["0.4–0.6","0.6–0.8"])
    ax.set(xlabel="Forecast interval (s)",ylabel="C2 vs C3 slow vD gain (m/s)",title="TCN prediction error around exit")
    ax.legend(frameon=False,fontsize=8)
    for ax in axs:ax.spines[["top","right"]].set_visible(False)
    save(fig,dest/"tcn_cache.png")


if __name__ == "__main__":
    main()
