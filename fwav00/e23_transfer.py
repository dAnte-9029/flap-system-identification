"""Allocate the change in E22 baseline contribution across input groups."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from e22_cross import stability, EPS, close, inputs
from e23_paths import LOCAL, RAD

OUT = Path(__file__).resolve().parent / "diagnostics_e23"
METRICS = "U R0 R1 V_M V_H R V D I D_R D_V".split()


def transfer(a, y):
    z = 2 * y - a.GF - a.NF

    def q(k):
        return z * (a["N" + k] - a["G" + k])

    w = pd.DataFrame(dict(U=q("H1") - q("M0"), R0=q("p0"), R1=q("p1"), V_M=q("vM"), V_H=q("vH")))
    w["R"] = (w.R0 + w.R1) / 2
    w["V"] = (w.V_M + w.V_H) / 2
    w["D"] = w.R - w.V
    w["I"] = w.R1 - w.R0
    w["D_R"] = w.R0 - w.V_H
    w["D_V"] = w.R1 - w.V_M
    for u in [w.R0 + w.V_H, w.V_M + w.R1, w.R + w.V]:
        close(w.U, u)
    close(w.I, w.V_H - w.V_M)
    close(w.I, q("i"))
    close(w.D, q("H0") - q("M1"))
    close(w.D_R, w.D - w.I)
    close(w.D_V, w.D + w.I)
    return w


def decide(s, six):
    signs = {k: stability(s[k])["direction"] for k in METRICS}
    avg = s.mean()
    if signs["D_R"] * signs["D_V"] == -1:
        route = 3
    elif signs["D"] == 1 and min(avg.D_R, avg.D_V, avg.R0, avg.R1) > EPS:
        route = 1
    elif signs["D"] == -1 and max(avg.D_R, avg.D_V) < -EPS and min(avg.V_M, avg.V_H) > EPS:
        route = 2
    else:
        route = 4
    days = int(((six.n >= 3) & (six.flights >= 2)).sum())
    enough = days >= 4 and six.n.sum() >= 20
    aligned = all(np.sign(avg[k]) * six[k].mean() > EPS for k in ["D_R", "D_V"])
    return dict(
        route=route,
        adequate_days=days,
        six_n=int(six.n.sum()),
        coverage=bool(enough),
        aligned=bool(aligned),
        limited=bool(not enough or (route != 4 and not aligned)),
    )


def draw(s):
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[1, 2], layout="constrained")
    for ax in (a, b):
        ax.axhline(0, color="#293d49", lw=1)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dce1e6")
        ax.set_axisbelow(True)
        ax.margins(y=0.22)
    for offset, color, label, keys in [
        (-0.19, "#126876", "先改滚转", ["R0", "V_H", "D_R"]),
        (0.19, "#c65b21", "先改纵向", ["R1", "V_M", "D_V"]),
    ]:
        bars = a.bar(np.arange(2) + offset, s[keys[:2]].mean(), 0.36, color=color)
        a.bar_label(bars, fmt="%.2f", padding=3)
        b.bar(np.arange(7) + offset, s[keys[2]], 0.36, color=color, label=label)
    a.set_xticks([0, 1], ["滚转贡献", "纵向贡献"])
    a.set_title("S  |  七日等权贡献（度²）")
    b.set_xticks(range(7), [f"{d} 日\nn={n}" for d, n in s.n.items()])
    b.set_title("逐日滚转减纵向（度²）")
    b.legend(ncol=2, frameon=False, loc="upper left")
    fig.savefig(OUT / "transfer.png", dpi=180)


def main():
    OUT.mkdir(exist_ok=True)
    a = pd.read_parquet(LOCAL / "angles.parquet")
    flags = pd.read_parquet(LOCAL / "status.parquet")
    cover = []
    for name, f in [("S", flags[flags.S]), ("mid", flags)]:
        g = f.groupby(["day", "cell"])
        cols = ["G_fail", "N_fail", "G_out", "N_out"]
        if name == "S":
            cols += ["prefix", "G_steps", "N_steps", "supported"]
        cover.append(g[cols].sum().assign(n=g.size(), cohort=name).reset_index())
    pd.concat(cover).to_csv(OUT / "coverage.csv", index=False)
    for m in "GN":
        for k in "ij":
            a[m + k + "_sq"] = a[m + k] ** 2
    for k in "ij":
        a[k + "_diff_sq"] = (a["N" + k] - a["G" + k]) ** 2
    cols = [m + k for m in "GN" for k in ["p0", "p1", "vM", "vH", "d0", "d1", "i", "j"]]
    squares = [k for k in a if k.endswith("_sq")]
    angles = []
    for cohort, h in [("S", a[a.S]), ("mid", a)]:
        vals = h.groupby("day")[cols + squares].mean().mean()
        vals[squares] = np.sqrt(vals[squares])
        angles.append(vals.rename(lambda k: k.replace("_sq", "_rms")).rename(cohort))
    pd.DataFrame(angles).to_csv(OUT / "angles.csv", index_label="cohort")
    x, t = inputs()
    x = x.loc[a.index]
    w = transfer(a, x.sign * t[x.idx, 15, 4] / RAD)
    w.to_parquet(LOCAL / "transfer.parquet")
    days = {}
    stats = []
    for cohort, h in [("S", a[a.S]), ("mid", a), ("S6", a[a.S6])]:
        g = h.groupby("day")
        d = w.loc[h.index].groupby(h.day).mean().assign(n=g.size(), flights=g.fid.nunique())
        days[cohort] = d
        if cohort != "S6":
            for key in METRICS:
                stats.append(dict(cohort=cohort, metric=key, **stability(d[key])))
        print(cohort, d.round(3).to_string(), d.mean().round(5).to_dict())
    pd.concat(days, names=["cohort", "day"]).to_csv(OUT / "daily.csv")
    pd.DataFrame(stats).to_csv(OUT / "stability.csv", index=False)
    result = decide(days["S"], days["S6"])
    print(result)
    (LOCAL / "decision.json").write_text(json.dumps(result))
    draw(days["S"])


if __name__ == "__main__":
    main()
