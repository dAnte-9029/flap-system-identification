"""E22: endpoint substitutions on the frozen E21 common and full cohorts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from e21_run import load
from study import RAD

OUT = Path(__file__).resolve().parent / "diagnostics_e22"
LOCAL = Path("/home/zn/fwav00-e22")
DAYS = [6, 11, 12, 13, 15, 16, 18]
CELLS = ["GG", "GN", "NG", "NN"]
GAINS = ["T", "H", "K_G", "K_N", "D_G", "D_N", "K", "D"]
EPS = 1e-9


def close(a, b):
    np.testing.assert_allclose(a, b, atol=EPS, rtol=EPS)


def inputs():
    df, t, ev = load("data")
    support = load("support")
    assert load("frozen").set_index("model").passed.to_dict() == {"G": True, "N": True}
    assert 26 not in set(df.fid) and set(df.day) == set(DAYS + [14])
    assert len(ev) == 449 and ev.index.is_unique and ev.idx.is_unique
    assert ev.idx.between(0, len(t) - 1).all() and ev.sign.isin([-1, 1]).all()
    for col in ["day", "fid", "mode", "block", "k"]:
        np.testing.assert_array_equal(df.iloc[ev.idx][col], ev[col])
    assert (t[ev.idx, 5, 4] == 0).all()
    close(t[ev.idx, 5, 5] / RAD, ev.sign * ev.U)
    mid = ev[ev.mid]
    assert len(mid) == len(support) == 414 and support.index.is_unique
    for col in ["day", "fid", "mode"]:
        np.testing.assert_array_equal(support.loc[mid.index, col], mid[col])
    mid = mid.join(support[["S"]], validate="one_to_one")
    assert mid.groupby("day").size().to_dict() == dict(zip(DAYS, [84, 19, 96, 54, 67, 57, 37]))
    s = mid[mid.S]
    assert s.groupby("day").size().to_dict() == dict(zip(DAYS, [13, 1, 45, 26, 36, 28, 8]))
    assert s["mode"].value_counts().to_dict() == {3: 147, 15: 10}
    rows = []
    for day, sub in mid.groupby("day"):
        facts, sims = load(f"facts{day}"), load(f"sims{day}")
        assert set(sims) == set(sub.index)
        for i, row in sub.iterrows():
            u, paths = sims[i]
            assert u.shape == (2, 10, 3) and np.isfinite(u).all()
            record = dict(origin=i)
            for m in "GN":
                for a in "FCAB":
                    path, ok, _ = facts[i, m + a] if a in "FC" else paths[m + a]
                    assert ok and path.shape == (10, 5) and np.isfinite(path).all()
                    record[m + a] = row.sign * np.float64(path[-1, 4]) / RAD
            diff = abs(t[row.idx, 5:15, 5] - u[:, :, 0]) / RAD
            for a, distances in zip("AB", diff):
                for n in [3, 5, 10]:
                    record[f"{a}{n}"] = (distances[:n] <= 4).all()
            rows.append(record)
    x = mid[["day", "fid", "mode", "S", "idx", "sign"]].join(pd.DataFrame(rows).set_index("origin"))
    return x, t


def combinations(x, base):
    b = {m: (x[m + "A"] + x[m + "B"]) / 2 if base == "AB" else x[m + "C"] for m in "GN"}
    r = {m: x[m + "F"] - b[m] for m in "GN"}
    p = pd.DataFrame({i + j: b[i] + r[j] for i in "GN" for j in "GN"})
    for m in "GN":
        close(p[m + m], x[m + "F"])
    return p


def score(pred, y):
    loss = pred.sub(y, axis=0).pow(2)
    gg, gn, ng, nn = (loss[c] for c in CELLS)
    loss = loss.assign(T=gg - nn, H=gn - ng, K_G=gg - ng, K_N=gn - nn, D_G=gg - gn, D_N=ng - nn)
    loss["K"] = (loss.K_G + loss.K_N) / 2
    loss["D"] = (loss.D_G + loss.D_N) / 2
    close(loss.K + loss.D, loss["T"])
    close(loss.K - loss.D, loss.H)
    return loss


def stability(v):
    pos, neg = (v > EPS).sum(), (v < -EPS).sum()
    best = v.index[v >= v.max() - EPS][0]
    worst = v.index[v <= v.min() + EPS][0]
    rest, reverse = v.drop(best).mean(), v.drop(worst).mean()
    direction = 0
    if pos >= 6 and v.mean() > EPS and rest > EPS:
        direction = 1
    if neg >= 6 and v.mean() < -EPS and reverse < -EPS:
        direction = -1
    return dict(
        mean=v.mean(),
        positive=pos,
        tie=7 - pos - neg,
        negative=neg,
        best=best,
        without_best=rest,
        worst=worst,
        without_worst=reverse,
        direction=direction,
    )


def route(summary):
    s = summary[summary.cohort == "S"].set_index(["base", "metric"])
    if s.loc[("AB", "T"), "direction"] != 1:
        return 1
    h = s.loc[("AB", "H"), "direction"]
    if h == 0:
        return 2
    winner = "K" if h == 1 else "D"
    if s.loc[("C", "H"), "direction"] != h or any(
        s.loc[(b, winner + "_" + m), "mean"] <= EPS for b in ["AB", "C"] for m in "GN"
    ):
        return 3
    return 4 if h == 1 else 5


def draw(daily):
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.1), width_ratios=[2, 1], layout="constrained")
    for axis in (ax, bx):
        axis.axhline(0, color="#304356", lw=1)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="y", color="#dee6ea", lw=0.6)
        axis.set_axisbelow(True)
    for base, offset, color in [("AB", -0.19, "#176b78"), ("C", 0.19, "#d76932")]:
        d = daily[(daily.cohort == "S") & (daily.base == base)]
        ax.bar(np.arange(7) + offset, d.H, 0.36, color=color, label=base)
        bars = bx.bar(np.arange(2) + offset, d[["K", "D"]].mean(), 0.36, color=color)
        bx.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(range(7), [f"{i} 日\nn={n}" for i, n in zip(DAYS, d.n)])
    ax.set(title="共同支持集 S  |  逐日 H（度²）", ylabel="正值表示 N 的基准更有利")
    ax.set_ylim(top=130)
    ax.legend(ncol=2, frameon=False, loc="upper right")
    bx.set_xticks([0, 1], ["基准 K", "相对变化 D"])
    bx.set_title("七日等权贡献（度²）")
    bx.margins(y=0.2)
    fig.savefig(OUT / "heading.png", dpi=180)


def main():
    x, t = inputs()
    predictions = {b: combinations(x, b) for b in ["AB", "C"]}
    y = x.sign * t[x.idx, 15, 4] / RAD
    assert np.isfinite(y).all()
    losses = {b: score(p, y) for b, p in predictions.items()}
    close(losses["AB"]["T"], losses["C"]["T"])
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    pd.concat(losses, names=["base", "origin"]).to_parquet(LOCAL / "losses.parquet")
    daily, summary, counts = [], [], []
    for cohort, sub in [("S", x[x.S]), ("mid", x)]:
        for mode, a in [(0, sub), (3, sub[sub["mode"] == 3]), (15, sub[sub["mode"] == 15])]:
            group = a.groupby("day")
            matches = group[["A3", "A5", "A10", "B3", "B5", "B10"]].sum()
            counts.append(
                matches.assign(n=group.size())
                .reindex(DAYS, fill_value=0)
                .assign(cohort=cohort, mode=mode)
                .reset_index()
            )
        for base, z in losses.items():
            g = z.loc[sub.index].groupby(sub.day)
            d = g.mean()
            for name in GAINS:
                summary.append(dict(cohort=cohort, base=base, metric=name, **stability(d[name])))
            daily.append(d.assign(n=g.size(), cohort=cohort, base=base).reset_index())
    daily = pd.concat(daily)
    summary = pd.DataFrame(summary)
    daily.to_csv(OUT / "daily_mse.csv", index=False)
    summary.to_csv(OUT / "gains.csv", index=False)
    pd.concat(counts).to_csv(OUT / "matches.csv", index=False)
    print(np.sqrt(daily.groupby(["cohort", "base"])[CELLS].mean()))
    print(summary.round(4).to_string(index=False), "route", route(summary))
    draw(daily)


if __name__ == "__main__":
    main()
