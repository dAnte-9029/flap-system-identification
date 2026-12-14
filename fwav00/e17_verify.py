"""Independent E17 reductions from the exported tables. No model imports or refits."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent / "diagnostics_e17"
DAYS = [6, 11, 12, 13, 15, 16, 18]
GROUPS = ["F", "D23", "D24", "D25", "D26"]


def read(name):
    return pd.read_csv(OUT/(name+".csv"), float_precision="round_trip")


def compare(errors, name, a, b, tol=1e-12):
    diff = float(np.max(abs(np.asarray(a)-np.asarray(b))))
    assert diff <= tol, (name, diff)
    errors[name] = max(errors.get(name, 0.), diff)


def split_check(out):
    cfg = json.loads((OUT/"config.json").read_text())
    assert cfg["isolation"]["predictions_and_S26_exact"]
    assert cfg["isolation"]["first_exact"] and cfg["isolation"]["second_exact"]
    assert len(out) == out.row.nunique() == 33072 and out.flight.nunique() == 36
    assert sorted(out.day.unique()) == DAYS
    assert (out.joint == (out.S_left & out.S_right & out.S26)).all()
    assert (out.bin == (out.t-out.start)//1000000).all()
    grid = {int(k): v for k, v in cfg["grid_by_flight"].items()}
    flights = {d: set(sub.flight) for d, sub in out.groupby("day")}
    flights[14] = {23, 24, 25, 26}
    assert set(grid) == set.union(*flights.values()) and sum(map(len, flights.values())) == 40
    folds = read("folds")
    assert len(folds) == 7*(5*8+2*4)
    for day in DAYS:
        unused = sorted(set(DAYS)-{day})
        for group in [*GROUPS, "left", "right"]:
            train = set(flights)-{day}
            if group in ("left", "right"):
                train = set(unused[int(group == "right")::2])
            removed = {int(group[1:])} if group.startswith("D") else set()
            sub = folds[(folds.day == day) & (folds.group == group)]
            assert sorted(sub.held) == sorted(train | {day})
            for row in sub.itertuples():
                dates = train-{row.held}
                ids = set.union(*(flights[d] for d in dates))-removed
                test = flights[row.held]-removed
                assert set(map(int, row.train_days.split(","))) == dates
                assert set(map(int, row.train_flights.split(","))) == ids
                assert set(map(int, row.held_flights.split(","))) == test
                assert row.grid == sum(grid[i] for i in ids)
                assert row.held_grid == sum(grid[i] for i in test)
    rep = read("reproduction")
    assert rep.day.tolist() == DAYS and rep.rows.sum() == len(out)
    assert rep.identity.all() and rep.support.all() and rep.iloc[:, 4:].abs().max().max() <= 1e-9
    for r in read("coverage").itertuples():
        sub = out[out.day == r.day]
        keep = sub if r.sample == "all" else sub[sub[r.sample]]
        assert len(sub)-len(keep) == r.excluded and len(keep) == r.n
        assert keep.flight.nunique() == r.flights
        assert keep.groupby(["flight", "block", "bin"]).ngroups == r.bins


def projections(errors):
    # Normalize sufficient statistics by the FULL flight size, including its other mode.
    moments = read("moments")
    modes = read("projection").set_index(["day", "group", "mode"], verify_integrity=True)
    assert len(modes) == 70
    for (day, group), t in moments.groupby(["day", "group"]):
        size = t.groupby("flight").n.transform("sum")
        nflight = t.groupby("train_day").flight.transform("nunique")
        assert t.train_day.nunique() == 7 and day not in set(t.train_day)
        stats = t[["v2", "vy", "v2b"]].div(size*nflight*7, axis=0).groupby(t["mode"]).sum()
        assert set(stats.index) == {3, 15}
        for mode, s in stats.iterrows():
            r = modes.loc[day, group, mode]
            assert s.v2 > 0
            compare(errors, "denominator", s.v2, r.denominator)
            compare(errors, "projection_Y", s.vy/s.v2, r.c)
            compare(errors, "projection_slope", s.v2b/s.v2, r.c_from_slope)
            compare(errors, "two_formulas", s.vy/s.v2, s.v2b/s.v2, 1e-9)


def losses(out, errors):
    daily = read("daily").set_index(["sample", "day", "group"], verify_integrity=True)
    effects = read("influence").set_index(["sample", "day", "group"], verify_integrity=True)
    assert len(daily) == 70 and len(effects) == 84
    for key, data in [("S26", out[out.S26]), ("all", out)]:
        for day, sub in data.groupby("day"):
            # Equal means per flight, with no weight vector from the experiment.
            loss = {}
            for group in GROUPS:
                names = [group+"_"+m for m in ("M1", "P", "M2fix", "M2")]
                mse = sub[names].sub(sub.Y, axis=0).pow(2).groupby(sub.flight).mean().mean()
                a, p, c, b = mse
                r = daily.loc[key, day, group]
                compare(errors, "MSE", mse, [r.M1, r.P, r.M2fix, r.M2])
                for name, v in dict(A=a-p, B=p-c, H=c-b, T=a-b).items():
                    compare(errors, name, v, r[name])
                compare(errors, "A+B+H", r.A+r.B+r.H, a-b)
                loss[group] = np.array([a, b, a-b])
            diff = {g: loss["F"]-loss[g] for g in GROUPS[1:]}
            diff["controls"] = (diff["D23"]+diff["D24"]+diff["D25"])/3
            diff["excess"] = diff["D26"]-diff["controls"]
            for g, (r1, r2, c) in diff.items():
                row = effects.loc[key, day, g]
                compare(errors, "recovery", [r1, r2], [row.R1, row.R2])
                compare(errors, "C_from_T", c, row.C)
                compare(errors, "C_from_R", r1-r2, row.C)
    assert abs(daily.loc["all"].xs("F", level="group").T.loc["T"].mean()-.011257) < 1e-6


def repetition(out, errors):
    align = read("alignment").set_index(["day", "flight"], verify_integrity=True)
    repeat = read("repeat").set_index("day")
    for day, sub in out[out.joint].groupby("day"):
        # Mode-specific mass uses flight sizes BEFORE splitting by mode.
        mass = 1/sub.groupby("flight").row.transform("size")
        centered = sub[["left", "right"]].copy()
        for _, rows in sub.groupby("mode"):
            w = mass.loc[rows.index]
            for col in ("left", "right"):
                centered.loc[rows.index, col] -= (w*rows[col]).sum()/w.sum()
        centered["product"] = centered.left*centered.right
        centered["gap"] = sub.left-sub.right
        per_flight = centered[["left", "right", "gap"]].pow(2).groupby(sub.flight).mean()
        xx, yy, delta = per_flight.mean()
        cross = centered["product"].groupby(sub.flight).mean()
        compare(errors, "flight_alignment", cross/len(cross), align.loc[day, "product"].reindex(cross.index))
        assert xx+yy > 0
        r = repeat.loc[day]
        compare(errors, "J", 2*cross.mean()/(xx+yy), r.J)
        compare(errors, "RMS", np.sqrt([xx, yy, delta]), [r.rms_left, r.rms_right, r.rms_difference])


def decisions(errors):
    ranks = read("rank")
    assert (ranks.groupby("model").size().to_dict() == {"M1": 35, "M2": 49})
    assert (ranks["rank"] == ranks.model.map({"M1": 67, "M2": 75})).all()
    assert (ranks[ranks.model == "M2"].gain == 8).all()
    daily, effects = read("daily"), read("influence")
    for r in read("summary").itertuples():
        if r.metric == "J":
            sub = read("repeat")
        else:
            tab = daily if r.metric in daily else effects
            sub = tab[(tab["sample"] == r.sample) & (tab.group == r.group)]
        x = sub.set_index("day")[r.metric].sort_index()
        assert x.index.tolist() == DAYS and r.eligible
        compare(errors, "mean", x.mean(), r.mean)
        compare(errors, "trim", x.drop(x.idxmax()).mean(), r.without_max)
        compare(errors, "trim", x.drop(x.idxmin()).mean(), r.without_min)
        assert (r.positive, r.negative) == ((x > 1e-12).sum(), (x < -1e-12).sum())
        for sign in (1, -1):
            v = sign*x
            passed = (v > 1e-12).sum() >= 6 and v.mean() > 1e-12 and (v.sum()-v.max())/6 > 1e-12
            assert passed == (r.direction == sign)


def plot():
    daily, effects = read("daily"), read("influence")
    d = daily[(daily["sample"] == "S26") & (daily.group == "D26")].set_index("day").loc[DAYS]
    r = effects[effects["sample"] == "S26"]
    coverage = read("coverage").pivot(index="day", columns="sample", values="fraction").loc[DAYS]
    j = read("repeat").set_index("day").loc[DAYS, "J"]
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ink, teal, gold, muted = "#173553", "#007F78", "#C35D24", "#8093AA"
    fig = Figure(figsize=(13.6, 8.6))
    fig.subplots_adjust(left=.075, right=.973, top=.835, bottom=.09, wspace=.19, hspace=.42)
    fig.text(.075, .948, "移除架次 26 后，逐起点调节在 7 天中有 5 天降低误差",
             color=ink, fontproperties=font, fontsize=21)
    fig.text(.075, .907, "9 月留出日  /  前两图使用相同的双侧支持起点，纵轴为 MSE 差 × 1,000，正值表示改善",
             color=ink, fontproperties=font, fontsize=12)
    (a, b), (c, f) = fig.subplots(2, 2)
    x = np.arange(len(DAYS))
    a.bar(x-.18, 1000*d.H, width=.35, color=teal, label="H  仅改变斜率")
    a.bar(x+.18, 1000*d["T"], width=.35, color=muted, label="T  完整 M2 对 M1")
    a.set_ylim(-3.35, 3.95)
    for col, name, color, offset in [("R1", "M1", ink, -.18), ("R2", "M2", gold, .18)]:
        y = r.pivot(index="day", columns="group", values=col).loc[DAYS]*1000
        b.bar(x+offset, y.D26, width=.33, color=color, label=name+" 删 26")
        b.scatter(x+offset, y.controls, marker="D", s=38, edgecolors="white", linewidths=.8, color=color, label=name+" 参照均值", zorder=4)
    b.set_ylim(-10, 42)
    for ax in (a, b):
        ax.axhline(0, color=ink, linewidth=.8)
        ax.set_ylabel("10⁻³ (rad/s)²", color=ink)
        ax.legend(prop=font, frameon=False, ncol=2, loc="upper right", columnspacing=1.2)
    c.bar(x, j, width=.54, color=teal)
    for i, val in enumerate(j):
        c.text(i, val+.03, f"{val:.3f}", ha="center", fontsize=10, color=ink)
    c.set_ylim(0, 1.04)
    c.set_ylabel("J", color=ink)
    f.bar(x, coverage.S26, width=.54, color="#B6C8DA", label="S26")
    f.bar(x, coverage.joint, width=.54, color=ink, label="三组交集")
    f.set_ylim(0, 1.11)
    f.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    f.legend(prop=font, frameon=False, loc="upper right", ncol=2)
    for ax, title in [(a, "A    D26 的预测收益"), (b, "B    相对未删组的恢复量"),
                      (c, "C    独立日期组的斜率趋势一致性"), (f, "D    占当日共同起点的比例")]:
        ax.set_title(title, fontproperties=font, fontsize=15, color=ink, loc="left", pad=10)
        ax.set_xticks(x, DAYS)
        ax.set_xlabel("9 月留出日", fontproperties=font, color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6ED", linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=6)
    fig.savefig(OUT/"influence.png", dpi=160)


if __name__ == "__main__":
    data = pd.read_parquet(OUT/"predictions.parquet")
    checks = {}
    split_check(data)
    projections(checks)
    p = read("projection")
    compare(checks, "direct_formulas", p.c, p.c_from_slope, 1e-9)
    losses(data, checks)
    repetition(data, checks)
    decisions(checks)
    pd.Series(checks, name="max_abs_error").rename_axis("check").to_csv(OUT/"verified.csv")
    plot()
    print(checks)
