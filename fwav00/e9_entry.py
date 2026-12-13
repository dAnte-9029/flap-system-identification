"""E9. Held-date 2 s entry predictions and common-history choice stability."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from e45_common import FONT, STEP_US
from e7_decision import FUTURE, TOL, labels
from e8_goal import E7, IDENTITY, OUT as E8, locate
from records import flights
from study import (BANK, FWD, HISTORY, P, R, RAD, RIGHT, TH, V, W, YAW,
                   fit, forward, prepare, run)

OUT = Path(__file__).resolve().parent / "diagnostics_e9"
GOALS = np.arange(0, 31, 5)
RIDGE = .25
DIRECT = ("D-U", "D-X", "D")
METHODS = ("R_mode", "M0-P", "mu", "C") + DIRECT
REF = slice(BANK, TH+1)


def save(frame, name):
    frame.to_csv(OUT / (name+".csv"), index=False)


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=TOL)


def macro(frame, values):
    # One row per pair, or the same seven goals per pair.
    return pd.Series(np.asarray(values)).groupby(frame.date.to_numpy()).mean().mean()


def centers(pairs, values):
    """Daily means on training pairs, then equal days within each mode."""
    return (pairs.assign(value=values).groupby(["mode", "date"]).value.mean()
            .groupby(level=0).mean())


def choose(a, b, g):
    return np.where(abs(a-g)-abs(b-g) <= TOL, "A", "B")


def score(ends, baseline, methods):
    tbl = baseline[["pair_id", "goal_deg", "choice_R_mode"]].merge(
        ends, on="pair_id", validate="many_to_one")
    assert len(tbl) == 462 and not tbl.duplicated(["pair_id", "goal_deg"]).any()
    goals = tbl.sort_values(["pair_id", "goal_deg"]).goal_deg.to_numpy()
    np.testing.assert_array_equal(goals.reshape(66, 7), np.tile(GOALS, (66, 1)))
    assert tbl.pair_id.nunique() == 66 and tbl.groupby("pair_id").size().eq(7).all()
    out = tbl[["pair_id", "date", "mode", "cross", "goal_deg"]].copy()
    g = tbl.goal_deg
    ea, eb = abs(tbl.real_A-g), abs(tbl.real_B-g)
    out["oracle"] = np.minimum(ea, eb)
    out["winner"] = np.where(abs(ea-eb) <= TOL, "tie", np.where(ea < eb, "A", "B"))
    for name in methods:
        if name == "R_mode":
            pick = tbl.choice_R_mode
        else:
            b = tbl["M0-H_B"] if name == "mu_H" else tbl["M0-P_B"]
            pick = choose(tbl[name+"_A"], b, g)
        out["choice_"+name] = pick
        err = np.where(pick == "A", ea, eb)
        out["error_"+name] = err
        out["loss_"+name] = np.where(out.winner == "tie", 0., err-out.oracle)
        check(out["loss_"+name], err-out.oracle)
    assert not out.isna().any().any()
    return out


def reproduce():
    """First verify the exploratory table from E8 alone, before any fit."""
    def entry(stem):
        df = pd.read_csv(E8 / (stem+".csv"), float_precision="round_trip")
        return df[(df.scene == "entry") & (df.seconds == 2)].reset_index(drop=True)

    ends = entry("endpoints")[IDENTITY+["cross", "real_A", "real_B", "M0-P_A", "M0-P_B", "M0-H_B"]]
    base = entry("scores").sort_values(["pair_id", "goal_deg"]).reset_index(drop=True)
    assert len(ends) == 66 and ends.pair_id.is_unique and ends.cross.sum() == 49
    for date in ends.date.unique():
        held = ends.date == date
        train = ends[~held]
        mu = centers(train, train.real_A)
        ends.loc[held, "mu_A"] = ends.loc[held, "mode"].map(mu)
    methods = ("R_mode", "M0-P", "mu_H", "mu")
    scores = score(ends.assign(mu_H_A=ends.mu_A), base, methods)
    for name in methods[:2]:
        np.testing.assert_array_equal(scores["choice_"+name], base["choice_"+name])
        check(scores["loss_"+name], base["loss_"+name])
    for sub, expected, wins in [(scores, [2.390, 3.430, 1.842, 1.653], 7),
                                (scores[scores.cross], [2.477, 3.082, 1.916, 1.809], 6)]:
        values = np.array([macro(sub, sub["loss_"+m]) for m in methods])
        days = (sub.loss_R_mode-sub.loss_mu).groupby(sub.date).mean()
        print("E8", len(sub)//7, "pairs", methods, values, "mu wins", (days > TOL).sum())
        np.testing.assert_array_equal(values.round(3), expected)
        assert len(days) == 8 and (days > TOL).sum() == wins
    checks = [macro(ends, abs(ends.mu_A-ends.real_A)), macro(scores, scores.error_mu),
              macro(scores, scores.oracle), macro(ends, ends.real_A), macro(ends, ends["M0-P_A"]),
              macro(ends, ends["M0-P_B"]-ends.real_B), macro(ends, abs(ends["M0-P_B"]-ends.real_B))]
    print("E8 mu MAE, selected MAE, oracle, A real/pred, B bias/MAE", checks, flush=True)
    np.testing.assert_array_equal(np.round(checks, 3), [9.856, 10.767, 9.113, 28.381, 10.139, -.211, 7.891])
    return ends.drop(columns="M0-H_B"), base


def candidates(blocks):
    """Use the E7 eligibility logic without calling its file-writing enumerator."""
    rows, tapes = [], []
    event = 0
    for block_id, b in enumerate(blocks):
        k = np.flatnonzero(forward(b.x))
        k = k[(k >= HISTORY) & (k+FUTURE < len(b.x))]
        u = b.x[k[:, None]+np.arange(-3, 3), REF] / [RAD, RAD, 1.]
        _, a, _, sign = labels("entry", b.x[k, R]/RAD, u[:, :3].mean(1), u[:, 3:].mean(1))
        prev = None
        for i, s in zip(k[a], sign[a]):
            if prev != (i-1, s):
                event += 1
            prev = (i, s)
            interval = slice(i-HISTORY, i+FUTURE+1)
            assert (np.diff(b.t[interval]) == STEP_US).all()
            rows.append((b.date, b.flight, b.t[i], b.mode, block_id, i, int(s), event))
            tapes.append(b.x[interval])
    meta = pd.DataFrame(rows, columns=["date", "flight", "us", "mode", "block", "k", "sign", "event"])
    assert not meta.duplicated(["flight", "us"]).any()
    coverage = pd.read_csv(E7 / "coverage.csv").query("scene == 'entry'").set_index("date")
    counts = meta.groupby("date").agg(origins=("us", "size"), events=("event", "nunique"))
    assert counts.origins.equals(coverage.A)
    assert counts.origins.tolist() == [47, 10, 60, 43, 18, 35, 29, 8]
    print(counts, flush=True)
    tapes = np.stack(tapes)
    meta["y"] = meta.sign*(tapes[:, -1, YAW]-tapes[:, HISTORY, YAW])/RAD
    return meta, tapes


def inputs(tapes):
    history = tapes[:, :HISTORY+1].copy()
    history[:, -1, REF] = history[:, -2, REF]
    return history, tapes[:, HISTORY:HISTORY+3, REF].copy()


X = ["s", "roll", "pitch", "tas", "climb", "forward", "right", "droll", "dyaw",
     "old_bank", "old_pitch", "old_thrust"]
U = ["s", "bank", "elev", "thrust", "dbank", "delev", "dthrust"]
COLS = {"D-U": U, "D-X": X, "D": X+U[1:]}


def features(history, short, sign):
    s = np.asarray(sign)
    x = history[:, -1]
    change = x-history[:, -3]
    units = np.column_stack([s/RAD, np.full(len(s), 1/RAD), np.ones(len(s))])
    old = history[:, -4:-1, REF].mean(1)*units
    data = np.column_stack([s, s*x[:, R]/RAD, x[:, P]/RAD, x[:, V], x[:, W], x[:, FWD],
                            s*x[:, RIGHT], s*change[:, R]/RAD, s*change[:, YAW]/RAD,
                            old, short.mean(1)*units, (short[:, -1]-short[:, 0])*units])
    assert np.isfinite(data).all()
    return pd.DataFrame(data, columns=COLS["D"])


def m0(model, history, short, sign):
    commands = np.concatenate([short, np.repeat(short[:, -1:], FUTURE-3, axis=1)], axis=1)
    return np.asarray(sign)*run(model, history, commands, coupled=False)[:, -1, YAW]/RAD


def weights(train):
    n = train.groupby("event").event.transform("size")
    events = train.groupby("date").event.transform("nunique")
    w = 1./(train.date.nunique()*events*n)
    assert train.date.nunique() == 7
    check(w.groupby(train.date).sum(), 1/7)
    check(w.sum(), 1.)
    return w.to_numpy()


def ridge(train, design, paired, swapped):
    """Fit shared slopes. Neither the mode centers nor scale use the held day."""
    w = weights(train)
    data = np.column_stack([design, train.y])
    means = {}
    centered = np.empty_like(data)
    for mode in (3, 15):
        use = train["mode"].to_numpy() == mode
        means[mode] = np.average(data[use], axis=0, weights=w[use])
        centered[use] = data[use]-means[mode]
        check(np.average(centered[use], axis=0, weights=w[use]), 0.)
    scale = np.sqrt(w @ centered[:, :-1]**2)
    # Constant within every mode: suppress even floating point centering noise.
    constant = design.groupby(train["mode"]).nunique().eq(1).all().to_numpy()
    scale[constant] = 0.

    def transform(x):
        return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)

    z, t = transform(centered[:, :-1]), centered[:, -1]
    check(w @ z**2, (scale > 0).astype(float))
    beta = np.linalg.solve((z.T*w) @ z + RIDGE*np.eye(z.shape[1]), z.T @ (w*t))
    check(z.T @ (w*(t-z @ beta)), RIDGE*beta)

    def predict(frame):
        # The known mode is used for centering only.
        center = np.stack([means[m][:-1] for m in frame["mode"]])
        return transform(frame[design.columns].to_numpy()-center) @ beta

    params = pd.DataFrame(dict(feature=design.columns, scale=scale, beta=beta,
                               center_3=means[3][:-1], center_15=means[15][:-1]))
    return predict(paired), predict(swapped) if swapped is not None else None, params


def predict(ends):
    pairs = pd.read_csv(E7 / "pairs.csv", usecols=IDENTITY).query("scene == 'entry'")
    pd.testing.assert_frame_equal(pairs[IDENTITY].reset_index(drop=True), ends[IDENTITY])
    blocks = prepare(list(flights()))
    assert len({b.flight for b in blocks}) == 41 and {b.date for b in blocks} == set(ends.date)
    meta, tapes = candidates(blocks)
    both = locate(pairs, blocks)
    a, b = both[::2], both[1::2]
    s = ends.sign.to_numpy()
    check(s*(a[:, -1, YAW]-a[:, HISTORY, YAW])/RAD, ends.real_A)
    check(s*(b[:, -1, YAW]-b[:, HISTORY, YAW])/RAD, ends.real_B)
    index = meta.set_index(["flight", "us"]).index.get_indexer(zip(ends.A_flight, ends.A_us))
    assert (index >= 0).all()
    np.testing.assert_array_equal(tapes[index], a)
    ha, ua = inputs(a)
    hb, ub = inputs(b)
    design = features(*inputs(tapes), meta.sign)
    own = features(ha, ua, s)
    check(own, design.iloc[index])
    swapped = features(hb, ua, s)
    own["mode"] = swapped["mode"] = ends["mode"]
    # Both actions use the same starting mode and A direction in each pair.
    common = ends[["pair_id", "date", "mode", "sign", "mu_A"]].copy()
    folds, coefficients = [], []
    for date in sorted(ends.date.unique()):
        held = ends.date == date
        keep = meta.date != date
        train = meta[keep]
        train_pairs = ends[~held]
        assert set(train.date) == set(train_pairs.date)
        assert set(train.flight).isdisjoint(meta.loc[~keep, "flight"])
        model = fit(blocks, leave_out=date)
        # Same fold M0 for calibration and evaluation; never pool E8 predictions.
        p = m0(model, ha, ua, s)
        check(p[held], ends.loc[held, "M0-P_A"])
        common.loc[held, "B_from_A"] = m0(model, ha[held], ub[held], s[held])
        common.loc[held, "B_from_B"] = m0(model, hb[held], ub[held], s[held])
        mu = centers(train_pairs, train_pairs.real_A)
        check(ends.loc[held, "mu_A"], ends.loc[held, "mode"].map(mu))
        calibration = pd.DataFrame({"mu": mu})
        common_inputs = pd.concat([own[held], swapped[held]])
        for name in ("C",)+DIRECT:
            if name == "C":
                raw = p
            else:
                raw, alternate, params = ridge(train, design.loc[keep, COLS[name]], own,
                                               common_inputs if name == "D" else None)
                coefficients.append(params.assign(date=date, method=name))
            offset = centers(train_pairs, raw[~held])
            calibration["center_"+name] = offset
            shift = ends["mode"].map(mu-offset)
            pred = shift+raw
            check(centers(train_pairs, pred[~held]), mu)
            ends.loc[held, name+"_A"] = pred[held]
            if name == "D":
                diagonal, crossed = np.split(alternate, 2)
                common.loc[held, "D_from_A"] = shift[held]+diagonal
                common.loc[held, "D_from_B"] = shift[held]+crossed
        for mode, row in calibration.iterrows():
            paired = train_pairs[train_pairs["mode"] == mode]
            origins = train[train["mode"] == mode]
            folds.append(dict(date=date, mode=mode, train_days=train.date.nunique(),
                              train_origins=len(origins), train_events=origins.event.nunique(),
                              train_pairs=len(paired), paired_days=paired.date.nunique(),
                              held_origins=((~keep) & (meta["mode"] == mode)).sum(),
                              held_events=meta.loc[(~keep) & (meta["mode"] == mode), "event"].nunique(),
                              held_pairs=(ends.loc[held, "mode"] == mode).sum(), **row))
    print("Max B diagonal error vs E8", abs(common.B_from_B-ends["M0-P_B"]).max())
    check(common.B_from_B, ends["M0-P_B"])
    check(common.D_from_A, ends.D_A)
    check(common.mu_A, ends.mu_A)
    assert len(folds) == 16 and len(coefficients) == 24
    assert not ends.isna().any().any() and not common.isna().any().any()
    save(pd.DataFrame(folds), "folds")
    save(pd.concat(coefficients, ignore_index=True), "coefficients")
    save(ends, "endpoints")
    save(common, "common_endpoints")
    return common


def daily_gains(scores, ref, name):
    delta = scores["loss_"+ref]-scores["loss_"+name]
    return delta.groupby(scores.date).mean()


def compare(scores, ref, name):
    daily = daily_gains(scores, ref, name)
    cross = daily_gains(scores[scores.cross], ref, name)
    assert len(daily) == len(cross) == 8
    rest = daily.drop(daily.idxmax()).mean()
    wins = (daily > TOL).sum()
    passed = daily.mean() > TOL and wins >= 5 and rest > TOL and cross.mean() > TOL
    return dict(reference=ref, method=name, gain=daily.mean(), wins=wins,
                ties=(abs(daily) <= TOL).sum(), losses=(daily < -TOL).sum(),
                best_date=daily.idxmax() if abs(daily).max() > TOL else "",
                without_best=rest, cross_gain=cross.mean(), passed=passed)


def summarize(ends, scores):
    summary, daily = [], []
    for sample, sub, pairs in [("all", scores, ends), ("cross", scores[scores.cross], ends[ends.cross])]:
        assert len(sub) == len(pairs)*len(GOALS)
        for name in METHODS:
            gain = daily_gains(sub, "mu", name)
            row = dict(sample=sample, method=name, pairs=len(pairs), decisions=len(sub),
                       loss=macro(sub, sub["loss_"+name]), selected_mae=macro(sub, sub["error_"+name]),
                       oracle_mae=macro(sub, sub.oracle), gain_vs_mu=gain.mean(),
                       wins=(gain > TOL).sum(), ties=(abs(gain) <= TOL).sum(), losses=(gain < -TOL).sum())
            check(row["selected_mae"]-row["oracle_mae"], row["loss"])
            if name != "R_mode":
                err = pairs[name+"_A"]-pairs.real_A
                mid_err = (err+pairs["M0-P_B"]-pairs.real_B)/2
                row.update(A_mae=macro(pairs, abs(err)), A_bias=macro(pairs, err),
                           midpoint_mae=macro(pairs, abs(mid_err)))
            summary.append(row)
        for date, day in sub.groupby("date"):
            rec = dict(sample=sample, date=date, pairs=day.pair_id.nunique(), oracle=day.oracle.mean())
            for name in METHODS:
                rec["loss_"+name] = day["loss_"+name].mean()
            for ref in ("mu", "C", "D-U", "D-X"):
                rec[ref+"_minus_D"] = (day["loss_"+ref]-day.loss_D).mean()
            daily.append(rec)
    comparisons = [compare(scores, "mu", m) for m in ("C",)+DIRECT]
    comparisons.extend(compare(scores, ref, "D") for ref in ("C", "D-U", "D-X"))
    save(pd.DataFrame(summary), "summary")
    save(pd.DataFrame(comparisons), "comparisons")
    table = pd.DataFrame(daily)
    save(table, "daily")
    return table[table["sample"] == "all"]


def stability(common, scores):
    # Crossed commands have no outcome. Only the original choices have measured costs.
    df = scores[["pair_id", "date", "goal_deg", "choice_mu", "choice_D"]].copy()
    df["original_gain"] = scores.loss_mu-scores.loss_D
    df = df.merge(common, on=["pair_id", "date"], validate="many_to_one")
    different = df.choice_mu != df.choice_D
    stable = different.copy()
    results = []
    for method in ("mu", "D"):
        midpoint = {}
        for origin in "AB":
            a = df.mu_A if method == "mu" else df["D_from_"+origin]
            b = df["B_from_"+origin]
            pick = choose(a, b, df.goal_deg)
            df[method+"_at_"+origin] = pick
            stable &= pick == df["choice_"+method]
            midpoint[origin] = (a+b)/2
        same = df[method+"_at_A"] == df[method+"_at_B"]
        shift = abs(midpoint["A"]-midpoint["B"])
        df[method+"_midpoint_gap"] = shift
        for sample, mask in [("all", df.pair_id.notna()), ("disagree", different)]:
            results.append(dict(method=method, sample=sample, pairs=df[mask].pair_id.nunique(),
                                decisions=mask.sum(), same=same[mask].sum(), rate=same[mask].mean(),
                                midpoint_gap=shift[mask].mean()))
    df["group"] = np.select([stable, different], ["stable", "sensitive"], default="agree")
    assert (df.loc[~different, "original_gain"] == 0).all()
    contributions = []
    for label in ("stable", "sensitive"):
        mask = df.group == label
        delta = df.original_gain.where(mask, 0.)
        contributions.append(dict(group=label, pairs=df[mask].pair_id.nunique(),
                                  decisions=mask.sum(), corrected=(delta > TOL).sum(),
                                  worsened=(delta < -TOL).sum(), ties=(mask & (abs(delta) <= TOL)).sum(),
                                  contribution=macro(df, delta)))
    check(sum(r["contribution"] for r in contributions), macro(scores, scores.loss_mu-scores.loss_D))
    save(df.drop(columns=list(common.columns[2:])), "common_choices")
    save(pd.DataFrame(results), "stability")
    save(pd.DataFrame(contributions), "contributions")


def plot(daily):
    fig = Figure(figsize=(10, 4.4), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(daily))
    ax.axhline(0, color="#334155", lw=.9)
    for offset, col, label, color in [(-.19, "mu_minus_D", "μ − D", "#126782"),
                                       (.19, "D-U_minus_D", "D-U − D", "#dc792e")]:
        ax.bar(x+offset, daily[col], .38, color=color, label=label)
    ax.set_title("转入 2 s ｜ 正值表示 D 减少了选错损失", loc="left", fontproperties=FONT, fontsize=14)
    ax.set_ylabel("日均损失减少量 (°)", fontproperties=FONT, fontsize=11)
    ax.set_xticks(x, [f"{date[5:]} (n={n})" for date, n in zip(daily.date, daily.pairs)])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.22)
    fig.savefig(OUT / "daily_gains.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ends, base = reproduce()
    common = predict(ends)
    scores = score(ends, base, METHODS)
    save(scores, "scores")
    daily = summarize(ends, scores)
    stability(common, scores)
    plot(daily)
