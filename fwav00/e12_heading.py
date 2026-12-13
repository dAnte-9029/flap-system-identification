"""E12: frozen K roll integrals and nested held-date heading diagnostics."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from e10_response import TOL, check, first_stage, weights
from e11_chain import OUT as E11, basis, gain_stats, k_inputs
from e45_common import FONT, STEP_US
from records import flights
from study import BANK, DT, HISTORY as H, R, RAD, YAW, prepare

OUT = Path(__file__).resolve().parent / "diagnostics_e12"
KEY = ["flight", "us"]
ROLL = [f"roll{j}" for j in range(1, 11)]
IDS = ["origin", "date", "flight", "block", "us", "k", "mode", "sign", "event",
       "retained", "complete", "P_origin", "weight"]
COUNTS = [91, 23, 105, 57, 52, 74, 61, 38]


def save(frame, stem):
    frame.to_csv(OUT / f"{stem}.csv", index=False)


def old(stem, columns=None):
    return pd.read_csv(E11 / f"{stem}.csv", usecols=columns, float_precision="round_trip")


def integral(z, changes):
    angle = (z.roll.to_numpy()[:, None] + changes) * RAD
    return DT * 9.81 / (z.tas.to_numpy() * RAD) * np.tan(angle).sum(axis=1)


def freeze():
    """Lock A before reading any measured outcomes or subsequent references."""
    cols = [[f"R{i}_{t}" for t in ROLL] for i in range(2)]
    pred = old("K_predictions", IDS + cols[0] + cols[1])
    z = old("K_conditions")
    a = pred.merge(z, on="origin", how="outer", validate="1:1").sort_values("origin", ignore_index=True)
    assert len(a) == a.event.nunique() == 501 and not a.duplicated(KEY).any()
    assert a.groupby("date").size().tolist() == COUNTS
    assert (a.tas > 0).all() and a.complete.all() and a.retained.all()
    check(a.s, a.sign)
    check(a.weight, weights(a))
    locked = a[IDS + ["roll", "tas"]].copy()
    for i, names in enumerate(cols):
        locked[f"J{i}"] = integral(a, a[names].to_numpy())
    assert np.isfinite(locked[["J0", "J1"]]).all().all()
    save(locked, "frozen")
    print("Locked 501 J0/J1 pairs", flush=True)
    return locked, a[z.columns.drop("origin")]


def recover(a, z):
    retained = old("K_retained")
    assert len(retained) == 523 and retained.retained.all() and (~retained.complete).sum() == 22
    assert not retained.duplicated(KEY).any()
    pd.testing.assert_frame_equal(retained[retained.complete].reset_index(drop=True), a[retained.columns])
    logs = list(flights())
    assert len(logs) == a.flight.nunique() == 41 and len({f[0] for f in logs}) == 8
    blocks = prepare(logs)
    grid = {}
    for n, b in enumerate(blocks):
        for k, us in enumerate(b.t):
            key = (b.flight, us)
            assert key not in grid
            grid[key] = (n, k)
    windows = []
    for row in retained.itertuples():
        n, k = grid[row.flight, row.us]
        b = blocks[n]
        assert (b.date, n, k, b.mode, np.sign(b.x[k, BANK])) == (
            row.date, row.block, row.k, row.mode, row.sign)
        assert (k + 10 < len(b.x)) == row.complete and k >= H
        if row.complete:
            span = slice(k-H, k+11)
            assert (np.diff(b.t[span]) == STEP_US).all()
            windows.append(b.x[span])
    tapes = np.stack(windows)
    design, u = k_inputs(tapes)
    pd.testing.assert_frame_equal(design, z, atol=TOL, rtol=0)
    prior = old("K_predictions", ["origin", "U", "q"] + ROLL).set_index("origin").loc[a.origin]
    check(u, prior.U)
    s = a.sign.to_numpy()
    d = s[:, None] * (tapes[:, H+1:, R] - tapes[:, H:H+1, R]) / RAD
    check(d, prior[ROLL])
    a = a.assign(Y=s * (tapes[:, H+10, YAW] - tapes[:, H, YAW]) / RAD, J=integral(z, d))
    p = old("P_predictions", KEY + ["origin", "sign", "yaw10", "int10"])
    joined = a[KEY].merge(p, on=KEY, how="left", validate="1:1")
    check(joined.origin, a.P_origin)
    overlap = a.P_origin.notna()
    assert overlap.sum() == 72 and a[overlap].groupby("date").size().iloc[-1] == 1
    for col, name in [("sign", "sign"), ("yaw10", "Y"), ("int10", "J")]:
        check(joined.loc[overlap, col], a.loc[overlap, name])
    a["gY"] = (a.Y - a.J0)**2 - (a.Y - a.J1)**2
    a["gJ"] = (a.J - a.J0)**2 - (a.J - a.J1)**2
    a["c"] = 2 * (a.Y - a.J) * (a.J1 - a.J0)
    check(a.gY, a.gJ + a.c)
    return a, tapes, prior.q.to_numpy()


def score(frame, sample, target, ref, method, part):
    """Each K row is one event. Reweight dates within the requested sample."""
    keys = dict(part=part, sample=sample, target=target, reference=ref, candidate=method)
    e0 = (frame[target] - frame[ref])**2
    e1 = (frame[target] - frame[method])**2
    values = pd.DataFrame(dict(date=frame.date, mse0=e0, mse1=e1, gain=e0-e1))
    if part == "A" and target == "Y":
        values = values.assign(gJ=frame.gJ, c=frame.c, gY=frame.gY, residual_mse=(frame.Y-frame.J)**2,
                               contribution=frame.weight*frame.gY)
    daily = values.groupby("date").agg(lambda x: x.mean(skipna=False))
    daily["origins"] = frame.groupby("date").size()
    daily["ref_rmse"] = np.sqrt(daily.mse0)
    daily["rmse"] = np.sqrt(daily.mse1)
    daily["direction"] = np.select([daily.gain > TOL, daily.gain < -TOL, abs(daily.gain) <= TOL],
                                   ["win", "loss", "tie"], default="unavailable")
    gain = daily.gain.mean(skipna=False)
    stats = gain_stats(daily.gain)
    ok = len(daily) == 8 and np.isfinite(daily.gain).all()
    row = dict(**keys, origins=len(frame), days=len(daily), ref_rmse=np.sqrt(daily.mse0.mean(skipna=False)),
               rmse=np.sqrt(daily.mse1.mean(skipna=False)), gain=gain, **stats,
               supported=(gain > 0 and stats["wins"] >= 5 and stats["without_best"] > 0) if ok else None)
    if "gJ" in daily:
        daily["contribution"] *= daily.origins
        daily["J_rmse"] = np.sqrt(daily.residual_mse)
        row.update(gJ=daily.gJ.mean(), c=daily.c.mean(), gY=daily.gY.mean(),
                   contribution=daily.contribution.sum(), J_rmse=np.sqrt(daily.residual_mse.mean()))
        check(row["gJ"] + row["c"], gain)
    return row, daily.reset_index().assign(**keys)


def evaluate_a(a):
    overlap = a.P_origin.notna()
    rows = []
    for sample, frame in [("all", a), ("new", a[~overlap]), ("overlap", a[overlap])]:
        for target in ("Y", "J"):
            rows.append(score(frame, sample, target, "J0", "J1", "A"))
    summary = pd.DataFrame([r for r, _ in rows]).set_index(["sample", "target"])
    for key, expected in [(("all", "J"), [11.824, 10.950, 7]), (("new", "J"), [11.084, 10.695, 6]),
                          (("overlap", "Y"), [17.106, 14.212, 8])]:
        check(np.round(summary.loc[key, ["ref_rmse", "rmse", "wins"]].to_numpy(float), 3), expected)
    check(np.round(summary.loc[("overlap", "Y"), ["gJ", "c", "gY"]].to_numpy(float), 3),
          [73.445, 17.216, 90.661])
    check(summary.loc[("all", "Y"), "gain"], summary.contribution.iloc[2:].sum())
    print(summary.to_string(), flush=True)
    return rows


def references(tapes, last):
    z, u = k_inputs(tapes)
    for j in range(1, last+1):
        z[f"b{j}"] = z.s * tapes[:, H+j, BANK] / RAD
    return z, u


def coverage(a):
    energy = a.weight @ (a.J1 - a.J0)**2
    rows = []
    for sustained in [False, True]:
        for high in [False, True, None]:
            f = a[a.sustained == sustained]
            if high is not None:
                f = f[f.high == high]
            mass = f.weight.sum()
            missing = sorted(set(a.date) - set(f.date))
            def rmse(col):
                return np.sqrt(weights(f) @ (f.Y - f[col])**2) if mass else np.nan
            rows.append(dict(sustained=sustained, amplitude="all" if high is None else ">=16" if high else "<16",
                             origins=len(f), flights=f.flight.nunique(), days=f.date.nunique(),
                             missing_days="|".join(missing), weight=mass, ref_rmse=rmse("J0"), rmse=rmse("J1"),
                             contribution=f.weight @ f.gY,
                             shift_share=(f.weight @ (f.J1-f.J0)**2)/energy if energy else np.nan))
    result = pd.DataFrame(rows)
    for _, subset in result.groupby(result.amplitude == "all"):
        check(subset.weight.sum(), 1.)
        check(subset.contribution.sum(), a.weight @ a.gY)
        if energy:
            check(subset.shift_share.sum(), 1.)
    save(result, "coverage")
    print(result.to_string(index=False), flush=True)


def replay(test, tapes, last, params, bias, beta):
    """Recompute held-day inputs, applying fixed training-fold transformations only."""
    z, u = references(tapes, last)
    assert z.columns.tolist() == params.feature.tolist()
    mode3 = (test["mode"] == 3).to_numpy()[:, None]
    dev = z.to_numpy() - np.where(mode3, params.center3.to_numpy(), params.center15.to_numpy())
    scale = params.scale.to_numpy()
    x = np.divide(dev, scale, where=scale > 0, out=np.zeros_like(dev))
    pred = x @ params[bias.columns].to_numpy() + np.where(mode3, *bias.to_numpy())
    m, q = pred[:, :-1], pred[:, -1]
    return q, m, m + (u-q)[:, None] * (basis(test) @ beta)


def timing(test, tapes, last, params, bias, beta, expected):
    # Preserve only history, current inputs and allowed bank reference prefix.
    poison = tapes.copy()
    poison[:, H+1:] = np.nan
    poison[:, H+1:H+last+1, BANK] = tapes[:, H+1:H+last+1, BANK]
    for actual, target in zip(replay(test, poison, last, params, bias, beta), expected):
        check(actual, target)
    changed = tapes.copy()
    changed[:, H, BANK] += test.sign.to_numpy() * RAD
    q, m, _ = replay(test, changed, last, params, bias, beta)
    check(q, expected[0])
    check(m, expected[1])


def verify_frozen(a, tapes):
    par = old("K_first_stage")
    slopes = old("K_slopes")
    for day, test in a.groupby("date"):
        p = par[(par.outer == day) & (par.held == day)]
        cols = ["beta_" + col for col in ROLL + ["q"]]
        bias = p.set_index("feature").loc[["intercept_3", "intercept_15"], cols]
        beta = slopes[slopes.outer == day].set_index("target").loc[ROLL, ["constant", "mode15", "sign"]]
        args = (0, p.iloc[:-2], bias, beta.to_numpy().T)
        x = tapes[test.index]
        expected = replay(test, x, *args)
        check(integral(test, expected[1]), test.J0)
        check(integral(test, expected[2]), test.J1)
        timing(test, x, *args, expected)


def nested(a, tapes, label, last, targets):
    """Fit q separately for each prefix. No outer prediction is used for training."""
    z, u = references(tapes, last)
    check(u, a.b0)
    folds, slopes, outputs = [], [], []
    ids = a[["date", "flight", "event", "mode", "sign"]]
    for day, test in ids.groupby("date"):
        train = ids[ids.date != day]
        y = a.loc[train.index, targets].assign(q=u[train.index])
        assert train.date.nunique() == 7 and train.event.is_unique

        def stage(fit, held):
            dates = set(fit.date)
            held_day = held.date.iat[0]
            assert dates == set(ids.date) - {day, held_day}
            assert held.date.nunique() == 1 and day not in dates
            folds.append(dict(condition=label, outer=day, held=held_day, train_dates="|".join(sorted(dates)),
                              train_n=len(fit), held_n=len(held), features=z.shape[1]))
            pred, _, _, params = first_stage(fit, held, z, y.loc[fit.index])
            return pred, params

        if any(set(train.loc[train.date != d, "mode"]) != {3, 15} for d in train.date.unique()):
            for target in targets:
                slopes.append(dict(condition=label, outer=day, target=target, status="missing training mode"))
            outputs.append(pd.DataFrame(np.nan, index=test.index, columns=["q_"+label] +
                                        [name for t in targets for name in prediction_names(t, label)]))
            continue
        parts = []
        for inner, held in train.groupby("date"):
            pred, _ = stage(train[train.date != inner], held)
            parts.append(y.loc[held.index] - pred)
        residual = pd.concat(parts, verify_integrity=True).sort_index()
        assert residual.index.equals(train.index) and np.isfinite(residual).all().all()
        v = residual.pop("q").to_numpy()
        w = weights(train)
        info = w*v**2
        design = basis(train) * (v*np.sqrt(w))[:, None]
        rhs = residual.to_numpy()*np.sqrt(w)[:, None]
        beta, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=None)
        estimable = rank == 3 and np.ptp(v) > 0 and info.sum() > np.finfo(float).eps
        if estimable:
            check(design.T @ (rhs - design @ beta), 0.)
        else:
            beta[:] = np.nan
        for target, coef in zip(targets, beta.T):
            slopes.append(dict(condition=label, outer=day, target=target, train_n=len(train), rank=rank,
                               v_rms=np.sqrt(info.sum()), effective_events=info.sum()**2/(info @ info)
                               if info.sum() else np.nan, constant=coef[0], mode15=coef[1], sign=coef[2],
                               status="ok" if estimable else "rank or residual degeneracy"))
        pred, params = stage(train, test)
        bias = pd.DataFrame([{"beta_"+t: pred.attrs[t+str(m)] for t in y} for m in (3, 15)])
        q = pred.pop("q").to_numpy()
        m = pred.to_numpy()
        plus = m + (u[test.index] - q)[:, None] * (basis(test) @ beta)
        timing(test, tapes[test.index], last, params, bias, beta, (q, m, plus))
        result = {"q_"+label: q}
        for j, target in enumerate(targets):
            minus_name, plus_name = prediction_names(target, label)
            result[minus_name], result[plus_name] = m[:, j], plus[:, j]
        outputs.append(pd.DataFrame(result, index=test.index))
    return pd.concat(outputs, verify_integrity=True).sort_index(), folds, slopes


def prediction_names(target, label):
    if target != "Y":
        return target+"_minus", target+"_plus"
    return {"Z": ("D0", "D1"), "short": ("short_minus", "short_plus"),
            "long": ("long_minus", "long_plus")}[label]


def diagnose(a, tapes, prior_q, rows):
    refs, u = references(tapes, 9)
    a = a.assign(b0=u, **{f"b{j}": refs[f"b{j}"] for j in range(1, 10)})
    a["high"] = a.b0 >= 16
    a["sustained"] = (a.b1 > 8) & (a.b2 > 8)
    assert a.high.sum() == 38 and a[a.P_origin.notna()].high.sum() == 34
    coverage(a)
    a["early"] = (a.b1+a.b2)/2
    a["late"] = a[[f"b{j}" for j in range(3, 10)]].mean(axis=1)
    folds, slopes = [], []
    for label, last, targets in [("Z", 0, ["Y", "early", "late"]), ("short", 2, ["Y"]), ("long", 9, ["Y"])]:
        pred, splits, coef = nested(a, tapes, label, last, targets)
        a = a.join(pred, validate="1:1")
        folds.extend(splits)
        slopes.extend(coef)
        if label == "Z":
            check(a.q_Z, prior_q)
            print("Z q max difference", abs(a.q_Z-prior_q).max())
    save(pd.DataFrame(folds), "folds")
    save(pd.DataFrame(slopes), "slopes")
    save(a, "predictions")
    for t in ("early", "late"):
        rows.append(score(a, "all", t, *prediction_names(t, "Z"), "B"))
    for ref, method in [("D0", "D1"), ("D1", "J1"), ("D1", "short_plus"), ("short_plus", "long_plus"),
                        ("short_minus", "short_plus"), ("long_minus", "long_plus")]:
        rows.append(score(a, "all", "Y", ref, method, "C"))
    summary = pd.DataFrame([r for r, _ in rows])
    daily = pd.concat([d for _, d in rows], ignore_index=True)
    save(summary, "summary")
    save(daily, "daily")
    print(summary.iloc[6:].to_string(index=False))
    return summary, daily


def plot(summary, daily):
    fig = Figure(figsize=(12, 10), layout="constrained")
    axes = fig.subplots(3, 2).ravel()
    blue, teal, orange, red = "#22679d", "#147c72", "#c36b28", "#b4434c"

    def bars(ax, labels, values, colors, title, unit, fmt="%+.2f"):
        rects = ax.bar(np.arange(len(labels)), values, color=colors, width=.67)
        ax.set_xticks(np.arange(len(labels)), labels, fontproperties=FONT)
        ax.set_title(title, loc="left", pad=10, fontproperties=FONT, fontsize=13)
        ax.set_ylabel(unit, fontproperties=FONT)
        ax.axhline(0, color="#45596b", lw=.8)
        ax.bar_label(rects, fmt=fmt, padding=3, fontsize=9)
        ax.margins(y=.19)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right", "bottom"]].set_visible(False)

    for ax, sample, title in zip(axes, ["all", "new"], ["全部 501 个起点", "非重合 429 个起点"]):
        d = daily[(daily.part == "A") & (daily["sample"] == sample) & (daily.target == "Y")]
        bars(ax, d.date.str[5:], d.gain, np.where(d.gain >= 0, blue, red),
             "A   "+title+" · 逐日航向收益", "配对 MSE 收益 (度²)", "%+.1f")
    low = min(ax.get_ylim()[0] for ax in axes[:2])
    high = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(low, high)
    table = pd.read_csv(OUT / "coverage.csv")
    cells = table[table.amplitude != "all"]
    labels = ["未持续\n<16°", "未持续\n≥16°", "持续\n<16°", "持续\n≥16°"]
    bars(axes[2], labels, cells.origins, [blue, blue, teal, teal], "B   两格延续与当前幅值 · 覆盖", "起点数", "%d")
    bars(axes[3], labels, cells.contribution, [blue, blue, teal, teal], "B   各格对全体航向收益的贡献", "原权重贡献 (度²)")
    c = summary[summary.part == "C"].set_index(["reference", "candidate"]).gain
    bars(axes[4], ["D1 对 D0\n加入幅值", "J1 对 D1\n积分对直接"],
         [c["D0", "D1"], c["D1", "J1"]], blue, "C   只用起点可见信息", "配对 MSE 收益 (度²)")
    bars(axes[5], ["增加前两格", "再加七格", "短段加幅值", "长段加幅值"],
         [c["D1", "short_plus"], c["short_plus", "long_plus"], c["short_minus", "short_plus"],
          c["long_minus", "long_plus"]], orange, "C   给定未来参考 · 仅离线诊断", "配对 MSE 收益 (度²)")
    fig.savefig(OUT / "heading.png", dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    locked, z = freeze()
    a, tapes, q = recover(locked, z)
    verify_frozen(a, tapes)
    rows = evaluate_a(a)
    summary, daily = diagnose(a, tapes, q, rows)
    plot(summary, daily)


if __name__ == "__main__":
    main()
