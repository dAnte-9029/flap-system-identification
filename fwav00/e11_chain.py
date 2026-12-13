"""E11: held-date roll response, heading transfer and offline continuations."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from e10_response import (ID, OUT as E10, TOL, check, conditions, dataset, first_stage,
                          quantiles, weights)
from e45_common import FONT, STEP_US
from e7_decision import GAP, LIMIT
from e9_entry import REF, X, inputs
from records import flights
from study import (BANK, DT, ELEV, FWD, HISTORY, P, R, RAD, RIGHT, TH, V, W, YAW,
                   forward, prepare)

OUT = Path(__file__).resolve().parent / "diagnostics_e11"
H = HISTORY
HORIZONS = range(3, 11)


def save(table, stem):
    table.to_csv(OUT / (stem+".csv"), index=False)


def previous(stem):
    return pd.read_csv(E10 / (stem+".csv"), float_precision="round_trip")


def match(ids, z, u, old, shape):
    """No outcome arguments. Greedy same-day contrasts oriented strong to weak."""
    state = z[X[1:9]].to_numpy()
    rows = []
    for i, a in enumerate(ids.itertuples()):
        mask = ((ids.date == a.date) & (ids["mode"] == a.mode) & (ids.sign == a.sign)
                & (ids.event != a.event) & (u[i]-u >= 4)
                & ((ids.flight != a.flight) | (abs(ids.us-a.us) >= GAP)))
        for j in np.flatnonzero(mask):
            parts = [abs(state[i]-state[j])]
            for seq in (old, shape):
                parts.append(np.sqrt(np.mean((seq[i]-seq[j])**2, axis=0)))
            d = np.concatenate(parts)/np.r_[LIMIT, 4., 3., .07]
            distance = np.sqrt((d**2).mean())
            if distance <= .75 and d.max() <= 1.5:
                rows.append(dict(strong=i, weak=j, date=a.date, distance=distance,
                                 peak=d.max(), gap=u[i]-u[j], cross=a.flight != ids.at[j, "flight"]))
    edges = pd.DataFrame(rows).sort_values(["distance", "strong", "weak"], ignore_index=True)
    used, times = set(), {}
    edges["selected"] = False
    for e in edges.itertuples():
        pair = ids.loc[[e.strong, e.weak]]
        if used.intersection(pair.event):
            continue
        if any(abs(row.us-us) < GAP for row in pair.itertuples() for us in times.get(row.flight, [])):
            continue
        edges.at[e.Index, "selected"] = True
        used.update(pair.event)
        for row in pair.itertuples():
            times.setdefault(row.flight, []).append(row.us)
    chosen = edges[edges.selected]
    assert (len(edges), len(chosen), len(used), chosen.date.nunique(), chosen.cross.sum()) == (37, 15, 30, 5, 13)
    save(edges, "matches")
    print("Frozen strong/weak pairs", list(zip(chosen.strong, chosen.weak)), flush=True)
    return chosen


def p_inputs(ids, tapes):
    return conditions(ids[ID], *inputs(tapes))


def primary():
    meta, tapes = dataset()
    ids = meta[ID].assign(origin=meta.index)
    coverage = previous("coverage")
    pd.testing.assert_frame_equal(ids[ID], coverage[ID])
    ids["S"] = coverage.S
    assert (ids.flight.nunique(), ids.S.sum(), ids[ids.S].event.nunique()) == (40, 86, 62)
    z, u, old, shape = p_inputs(ids, tapes)
    audit = previous("conditions")
    check(z, audit[z.columns])
    check(u, coverage.U)
    prior = audit["prior_bank_-1"]*ids.sign
    check(prior, ids.sign*tapes[:, H-1, BANK]/RAD)
    crossing = (abs(prior) <= 8) & (ids.sign*tapes[:, H, BANK]/RAD > 8)
    assert ((prior > 8).sum(), (prior[ids.S] > 8).sum(), crossing.sum()) == (133, 40, 96)
    pairs = match(ids, z, u, old, shape)
    return ids, tapes, z, u, pairs


def current_origins(pids):
    # E10.dataset returns only P tapes. Reconstruct K separately from complete blocks.
    blocks = prepare(list(flights()))
    rows = []
    for n, b in enumerate(blocks):
        for k in range(H, len(b.x)):
            x = b.x
            if (forward(x[k]) and abs(x[k, R]/RAD) <= 8
                    and abs((x[k-3:k, BANK]/RAD).mean()) <= 8
                    and abs(x[k-1, BANK]/RAD) <= 8 and abs(x[k, BANK]/RAD) > 8):
                rows.append((b.date, b.flight, n, b.t[k], k, b.mode, int(np.sign(x[k, BANK]))))
    names = ["date", "flight", "block", "us", "k", "mode", "sign"]
    all_k = pd.DataFrame(rows, columns=names).sort_values(["flight", "us"], ignore_index=True)
    last = {}
    all_k["retained"] = False
    for r in all_k.itertuples():
        if r.flight not in last or r.us-last[r.flight] >= GAP:
            all_k.at[r.Index, "retained"] = True
            last[r.flight] = r.us
    # Only now inspect the right boundary. An incomplete retained row still blocks later ones.
    candidates = all_k[all_k.retained].copy()
    candidates["complete"] = [r.k+10 < len(blocks[r.block].x) for r in candidates.itertuples()]
    index = pids.set_index(["flight", "us"]).origin
    candidates["P_origin"] = index.reindex(zip(candidates.flight, candidates.us)).values
    save(candidates, "K_retained")
    ids = candidates[candidates.complete].reset_index(drop=True)
    ids["origin"] = ids["event"] = ids.index
    counts = candidates.groupby(["date", "flight", "mode", "sign"]).agg(
        retained=("us", "size"), complete=("complete", "sum"), shared=("P_origin", "count"))
    counts["truncated"] = counts.retained-counts.complete
    save(counts.reset_index(), "K_counts")
    assert ids.groupby("flight").us.diff().dropna().ge(GAP).all()
    windows = []
    for row in ids.itertuples():
        b = blocks[row.block]
        span = slice(row.k-H, row.k+11)
        assert (np.diff(b.t[span]) == STEP_US).all() and row.us == b.t[row.k]
        windows.append(b.x[span])
    print("K eligible / retained / complete / shared with P", len(all_k), len(candidates),
          len(ids), ids.P_origin.count(), flush=True)
    return ids, np.stack(windows)


def k_inputs(tapes):
    """Use exactly the six rows through k. Never construct the P feature vector."""
    hist = tapes[:, :H+1]
    x = hist[:, -1]
    u = abs(x[:, BANK]/RAD)
    s = np.sign(x[:, BANK])
    prev = hist[:, -4:-1, REF].mean(axis=1)
    dr = x[:, R]-hist[:, -3, R]
    dyaw = x[:, YAW]-hist[:, -3, YAW]
    data = np.column_stack([s, s*x[:, R]/RAD, x[:, P]/RAD, x[:, V], x[:, W],
                            x[:, FWD], s*x[:, RIGHT], s*dr/RAD, s*dyaw/RAD,
                            s*prev[:, 0]/RAD, prev[:, 1]/RAD, prev[:, 2],
                            1/x[:, V], x[:, ELEV]/RAD, x[:, TH]])
    return pd.DataFrame(data, columns=X+["inv_tas", "pitch_ref0", "thrust_ref0"]), u


def targets(group, ids, tapes):
    s = ids.sign.to_numpy()
    roll = tapes[:, :, R]
    labels = {}
    for h in (HORIZONS if group == "P" else range(1, 11)):
        labels[f"roll{h}"] = s*(roll[:, H+h]-roll[:, H])/RAD
    if group == "P":
        labels["past"] = s*(roll[:, H-2]-roll[:, H-5])/RAD
        yaw = tapes[:, :, YAW]
        # Each measured mean represents the interval ending at that knot.
        turn = np.cumsum(np.tan(roll[:, H+1:]), axis=1)
        for h in HORIZONS:
            labels[f"yaw{h}"] = s*(yaw[:, H+h]-yaw[:, H])/RAD
            labels[f"int{h}"] = s*DT*9.81*turn[:, h-1]/(RAD*tapes[:, H, V])
            if h >= 4:
                labels[f"follow{h}"] = s*tapes[:, H+3:H+h, BANK].mean(axis=1)/RAD
        check(labels["follow4"], s*tapes[:, H+3, BANK]/RAD)
    table = pd.DataFrame(labels)
    assert np.isfinite(table.to_numpy()).all()
    return table


def basis(ids):
    return np.column_stack([np.ones(len(ids)), ids["mode"] == 15, ids.sign])


def project(x, y, w):
    denom = w @ x**2
    if denom <= np.finfo(float).eps:
        return np.nan
    return (w*x) @ y/denom


def transfers(residual, v, design, beta, w):
    # Inner predictions are always held out within the same outer fold.
    e = residual-(design @ beta)*v[:, None]
    params = {}
    for h in HORIZONS:
        params[f"lambda{h}"] = project(residual[f"int{h}"].values, residual[f"yaw{h}"].values, w)
        if h == 3:
            continue
        f = e[f"follow{h}"].values
        aug = np.column_stack([v[:, None]*design, residual[f"follow{h}"]])
        rank = np.linalg.matrix_rank(aug*np.sqrt(w)[:, None])
        params[f"rank_F{h}"] = rank
        for target in ("roll", "yaw"):
            name = f"{target}{h}"
            params["delta_"+name] = project(f, e[name].values, w) if rank == 4 else np.nan
    return params


def nested(group, ids, z, u, labels):
    """One joint solve per split, with separate coefficients for each right-hand side."""
    counts, coefficients, slopes, transfer, outputs, frozen = [], [], [], [], [], []
    for day in sorted(ids.date.unique()):
        train, test = ids[ids.date != day], ids[ids.date == day]
        train_y = labels.loc[train.index].assign(q=u[train.index])
        if any(set(train.loc[train.date != d, "mode"]) != {3, 15} for d in train.date.unique()):
            counts.append(dict(outer=day, estimable=False, reason="missing training mode"))
            continue

        def stage(rows, held):
            assert day not in set(rows.date) and held.date.nunique() == 1
            if held.date.iat[0] != day:
                assert day not in set(held.date)
            pred, _, _, par = first_stage(rows, held, z, train_y.loc[rows.index])
            identity = dict(outer=day, held=held.date.iat[0])
            counts.append(dict(**identity, estimable=True, fit_n=len(rows), fit_days=rows.date.nunique(),
                               fit_events=rows.event.nunique(), held_n=len(held), held_events=held.event.nunique()))
            # Store mode intercepts as two extra rows in the coefficient table.
            bias = pd.DataFrame([dict(feature=f"intercept_{m}",
                                      **{"beta_"+t: pred.attrs[t+str(m)] for t in train_y})
                                 for m in (3, 15)])
            coefficients.append(pd.concat([par, bias]).assign(**identity))
            return pred, par, bias

        parts = []
        for inner_day in sorted(train.date.unique()):
            held = train[train.date == inner_day]
            pred, _, _ = stage(train[train.date != inner_day], held)
            parts.append(train_y.loc[held.index]-pred)
        residual = pd.concat(parts, verify_integrity=True).sort_index()
        assert residual.index.equals(train.index) and not residual.isna().any().any()
        v = residual.pop("q").to_numpy()
        w = weights(train)
        design = basis(train)
        a = design*(v*np.sqrt(w))[:, None]
        b = residual.to_numpy()*np.sqrt(w)[:, None]
        info = pd.Series(w*v**2, index=train.index).groupby(train.event).sum()
        beta, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank != 3 or np.ptp(v) == 0:
            beta[:] = np.nan
        else:
            check(a.T @ (b-a @ beta), 0.)
        for name, coef in zip(labels, beta.T):
            slopes.append(dict(outer=day, target=name, rank=rank, fit_n=len(train),
                               fit_events=len(info), effective_events=info.sum()**2/(info @ info),
                               constant=coef[0], mode15=coef[1], sign=coef[2]))
        if group == "P":
            transfer.append(dict(date=day, **transfers(residual, v, design, beta, w)))

        m, params, bias = stage(train, test)
        q = m.pop("q")
        tau = pd.DataFrame(basis(test) @ beta, index=test.index, columns=labels.columns)
        out = pd.concat([q, m.add_prefix("R0_"), tau.add_prefix("tau_"),
                         (m+tau.mul(u[test.index]-q, axis=0)).add_prefix("R1_")], axis=1)
        outputs.append(out)
        frozen.append((test, params, bias, beta))
    save(pd.DataFrame(counts), group+"_folds")
    save(pd.concat(coefficients, ignore_index=True), group+"_first_stage")
    save(pd.DataFrame(slopes), group+"_slopes")
    oof = pd.concat(outputs, verify_integrity=True).reindex(ids.index)
    return oof, pd.DataFrame(transfer), frozen


def timing_check(group, ids, tapes, oof, frozen, columns):
    """Poison forbidden future rows once, then replay only frozen coefficients."""
    altered = tapes.copy()
    altered[:, H+1:, :] = np.nan
    if group == "P":
        altered[:, H+1:H+3, REF] = tapes[:, H+1:H+3, REF]
        z, u, _, _ = p_inputs(ids, altered)
    else:
        z, u = k_inputs(altered)
    for test, params, bias, beta in frozen:
        idx = test.index
        choose3 = (test["mode"] == 3).values[:, None]
        center = np.where(choose3, params.center3.values, params.center15.values)
        scale = params.scale.to_numpy()
        dev = z.loc[idx].to_numpy()-center
        std = np.divide(dev, scale, where=scale > 0, out=np.zeros_like(dev))
        pred = {}
        for name in [*columns, "q"]:
            col = "beta_"+name
            pred[name] = np.where(choose3[:, 0], *bias[col].values)+std @ params[col].values
        q = pred.pop("q")
        m = np.column_stack(list(pred.values()))
        y = m+(u[idx]-q)[:, None]*(basis(test) @ beta)
        check(q, oof.loc[idx, "q"])
        check(m, oof.loc[idx, ["R0_"+c for c in columns]])
        check(y, oof.loc[idx, ["R1_"+c for c in columns]])
    print(group, "frozen timing check passed", flush=True)


def verify_e10(ids, u, labels, oof):
    old = previous("predictions")
    pd.testing.assert_frame_equal(ids[ID+["origin", "S"]], old[ID+["origin", "S"]])
    cols = dict(U=u, Y=labels.yaw10, q=oof.q, R0=oof.R0_yaw10, R1=oof.R1_yaw10)
    for name, current in cols.items():
        check(current, old[name])
    print("E10 maximum discrepancy", max(abs(old[n]-v).max() for n, v in cols.items()))
    for rows, expected in [(ids, [12.327, 12.500]), (ids[ids.S], [11.888, 11.325])]:
        idx, w = rows.index, weights(rows)
        check(w, old.loc[idx, "weight" if len(rows) == 250 else "weight_S"])
        rmse = [np.sqrt(w @ (labels.yaw10[idx]-oof.loc[idx, m+"_yaw10"])**2) for m in ("R0", "R1")]
        np.testing.assert_array_equal(np.round(rmse, 3), expected)
        print("E10 RMSE", len(idx), rmse)


def offline(ids, tapes, labels, oof, link):
    """Only this post-prediction step uses held-out roll integrals or follow-on inputs."""
    save(link, "transfer")
    coef = link.set_index("date").loc[ids.date].set_axis(ids.index)
    b2 = ids.sign*tapes[:, H+2, BANK]/RAD
    diag = {"b2": b2}
    for h in HORIZONS:
        m = oof[f"R0_yaw{h}"]
        for name, j in [("predJ", oof[f"R1_int{h}"]), ("realJ", labels[f"int{h}"])]:
            diag[name+str(h)] = m+coef[f"lambda{h}"]*(j-oof[f"R0_int{h}"])
        if h == 3:
            continue
        diag[f"b{h-1}"] = ids.sign*tapes[:, H+h-1, BANK]/RAD
        for target in ("roll", "yaw"):
            t = target+str(h)
            for name, ref in [("hold", b2), ("known", labels[f"follow{h}"])]:
                diag[name+"_"+t] = oof["R1_"+t]+coef["delta_"+t]*(ref-oof[f"R1_follow{h}"])
    return pd.DataFrame(diag)


def comparisons(group):
    for h in (HORIZONS if group == "P" else range(1, 11)):
        yield h, "roll", "R0", "R1"
    if group == "K":
        return
    yield 0, "past", "R0", "R1"
    for h in HORIZONS:
        yield h, "int", "R0", "R1"
        yield h, "yaw", "R0", "R1"
        for ref in ("R0", "R1"):
            for name in ("predJ", "realJ"):
                yield h, "yaw", ref, name
        if h >= 4:
            for t in ("roll", "yaw"):
                for ref, name in [("R1", "known"), ("hold", "known"), ("R1", "hold")]:
                    yield h, t, ref, name


def column(name, t, h):
    if name in ("predJ", "realJ"):
        return name+str(h)
    return name+"_"+t+(str(h) if h else "")


def gain_stats(daily):
    ok = np.isfinite(daily).all()
    best = daily.idxmax() if ok else None
    return dict(wins=(daily > TOL).sum(), ties=(abs(daily) <= TOL).sum(),
                losses=(daily < -TOL).sum(), best_day=best,
                without_best=daily.drop(best).mean() if ok and len(daily) > 1 else np.nan)


def evaluate(group, ids, u, targets, oof, diag=None):
    table = pd.concat([ids, targets, oof, diag], axis=1).assign(U=u, weight=weights(ids))
    if group == "P":
        table["weight_S"] = 0.
        table.loc[ids.S, "weight_S"] = weights(ids[ids.S])
    save(table, group+"_predictions")
    samples = {group: table}
    if group == "P":
        samples["S"] = table[ids.S]
    summary, daily, slopes, continuation = [], [], [], []
    for sample, frame in samples.items():
        w = weights(frame)
        day_weight = w*frame.date.nunique()
        dates = frame.groupby("date")
        for h, t, ref, name in comparisons(group):
            y = frame[t+(str(h) if h else "")].to_numpy()
            e0 = (frame[column(ref, t, h)].to_numpy()-y)**2
            e1 = (frame[column(name, t, h)].to_numpy()-y)**2
            delta = e0-e1
            ident = dict(sample=sample, h=h, target=t, reference=ref, method=name)
            per_day = pd.DataFrame(dict(date=frame.date, gain=delta*day_weight,
                                        mse0=e0*day_weight, mse1=e1*day_weight))
            d = per_day.groupby("date").sum(min_count=1)
            d["direction"] = np.select([d.gain > TOL, d.gain < -TOL, d.gain.abs() <= TOL],
                                       ["win", "loss", "tie"], default="unavailable")
            d["origins"] = dates.size()
            d["events"] = dates.event.nunique()
            daily.append(d.reset_index().assign(**ident))
            r0, r1 = np.sqrt(w @ e0), np.sqrt(w @ e1)
            check(w @ delta, r0**2-r1**2)
            summary.append(dict(**ident, origins=len(frame), events=frame.event.nunique(),
                                complete8=frame.date.nunique() == 8 and np.isfinite(delta).all(),
                                gain=w @ delta, ref_rmse=r0, rmse=r1, drop=r0-r1, **gain_stats(d.gain)))
        if sample in ("K", "S"):
            scale = 4 if sample == "S" else 1
            for h in (HORIZONS if sample == "S" else range(1, 11)):
                slope = scale*frame[f"tau_roll{h}"].to_numpy()
                row = dict(sample=sample, h=h, reference_gap=scale)
                if np.isfinite(slope).all():
                    row.update(positive=np.average(slope > 0, weights=w), **quantiles(slope, w))
                slopes.append(row)
        if group == "P":
            for h in range(4, 11):
                def rms(values):
                    return np.sqrt(w @ (values-frame.b2).to_numpy()**2)
                continuation.append(dict(sample=sample, h=h, last_ref_step=h-1,
                                         mean_gap_rms=rms(frame[f"follow{h}"]),
                                         step_gap_rms=rms(frame[f"b{h-1}"])))
    metrics = pd.DataFrame(summary)
    keys = ["h", "target", "reference", "method"]
    support = metrics.complete8 & (metrics.gain > 0) & (metrics.wins >= 5) & (metrics.without_best > 0)
    if group == "P":
        gain_s = metrics[metrics["sample"] == "S"].set_index(keys).gain
        support &= metrics.set_index(keys).index.map(gain_s).to_numpy() > 0
        save(pd.DataFrame(continuation), "continuation")
    metrics["supported"] = support.where(metrics["sample"] != "S")
    save(metrics, group+"_summary")
    save(pd.concat(daily, ignore_index=True), group+"_daily")
    save(pd.DataFrame(slopes), group+"_roll_slopes")
    return table, metrics


def pair_diagnostic(table, pairs):
    rows, summary = [], []
    for target, h, names in [("roll", 3, ["R0", "R1"]), ("int", 10, ["R0", "R1"]),
                             ("yaw", 10, ["R0", "R1", "predJ", "realJ", "hold", "known"])]:
        part = pairs[["date", "strong", "weak", "cross", "gap"]].copy()

        def contrast(col):
            return table.loc[part.strong, col].values-table.loc[part.weak, col].values

        part["observed"] = contrast(target+str(h))
        for name in names:
            part[name] = contrast(column(name, target, h))
        rows.append(part.assign(target=target, h=h))
        for subset, g in [("all", part), ("no_0913", part[part.date != "2026-09-13"])]:
            assert len(g) == (15 if subset == "all" else 12)
            mse = {}
            for name in names:
                mse[name] = ((g[name]-g.observed)**2).groupby(g.date).mean()
                valid = abs(g.observed) > TOL
                hits = ((g[name]*g.observed > 0) & (abs(g[name]) > TOL) & valid).sum()
                summary.append(dict(target=target, h=h, subset=subset, method=name,
                                    count=len(g), days=g.date.nunique(), non_ties=valid.sum(),
                                    strong_wins=(g.observed > TOL).sum(), correct=hits,
                                    rmse=np.sqrt(mse[name].mean())))
            if target == "yaw" and subset == "all":
                gain = mse["R0"]-mse["R1"]
                print("Same-day yaw, fraction from 09-13", gain.loc["2026-09-13"]/gain.sum())
                np.testing.assert_array_equal(np.round([np.sqrt(mse[m].mean()) for m in ("R0", "R1")], 3),
                                              [16.379, 12.316])
                assert (g.observed > 0).sum() == (g.R1*g.observed > 0).sum() == 12
    save(pd.concat(rows), "pair_differences")
    save(pd.DataFrame(summary), "pair_summary")


def plot(pm, km):
    fig = Figure(figsize=(12, 10.8), layout="constrained")
    axes = fig.subplots(3, 2).ravel()
    blue, green, orange = "#146789", "#208060", "#c55722"

    def series(ax, sample, target, ref, method, label, color, style):
        m = km if sample == "K" else pm
        g = m[(m["sample"] == sample) & (m.target == target) & (m.reference == ref)
              & (m.method == method)].sort_values("h")
        ax.plot(g.h*DT, g["drop"], color=color, label=label, ls=style, lw=1.9,
                marker="o", ms=5, mfc="white", mew=1.25)
        supported = g[g.supported == True]
        ax.scatter(supported.h*DT, supported["drop"], color=color, s=27, zorder=3)
        ax.set_xticks(g.h*DT)

    series(axes[0], "P", "roll", "R0", "R1", "三格指令 P", blue, "-")
    series(axes[0], "S", "roll", "R0", "R1", "其中有对照 S", green, "-.")
    series(axes[1], "K", "roll", "R0", "R1", "当前指令 K", blue, "-")
    series(axes[2], "P", "yaw", "R0", "R1", "直接预测", blue, "-")
    series(axes[2], "P", "yaw", "R0", "predJ", "预测积分", green, "-")
    series(axes[3], "P", "yaw", "R0", "realJ", "未来实测滚转（离线）", orange, "--")
    for ax, t in zip(axes[4:], ("roll", "yaw")):
        series(ax, "P", t, "R1", "hold", "假定保持", blue, "-")
        series(ax, "P", t, "R1", "known", "后续参考（离线）", orange, "--")
    titles = ["A   滚转变化 · 相对 R0", "A   滚转变化 · 相对 R0",
              "B   航向 · 短指令预测相对 R0", "B   航向 · 实测积分相对 R0",
              "C   滚转变化 · 相对短指令", "C   航向 · 相对短指令"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontproperties=FONT, fontsize=12, loc="left", pad=27)
        ax.legend(prop=FONT, ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, .98))
        ax.set_ylabel("RMSE 降幅 (°)", fontproperties=FONT)
        ax.set_xlabel("时域 (s)", fontproperties=FONT)
        ax.axhline(0, color="#475569", lw=.9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "chain.png", dpi=150)


def main():
    OUT.mkdir(exist_ok=True)
    pi, pt, pz, pu, pairs = primary()
    pl = targets("P", pi, pt)
    po, link, pf = nested("P", pi, pz, pu, pl)
    verify_e10(pi, pu, pl, po)
    timing_check("P", pi, pt, po, pf, pl.columns)
    diag = offline(pi, pt, pl, po, link)
    p, pm = evaluate("P", pi, pu, pl, po, diag)
    pair_diagnostic(p, pairs)

    ki, kt = current_origins(pi)
    kz, ku = k_inputs(kt)
    check(kz.s, ki.sign)
    save(kz.assign(origin=ki.origin), "K_conditions")
    kl = targets("K", ki, kt)
    ko, _, kf = nested("K", ki, kz, ku, kl)
    timing_check("K", ki, kt, ko, kf, kl.columns)
    _, km = evaluate("K", ki, ku, kl, ko)
    plot(pm, km)


if __name__ == "__main__":
    main()
