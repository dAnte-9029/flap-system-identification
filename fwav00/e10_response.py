"""E10: amplitude information in turn entries, using nested held-date residuals."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from e45_common import FONT
from e7_decision import LIMIT
from e9_entry import OUT as E9, REF, X, candidates, features, inputs
from records import flights
from study import HISTORY, RAD, YAW, prepare

OUT = Path(__file__).resolve().parent / "diagnostics_e10"
ID = ["date", "flight", "block", "us", "event", "mode", "sign"]
TOL = 1e-9


def save(table, stem):
    table.to_csv(OUT / f"{stem}.csv", index=False)


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def dataset():
    logs = list(flights())
    assert len(logs) == 41 and len({f[0] for f in logs}) == 8
    meta, tapes = candidates(prepare(logs))
    assert len(meta) == 250 and meta.event.nunique() == 161
    assert meta.groupby("flight").date.nunique().eq(1).all()
    assert meta.groupby("event")[["flight", "block", "sign", "mode"]].nunique().eq(1).all().all()
    assert meta.groupby("mode").size().to_dict() == {3: 80, 15: 170}
    assert meta.groupby("mode").event.nunique().to_dict() == {3: 53, 15: 108}
    for f in pd.read_csv(E9 / "folds.csv").itertuples():
        m = meta[meta["mode"] == f.mode]
        for train, n, e in [(True, f.train_origins, f.train_events),
                            (False, f.held_origins, f.held_events)]:
            part = m[(m.date != f.date) == train]
            assert (len(part), part.event.nunique()) == (n, e)
    return meta, tapes


def conditions(ids, history, short):
    """No outcomes or future state accepted. Mode supplies the intercept separately."""
    base = features(history, short, ids.sign)
    new = short / [RAD, RAD, 1.]
    bank = new[:, :, 0]*ids.sign.to_numpy()[:, None]
    u = bank.mean(axis=1)
    check(u, base.bank)
    assert (u >= 16).all()
    z = base[X].copy()
    z["step1"], z["step2"] = np.diff(bank, axis=1).T
    for channel, name in [(1, "pitch_ref"), (2, "thrust_ref")]:
        for j in range(3):
            z[f"{name}{j}"] = new[:, j, channel]
    z["inv_tas"] = 1./z.tas
    assert z.shape == (len(ids), 21) and np.isfinite(z.to_numpy()).all()
    old = history[:, -4:-1, REF] / [RAD, RAD, 1.]
    shape = new.copy()
    shape[:, :, 0] = bank-u[:, None]
    return z, u, old, shape


def freeze_coverage(ids, history, short):
    """Enumerate directed cross-date edges before examining the outcome."""
    assert list(ids) == ID
    z, u, old, shape = conditions(ids, history, short)
    state = z[X[1:9]].to_numpy()
    events = ids.event.to_numpy()
    coverage = ids.assign(U=u, signed_roll=z.roll, tas=z.tas)
    rows, edges = [], []
    for i, r in enumerate(ids.itertuples()):
        j = np.flatnonzero((ids.date != r.date) & (ids["mode"] == r.mode) & (ids.sign == r.sign))
        # Same direction on both ends, so signed state gaps equal unsigned gaps.
        def rms(ref):
            return np.sqrt(np.mean((ref[j]-ref[i])**2, axis=1))

        diffs = np.column_stack([abs(state[j]-state[i]), rms(old), rms(shape)])
        norm = diffs / np.r_[LIMIT, 4., 3., .07]
        d = np.sqrt(np.mean(norm**2, axis=1))
        peak = norm.max(axis=1)
        close = (d <= .75) & (peak <= 1.5)
        gap = u[j]-u[i]
        valid = close & (abs(gap) >= 4)
        rows.append(dict(eligible_events=len(np.unique(events[j])),
                         near_events=len(np.unique(events[j[close]])),
                         contrast_events=len(np.unique(events[j[valid]])),
                         max_near_gap=abs(gap[close]).max() if close.any() else np.nan,
                         stronger=(gap[valid] > 0).any(), weaker=(gap[valid] < 0).any(),
                         S=valid.any()))
        for pos in np.flatnonzero(valid):
            edges.append((i, j[pos], d[pos], peak[pos], gap[pos]))
    coverage = pd.concat([coverage, pd.DataFrame(rows)], axis=1)
    edge = pd.DataFrame(edges, columns=["i", "j", "distance", "peak", "delta_U"])
    for side in ("i", "j"):
        for name in ID+["U"]:
            edge[f"{side}_{name}"] = coverage[name].to_numpy()[edge[side].to_numpy(dtype=int)]
    edge.sort_values(["i_date", "distance", "i_flight", "i_us", "j_flight", "j_us"],
                     inplace=True, ignore_index=True)
    edge["selected"] = False
    for day, group in edge.groupby("i_date"):
        used = set()
        for row in group.itertuples():
            if row.i_event in used or row.j_event in used:
                continue
            used.update([row.i_event, row.j_event])
            edge.at[row.Index, "selected"] = True
    closest = edge.drop_duplicates("i").set_index("i")
    for c in ["j_date", "j_flight", "j_us", "j_event", "j_U", "distance", "delta_U"]:
        coverage["nearest_"+c] = closest[c]
    chosen = edge[edge.selected]
    coverage["retained"] = coverage.index.isin(chosen.i)
    assert coverage.S.equals(coverage.nearest_distance.notna())
    assert chosen.i_event.is_unique and (chosen.i_date != chosen.j_date).all()
    groups = []
    for (day, mode, sign), part in coverage.groupby(["date", "mode", "sign"]):
        row = dict(date=day, mode=mode, sign=sign)
        for label, sample in [("all", part), ("eligible", part[part.eligible_events > 0]),
                              ("near", part[part.near_events > 0]), ("S", part[part.S]),
                              ("retained", part[part.retained])]:
            row[label+"_n"] = len(sample)
            row[label+"_events"] = sample.event.nunique()
        groups.append(row)
    funnel = pd.DataFrame(groups)
    daily = funnel.groupby("date").sum(numeric_only=True).drop(columns=["mode", "sign"])
    passed = bool(len(chosen) >= 20 and (daily.retained_events >= 3).sum() >= 5)
    # Export only pre-outcome quantities for independent distance and fold checks.
    audit = z.assign(origin=ids.index)
    for k in range(3):
        for c, name in enumerate(("bank", "pitch", "thrust")):
            audit[f"prior_{name}_{k-3}"] = old[:, k, c]
    save(audit, "conditions")
    save(coverage, "coverage")
    save(edge, "event_edges")
    save(funnel, "coverage_groups")
    save(daily.reset_index().assign(enter_R2=passed), "coverage_daily")
    print(daily.to_string(), "\nR2 gate:", passed, "retained:", len(chosen), flush=True)
    return z, u, coverage.S, passed


def weights(part):
    size = part.groupby("event").event.transform("size")
    count = part.groupby("date").event.transform("nunique")
    w = 1./(part.date.nunique()*count*size)
    check(w.sum(), 1.)
    check(w.groupby(part.date).sum(), 1./part.date.nunique())
    check(w.groupby(part.event).transform("sum"), 1./(count*part.date.nunique()))
    return w.to_numpy()


def first_stage(train, test, design, targets):
    """Only in-fold labels enter the weighted, mode-centered ridge regression."""
    assert targets.index.equals(train.index)
    for key in ("date", "flight", "event"):
        assert set(train[key]).isdisjoint(test[key])
    assert test.date.nunique() == 1 and set(train["mode"]) == {3, 15}
    w = weights(train)
    x = design.loc[train.index]
    joint = np.column_stack([x, targets])
    means = {}
    for mode in (3, 15):
        mask = (train["mode"] == mode).to_numpy()
        means[mode] = np.average(joint[mask], axis=0, weights=w[mask])

    def center(frame):
        return np.stack([means[m] for m in frame["mode"]])

    p = x.shape[1]
    centered = joint-center(train)
    scale = np.sqrt(w @ centered[:, :p]**2)
    constant = x.groupby(train["mode"]).nunique().eq(1).all().to_numpy()
    scale[constant] = 0.

    def standardize(a):
        return np.divide(a, scale, where=scale > 0, out=np.zeros_like(a))

    z, t = standardize(centered[:, :p]), centered[:, p:]
    check(w @ z**2, (scale > 0).astype(float))
    check(w @ z, 0.)
    beta = np.linalg.solve((z.T*w) @ z + .10*np.eye(p), z.T @ (w[:, None]*t))
    check(z.T @ (w[:, None]*(t-z @ beta)), .10*beta)
    mu = center(test)
    ze = standardize(design.loc[test.index].to_numpy()-mu[:, :p])
    pred = pd.DataFrame(mu[:, p:]+ze @ beta, index=test.index, columns=targets.columns)
    params = pd.DataFrame(dict(feature=x.columns, scale=scale, center3=means[3][:p],
                               center15=means[15][:p]))
    for j, label in enumerate(targets):
        params["beta_"+label] = beta[:, j]
        for mode in means:
            pred.attrs[label+str(mode)] = means[mode][p+j]
    return pred, z, ze, params


def basis(frame, standardized, model, columns):
    base = np.column_stack([np.ones(len(frame)), frame["mode"] == 15, frame.sign])
    if model == "R1":
        return base
    return np.column_stack([base, standardized[:, columns.get_indexer(["roll", "inv_tas"])]])


def response(train, test, z, ze, columns, inner, model):
    """Test the unpenalized weighted design before any interaction penalty."""
    w = weights(train)
    v, r = inner.v.to_numpy(), inner.r.to_numpy()
    assert inner.index.equals(train.index)
    b = basis(train, z, model, columns)
    a = (np.sqrt(w)*v)[:, None]*b
    target = np.sqrt(w)*r
    info = pd.Series(w*v**2, index=train.index).groupby(train.event).sum()
    norm = np.linalg.norm(a, axis=0)
    normalized = np.divide(a, norm, out=np.zeros_like(a), where=norm > 0)
    sv = np.linalg.svd(normalized, compute_uv=False)
    rank = np.linalg.matrix_rank(a)
    ok = (np.ptp(v) > 0 and (norm > 0).all() and rank == b.shape[1]
          and np.linalg.matrix_rank(normalized) == b.shape[1])
    diag = dict(model=model, rank=rank, estimable=ok, information=info.sum(),
                effective_events=info.sum()**2/(info @ info) if info.sum() else np.nan,
                max_share=info.max()/info.sum() if info.sum() else np.nan,
                max_event=info.idxmax() if info.sum() else np.nan,
                condition=sv[0]/sv[-1] if sv[-1] else np.inf,
                **{f"sv{i+1}": value for i, value in enumerate(sv)})
    if not ok:
        return np.full(len(test), np.nan), diag
    if model == "R2":
        # All five slopes are jointly estimated; only the two interactions shrink.
        penalty = .25*info.sum()
        a = np.vstack([a, np.sqrt(penalty)*np.eye(5)[-2:]])
        target = np.r_[target, 0., 0.]
    beta = np.linalg.lstsq(a, target, rcond=None)[0]
    check(a.T @ (target-a @ beta), 0.)
    diag.update(zip(["beta0", "beta_mode15", "beta_sign", "gamma_roll", "gamma_inv_tas"], beta))
    return basis(test, ze, model, columns) @ beta, diag


def crossfit(ids, design, u, y, models, frozen_q=None, prefix=""):
    """Separate inner residuals per outer fold. A reverse check reuses all q predictions."""
    cache = {} if frozen_q is None else frozen_q
    outer_rows, inner_rows, diagnostics, parameters, counts = [], [], [], [], []
    for day in sorted(ids.date.unique()):
        test = ids[ids.date == day]
        train = ids[ids.date != day]
        assert train.date.nunique() == 7
        labels = pd.DataFrame({"m": y.loc[train.index]}, index=train.index)
        if frozen_q is None:
            labels["q"] = u[train.index]

        def predict_fold(fit_rows, held, omit):
            pred, z, ze, params = first_stage(fit_rows, held, design, labels.loc[fit_rows.index])
            key = (day, omit)
            if frozen_q is None:
                cache[key] = pred.q.copy()
            else:
                assert cache[key].index.equals(held.index)
                pred["q"] = cache[key]
            pred["v"] = u[held.index]-pred.q
            counts.append(dict(outer=day, held=omit or day, stage="inner" if omit else "outer",
                               train_days=fit_rows.date.nunique(), train_n=len(fit_rows),
                               train_events=fit_rows.event.nunique(), held_n=len(held),
                               held_events=held.event.nunique(), **pred.attrs))
            parameters.append(params.assign(outer=day, held=omit or day))
            pred.attrs.clear()
            return pred, z, ze

        folds = []
        for omit in sorted(train.date.unique()):
            fit_rows = train[train.date != omit]
            held = train[train.date == omit]
            assert fit_rows.date.nunique() == 6 and day not in set(fit_rows.date)
            residuals, _, _ = predict_fold(fit_rows, held, omit)
            residuals["r"] = labels.loc[held.index, "m"]-residuals.m
            folds.append(residuals)
        inner = pd.concat(folds, verify_integrity=True).sort_index()
        assert inner.index.equals(train.index) and not inner.isna().any().any()
        pred, z, ze = predict_fold(train, test, None)
        inner_rows.append(train[["date", "event"]].join(inner).assign(
            outer=day, origin=train.index, weight=weights(train)))
        pred["R0"] = pred.m
        for model in models:
            tau, diag = response(train, test, z, ze, design.columns, inner, model)
            pred["tau_"+model] = tau
            pred[model] = pred.m+pred.v*tau
            diagnostics.append(dict(outer=day, **diag))
        outer_rows.append(pred)
    oof = pd.concat(outer_rows, verify_integrity=True).sort_index()
    assert oof.index.equals(ids.index) and len(cache) == 64
    save(pd.DataFrame(counts), prefix+"folds")
    save(pd.concat(parameters), prefix+"first_stage")
    save(pd.DataFrame(diagnostics), prefix+"response")
    save(pd.concat(inner_rows), prefix+"inner")
    return oof, cache


def quantiles(values, w):
    """Inverse weighted empirical CDF, no interpolation between events."""
    x = np.asarray(values)
    order = np.argsort(x)
    cuts = np.searchsorted(np.cumsum(w[order]), [.25, .5, .75])
    return dict(zip(["p25", "p50", "p75"], x[order[cuts]]))


def amplitude(table, models):
    rows = []
    for name, part in [("all", table), *table.groupby("mode")]:
        w = weights(part)
        v = part.v.to_numpy()
        rows.append(dict(mode=name, origins=len(part), events=part.event.nunique(),
                         days=part.date.nunique(), mean_v=w @ v, mae=w @ abs(v),
                         rmse=np.sqrt(w @ v**2), **quantiles(v, w)))
    save(pd.DataFrame(rows), "amplitude")
    supported = table[table.S]
    shifts = []
    if supported.empty:
        return
    for model in models:
        for (mode, sign), part in [(("all", "all"), supported),
                                   *supported.groupby(["mode", "sign"])]:
            w = weights(part)
            delta = 4*part["tau_"+model].to_numpy()
            row = dict(model=model, mode=mode, sign=sign, days=part.date.nunique(),
                       origins=len(part), events=part.event.nunique(), predicted=np.isfinite(delta).sum())
            if np.isfinite(delta).all():
                row.update(positive_weight=w @ (delta > 0), **quantiles(delta, w))
            shifts.append(row)
    save(pd.DataFrame(shifts), "supported_response")


def evaluate(ids, u, y, support, oof, comparisons, passed, prefix=""):
    table = ids.join(oof).assign(origin=ids.index, U=u, S=support, Y=y, weight=weights(ids))
    table["r"] = table.Y-table.m
    table["weight_S"] = 0.
    if support.any():
        table.loc[support, "weight_S"] = weights(ids[support])
    save(table, prefix+"predictions")
    models = sorted({model for pair in comparisons for model in pair})
    if not prefix:
        amplitude(table, [m for m in models if m != "R0"])
    daily, summary = [], []
    for sample, part in [("all", table), ("S", table[support])]:
        if part.empty:
            continue
        for date, frame in [*part.groupby("date"), ("overall", part)]:
            w = weights(frame)
            row = dict(sample=sample, date=date, days=frame.date.nunique(),
                       events=frame.event.nunique(), origins=len(frame))
            sq = {}
            for model in models:
                err = (frame.Y-frame[model]).to_numpy()
                sq[model] = err**2
                row[model+"_n"] = np.isfinite(err).sum()
                row[model+"_mae"] = w @ abs(err)
                row[model+"_rmse"] = np.sqrt(w @ sq[model])
            for ref, model in comparisons:
                key = model+"_vs_"+ref
                # Positive is a reduction in squared error.
                gain = sq[ref]-sq[model]
                resid = {}
                for m in (ref, model):
                    extra = 0 if m == "R0" else frame.v*frame["tau_"+m]
                    resid[m] = (frame.r-extra)**2
                check(gain, resid[ref]-resid[model])
                row[key] = w @ gain
                row[key+"_rmse_drop"] = row[ref+"_rmse"]-row[model+"_rmse"]
            (summary if date == "overall" else daily).append(row)
    daily = pd.DataFrame(daily)
    save(daily, prefix+"daily")
    overall = pd.DataFrame(summary).set_index("sample")
    save(overall.reset_index(), prefix+"summary")
    decisions, supported = [], []
    for ref, model in comparisons:
        key = model+"_vs_"+ref
        complete = np.isfinite(table[[ref, model]].to_numpy()).all()
        for sample in overall.index:
            g = daily[daily["sample"] == sample].set_index("date")[key]
            avg = overall.at[sample, key]
            best = g.idxmax() if g.notna().all() else None
            rest = g.drop(best).mean() if best and len(g) > 1 else np.nan
            ok = (sample == "all" and passed and complete and len(g) == 8 and avg > 0
                  and (g > TOL).sum() >= 5 and rest > 0 and "S" in overall.index
                  and overall.at["S", key] > 0)
            if ok:
                supported.append((ref, model))
            decisions.append(dict(comparison=key, sample=sample, complete_8=complete,
                                  mse_gain=avg, wins=(g > TOL).sum(), ties=(abs(g) <= TOL).sum(),
                                  losses=(g < -TOL).sum(), best_day=best, without_best=rest,
                                  supported=bool(ok) if sample == "all" else None))
    result = pd.DataFrame(decisions)
    save(result, prefix+"comparisons")
    print(prefix, overall.to_string(), "\n", result.to_string(index=False), flush=True)
    return daily, supported


def main():
    OUT.mkdir(exist_ok=True)
    meta, tapes = dataset()
    ids = meta[ID]
    z, u, support, passed = freeze_coverage(ids, *inputs(tapes))
    methods = ["R1", "R2"] if passed else ["R1"]
    comparisons = [("R0", "R1")]
    if passed:
        comparisons.extend([("R1", "R2"), ("R0", "R2")])
    oof, q = crossfit(ids, z, u, meta.y, methods)
    check(meta.y, ids.sign*(tapes[:, HISTORY+10, YAW]-tapes[:, HISTORY, YAW])/RAD)
    daily, supported = evaluate(ids, u, meta.y, support, oof, comparisons, passed)
    if supported:
        needed = sorted({m for pair in supported for m in pair} - {"R0"})
        past = ids.sign*(tapes[:, HISTORY-2, YAW]-tapes[:, HISTORY-5, YAW])/RAD
        reverse, _ = crossfit(ids, z, u, past, needed, frozen_q=q, prefix="past_")
        check(reverse.q, oof.q)
        evaluate(ids, u, past, support, reverse, supported, passed, prefix="past_")
    else:
        print("No supported comparison. Reverse-time check not triggered.")
    plot(daily, passed)


def plot(daily, passed):
    coverage = pd.read_csv(OUT / "coverage_daily.csv").set_index("date")
    gains = daily[daily["sample"] == "all"].set_index("date").loc[coverage.index]
    x = np.arange(len(gains))
    fig = Figure(figsize=(10.5, 6.7), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.bar(x, coverage.S_events, .6, color="#bdd9df", label="有幅值对照")
    bars = top.bar(x, coverage.retained_events, .38, color="#16687d", label="折内两端事件去重后")
    top.bar_label(bars, padding=3, fontsize=9)
    top.axhline(3, ls="--", lw=1, color="#a04a25", label="每日门槛 3 个")
    top.set_ylim(0, coverage.S_events.max()+3)
    top.set_title("跨日强弱对照覆盖", fontproperties=FONT, fontsize=14, loc="left")
    top.set_ylabel("留出事件数", fontproperties=FONT, fontsize=11)
    if passed:
        for shift, col, label, color in [
                (-.25, "R1_vs_R0", "R1 对 R0", "#4798a8"),
                (0, "R2_vs_R1", "R2 对 R1（主比较）", "#c35b23"),
                (.25, "R2_vs_R0", "R2 对 R0", "#515b79")]:
            bottom.bar(x+shift, gains[col], .24, color=color, label=label)
        bottom.axhline(0, color="#334155", lw=.9)
        bottom.set_title("全体起点的留日预测收益", fontproperties=FONT, fontsize=14, loc="left")
        bottom.set_ylabel("均方误差减少量 (°²)", fontproperties=FONT, fontsize=11)
    else:
        bottom.bar(x, coverage.all_events-coverage.near_events, label="无近邻")
        bottom.bar(x, coverage.near_events-coverage.S_events,
                   bottom=coverage.all_events-coverage.near_events, label="近邻幅值差不足")
        bottom.set_ylabel("缺少对照的事件数", fontproperties=FONT)
    bottom.set_xticks(x, [date[5:] for date in coverage.index])
    for ax in (top, bottom):
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, prop=FONT, frameon=False)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(OUT / "daily_gains.png", dpi=150)


if __name__ == "__main__":
    main()
