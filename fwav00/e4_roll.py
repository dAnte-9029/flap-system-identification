"""E4: nested leave-date-out identification of closed-loop roll response."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from matplotlib.figure import Figure

from diagnose import TIMES, lateral, prefix, summarize
from e45_common import FONT, OUT, dataset, native_segments, save, verify_e3
from study import BANK, E, H, HISTORY, R, RAD, TH, V, YAW, fit, run, truth, wrap

DELAYS = np.arange(0, 401, 50)
CONTROL = {"B": "B", "D": "B", "G": "D", "P": "D", "S": "G", "R": "B"}
STEPS = 10  # 0.2 to 2.0 s, all ten endpoints, including during fitting


def reference_bank(records, df, tapes):
    # Effective availability is the local-position publication carrying the
    # held setpoint, exactly as in prepare(). Never backdate to an earlier row.
    u = np.full((len(df), len(DELAYS), H), np.nan)
    for ids, seg, grid, _ in native_segments(records, df, tapes):
        targets = grid[:, None, :-1] - 1000 * DELAYS[None, :, None]
        index = seg.t.values.searchsorted(targets, side="right") - 1
        assert index.min() >= 0
        assert (seg.sp_time.values[index] <= seg.t.values[index]).all()
        assert (seg.t.values[index] <= targets).all()
        u[ids] = seg.bank.values[index]
    assert np.isfinite(u).all()
    np.testing.assert_array_equal(u[:, 4], tapes[:, HISTORY-1:-2, BANK])
    np.testing.assert_array_equal(u[:, 0], tapes[:, HISTORY:-1, BANK])
    return u


def baseline(model):
    c, a, b, d = model[0][0]
    alpha = -a
    # Only meaningful for well-conditioned stable dynamics.
    if alpha < 1e-8 or abs(b) >= 1 or alpha >= 2*(1+b):
        raise ValueError(f"Invalid steady-state interpretation: {model[0][0]}")
    return np.array([alpha, b, c/alpha, d/alpha, 0.])


def simulate(params, initial, refs, limits, z=0.):
    alpha, beta, offset, gain, slope = params
    target = offset + np.expand_dims(gain + slope*np.asarray(z), -1) * refs
    prev, cur = initial.T
    history = [cur]
    clipped = np.zeros(len(cur), int)
    for value in target.T:
        trial = cur + alpha*(value-cur) + beta*(cur-prev)
        prev, cur = cur, trial.clip(limits[0][R], limits[1][R])
        clipped += cur != trial
        history.append(cur)
    return np.stack(history, axis=1), clipped / refs.shape[1]


def weights(part):
    # One unit per day; equal flights in each day and equal windows per flight.
    n = part.groupby(["date", "flight"]).us.transform("size")
    f = part.groupby("date").flight.transform("nunique")
    w = (1 / (n * f * part.date.nunique())).to_numpy()
    np.testing.assert_allclose(w.sum(), 1)
    return w


def select_delay(blocks, df, outer, initial, refs, observed):
    train_blocks = [b for b in blocks if b.date != outer]
    train = df[df.date != outer]
    daily = []
    for inner, part in train.groupby("date"):
        model = fit(train_blocks, leave_out=inner)
        p, w = baseline(model), weights(part)
        i = part.index
        row = []
        for j in range(len(DELAYS)):
            phi, _ = simulate(p, initial[i], refs[i, j, :STEPS], model[1])
            loss = abs(phi[:, 1:] - observed[i, 1:STEPS+1]).mean(axis=1) / RAD
            row.append(w @ loss)
        daily.append(row)
    assert len(daily) == 7
    scores = np.mean(daily, axis=0)
    index = min(range(len(scores)), key=lambda j: (scores[j], abs(DELAYS[j]-200)))
    return index, scores


def identify(kind, start, initial, refs, observed, limits, z, w):
    # Stable second-order denominator: |beta| < 1, 0 < alpha < 2(1+beta).
    fields, steps = {"G": ([2, 3], [.02, .1]), "P": ([0, 1], [.02, .05]),
                     "S": ([2, 3, 4], [.02, .1, .05])}[kind]
    def unpack(x):
        p = start.copy()
        p[fields] = x
        return p

    def objective(x):
        p = unpack(x)
        if abs(p[1]) >= 1 or not 0 < p[0] < 2 * (1 + p[1]):
            return np.inf
        phi, _ = simulate(p, initial, refs[:, :STEPS], limits, z)
        return w @ abs(phi[:, 1:] - observed[:, 1:STEPS+1]).mean(axis=1) / RAD

    x = start[fields]
    result = minimize(objective, x, method="Nelder-Mead", options={
        "initial_simplex": np.vstack([x, x + np.diag(steps)]),
        "xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    if not result.success or result.fun > objective(x) + 1e-10:
        raise RuntimeError(result.message)
    return unpack(result.x), result.fun


def crossfit(blocks, df, tapes, refs, actual):
    initial = tapes[:, HISTORY-1:HISTORY+1, R]
    v0 = tapes[:, HISTORY, V]
    paths = {k: np.full((len(df), H+1, 3), np.nan) for k in CONTROL}
    params, delays = [], []
    parity = np.zeros(3)
    for day, part in df.groupby("date"):
        idx = part.index.to_numpy()
        train = df[df.date != day]
        i = train.index.to_numpy()
        model = fit(blocks, leave_out=day)
        p = baseline(model)
        j, scores = select_delay(blocks, df, day, initial, refs, actual[:, :, R])
        delays.extend(dict(date=day, tau_ms=t, inner_mae_deg=s, selected=k == j)
                      for k, (t, s) in enumerate(zip(DELAYS, scores)))
        mu, sd = v0[i].mean(), v0[i].std()
        assert sd > 0
        z = (v0 - mu) / sd
        p10, p90 = np.quantile(v0[i], [.1, .9])
        w = weights(train)
        hist = tapes[idx, :HISTORY+1]
        b = run(model, hist, tapes[idx, HISTORY:-1, BANK:TH+1], coupled=False)
        fitted = {"B": p, "D": p}
        for kind in CONTROL:
            if kind == "R":
                roll = actual[idx, :, R]  # offline oracle only
            else:
                k = 4 if kind == "B" else j
                if kind in ("G", "P", "S"):
                    fitted[kind], objective = identify(
                        kind, fitted[CONTROL[kind]], initial[i], refs[i, k],
                        actual[i, :, R], model[1], z[i], w)
                else:
                    train_phi, _ = simulate(p, initial[i], refs[i, k, :STEPS], model[1])
                    objective = w @ abs(train_phi[:, 1:] - actual[i, 1:STEPS+1, R]).mean(1) / RAD
                a, beta, offset, gain, slope = fitted[kind]
                poles = np.roots([1., a-1-beta, beta])
                assert abs(poles).max() < 1
                roll, clips = simulate(fitted[kind], initial[idx], refs[idx, k], model[1], z[idx])
                params.append(dict(date=day, variant=kind, tau_ms=DELAYS[k], alpha=a, beta=beta,
                                   b0_rad=offset, K=gain, Kv=slope, pole1_re=poles[0].real,
                                   pole1_im=poles[0].imag, pole2_re=poles[1].real,
                                   pole2_im=poles[1].imag, clip_fraction=clips.mean(),
                                   v0_mean_mps=mu, v0_sd_mps=sd, v0_p10_mps=p10, v0_p90_mps=p90,
                                   train_mae_deg=objective,
                                   windows=len(idx), flights=part.flight.nunique()))
            horizontal = lateral(model, hist, roll, b[:, :, V])
            result = np.dstack([roll, horizontal])
            if kind == "B":
                original = b[:, :, [R, E, YAW]]
                parity = np.maximum(parity, abs(result-original).max(axis=(0, 1)))
                np.testing.assert_allclose(result, original, atol=1e-10, rtol=0)
                result = original
            paths[kind][idx] = result
        print(day, "selected ms", DELAYS[j], "inner MAE (deg)", scores.round(4))
    print("B max deviation [roll rad, right m, heading rad]", parity)
    assert all(np.isfinite(x).all() for x in paths.values())
    return paths, pd.DataFrame(params), pd.DataFrame(delays)


def evaluate(df, actual, paths):
    results = []
    for t in TIMES:
        target = prefix(actual, t, YAW)[:, -1, [R, E, YAW]]
        errors = {}
        for k, x in paths.items():
            err = prefix(x, t, 2)[:, -1] - target
            err[:, 0] /= RAD
            err[:, 2] = wrap(err[:, 2]) / RAD
            errors[k] = err
        for k, control in CONTROL.items():
            values = {}
            for j, metric in enumerate(["roll_deg", "right_m", "direction_deg"]):
                signed = errors[k][:, j]
                values[metric+"_mae"] = abs(signed)
                values[metric+"_bias"] = signed
                values[metric+"_gain"] = abs(errors[control][:, j]) - abs(signed)
            # Entry is a subset of high, never included twice in the main strata.
            extra = df[df.entry].assign(**{"class": "entry"})
            entry = summarize(extra, {key: a[extra.index] for key, a in values.items()})
            combined = pd.concat([summarize(df, values), entry], ignore_index=True)
            results.append(combined.assign(horizon_s=t, variant=k, control=control))
    table = pd.concat(results, ignore_index=True).rename(columns={"direction_deg_mae": "direction_mae_deg"})
    for k, old in [("B", "Base"), ("R", "R")]:
        verify_e3(table[table.variant == k], old)
    gains = ["roll_deg_gain", "direction_deg_gain", "right_m_gain"]
    daily = table[table.date != "ALL"].copy()
    daily["joint"] = (daily[gains] > 0).all(axis=1)
    keys = ["class", "horizon_s", "variant"]
    for col in gains:
        daily[col] = daily[col] > 0
    wins = daily.groupby(keys)[gains + ["joint"]].sum().add_suffix("_days")
    # Wins describe dates, so show them only on date-equal summary rows.
    wins["date"] = "ALL"
    return table.merge(wins.reset_index(), on=keys + ["date"], how="left", validate="one_to_one")


def plot(table):
    fig = Figure(figsize=(12.4, 5.3), facecolor="white")
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.071, right=.98, bottom=.21, top=.72, wspace=.30)
    fig.text(.05, .89, "大转向  |  滚转改善能否传到航向和横移？", fontproperties=FONT, fontsize=18)
    fig.text(.05, .80, "各自对照的 MAE 减去候选 MAE，正值表示改善。每组保留相同的 455 个窗口。",
             fontproperties=FONT, fontsize=11)
    subset = table[(table["class"] == "high") & (table.date == "ALL")]
    variants = ["D", "G", "P", "S"]
    for ax, col, title in zip(axes, ["roll_deg_gain", "direction_deg_gain", "right_m_gain"],
                              ["滚转（°）", "方向敏感航向（°）", "横移（cm）"]):
        for t, dx, color in [(2, -.18, "#349494"), (6, .18, "#234972")]:
            v = subset[subset.horizon_s == t].set_index("variant").loc[variants, col]
            if col == "right_m_gain":
                v = 100 * v
            bars = ax.bar(np.arange(4)+dx, v, .34, label=f"{t} s", color=color)
            ax.bar_label(bars, fmt="%.2f" if col == "right_m_gain" else "%.3f",
                         fontsize=7.4, padding=3)
        ax.axhline(0, lw=.8, color="#354c62")
        ax.set_xticks(range(4), ["D/B", "G/D", "P/D", "S/G"])
        ax.set_title(title, fontproperties=FONT, fontsize=12)
        ax.margins(y=.21)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ebef")
    axes[-1].legend(loc="lower right", bbox_to_anchor=(1,1.12), frameon=False, ncol=2)
    fig.text(.05, .058, "横轴为候选 / 对照。B 原模型，D 时延，G 稳态映射，P 瞬态动态，S 空速调节。各面板使用各自单位。",
             fontproperties=FONT, fontsize=10)
    fig.savefig(OUT / "e4_transfer.png", dpi=155)


def main():
    records, blocks, df, tapes = dataset()
    refs = reference_bank(records, df, tapes)
    actual = truth(tapes)
    paths, params, delays = crossfit(blocks, df, tapes, refs, actual)
    table = evaluate(df, actual, paths)
    save(delays, "e4_delays.csv")
    save(params, "e4_parameters.csv")
    save(table, "e4_errors.csv")
    plot(table)


if __name__ == "__main__":
    main()
