"""E6: fixed-axis speed projection, initial drift, and a single roll coefficient."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from diagnose import summarize
from e45_common import FONT, STEP_US, dataset, native_segments
from e5_ground import correlation, integral
from study import BANK, DT, E, FWD, H, HISTORY, R, RAD, RIGHT, TH, V, YAW, fit, run, truth

HERE = Path(__file__).resolve().parent
OUT = HERE / "diagnostics_e6"
OLD = HERE / "diagnostics_e4_e5"
HORIZONS = (2, 6)
# Five completed intervals ending at -0.8, -0.6, -0.4, -0.2 and 0 seconds.
ZERO = HISTORY - 1
assert HISTORY == 5 and STEP_US == 200000


def native_means(records, df, tapes):
    """Unscaled projections for k=-4..30. Fractions are for scoring only."""
    g, aligned, fraction = np.full((3, len(df), HISTORY + H), np.nan)
    counts = np.zeros_like(g, dtype=int)
    for ids, seg, grid, positions in native_segments(records, df, tapes):
        ts = seg.t.values
        edges = grid[:, :1] + STEP_US * np.arange(-HISTORY, H + 1)
        cuts = ts.searchsorted(edges, side="right")
        np.testing.assert_array_equal(cuts[:, HISTORY:] - 1, positions)
        assert np.all(np.diff(cuts, axis=1) > 0)
        for i, edge, cut in zip(ids, edges, cuts, strict=True):
            psi0 = tapes[i, HISTORY, YAW]
            sl = slice(cut[0], cut[-1])
            n = np.diff(cut)
            counts[i] = n
            starts = cut[:-1] - cut[0]

            def means(x):
                return np.add.reduceat(x, starts) / n

            # Only rows in (left, right], in one continuous segment.
            rel = (ts[sl] - np.repeat(edge[:-1], n)) / STEP_US
            assert np.all((rel > 0) & (rel <= 1))
            fraction[i] = means(rel)
            g[i] = means(seg.ve.values[sl] * np.cos(psi0) - seg.vn.values[sl] * np.sin(psi0))
            aligned[i] = means(seg.speed.values[sl] * np.sin(seg.yaw.values[sl] - psi0))
    rows = tapes[:, 1:]
    delta = rows[:, :, YAW] - tapes[:, HISTORY, YAW, None]
    expected = rows[:, :, FWD] * np.sin(delta) + rows[:, :, RIGHT] * np.cos(delta)
    np.testing.assert_allclose(g, expected, atol=1e-10, rtol=0)
    print("Native row counts per interval", counts.min(), counts.max(),
          "fixed-axis max difference", abs(g - expected).max())
    return g, aligned, fraction[:, ZERO+1:]


def run_folds(blocks, df, tapes):
    models = {}
    base = np.full_like(tapes[:, HISTORY:], np.nan)
    scale = np.full(len(df), np.nan)
    for day, part in df.groupby("date"):
        idx = part.index.to_numpy()
        model = fit(blocks, leave_out=day)
        models[day] = model[2]
        scale[idx] = model[2]
        base[idx] = run(model, tapes[idx, :HISTORY+1],
                        tapes[idx, HISTORY:-1, BANK:TH+1], coupled=False)
    assert np.isfinite(base).all() and np.isfinite(scale).all()
    return models, scale[:, None], base


def baseline_check(df, actual, base, yv):
    keys = ["class", "date", "windows", "flights", "horizon_s"]
    for file, y, bias in [("e4_errors", base[:, :, E], "right_m_bias"),
                          ("e5_decomposition", yv, "bias_m")]:
        old = pd.read_csv(OLD / (file + ".csv"))
        if file == "e4_errors":
            old = old[old.variant.eq("B")]
        old = old[old.horizon_s.isin(HORIZONS) & old["class"].isin(df["class"])]
        pieces = []
        for t in HORIZONS:
            k = round(t / DT)
            err = y[:, k] - actual[:, k, E]
            pieces.append(summarize(df, {"right_m_mae": abs(err), bias: err}).assign(horizon_s=t))
        new = pd.concat(pieces).set_index(keys).sort_index()
        ref = old.set_index(keys).sort_index()[new.columns]
        assert ref.index.equals(new.index)
        np.testing.assert_allclose(new, ref, atol=1e-10, rtol=5.1e-10)
        print(file, "max difference vs CSV", abs(new-ref).max().to_dict())


def estimate(df, scales, phi, g, aligned):
    """Recompute training residuals with the current outer scale, never OOF scales."""
    coefficients = []
    held = np.full((len(df), 1), np.nan)
    for day, s in scales.items():
        train = df.loc[df.date != day, ["date", "flight"]].copy()
        assert train.date.nunique() == 7
        idx = train.index.to_numpy()
        r = g[idx] - s * aligned[idx]
        x = phi[idx, 1:] - phi[idx, :1]
        y = r[:, 1:] - r[:, :1]
        train["xx"] = np.mean(x*x, axis=1)
        train["xy"] = np.mean(x*y, axis=1)
        per_flight = train.groupby(["date", "flight"]).mean()
        moments = per_flight.groupby(level="date").mean().mean()
        if moments.xx <= 0:
            raise ValueError(f"Unidentifiable roll slope on fold {day}, denominator {moments.xx}")
        b = moments.xy / moments.xx
        held[df.date == day] = b
        coefficients.append(dict(held_date=day, train_dates=train.date.nunique(),
                                 train_flights=len(per_flight), train_windows=len(train),
                                 scale=s, mean_x2_rad2=moments.xx, mean_xy=moments.xy,
                                 b_mps_per_rad=b))
    assert np.isfinite(held).all()
    return held, pd.DataFrame(coefficients)


def autonomous(base, scale, b, d_o, d_a, d_h, phi_h):
    """Only frozen predictions and origin-available quantities enter the candidates."""
    q = scale * base[:, :, V] * np.sin(base[:, :, YAW])
    roll = base[:, :, R]
    speed = {"M0": q+d_o, "A0": q+d_a, "H": q+d_h,
             "C-A": q+d_a+b*(roll-roll[:, :1]), "C-H": q+d_h+b*(roll-phi_h)}
    diff = integral(speed["M0"]) - base[:, :, E]
    np.testing.assert_allclose(diff, 0, atol=1e-10)
    print("M0 integral max difference", abs(diff).max())
    return speed


def score(df, speeds, controls, observed_g, actual_y, fraction=None):
    """For grid predictions, mean the linear interpolant over actual publication rows."""
    paths = {name: integral(v) for name, v in speeds.items()}
    eligible = {}
    for name, v in speeds.items():
        if fraction is not None:
            # Mean of an affine function = its value at the mean row fraction.
            eligible[name] = v[:, :-1] + fraction * np.diff(v, axis=1)
        elif name not in ("O", "A0"):
            eligible[name] = v[:, 1:]  # qA already uses interval means
    results = []
    for t in HORIZONS:
        k = round(t / DT)
        pos = {name: y[:, k] - actual_y[:, k] for name, y in paths.items()}
        vel = {name: abs(v[:, :k] - observed_g[:, 1:k+1]).mean(axis=1)
               for name, v in eligible.items()}
        for name, control in controls.items():
            metrics = dict(y_mae_m=abs(pos[name]), y_bias_m=pos[name],
                           y_gain_m=abs(pos[control])-abs(pos[name]))
            if name in vel:
                metrics["v_mae_mps"] = vel[name]
                if control in vel:
                    metrics["v_gain_mps"] = vel[control] - vel[name]
            if fraction is not None:
                metrics["net_y_m"] = abs(pos["M0"]) - abs(pos[name])
                metrics["net_v_mps"] = vel["M0"] - vel[name]
            results.append(summarize(df, metrics).assign(horizon_s=t, variant=name, control=control))
    data = pd.concat(results, ignore_index=True)
    keys = ["class", "horizon_s", "variant"]
    daily = data[data.date != "ALL"].copy()
    for pair, y, v in [("gain", "y_gain_m", "v_gain_mps"), ("net", "net_y_m", "net_v_mps")]:
        if y not in data:
            continue
        for label, values in [("y", daily[y]), ("v", daily[v]), ("joint", np.minimum(daily[y], daily[v]))]:
            daily[f"{pair}_{label}_days"] = (values > 0).where(values.notna()).astype(float)
        daily[pair + "_joint"] = daily[pair + "_joint_days"]
    cols = [c for c in daily if c.endswith("_days")]
    totals = daily.groupby(keys)[cols].sum(min_count=1).reset_index().assign(date="ALL")
    flags = daily[keys + ["date"] + [c for c in daily if c.endswith("_joint")]]
    return data.merge(flags, on=keys+["date"], how="left").merge(totals, on=keys+["date"], how="left")


def timing(df, phi, r_o, r_a, q_o, q_a, offline, actual_y):
    corr_o = correlation(phi[:, 1:], r_o[:, 1:] - r_o[:, :1])
    corr_a = correlation(phi[:, 1:], r_a[:, 1:] - r_a[:, :1])
    assert np.isfinite(corr_o + corr_a).all()
    associations = summarize(df, dict(corr_O=corr_o, corr_A=corr_a, change=corr_a-corr_o))
    keys = ["class", "date", "windows", "flights"]
    old = pd.read_csv(OLD / "e5_association.csv").set_index(keys).sort_index()
    now = associations.set_index(keys).sort_index()
    assert now.index.equals(old.index)
    np.testing.assert_allclose(now.corr_O, old.roll_corr, atol=1e-10, rtol=5.1e-10)

    y = {name: integral(offline[name]) for name in ("O", "A0", "A", "H", "grid")}
    high = df[df["class"] == "high"].copy()
    high["class"] = np.where(abs(phi[high.index, 0]) <= 8*RAD, "at_most_8deg", "over_8deg")
    results, strata = [], []
    for t in HORIZONS:
        k = round(t / DT)
        origin = t*(r_a[:, 0]-r_o[:, 0])
        later = integral(q_a - q_o)[:, k]
        history = t*(offline["H"][:, 0]-offline["A"][:, 0])
        total = y["A"][:, k]-y["O"][:, k]
        checks = [total-origin-later, y["H"][:, k]-y["A"][:, k]-history,
                  y["A0"][:, k]-y["O"][:, k]-origin]
        print("Closure", t, "s [A-O, H-A, A0-O]", np.max(np.abs(checks), axis=1))
        np.testing.assert_allclose(checks, 0, atol=1e-10)
        values = dict(origin_abs_m=abs(origin), later_abs_m=abs(later), sum_abs_m=abs(total),
                      history_abs_m=abs(history), opposite=1.*(origin*later < 0),
                      grid_mae_m=abs(y["grid"][:, k]-actual_y[:, k]))
        results.append(summarize(df, values).assign(horizon_s=t))
        improvement = abs(y["O"][:, k]-actual_y[:, k])-abs(y["A0"][:, k]-actual_y[:, k])
        i = high.index
        strata.append(summarize(high, dict(delta_d_abs_mps=abs(origin[i])/t,
                                            origin_abs_m=abs(origin[i]), A0_gain_m=improvement[i]))
                      .assign(horizon_s=t))
    return associations, pd.concat(results), pd.concat(strata)


def main():
    records, blocks, df, tapes = dataset()
    g_all, aligned, fraction = native_means(records, df, tapes)
    scales, scale, base = run_folds(blocks, df, tapes)
    actual = truth(tapes)
    phi = actual[:, :, R]
    g = g_all[:, ZERO:]
    q_o = scale * actual[:, :, V] * np.sin(actual[:, :, YAW])
    q_a_all = scale * aligned
    q_a = q_a_all[:, ZERO:]
    r_o = g - q_o
    r_a_all = g_all - q_a_all
    r_a = r_a_all[:, ZERO:]
    d_o, d_a = r_o[:, :1], r_a[:, :1]
    d_h = r_a_all[:, :ZERO+1].mean(axis=1, keepdims=True)
    phi_h = tapes[:, 1:HISTORY+1, R].mean(axis=1, keepdims=True)
    offline = {"O": q_o+d_o, "A0": q_o+d_a, "A": q_a+d_a, "H": q_a+d_h, "grid": g}
    baseline_check(df, actual, base, integral(offline["O"]))
    associations, effects, strata = timing(df, phi, r_o, r_a, q_o, q_a, offline, actual[:, :, E])

    b, coefficients = estimate(df, scales, phi, g, aligned[:, ZERO:])
    auto = autonomous(base, scale, b, d_o, d_a, d_h, phi_h)
    main_scores = score(df, auto, {"M0":"M0", "A0":"M0", "H":"A0", "C-A":"A0", "C-H":"H"},
                        g, actual[:, :, E], fraction)
    offline["A_measured_roll"] = offline["A"] + b*(phi-phi[:, :1])
    offline["A_predicted_roll"] = offline["A"] + b*(base[:, :, R]-phi[:, :1])
    diagnostic = score(df, offline, {"O":"O", "A0":"O", "A":"A0", "H":"A",
                                    "A_measured_roll":"A", "A_predicted_roll":"A"},
                       g, actual[:, :, E])
    OUT.mkdir(exist_ok=True)
    for name, frame in dict(autonomous=main_scores, offline=diagnostic, effects=effects,
                            strata=strata, correlations=associations, coefficients=coefficients).items():
        frame.to_csv(OUT / (name+".csv"), index=False, float_format="%.12g")
    plot(main_scores)


def plot(scores):
    """Show signed paired gains on the same days, with separate physical units."""
    fig = Figure(figsize=(12, 7.2), facecolor="white")
    axes = fig.subplots(2, 2, sharey=True)
    fig.subplots_adjust(left=.105, right=.97, top=.78, bottom=.14, wspace=.20, hspace=.35)
    fig.text(.055, .92, "预测滚转能否同时改善横向地速和横移？",
             fontproperties=FONT, fontsize=19, color="#183347")
    fig.text(.055, .858, "大转向  ·  455 个窗口，41 架次  |  同一行对应同一天。零线右侧表示误差降低。",
             fontproperties=FONT, fontsize=11, color="#3d596e")
    for row, t in enumerate(HORIZONS):
        part = scores[(scores["class"] == "high") & (scores.horizon_s == t)]
        for col, (key, title) in enumerate([("v_gain_mps", "横向地速（m/s）"), ("y_gain_m", "横移（m）")]):
            ax = axes[row, col]
            data = part.pivot(index="date", columns="variant", values=key)
            y = np.arange(len(data))
            ax.axhspan(7.5, 8.5, color="#e8eff4")
            ax.axvline(0, linewidth=1.2, color="#354d60")
            for i, (k, label, color, shape) in enumerate([
                    ("C-A", "C-A 对 A0", "#156979", "o"), ("C-H", "C-H 对 H", "#c55922", "D")]):
                ypos = y + (i-.5)*.32
                ax.hlines(ypos, 0, data[k], color=color, alpha=.58, lw=1.5)
                ax.scatter(data[k], ypos, c=color, label=label, marker=shape, s=29, zorder=3)
            ax.set_yticks(y, [s[5:] if s != "ALL" else "日期等权" for s in data.index],
                          fontproperties=FONT, fontsize=9)
            ax.set_ylim(8.58, -.6)
            ax.set_title(f"{t} s   {title}", fontproperties=FONT, fontsize=12)
            ax.grid(axis="x", color="#e4eaef")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=9)
            ax.margins(x=.1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(.98, .96),
               ncol=2, frameon=False, prop=FONT)
    fig.text(.055, .032, "改善量 = 相同初始化下无滚转修正的 MAE − 加入滚转修正的 MAE。各面板横轴刻度独立。",
             fontproperties=FONT, fontsize=10, color="#3d596e")
    fig.savefig(OUT / "paired_gains.png", dpi=155)


if __name__ == "__main__":
    main()
