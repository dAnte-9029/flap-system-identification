"""E5 offline identity. The only model parameter used is the original fold's TAS scale."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from pyulog import ULog

from diagnose import TIMES, lateral, prefix, summarize
from e45_common import FONT, OUT, dataset, native_segments, save, verify_e3
from records import DATA, ROOT, ID, latest
from study import DT, E, FWD, H, HISTORY, R, RAD, RIGHT, V, YAW, fit, truth


def integral(v, dt=DT):
    area = .5 * (v[..., 1:] + v[..., :-1]) * dt
    return np.concatenate([np.zeros_like(v[..., :1]), area.cumsum(axis=-1)], axis=-1)


def native_displacement(records, df, tapes):
    result = np.full((len(df), H+1), np.nan)
    times = np.zeros_like(result, dtype=np.int64)
    for ids, seg, _, pos in native_segments(records, df, tapes):
        # Project all velocity samples into the SAME right axis before integrating.
        ts, vn, ve = seg.t.values, seg.vn.values, seg.ve.values
        times[ids] = ts[pos]
        for i, knots in zip(ids, pos):
            sl = slice(knots[0], knots[-1]+1)
            psi = tapes[i, HISTORY, YAW]
            right = ve[sl]*np.cos(psi) - vn[sl]*np.sin(psi)
            path = integral(right, np.diff(ts[sl])*1e-6)
            result[i] = path[knots-knots[0]]
    assert np.isfinite(result).all() and (np.diff(times, axis=1) > 0).all()
    print("Native elapsed time minus nominal (ms), range",
          np.ptp(times, axis=1).min()/1000-6000, np.ptp(times, axis=1).max()/1000-6000)
    return result, times


def wind_at(topics, t):
    """wind.0 is the selected EKF output. Check the active instance at publication."""
    wind = topics.get(("wind", 0))
    selector = topics.get(("estimator_selector_status", 0))
    if wind is None or selector is None:
        return np.full(t.shape, np.nan+1j*np.nan), np.full(t.shape, "missing"), None
    pub = wind["timestamp"].astype("i8")
    wi, age = latest(t, pub)
    sample = wind["timestamp_sample"][wi].astype("i8")
    si, sa = latest(pub[wi], selector["timestamp"].astype("i8"))
    active = selector["primary_instance"][si]
    flag_age = np.full(t.shape, np.inf)
    status = np.zeros(t.shape, bool)
    for instance in np.unique(active):
        flags = topics.get(("estimator_status_flags", instance))
        if flags is None:
            continue
        mask = active == instance
        fi, fa = latest(pub[wi][mask], flags["timestamp"].astype("i8"))
        status[mask] = flags["cs_wind"][fi] == 1
        flag_age[mask] = fa
    vec = wind["windspeed_north"][wi].astype(float) + 1j*wind["windspeed_east"][wi]
    vn, ve = wind["variance_north"][wi], wind["variance_east"][wi]
    missing = ~np.isfinite(age + sa + flag_age)
    stale = (age > 100000) | (t-sample > 350000) | (sa > 1200000) | (flag_age > 1200000)
    invalid = (~status | (sample <= 0) | (sample > pub[wi]) | ~np.isfinite(vec)
               | ~np.isfinite(vn+ve) | (vn <= 0) | (ve <= 0))
    reason = np.select([missing, stale, invalid], ["missing", "stale", "invalid"], default="valid")
    vec[reason != "valid"] = np.nan
    return vec, reason, active


def read_wind(df, times, tapes):
    # Re-open only verified train logs from records.flights; other topics and
    # partitions are not consulted. No wind data enter either model.
    reg = yaml.safe_load((ROOT / "configs/data/trajectory_dataset_registry.yaml").read_text())
    manifest = json.loads((DATA / reg["datasets"][ID]["manifest_path"]).read_text())
    train = manifest["split_contract"]["assignments"]["train"]
    assert set(df.flight) == set(train)
    right = np.full(times.shape, np.nan)
    audit = []
    for name, part in df.groupby("flight"):
        i = part.index.to_numpy()
        path = next(Path(root) / name for root in manifest["source"]["roots"]
                    if (Path(root) / name).exists())
        u = ULog(str(path), message_name_filter_list=["wind", "estimator_selector_status",
                                                     "estimator_status_flags"])
        topics = {(d.name, d.multi_id): d.data for d in u.data_list}
        vec, reason, active = wind_at(topics, times[i])
        right[i] = (vec * np.exp(-1j*tapes[i, HISTORY, YAW, None])).imag
        audit.append(dict(date=part.date.iloc[0], windows=len(i), knots=reason.size,
                          primary0=np.sum(active == 0), primary1=np.sum(active == 1),
                          **{key: (reason == key).sum() for key in ("missing","stale","invalid","valid")}))
    counts = pd.DataFrame(audit).groupby("date").sum()
    assert counts.knots.sum() == counts[["missing","stale","invalid","valid"]].values.sum()
    print("Wind coverage (window knots, including origin)\n", counts.to_string())
    save(counts.reset_index(), "e5_wind_coverage.csv")
    return right


def projection(blocks, df, tapes, observed):
    psi = observed[:, :, YAW]
    speed = observed[:, :, V]
    g = observed[:, :, FWD]*np.sin(psi) + observed[:, :, RIGHT]*np.cos(psi)
    scale = np.empty(len(df))
    check = np.empty_like(psi)
    for date, part in df.groupby("date"):
        i = part.index.to_numpy()
        model = fit(blocks, leave_out=date)
        scale[i] = model[2]
        check[i] = lateral(model, tapes[i, :HISTORY+1], observed[i, :, R],
                           speed[i], psi[i])[:, :, 0]
    q = scale[:, None] * speed * np.sin(psi)
    r = g - q
    yv = integral(q + r[:, :1])
    np.testing.assert_allclose(yv, check, rtol=0, atol=1e-10)
    print("YV max |difference| vs lateral (m)", abs(yv-check).max())
    return integral(g), yv, r-r[:, :1]


def decompose(df, observed, native, grid, yv, dr):
    # Last column is the unwrapped heading consumed by prefix at 0.5 s.
    paths = np.stack([observed[:, :, E], native, grid, yv, integral(-dr),
                      dr, observed[:, :, YAW]], axis=2)
    reports = []
    for t in TIMES:
        y, n, g, v, check, change, _ = prefix(paths, t, -1)[:, -1].T
        e = v-y
        terms = [n-y, g-n, v-g]
        aligned = np.sign(e) * np.array(terms)
        errors = [abs(e-sum(terms)).max(), abs(check-terms[-1]).max(),
                  abs(abs(e)-aligned.sum(axis=0)).max()]
        assert max(errors) < 1e-10
        metrics = dict(right_m_mae=abs(e), bias_m=e, mae_per_s=abs(e)/t,
                       abs_delta_r_mps=abs(change))
        for j, term in enumerate(terms, 1):
            metrics[f"e{j}_mean_m"] = term
            metrics[f"e{j}_mae_m"] = abs(term)
            metrics[f"C{j}_m"] = aligned[j-1]
        result = summarize(df, metrics)
        np.testing.assert_allclose(result[["C1_m","C2_m","C3_m"]].sum(axis=1),
                                   result.right_m_mae, rtol=0, atol=1e-10)
        print(t, "max closure errors [sum, residual integral, C] (m)", errors)
        reports.append(result.assign(horizon_s=t))
    table = pd.concat(reports, ignore_index=True)
    verify_e3(table, "YV", yaw=False)
    return table


def correlation(x, y):
    """One centered association per window; no point-level inference."""
    a = x - x.mean(axis=1, keepdims=True)
    b = y - y.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a*b).sum(axis=1), den, out=np.full(len(x), np.nan), where=den>0)


def associations(df, observed, dr, wind):
    # Align to direction of the largest absolute measured heading excursion.
    psi = observed[:, :, YAW]
    direction = np.sign(psi[np.arange(len(df)), abs(psi).argmax(axis=1)])[:, None]
    assert (direction != 0).all()
    bank, yaw, residual = [direction*x for x in (observed[:, :, R], psi, dr)]
    # Descriptive correlations of the 30 post-origin observations in each 6 s window.
    phi_corr = correlation(bank[:, 1:], residual[:, 1:])
    psi_corr = correlation(yaw[:, 1:], residual[:, 1:])
    assert np.isfinite(phi_corr + psi_corr).all()
    assoc = summarize(df, dict(roll_corr=phi_corr, heading_corr=psi_corr))
    print("Positive flight-averaged correlation days")
    print((assoc[assoc.date != "ALL"].set_index("class")[["roll_corr","heading_corr"]] > 0)
          .groupby(level=0).sum())
    save(assoc, "e5_association.csv")
    wind_change = direction*(wind-wind[:, :1])
    paths = np.stack([residual, wind_change, bank, yaw], axis=2)
    reports = []
    for t in TIMES:
        r, dw, phi, heading = prefix(paths, t, -1)[:, -1].T
        # At 0.5 s require both neighboring wind samples as well as the origin.
        ok = np.isfinite(dw)
        all_rows = summarize(df, dict(aligned_roll_deg=phi/RAD, aligned_heading_deg=heading/RAD,
                                      aligned_delta_r_mps=r))
        common = summarize(df[ok], dict(before_mps=abs(r[ok]), after_mps=abs(r[ok]-dw[ok]),
                                        gain_mps=abs(r[ok])-abs(r[ok]-dw[ok])))
        common = common.rename(columns={"windows":"valid_windows", "flights":"valid_flights"})
        result = all_rows.merge(common, how="left", on=["class","date"], validate="one_to_one")
        reports.append(result.assign(horizon_s=t))
    combined = pd.concat(reports, ignore_index=True)
    better = combined[combined.date != "ALL"].assign(improved=lambda x: x.gain_mps > 0)
    wins = better.groupby(["class", "horizon_s"]).improved.sum().rename("improved_days")
    totals = wins.reset_index().assign(date="ALL")
    save(combined.merge(totals, how="left", on=["class","horizon_s","date"],
                        validate="one_to_one"), "e5_wind.csv")


def plot(table):
    fig = Figure(figsize=(11, 5), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.075, right=.97, top=.73, bottom=.21, wspace=.20)
    fig.text(.05,.90,"大转向  |  已知航向和空速后，横移误差来自哪里？",fontproperties=FONT,fontsize=17)
    fig.text(.05,.81,"左图比较各项误差大小，右图按最终误差方向投影。只有右图的三项可以相加。",
             fontproperties=FONT,fontsize=11)
    a = table[(table["class"]=="high") & (table.date=="ALL")]
    for ax, title, keys in zip(axes, ["各项 MAE（m）", "与最终误差同向的平均分量（m）"],
                               [["e1_mae_m","e2_mae_m","e3_mae_m"],["C1_m","C2_m","C3_m"]]):
        for key, label, color, marker in zip(keys+["right_m_mae"],
                ["位置与地速","网格处理","固定漂移","总 MAE"],
                ["#386ba8","#14958b","#d45b34","#243348"],["s","^","o","x"]):
            ax.plot(TIMES, a[key], marker=marker, color=color, label=label, ms=6,
                    linestyle="--" if marker=="x" else "-", linewidth=1.7)
        ax.axhline(0, lw=.7, color="#577485")
        ax.set_title(title,fontproperties=FONT,fontsize=12)
        ax.set_xlabel("距窗口起点的时间（s）",fontproperties=FONT)
        ax.set_xticks(TIMES, ["0.5","1","2","3","4","6"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color="#e3eaf0")
        ax.legend(loc="upper left",prop=FONT,frameon=False)
    fig.text(.05,.039,"离线诊断  ·  455 个窗口，8 天等权。右图负值表示抵消。固定漂移项包含投影模型未表示的变化。",
             fontproperties=FONT,fontsize=10)
    fig.savefig(OUT / "e5_decomposition.png", dpi=155)


def main():
    records, blocks, df, tapes = dataset()
    actual = truth(tapes)
    native, times = native_displacement(records, df, tapes)
    grid, yv, dr = projection(blocks, df, tapes, actual)
    table = decompose(df, actual, native, grid, yv, dr)
    save(table, "e5_decomposition.csv")
    associations(df, actual, dr, read_wind(df, times, tapes))
    plot(table)


if __name__ == "__main__":
    main()
