"""Independent raw hit, draw, primal/dual, original endpoint and routing audit."""
from io import BytesIO
import json
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from e35_lock import LOCAL, OUT, DAYS, READY, ENDS, prepare, M, same, BANK, BASE
from e35_main import MAIN
from e35_solve import toy

errors = []
records = []


def close(x, y):
    x, y = np.array(x, float), np.array(y, float)
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9, equal_nan=False)
    errors.append(abs(x - y).max())


def check(day, kind, s, w, k, eta, dual=None):
    # Reconstruct dual potentials independently by double centering.
    n = len(s)
    row = abs(w.sum(1) - 1 / n).max()
    col = abs(w.sum(0) - 1 / 21).max()
    cost = rel_entr(w, 1 / w.size).sum()
    val = np.sum(w * s)
    if dual is not None:
        u, v = dual[:n], dual[n:]
        upper = u.mean() + v.mean() + max(0.0, (s - u[:, None] - v).max())
    elif eta > 0:
        h = s - eta * np.log(w * w.size)
        u = h.mean(1)
        v = h.mean(0) - h.mean()
        upper = (
            eta * k
            + u.mean()
            + v.mean()
            + eta * np.expm1((s - u[:, None] - v) / eta).mean()
        )
    else:
        # All observed zero-multiplier cases have additive scores.
        close(s - s.mean(1, keepdims=True) - s.mean(0) + s.mean(), np.zeros_like(s))
        upper = s.mean()
    gap = abs(upper - val)
    assert (
        max(row, col) <= 1e-10
        and w.min() >= -1e-12
        and cost - k <= 1e-9
        and gap <= 1e-7
    )
    records.append(
        dict(
            day=day,
            kind=kind,
            row=row,
            column=col,
            negative=max(0.0, -w.min()),
            excess=max(0.0, cost - k),
            gap=gap,
            lower=val,
            upper=max(val, upper),
        )
    )
    return val, upper


def hits(end):
    yaw = end[..., 0, None]
    ok = abs(end[..., 1, None]) <= 10
    left = ok & (abs(yaw - (M - 4)) <= 2)
    right = ok & (abs(yaw - (M + 4)) <= 2)
    return np.stack(
        [
            a.any(-2) & b.any(-2)
            for a, b in zip(np.split(left, 3, axis=-2), np.split(right, 3, axis=-2))
        ],
        -1,
    )


def original(data, raw, offset):
    ref = OUT.with_name("diagnostics_e34")
    for name, keys in [
        ("summary", ["weight", "scoring"]),
        ("deletions", ["weight", "scoring", "removed"]),
    ]:
        old = pd.read_csv(ref / (name + ".csv"))
        old = old[old.weight.isin(["w0", "wN"])].set_index(keys)
        new = pd.read_csv(OUT / f"original_{name}.csv").set_index(keys)
        close(old, new.loc[old.index, old.columns])
    summary = pd.read_csv(OUT / "original_summary.csv").set_index(["weight", "scoring"])
    leave = pd.read_csv(OUT / "original_deletions.csv").set_index(
        ["weight", "scoring", "removed"]
    )
    margins = []
    for mode, paths in (("raw", raw), ("offset", offset)):
        Y = hits(paths)
        F = Y.any(-1).mean(1)
        y = Y.mean(1)
        for drop in (0, *DAYS):
            sel = data["day"] != drop
            w = data["wP"][sel] / (6 if drop else 7)
            values = [w * y[sel, :, a] for a in range(3)]
            B = sum(max(z[:, j].sum() for z in values) for j in range(21))
            U = np.maximum.reduce(values).sum()
            f = np.sum(w * F[sel])
            G = U - B
            row = leave.loc[("wP", mode, drop)] if drop else summary.loc[("wP", mode)]
            close([f, U, B, G], row[["F", "U", "B", "G"]])
            margins.append(G - (0.03 if drop else 0.05))
            if not drop:
                margins.append(f - (data["w0"] * F).sum() / 7 - 1 / 21)
    return min(margins), F


def main():
    small = toy()
    data = dict(np.load(READY))
    summary = json.loads((OUT / "summary.json").read_text())
    main = dict(np.load(MAIN))
    daily = pd.read_csv(OUT / "daily.csv").set_index("day")
    obs = pd.read_csv(OUT / "observed.csv").set_index("day")
    with np.load(ENDS) as end:
        raw = end["raw"]
        offset = raw + end["shift"][:, :, None]
    # Replace all recorded offsets with NaNs, reconstruct every input,
    # then use only those rebuilt inputs and saved primal/dual witnesses.
    buf = BytesIO()
    np.savez(buf, raw=raw, shift=np.full((147, 3, 2), np.nan))
    buf.seek(0)
    clean = prepare(buf)
    for key, value in clean.items():
        same(value, data[key])
    R, O = original(data, raw, offset)
    close(R, summary["R"]["wP"])
    results = []
    for j, d in enumerate(DAYS):
        rows = clean["day"] == d
        n = sum(rows)
        w0, wn, sn = [clean[key][rows] for key in ("w0", "wN", "sN")]
        wp = data["wP"][rows]
        k = rel_entr(wn, w0).sum()
        close(k, data["K"][j])
        p = clean[f"p{d}"]
        with np.load(BANK[d]) as bank:
            err = np.c_[bank["inc"][0, :, 1], bank["q"]]
        with np.load(BASE / "plans.npz") as plans:
            n_end = plans["n"][rows]
        h = clean[f"h{d}"]
        for i, point in enumerate(raw[rows]):
            same(hits(point[None] + err[:, None, None]).any(-1).mean(1), h[i])
            close(p @ hits(n_end[i] + err[:, None]).any(-1), sn[i])
        sp = np.einsum("ijm,j->im", h, p)
        close(sp, clean["sP"][rows])
        check(d, "N", sn, wn, k, 0.10)
        b, _ = check(d, "P", sp, wp, k, data[f"P_eta_{d}"])
        l, ub = check(d, "LP", sp, data[f"primal{d}"], np.inf, 0, data[f"dual{d}"])
        base = np.sum(w0 * sp)
        a = np.sum(wn * sp)
        m = b - a
        if n > 1:
            saved = dict(np.load(LOCAL / f"sample{d}.npz"))
            # Reconstruct PCG64 choice by inversion with the identical uniform stream.
            u = np.random.Generator(np.random.PCG64(35000 + d)).random((512, n))
            cdf = np.cumsum(p)
            idx = np.searchsorted(cdf / cdf[-1], u, side="right")
            same(idx, saved["draws"])
            delta = []
            sample = []
            for r, draw in enumerate(idx):
                H = h[np.arange(n), draw]
                val, _ = check(d, "scenario", H, saved["w"][r], k, saved["eta"][r])
                close(val, saved["value"][r])
                delta.append(np.sum((saved["w"][r] - wp) * H))
                sample.append(np.sum(H * wp) - np.sum(H * wn))
        else:
            close(wn, w0)
            close(wp, w0)
            delta = sample = np.zeros(512)
        close(delta, main[f"delta{d}"])
        close(sample, main[f"m{d}"])
        assert min(delta) >= -1e-10
        info = np.mean(delta)
        var = np.sum((np.asarray(delta) - info) ** 2) / 511
        close(
            [
                base,
                a,
                b,
                b + info,
                m,
                info,
                info - m,
                var,
                np.mean(sample),
                l - base,
                ub - base,
            ],
            daily.loc[
                d,
                [
                    "base",
                    "A",
                    "B",
                    "C",
                    "M",
                    "I",
                    "D",
                    "variance",
                    "sample_M",
                    "L_inf",
                    "L_upper",
                ],
            ],
        )
        with np.load(LOCAL / f"observed{d}.npz") as s:
            v, vub = check(d, "observed", O[rows], s["w"], k, s["eta"])
        mo = np.sum(O[rows] * (wp - wn))
        io = v - np.sum(O[rows] * wp)
        gain = v - np.sum(O[rows] * w0)
        close(mo + io, v - np.sum(wn * O[rows]))
        close([mo, io, io - mo, gain], obs.loc[d, ["M_obs", "I_obs", "D_obs", "gain"]])
        results.append([info - m, var, ub - base, gain, io - mo])
    tests = pd.read_csv(OUT / "stability.csv").set_index("removed")
    D, var, upper, gain, observed = np.array(results).T
    for drop in (0, *DAYS):
        use = np.array(DAYS) != drop
        se = np.linalg.norm(np.sqrt(var[use] / 512)) / sum(use)
        diff = D[use].mean()
        close([diff, se], tests.loc[drop, ["D", "SE"]])
        assert diff > 3 * se + 1e-6 + 1e-9
    assert sum(D > 1e-9) >= 5 and summary["direction"] == 1
    close(
        [D.mean(), upper.mean(), gain.mean(), observed.mean()],
        [summary[k] for k in ["D", "L_upper", "gain", "D_obs"]],
    )
    assert R < 0 and upper.mean() < 1 / 21 - 1e-9 and gain.mean() > 1 / 21 + 1e-9
    assert summary["route"] == "remaining_turn"
    for key in ("base", "A", "B", "C", "M", "I", "D", "L_inf", "N_gain", "sample_M"):
        close(summary[key], daily[key].mean())
    for key in ("M_obs", "I_obs", "gain", "D_obs"):
        close(summary[key], obs[key].mean())
    frame = pd.DataFrame(records)
    cols = ["row", "column", "negative", "excess", "gap"]
    stats = frame.groupby(["day", "kind"])[cols].max()
    stats["count"] = frame.groupby(["day", "kind"]).size()
    stats.to_csv(OUT / "certificates.csv")
    result = dict(
        toy=small,
        solutions=len(frame),
        scenario_count=int((frame.kind == "scenario").sum()),
        max_errors=frame[cols].max().to_dict(),
        max_abs_error=max(errors),
        discrete_mismatches=0,
        shift_replacement="NaN offsets, exact pre-draw inputs, all 3072 scenario certificates and daily results checked",
        route="remaining_turn",
    )
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
