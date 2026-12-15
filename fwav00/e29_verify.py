"""Independent N frame construction, scenario differences and day-weighted accounting."""
import json
import numpy as np
import pandas as pd
import torch
from e21_models import Model
from e27_evaluate import inputs
from e27_solve import load, DAYS, T, EPS
from e29_run import read, LOCAL, OLD, OUT, paths, policy, decide, update

equal = np.testing.assert_array_equal


def check(x, y):
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=0, equal_nan=False)
    return float(np.max(np.abs(np.asarray(x) - np.asarray(y))))


@torch.no_grad()
def manual(net, start, raw, u, sign, angles):
    # Build state at -0.2, 0, 0.2, 0.4. No reset/step or advance.
    states = list(np.vstack((start[4:6, :5], raw[:2])))
    for x, (yaw, roll) in zip(states[2:], angles):
        x[4] = np.radians(sign * yaw)
        x[0] = np.radians(sign * roll)
    frames = []
    for j in (0, 1, 2):
        frames.append(np.r_[states[j + 1][:4], states[j + 1][4] - states[j][4], u[j]])
    x = torch.tensor(states[-1], dtype=torch.float32)
    x[4] = 0
    mu, sd, bias, gain = net.stats
    result = []
    for j in range(2, 10):
        block = torch.tensor(np.stack(frames[-3:]), dtype=torch.float32)
        features = torch.cat((((block - mu) / sd).reshape(-1), torch.zeros(1)))
        change = bias + gain * net.net(features[None])[0]
        x = x + change
        result.append(x.numpy())
        if j < 9:
            frames.append(np.r_[x.numpy()[:4], change[4].item(), u[j + 1]])
    return np.array(result)


def correction(m, direct, x, q):
    h = int(x[0] >= -EPS) * 2 + int(x[1] >= -EPS)
    base = m["baseline"][h]
    return (
        base + np.dot(m["beta"], x - m["center"][h]),
        base + np.dot(direct["beta"], np.r_[x, q] - direct["center"][h]),
    )


def verify():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sub, trees, _, z, f, y = inputs()
    t = load("data")[1]
    p = read(OLD / "prefix.npz")
    c = read(LOCAL / "choices.npz")
    score = read(LOCAL / "scores.npz")
    raw = paths(sub, "ALBH")
    nf = paths(sub, "F")
    equal(p["leaf"], 2 * (trees[:, 0] // 16) + (trees[:, 0] % 2))
    equal(c["actions"][:2], read(OLD / "choices.npz")["actions"][[3, 5]])
    assert not (c["fail"].any() or score["ff"].any())
    models = {}
    for d in DAYS:
        m = read(OLD / f"fit{d}.npz")
        direct = read(LOCAL / f"D{d}.npz")
        a = direct["a"]
        group = (a[:, 0] >= -EPS) * 2 + (a[:, 1] >= -EPS)
        design = np.c_[np.eye(4)[group], a]
        weight = np.sqrt(m["p"])
        coef = np.linalg.lstsq(design * weight[:, None], m["w"] * weight, rcond=1e-12)[
            0
        ]
        check(
            design @ coef,
            m["baseline"][group] + (a - direct["center"][group]) @ direct["beta"],
        )
        models[d] = m, direct, Model(load(f"fit{d}"), "N")
    days = sub.day.values
    weights = np.array([1 / (7 * sum(days == d)) for d in days])
    k = np.full((6, 3, len(days), 121), np.nan)
    j = k.copy()
    mse = k[:5].copy()
    fm = np.empty((5, len(days)))
    gaperr = neterr = 0
    offset = 0
    for r, (i, s, h) in enumerate(zip(c["i"], c["s"], c["k"])):
        m, direct, net = models[days[i]]
        pair = slice(2 * h, 2 * h + 2)
        n = z[0, i, pair]
        mask = p["prefix"][i] == h
        target = T[mask]
        sign = p["sign"][i]
        measured = y[i, :2] + (z[s + 1, i, 2 * h, :2] - f[s + 1, i, :2])
        check(measured[0], y[i, 0])
        x = measured[1] - n[0, 1]
        q = y[i, 0] - n[0, 0] - x / 2
        gc, gd = correction(m, direct, x, q)
        orig = n[:, -1, 0] - n[:, 1, 0]
        bi, bh = np.degrees(c["traj"][r, :, :, -1, 4]) * sign + m["U"]
        b = np.array(
            [orig + m["U"], orig + gc, bi, bh, orig + gd, bi + np.mean(bh - bi)]
        )
        check(b[:5], c["b"][r])

        # Independent two-leaf loss difference, weighted jointly with roll.
        def loss(leaf):
            yaw = b[:, leaf, None, None] + measured[1, 0] + m["xi"][:, None]
            penalty = 0.25 * abs(n[leaf, -1, 1] + m["roll"][:, None])
            return abs(yaw - target) + penalty

        gap = np.einsum("a,mat->mt", m["p"], loss(1) - loss(0))
        gaperr = max(gaperr, check(gap[:5], c["gap"][:, offset : offset + len(target)]))
        offset += len(target)
        action = np.where(
            gap < -EPS, 2 * h + 1, np.where(gap > EPS, 2 * h, p["leaf"][i, mask])
        )
        equal(action[:5], c["actions"][:, s, i][:, mask])
        equal(action[5], score["M"][s, i, mask])
        end = y[i, -1] + (z[s + 1, i, :, -1] - f[s + 1, i, -1])
        cost = abs(end[:, 0, None] - target) + abs(end[:, 1, None]) / 4
        paid = cost[action, np.arange(len(target))]
        k[:, s, i][:, mask] = paid - cost[pair].min(0)
        j[:, s, i][:, mask] = paid - cost.min(0)
        mse[:, s, i][:, mask] = ((b[:5] + measured[1, 0] - end[pair, 0]) ** 2).mean(1)[
            :, None
        ]
        # Poison everything outside the selected prefix, including logged future.
        start = t[p["idx"][i]].copy()
        start[6:] = np.nan
        u = np.tile(start[5, 5:], (2, 10, 1))
        u[:, :, 0] *= np.array(
            [[1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0.5, 0, 0.5, 1, 0.5, 0, 0, 0, 0]]
            if h == 0
            else [[1, 1, 1, 0.5, 0, 0, 0, 0, 0, 0], [1] * 10]
        )
        clean = raw[i].copy()
        clean[2 - 2 * h : 4 - 2 * h] = np.nan
        obs = np.full_like(z[s + 1, i], np.nan)
        obs[2 * h, :2] = [y[i, 0], measured[1]]
        model = dict(m, dc=direct["center"], db=direct["beta"])
        args = net, start, u, clean[pair], sign, obs[2 * h, 1]
        pred, traj, failed = policy(model, *args, obs[2 * h, 0])
        assert not failed
        equal(traj, c["traj"][r])
        selected = decide(
            m, pred, measured[1, 0], n[:, -1, 1], target, p["leaf"][i, mask]
        )[0]
        equal(selected + 2 * h, action[:5])
        obs[2 * h, 0] = np.nan
        only, ok = update(*args)
        assert ok
        equal(only, traj[0])
        mid = n[0, 0] + x / 2
        degenerate, ok = update(*args, mid)
        assert ok
        equal(degenerate, only)
        for method, first in enumerate([mid, y[i, 0]]):
            for leaf in range(2):
                path = manual(
                    net, start, raw[i, 2 * h], u[leaf], sign, [first, measured[1]]
                )
                ref = traj[method, leaf]
                np.testing.assert_allclose(path, ref, rtol=1e-5, atol=1e-5)
                neterr = max(neterr, float(abs(path - ref).max()))
    assert offset == 53361
    for i, d in enumerate(days):
        m, direct, net = models[d]
        e = y[i] - f[0, i]
        gc, gd = correction(m, direct, e[1], e[0] - e[1] / 2)
        base = f[0, i, -1, 0] - f[0, i, 1, 0]
        a = t[p["idx"][i]]
        for method, mid in enumerate([f[0, i, 0] + e[1] / 2, y[i, 0]]):
            path = manual(net, a, nf[i, 0], a[5:15, 5:], p["sign"][i], [mid, y[i, 1]])
            ref = score["tf"][i, method]
            np.testing.assert_allclose(path, ref, rtol=1e-5, atol=1e-5)
            neterr = max(neterr, float(abs(path - ref).max()))
        bi, bh = np.degrees(score["tf"][i, :, -1, 4]) * p["sign"][i] + m["U"]
        bf = np.array([base + m["U"], base + gc, bi, bh, base + gd])
        check(bf, score["bf"][i])
        fm[:, i] = (bf - y[i, -1, 0] + y[i, 1, 0]) ** 2
    check(k[:5], score["K"])
    check(k[5], score["km"])
    check(j[:5], score["J"])
    check(mse, score["mse"])
    check(fm, score["fm"])

    def avg(v):
        return v.mean(axis=(-1, -3)) @ weights

    table = pd.read_csv(OUT / "summary.csv")
    for col, v in dict(
        K=avg(k[:5]),
        J=avg(j[:5]),
        above=avg(j[:5] > 1),
        pair_rmse=np.sqrt(avg(mse)),
        fact_rmse=np.sqrt(fm @ weights),
    ).items():
        check(v, table[col])
    result = json.loads((OUT / "decision.json").read_text())
    diff = k[2] - k[3]
    check(k[0] - k[3], k[0] - k[2] + diff)
    check(j[2] - j[3], diff)
    check(result["delta"], avg(diff))
    for name, v in dict(
        correct_gain=np.maximum(diff, 0),
        wrong_gain=np.minimum(diff, 0),
        center=k[2] - k[5],
        contrast=k[5] - k[3],
        U_Hist=k[0] - k[3],
        U_I=k[0] - k[2],
        C_D=k[1] - k[4],
    ).items():
        check(result[name], avg(v))
    daily = pd.read_csv(OUT / "daily.csv")
    seeds = pd.read_csv(OUT / "seeds.csv")
    for label, v in dict(delta=diff, U_Hist=k[0] - k[3], C_D=k[1] - k[4]).items():
        check(daily[label], [v[:, days == d].mean() for d in DAYS])
        check(seeds[label], v.mean(-1) @ weights)
    check(result["without_best"], daily.delta.drop(daily.delta.idxmax()).mean())
    check(result["without11"], daily.delta[daily.day != 11].mean())
    for name, l, r in [("Hist", 2, 3), ("D", 1, 4)]:
        counts = [
            sum(
                v[l, ..., days == d].mean() > v[r, ..., days == d].mean() + EPS
                for d in DAYS
            )
            for v in (mse.mean(-1), fm)
        ]
        equal(
            counts,
            [result["prediction"][name][key] for key in ("pair_days", "fact_days")],
        )
        assert min(counts) < 5 and not result["prediction"][name]["stable"]
    assert (
        avg(diff) < 0.1
        and avg(k[1] - k[4]) < 0.1
        and result["route"] == "later_feedback_U"
    )
    report = dict(
        cells_per_method=offset,
        blocks=len(c["i"]),
        manual_paths=len(c["i"]) * 4 + 294,
        max_network_error=neterr,
        max_gap_error_deg=gaperr,
        action_mismatches=0,
        delta_deg=avg(diff),
        verified=[
            "D_group_intercepts",
            "E28_U_C",
            "masked_inputs",
            "Hist_equals_I_on_interpolated_frame",
            "manual_N_and_F",
            "all_actions_including_M",
            "K_J_MSE",
            "daily_seed_gains",
            "decompositions",
            "route",
        ],
    )
    print(report)
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    verify()
