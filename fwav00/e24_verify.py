"""Independent scoring from trajectories. No calls to E24 scoring code."""
import csv, json
from collections import defaultdict
from e24_train import (
    DAYS,
    SEEDS,
    DEST,
    ROOT,
    OUT,
    folder,
    load,
    fold,
    check_weights,
    batches,
)
from e24_replay import simulator, history, command
import torch
import numpy as np
import pandas as pd

eps = 1e-9
metrics = "roll yaw tas roll2 yaw2 tas2".split()
groups = ["mid", "main", "hold", "deviate"]


def table(name, base=DEST):
    with (base / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def close(a, b, tol=eps):
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol, equal_nan=False)


def audit_job(d, s, tr, fit, a, mode):
    p = folder(d, s)
    info = json.loads((p / "done.json").read_text())
    (job,) = [r for r in table("jobs") if int(r["day"]) == d and int(r["seed"]) == s]
    assert {k: str(v) for k, v in info.items()} == job
    for name, keys, seed in [("motion", "M", s), ("heading", "PD", s + 1000)]:
        log = np.load(p / (name + ".npy"))
        assert log.shape == (2000, len(keys)) and np.isfinite(log).all()
        for j, k in enumerate(keys):
            assert info[k + "_steps"] == 2000 and info[k + "_first_cuda_changed"]
            close(log[[0, -1], j], [info[k + "_first"], info[k + "_last"]])
        idx = np.load(p / f"rows{seed}.npy")
        np.testing.assert_array_equal(idx, tr.index.to_numpy()[batches(tr, seed)])
    get = lambda name: torch.load(p / (name + ".pt"), weights_only=True)
    init = get("initial")
    check_weights(init["P"], init["D"])
    check_weights(get("frozen"), get("final")["M"])
    net = simulator(d, s, fit)
    h, m = history(a[:6], mode)
    u = command(a[5:15, 5:])
    whole = net.rollout(h, m, u)
    state = net.reset(h, m)
    for j, action in enumerate(u.unbind(1)):
        state, out, ok = net.step(state, action)
        for k in "PD":
            assert ok[k].all()
            close(out[k], whole[k][:, j], 1e-5)
    changed = u.clone()
    changed[:, 3:] += 0.05
    alt = net.rollout(h, m, changed)
    tape = torch.tensor(a[None], dtype=torch.float32)
    tape[:, 6:, :5] = torch.nan
    path = net.motion(tape, m)
    for k in "PD":
        close(whole[k][:, :3], alt[k][:, :3], 1e-5)
        close(path, whole[k][:, :, :4], 1e-5)
        close(net.heading(k, tape, m, path), whole[k][:, :, 4:], 1e-5)
    tape[:, 5:15, 5] += 0.3
    close(net.heading("P", tape, m, path), whole["P"][:, :, 4:], 1e-5)
    return whole


def direction(gains, seeds=None):
    def positive(y):
        ix = np.flatnonzero(y >= max(y) - eps)[0]
        return y.mean() > eps and sum(y > eps) >= 6 and np.delete(y, ix).mean() > eps

    for sign in [1, -1]:
        if positive(gains * sign) and (seeds is None or sum(seeds * sign > eps) >= 2):
            return sign
    return 0


def check_paths(x, t):
    actual = np.load(ROOT / "truth.npy")
    np.testing.assert_array_equal(actual, t[x.idx, 6:, :5])
    records = {}
    for d in DAYS:
        tr, _, fit = fold(d)
        i = x.index[(x.day == d) & x.main].min()
        frame = pd.read_pickle(ROOT / f"paths{d}.pkl")
        for r in frame.itertuples():
            key = (r.origin, r.kind, r.seed)
            assert key not in records and r.day == d == x.at[r.origin, "day"]
            p = r.path
            assert p.shape == (10, 5) and np.isfinite(p).all() and not r.fail
            assert (p[:, 2] > 0).all() and abs(p[:, :2]).max() < np.pi / 2
            low, high = fit["bounds"]
            assert ((p[:, :4] < low) | (p[:, :4] > high)).any() == r.outside
            records[key] = p
        for s in SEEDS:
            whole = audit_job(d, s, tr, fit, t[x.at[i, "idx"]], x.at[i, "mode"])
            for k in "PD":
                close(whole[k][0], records[i, k + "F", s], 1e-5)
    loss = defaultdict(list)
    response = defaultdict(list)
    expected = set()
    for y, row in zip(actual, x.itertuples()):
        i = row.Index
        for m in "GNOPD":
            for s in SEEDS if m in "PD" else [0]:
                keys = ["O"] if m == "O" else [m + "F", m + "C"]
                if m == "D" and row.deviate:
                    keys.append("XF")
                    np.testing.assert_array_equal(
                        records[i, "XF", s][:3], records[i, "DF", s][:3]
                    )
                    np.testing.assert_array_equal(
                        records[i, "XF", s][:, :4], records[i, "DF", s][:, :4]
                    )
                for k in keys:
                    expected.add((i, k, s))
                    e = (records[i, k, s] - y)[:, [0, 4, 2]]
                    e[:, :2] = np.degrees(e[:, :2])
                    loss[i, k].append(np.r_[np.mean(e * e, axis=0), e[-1] ** 2])
                if m == "P":
                    for k in "FCABH" if row.S else "FC":
                        np.testing.assert_array_equal(
                            records[i, "P" + k, s][:, :4], records[i, "D" + k, s][:, :4]
                        )
                if row.S and m != "O":
                    expected.update((i, m + k, s) for k in "ABH")
                    a, b, h = [records[i, m + k, s] for k in "ABH"]
                    close(a[0], b[0], 1e-5)
                    close(b[:3], h[:3], 1e-5)
                    for pair, diff in [("BA", b - a), ("HB", h - b)]:
                        z = np.degrees(diff[:, [0, 4]]) * row.sign
                        response[m, pair, s, row.day].append(np.c_[z, z[:, 1] < 0])
    assert set(records) == expected
    for r in table("response"):
        mm = (r["model"], r["pair"], int(r["seed"]))
        day = int(r["day"])
        values = np.mean(
            [np.mean(response[mm + (d,)], axis=0) for d in ([day] if day else DAYS)],
            axis=0,
        )
        close(
            values[int(r["step"]) - 1],
            [float(r[k]) for k in ["roll", "yaw", "negative"]],
        )
    return loss, len(records)


def aggregate(x, loss):
    data = {}
    for r in table("daily_mse"):
        g, mode, k, d = r["group"], int(r["mode"]), r["kind"], int(r["day"])
        ix = x.index[x[g] & (x.day == d) & ((mode == 0) | (x["mode"] == mode))]
        assert len(ix) == int(r["n"])
        if not len(ix):
            assert all(r[c] == "不可估" for c in metrics)
            continue
        z = np.stack([loss[i, k] for i in ix]).mean(axis=0)
        close(z.mean(0), [float(r[c]) for c in metrics])
        data[g, mode, k, d] = z
    for r in table("facts", OUT):
        if r["sample"] == "mid":
            z = data["mid", 0, r["kind"], int(r["day"])]
            close(np.sqrt(z[0]), [float(r[c]) for c in metrics])
            assert int(r["fail"]) == int(r["outside"]) == 0 and int(r["n"]) == sum(
                x.day == int(r["day"])
            )

    def block(g, mode, k):
        return np.stack([data[g, mode, k, d] for d in DAYS if (g, mode, k, d) in data])

    for r in table("rmse"):
        z = block(r["group"], int(r["mode"]), r["kind"])
        close(np.sqrt(z.mean((0, 1))), [float(r[c]) for c in metrics])
    pairs = {}
    for r in table("pairs"):
        g, mode, pair = r["group"], int(r["mode"]), r["pair"]
        a, b = [block(g, mode, k)[:, :, 4] for k in pair.split("-")]
        daily = (a - b).mean(1)
        seed = (a - b).mean(0)
        close(daily, [float(r["d" + str(d)]) for d in DAYS if r["d" + str(d)] != "不可估"])
        close(daily.mean(), float(r["mean"]))
        rows = [
            v
            for v in table("seeds")
            if (v["group"], v["mode"], v["pair"]) == (g, str(mode), pair)
        ]
        assert [int(v["seed"]) for v in rows] == SEEDS
        close(seed, [float(v["gain"]) for v in rows])
        stable = direction(daily, seed) if len(daily) == 7 else 0
        assert stable == int(r["stable"])
        if not mode:
            pairs[g, pair] = (daily.mean(), stable)
    passed = {}
    means = lambda g, k: block(g, 0, k).mean(1)
    for r in table("qualification"):
        m = r["model"]
        f, c, o = [means("mid", k) for k in [m + "F", m + "C", "O"]]
        gain = (c - f)[:, :2].sum(1)
        passed[m] = bool(
            direction(gain) == 1
            and all(f.mean(0)[i] + eps < o.mean(0)[i] for i in [0, 1, 4])
            and np.sqrt(f[:, 2].mean()) <= 1.25 * np.sqrt(o[:, 2].mean()) + eps
        )
        assert passed[m] == (r["passed"] == "True")
        close(gain.mean(), float(r["mean"]))
    j, sign = pairs["main", "PF-DF"]
    nominees = []
    result = json.loads((DEST / "decision.json").read_text())
    for m in "PD":

        def ratio(g, c):
            return np.sqrt(means(g, m + "F")[:, c].mean() / means(g, "NF")[:, c].mean())

        limits = [ratio("mid", 0), ratio("hold", 4), ratio("deviate", 4)]
        close(limits, result["ratios"][m])
        if (
            passed[m]
            and pairs["mid", "NF-" + m + "F"][1] == 1
            and ratio("mid", 4) <= 0.98
            and pairs["main", "NF-" + m + "F"][0] > eps
            and max(limits) <= 1.05
        ):
            nominees.append(m)
    keep = next((m for m in ("DP" if sign == 1 else "PD") if m in nominees), "N")
    route = (
        "paired" if nominees else ("tracking" if limits[0] > 1.05 else "identification")
    )
    assert [sign, nominees, keep, route] == [
        result[k] for k in ("J_direction", "nominees", "keep", "next")
    ]
    return dict(
        J=j,
        direction=sign,
        qualification=passed,
        nominees=nominees,
        keep=keep,
        next=route,
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    x = pd.read_pickle(ROOT / "events.pkl")
    df, t, ev = load("data")
    mid = ev[ev.mid]
    np.testing.assert_array_equal(x.index, mid.index)
    for c in ["day", "mode", "idx", "fid", "sign"]:
        np.testing.assert_array_equal(x[c], mid[c])
    np.testing.assert_array_equal(x.S, load("support").loc[x.index, "S"])
    b = np.degrees(t[x.idx, 5:15, 5])
    n = np.max(abs(b - b[:, 0, None])[:, :3], 1) <= 4
    h = np.max(abs(b - b[:, 0, None]), 1) <= 4
    np.testing.assert_array_equal(x[groups], np.c_[np.ones(len(b), bool), n, h, n & ~h])
    np.testing.assert_array_equal(
        x.groupby("day")[groups].sum().T,
        [
            [84, 19, 96, 54, 67, 57, 37],
            [33, 6, 72, 28, 47, 42, 23],
            [4, 1, 37, 11, 14, 9, 6],
            [29, 5, 35, 17, 33, 33, 17],
        ],
    )
    np.testing.assert_array_equal(
        x.groupby("mode")[groups].sum(), [[247, 196, 77, 119], [167, 55, 5, 50]]
    )
    assert x.S.sum() == 157 and len(table("jobs")) == 21
    loss, count = check_paths(x, t)
    result = aggregate(x, loss)
    result.update(
        jobs=21,
        updates=126000,
        paths=count,
        events=414,
        S=157,
        baseline_rows=35,
        checks=[
            "fold_scales_bounds",
            "batch_indices",
            "initial_and_frozen_weights",
            "step_rollout_future_and_P_invariance_21",
            "shared_motion_and_plan_prefixes",
            "response",
            "daily_seed_and_decision",
        ],
        float32=1e-5,
        float64=eps,
    )
    print(result)
    (DEST / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
