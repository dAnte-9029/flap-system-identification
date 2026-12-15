"""E29. Freeze D before releasing P observations. Settle only locked actions."""
import json
import numpy as np
import pandas as pd
import torch
from e21_models import Model
from e27_solve import metadata, load, observe, directed, ROOT, E25, L, DAYS, EPS, T
from e27_evaluate import inputs, SEEDS, plans
from e28_fit import LOCAL as OLD, OLD as CAL, OUT as REF, weights, predict, fit
from e28_eval import daily, choose

LOCAL = OLD.with_name("fwav00-e29")
OUT = REF.with_name("diagnostics_e29")
METHODS = ["U", "C", "I", "Hist", "D"]
equal = np.testing.assert_array_equal


def read(path):
    with np.load(path) as f:
        return dict(f)


def lock(name, **data):
    path = LOCAL / (name + ".npz")
    if path.exists():
        old = read(path)
        assert old.keys() == data.keys()
        for k, v in data.items():
            equal(v, old[k])
    else:
        np.savez(path, **data)


def calibrate(df, t, x):
    models, rows = {}, []
    for d, count in zip(DAYS, [221, 242, 177, 217, 194, 209, 222]):
        r = x[x.day != d]
        assert len(r) == count and set(r.day) == set(DAYS) - {d}
        train = load(f"fit{d}")["train"]
        equal(train, df.index[df.day != d])
        assert r.idx.isin(train).all()
        m = read(OLD / f"fit{d}.npz")
        cal = read(CAL / f"cal{d}.npz")
        for cache in (m, cal):
            equal(cache["origin"], r.index)
            equal(cache["idx"], r.idx)
        sign = r.sign.values[:, None, None]
        e = directed(t[r.idx, 6:, :5], sign) - directed(cal["paths"], sign)
        a = np.column_stack([e[:, 1], e[:, 0] - e[:, 1] / 2])
        w = e[:, 9, 0] - e[:, 1, 0]
        p = weights(r.day.values)
        for key, v in dict(days=r.day, x=a[:, :2], w=w, p=p, roll=e[:, 9, 1]).items():
            equal(m[key], v)
        for key, v in fit(a[:, :2], w, r.day.values).items():
            np.testing.assert_allclose(m[key], v, atol=1e-12, rtol=0)
        h = observe(a[:, :2], 0)
        assert m["seen"].all()
        center = np.stack(
            [np.average(a[h == g], axis=0, weights=p[h == g]) for g in range(4)]
        )
        beta, _, rank, _ = np.linalg.lstsq(
            (a - center[h]) * np.sqrt(p[:, None]),
            (w - m["baseline"][h]) * np.sqrt(p),
            rcond=1e-12,
        )
        lock(f"D{d}", center=center, beta=beta, a=a, origin=r.index)
        models[d] = dict(m, dc=center, db=beta)
        rows.append(dict(day=d, rows=count, rank=rank))
    pd.DataFrame(rows).to_csv(OUT / "fits.csv", index=False)
    return models


def commands(start):
    a, b = plans(start)
    h = np.tile(start[5, 5:], (10, 1))
    l = h.copy()
    l[:, 0] *= L
    u = np.stack([a, l, b, h])
    equal(u[:, 0], np.tile(start[5, 5:], (4, 1)))
    equal(u[::2, :3], u[1::2, :3])
    return u


def paths(sub, keys):
    cache = {}
    for path in [ROOT / f"paths{d}.pkl" for d in DAYS] + [E25 / "L.pkl"]:
        for r in pd.read_pickle(path).itertuples():
            if (
                r.seed == 0
                and r.kind in ["N" + k for k in keys]
                and r.origin in sub.index
            ):
                assert (path == E25 / "L.pkl" or r.day == sub.at[r.origin, "day"]) and (
                    r.origin,
                    r.kind,
                ) not in cache
                cache[r.origin, r.kind] = r.path
    return np.array([[cache[i, "N" + k] for k in keys] for i in sub.index])


def replay(net, start, u, raw, angles=None, sign=None):
    x = np.vstack([start[2:6, :5], raw[:2]])
    if angles is not None:
        x[-2:, [4, 0]] = np.deg2rad(angles * sign)
    history = x, np.vstack([start[2:5, 5:], u[:2]])
    path, ok = net.rollout(history, 3, u[2:10])
    return path, ok


def control(net, start, u, raw):
    full, ok = net.rollout((start[:6, :5], start[:5, 5:]), 3, u)
    assert ok
    np.testing.assert_allclose(full, raw, atol=1e-5, rtol=1e-5)
    ref = raw[2:].copy()
    ref[:, 4] -= raw[1, 4]
    path, ok = replay(net, start, u, raw)
    assert ok
    np.testing.assert_allclose(path, ref, atol=1e-5, rtol=1e-5)
    return abs(path - ref).max(axis=0)


def update(net, start, us, raw, sign, current, middle=None):
    first = raw[0]
    if middle is None:
        ref = directed(first[:2], sign)
        middle = ref[0] + (current - ref[1]) / 2
    runs = [replay(net, start, u, first, np.stack([middle, current]), sign) for u in us]
    return np.stack([r for r, _ in runs]), all(ok for _, ok in runs)


def policy(model, net, start, us, raw, sign, current, middle):
    n = directed(raw, sign)
    x = current - n[0, 1]
    q = middle - n[0, 0] - x / 2
    h = observe(x, 0)
    g, miss = predict(model, x)
    assert not miss
    gd = model["baseline"][h] + (np.r_[x, q] - model["dc"][h]) @ model["db"]
    rem = n[:, 9, 0] - n[:, 1, 0]
    i, oi = update(net, start, us, raw, sign, current)
    hist, oh = update(net, start, us, raw, sign, current, middle)
    traj = np.stack([i, hist])
    b = np.rad2deg(traj[:, :, -1, 4]) * sign + g[0]
    if not (oi and oh):
        b[:] = rem + g[0]
    return np.vstack([rem + g[0], rem + g[2], b, rem + gd]), traj, not (oi and oh)


def decide(model, b, current, roll, target, default):
    penalty = abs(roll[:, None] + model["roll"]) @ model["p"] * 0.25
    end = current + b
    cost = (
        abs(end[:, None, :, None] + model["xi"] - target[None, :, None, None])
        @ model["p"]
        + penalty
    )
    assert np.isfinite(cost).all()
    return choose(cost, default), cost


def select(sub, starts, raw, p, visible, models, nets):
    actions = np.full((5, 3, len(sub), len(T)), -1)
    records = []
    for i, (origin, r) in enumerate(sub.iterrows()):
        start = starts[i]
        u = commands(start)
        net = nets[r.day]
        for k in np.unique(p["prefix"][i]):
            mask = p["prefix"][i] == k
            pair = slice(2 * k, 2 * k + 2)
            for s in range(3):
                middle, current = visible[s, i, k]
                model = models[r.day]
                b, traj, fail = policy(
                    model, net, start, u[pair], raw[i, pair], r.sign, current, middle
                )
                a, cost = decide(
                    model,
                    b,
                    current[0],
                    p["n"][i, pair, 9, 1],
                    T[mask],
                    p["leaf"][i, mask],
                )
                actions[:, s, i][:, mask] = 2 * k + a
                records.append((i, s, k, b, traj, fail, cost[:, :, 1] - cost[:, :, 0]))
    assert (actions >= 0).all()
    equal(actions // 2, np.broadcast_to(p["prefix"], actions.shape))
    i, s, k, b, traj, fail, gap = zip(*records)
    lock(
        "choices",
        actions=actions,
        i=i,
        s=s,
        k=k,
        b=b,
        traj=traj,
        fail=fail,
        gap=np.concatenate(gap, 1),
    )
    return actions, records


def outside(traj, bounds):
    lo, hi = bounds
    return ((traj[..., :4] < lo) | (traj[..., :4] > hi)).any(axis=(-2, -1))


def settle(sub, t, raw, p, visible, models, nets, bounds, actions, records, z, f, y):
    days = p["day"]
    end = z[1:, :, :, 9] + (y[:, 9] - f[1:, :, 9])[:, :, None]
    costs = abs(end[..., 0, None] - T) + 0.25 * abs(end[..., 1, None])
    j = np.arange(3)[:, None, None]
    idx = np.arange(len(sub))[:, None]
    leaf = 2 * p["prefix"][..., None] + np.arange(2)
    pair = costs[j[..., None], idx[..., None], leaf, np.arange(len(T))[:, None]]
    paid = costs[j, idx, actions, np.arange(len(T))]
    K = paid - pair.min(-1)
    J = paid - costs.min(2)
    bgrid = np.empty((*actions.shape, 2))
    bad = np.zeros_like(K[0], bool)
    out = np.zeros((2, *bad.shape, 2), bool)
    M = np.empty_like(actions[0])
    for i, s, k, b, traj, fail, _ in records:
        d = days[i]
        mask = p["prefix"][i] == k
        bgrid[:, s, i][:, mask] = b[:, None, :]
        bad[s, i, mask] = fail
        out[:, s, i][:, mask] = outside(traj, bounds[d])[:, None, :]
        bm = b[2] + (b[3] - b[2]).mean()
        M[s, i, mask] = (
            decide(
                models[d],
                bm[None],
                visible[s, i, k, 1, 0],
                p["n"][i, 2 * k : 2 * k + 2, 9, 1],
                T[mask],
                p["leaf"][i, mask],
            )[0][0]
            + 2 * k
        )
    km = costs[j, idx, M, np.arange(len(T))] - pair.min(-1)
    actual = (
        end[j[..., None], idx[..., None], leaf, 0]
        - visible[j, idx, p["prefix"], 1, 0][..., None]
    )
    mse = ((bgrid - actual) ** 2).mean(-1)
    # F is released here only, once per origin.
    nf = paths(sub, "F")
    equal(directed(nf[:, 0], p["sign"][:, None, None]), f[0])
    facts = []
    for i, d in enumerate(days):
        a = t[p["idx"][i]]
        u = a[5:15, 5:]
        err = control(nets[d], a[:6], u, nf[i, 0])
        b, traj, fail = policy(
            models[d], nets[d], a[:6], u[None], nf[i], p["sign"][i], y[i, 1], y[i, 0]
        )
        facts.append((b[:, 0], traj[:, 0], fail, outside(traj[:, 0], bounds[d]), err))
    bf, tf, ff, of, err = map(np.array, zip(*facts))
    fm = (bf.T - (y[:, 9, 0] - y[:, 1, 0])) ** 2
    lock(
        "scores",
        K=K,
        J=J,
        M=M,
        km=km,
        mse=mse,
        fm=fm,
        bf=bf,
        tf=tf,
        ff=ff,
        of=of,
        out=out,
        bad=bad,
    )
    return np.max(err, axis=0)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    df, t, x, sub = metadata()
    p = read(OLD / "prefix.npz")
    equal(p["origin"], sub.index)
    for key in ("idx", "day", "fid", "sign"):
        equal(p[key], sub[key])
    equal(p["prefix"], p["leaf"] // 2)
    models = calibrate(df, t, x)
    nets, bounds = {}, {}
    for d in DAYS:
        frozen = load(f"fit{d}")
        nets[d] = Model(frozen, "N")
        bounds[d] = frozen["bounds"]
    starts = t[sub.idx, :6]
    raw = paths(sub, "ALBH")
    equal(raw[:, ::2, :3], raw[:, 1::2, :3])
    equal(directed(raw, p["sign"][:, None, None, None]), p["n"])
    errors = [
        control(nets[d], a, u, r)
        for a, d, paths_i in zip(starts, sub.day, raw)
        for u, r in zip(commands(a), paths_i)
    ]
    assert SEEDS == [17, 29, 43]
    check, trees, _, z, f, y = inputs()
    equal(check.index, sub.index)
    equal(trees[:, 0] // 16, p["prefix"])
    equal(z[0], p["n"])
    equal(z[1:, :, :, 0], np.broadcast_to(f[1:, :, None, 0], z[1:, :, :, 0].shape))
    obs = z[1:, :, :, :2] + (y[:, :2] - f[1:, :, :2])[:, :, None]
    np.testing.assert_allclose(
        obs[:, :, :, 0],
        np.broadcast_to(y[None, :, None, 0], obs[:, :, :, 0].shape),
        atol=EPS,
        rtol=0,
    )
    equal(obs[:, :, ::2], obs[:, :, 1::2])
    visible = obs[:, :, ::2].copy()
    visible[:, :, :, 0] = y[None, :, None, 0]
    actions, records = select(sub, starts, raw, p, visible, models, nets)
    equal(actions[:2], read(OLD / "choices.npz")["actions"][[3, 5]])
    facterr = settle(
        sub, t, raw, p, visible, models, nets, bounds, actions, records, z, f, y
    )
    audit = dict(
        first_max_deg=float(abs(obs[:, :, :, 0] - y[None, :, None, 0]).max()),
        reset_max=np.max(errors, axis=0).tolist(),
        fact_reset_max=facterr.tolist(),
        blocks=len(records),
        failed=sum(int(r[5]) for r in records),
    )
    print(audit)
    (OUT / "replay.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
