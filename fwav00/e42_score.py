"""Only locked paths may enter terminal opportunity calculations."""
from collections import Counter
import numpy as np
import pandas as pd
from e39_lock import inputs, T
from e37_replay import directed
from e42_replay import (
    DAYS,
    LOCAL,
    OUT,
    cohort,
    store,
    SEEDS,
    same,
    SPEC,
    LEAF,
    Q,
    K,
    SIGN,
    MAIN,
)

MODES = ("offset", "raw", "N")
EPS = 1e-9


def data(name):
    with np.load(LOCAL / (name + ".npz")) as f:
        return dict(f)


def ready(old):
    return abs(old[LEAF, K - 2, 1]) <= 10


def hits(z):
    yaw = (abs(z[:, None, 12:, 0] - T[None, :, None]) <= 2).all(-1)
    return yaw, yaw & (abs(z[:, 12:, 1]) <= 10).all(1)[:, None]


def opportunities(b, old, new, step, block):
    yaw, base = hits(old)
    _, corrected = hits(new)
    band = ready(old)
    group = np.arange(36)[:, None] // 6 == b // 6
    same_group = group[LEAF]
    fixed = LEAF[:, None] == b
    structural = step & block
    legal = structural & band

    def any_leaf(values, filter):
        return (values & filter[:, None]).any(0)

    B = base[b, np.arange(42)]
    O0 = (group & base).any(0)
    OB = B | any_leaf(fixed & corrected, MAIN & legal)
    O1 = O0 | any_leaf(same_group & corrected, MAIN & legal)
    O2 = O1 | any_leaf(same_group & corrected, ~MAIN & legal)
    O_step = O0 | any_leaf(same_group & corrected, MAIN & step & band)
    assert (B <= O0).all() and (O0 <= O1).all() and (O1 <= O2).all()
    assert (B <= OB).all() and (OB <= O1).all() and (O1 <= O_step).all()
    delta = O1 & ~O0
    can_yaw = (yaw & group).any(0)
    v = dict(
        B=B,
        O0=O0,
        OB=OB,
        O1=O1,
        O2=O2,
        O_step=O_step,
        delta=delta,
        extra=O2 & ~O1,
        R_B=OB & ~B,
        R_old=OB & ~B & O0,
        R_new=OB & ~O0,
        R_joint=O1 & ~OB & ~O0,
        yaw_possible=delta & can_yaw,
        yaw_missing=delta & ~can_yaw,
        step_delta=O_step & ~O0,
        range_delta=O2 & ~O0,
        legal_all=any_leaf(same_group, legal),
    )
    for label, leaves in [("any", same_group), ("fixed", fixed)]:
        time = any_leaf(leaves, MAIN)
        near = any_leaf(leaves, MAIN & step)
        segment = any_leaf(leaves, MAIN & structural)
        allowed = any_leaf(leaves, MAIN & legal)
        parts = dict(
            no_window=~time,
            no_step=time & ~near,
            no_segment=near & ~segment,
            no_band=segment & ~allowed,
            legal=allowed,
        )
        same(sum(parts.values()), np.ones(42))
        v.update({label + "_" + k: g for k, g in parts.items()})
    for target, l, r in [
        ("R_B", "R_old", "R_new"),
        ("delta", "R_new", "R_joint"),
        ("delta", "yaw_possible", "yaw_missing"),
    ]:
        same(v[target], v[l].astype(int) + v[r])
    return v, band


def structural_table(mask, banks, signs, b):
    parts = []
    for setname, scope in [("matched", MAIN), ("boundary", ~MAIN)]:
        for q in [1, 2]:
            for s in [1, -1]:
                use = scope & (Q == q) & (SIGN == s)
                if not use.any():
                    continue
                step = mask["step"][:, use]
                whole = step & mask["block"][:, use]
                row = dict(
                    library=setname,
                    q=q,
                    sign=s,
                    enumerated=step.size,
                    step=step.sum(),
                    whole=whole.sum(),
                )
                for mode, v in banks.items():
                    band = v[:, :, use]
                    row[mode + "_band"] = band.mean()
                    row[mode + "_band_given_whole"] = (
                        (band & whole[:, None]).sum() / (whole.sum() * band.shape[1])
                        if whole.any()
                        else np.nan
                    )
                    row[mode + "_legal"] = (
                        (band & whole[:, None]).sum() / band.shape[1] / step.size
                    )
                parts.append(row)
    pd.DataFrame(parts).to_csv(OUT / "support.csv", index=False)
    rows = []
    for direction in [-1, 1]:
        for q in (1, 2):
            for s in (-1, 1):
                change = np.rad2deg(0.1 * s * q * b[signs == direction])
                rows.append(
                    dict(
                        direction=direction,
                        q=q,
                        sign=s,
                        starts=len(change),
                        min_deg_s=change.min(),
                        max_deg_s=change.max(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "integrals.csv", index=False)


def main():
    mask = data("mask")
    a, rows = cohort()
    same(mask["rows"], rows)
    same(mask["spec"], SPEC)
    day, policy, y, fact, raw = inputs()
    same(policy["origin"], a["origin"][rows])
    OUT.mkdir(exist_ok=True)
    daily_ref = pd.read_csv(
        OUT.parent / "diagnostics_e41/daily.csv", float_precision="round_trip"
    ).set_index(["stream", "day"])
    failures = Counter()
    summaries = []
    daily = []
    leave = []
    banks = {}
    events = {mode: [] for mode in MODES}
    for i, row in enumerate(rows):
        f = data(f"row{row}")
        for m, seed in enumerate(SEEDS):
            for l in range(252):
                failures[
                    (
                        day[i],
                        "P" + str(seed) if seed else "N",
                        Q[l],
                        SIGN[l],
                        f["step"][m, l],
                        f["reason"][m, l],
                    )
                ] += 1
        new = directed(f["paths"], a["sign"][row])
        for mode in MODES:
            for m in [0] if mode == "N" else [1, 2, 3]:
                offset = 0.0 if mode == "raw" else y[i] - fact[i, m]
                values, band = opportunities(
                    policy["b"][i],
                    raw[i, m] + offset,
                    new[m] + offset,
                    mask["step"][i],
                    mask["block"][i],
                )
                events[mode].append(dict(**values, band=band))
    for mode in MODES:
        ev = {
            k: np.stack([u[k] for u in events[mode]]).reshape(
                143, -1, len(events[mode][0][k])
            )
            for k in events[mode][0]
        }
        store(mode, **ev)
        banks[mode] = ev.pop("band")
        table = (
            pd.DataFrame({k: v.mean((1, 2)) for k, v in ev.items()}).groupby(day).mean()
        )
        np.testing.assert_allclose(table.B, daily_ref.loc[mode].B_S, rtol=0, atol=EPS)
        table["Z"] = daily_ref.loc[mode].Z_S

        def aggregate(frame):
            r = frame.mean().to_dict()
            best = "B" if r["B"] >= r["Z"] else "Z"
            return dict(stream=mode, **r, best=best, K=r["OB"] - r[best])

        summaries.append(aggregate(table))
        for d in DAYS:
            daily.append(dict(day=d, **aggregate(table.loc[[d]])))
            leave.append(dict(removed=d, **aggregate(table.drop(d))))
    structural_table(mask, banks, a["sign"][rows], a["t"][rows, 5, 5])
    pd.DataFrame(
        [(*k, v) for k, v in sorted(failures.items())],
        columns=["day", "model", "q", "sign", "first_step", "reason", "count"],
    ).to_csv(OUT / "path_status.csv", index=False)
    for name, items in [("summary", summaries), ("daily", daily), ("deletions", leave)]:
        pd.DataFrame(items).to_csv(OUT / (name + ".csv"), index=False)
    print(pd.DataFrame(summaries).T)


if __name__ == "__main__":
    main()
