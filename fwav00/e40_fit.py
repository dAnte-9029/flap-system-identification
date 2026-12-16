"""Lock all five-day policies before opening any outer factual outcomes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from e38_plan import TARGET, solve
from e38_replay import DAYS, get, read, same

LOCAL = Path("/home/zn/fwav00-e40")
OUT = Path(__file__).resolve().with_name("diagnostics_e40")
DATA = LOCAL.with_name("fwav00-e37") / "data.npz"
FIELDS = ("b", "kind", "theta")
T = TARGET.ravel()


def save(name, **arrays):
    path = LOCAL / (name + ".npz")
    if path.exists():
        with np.load(path) as prior:
            same(sorted(prior.files), sorted(arrays))
            for k, v in arrays.items():
                same(prior[k], v)
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.chmod(0o400)
    tmp.replace(path)


def cache(name):
    with np.load(LOCAL / (name + ".npz")) as f:
        return dict(f)


def metadata():
    # No future motion or factual residuals in the fitting interface.
    with np.load(DATA) as f:
        a = {k: f[k] for k in f.files if k != "t"}
    support = read("support")
    common = get("common")
    same(support["origin"], a["origin"])
    assert support["formal"] and common["passed"]
    rows = np.flatnonzero(support["keep"])
    same(rows, np.flatnonzero(a["S"] & a["full"]))
    for k in ["origin", "day"]:
        same(a[k][rows], common[k])
    assert len(rows) == 143 and len(set(a["fid"][rows])) == 30
    assert (
        len(a["origin"])
        == len(set(a["origin"]))
        == len(set(a["idx"]))
        == len(set(zip(a["fid"], a["us"])))
        == 247
    )
    assert all(len(set(a["day"][a["fid"] == fid])) == 1 for fid in set(a["fid"]))
    assert common["n"].shape == (143, 36, 15, 2) and np.isfinite(common["n"]).all()
    config = json.loads(str(get("settings")["config"]))
    assert config == json.loads(
        (OUT.parent / "diagnostics_e38/policy.json").read_text()
    )
    same(TARGET, config["targets"])
    coverage = pd.read_csv(OUT.parent / "diagnostics_e37/coverage.csv").set_index("day")
    same(coverage.index, DAYS)
    for d in DAYS:
        sub = rows[a["day"][rows] == d]
        same(
            [len(sub), len(set(a["fid"][sub])), sum(a["full"] & (a["day"] == d))],
            coverage.loc[d, ["S15", "flights", "complete"]],
        )
    return a, common, rows


def calibration(d, a):
    cal = read(f"cal{d}")
    same(cal["rows"], np.flatnonzero(a["full"] & (a["day"] != d)))
    dates = a["day"][cal["rows"]]
    assert set(dates) == set(DAYS) - {d} and cal["valid"].all()
    assert (
        cal["residual"].shape == (len(dates), 15, 2)
        and np.isfinite(cal["residual"]).all()
    )
    assert len(dates) == dict(zip(DAYS, [215, 235, 171, 212, 188, 202, 217]))[d]
    return cal, dates


def training(e, dates, h):
    idx = np.flatnonzero(dates != h)
    fit = dates[idx]
    unique, inv, n = np.unique(fit, return_inverse=True, return_counts=True)
    assert len(unique) == 5 and h not in unique
    return idx, e[idx], 1 / (5 * n[inv.reshape(-1)])


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    a, common, rows = metadata()
    total = 0
    for d in DAYS:
        cal, dates = calibration(d, a)
        mask = common["day"] == d
        policy = get(f"policy{d}")
        same(policy["origin"], common["origin"][mask])
        save(f"six{d}", **{k: policy[k] for k in (*FIELDS, "origin", "A", "B")})
        for h in np.unique(dates):
            key = f"five{d}_{h}"
            idx, e, p = training(cal["residual"], dates, h)
            if not (LOCAL / (key + ".npz")).exists():
                results = [solve(n, e, p) for n in common["n"][mask]]
                arrays = dict(
                    zip(
                        (*FIELDS, "out", "A", "B"),
                        map(
                            np.stack,
                            ([r[j] for r in results] for j in [0, 1, 2, 4, 5, 6]),
                        ),
                    )
                )
                save(
                    key, origin=policy["origin"], train=cal["rows"][idx], p=p, **arrays
                )
            frozen = cache(key)
            same(frozen["origin"], policy["origin"])
            same(frozen["train"], cal["rows"][idx])
            same(frozen["p"], p)
            total += len(frozen["b"])
        print("locked", d, total, flush=True)
    assert total == 858


if __name__ == "__main__":
    main()
