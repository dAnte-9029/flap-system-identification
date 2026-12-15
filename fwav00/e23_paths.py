"""Complete only the three missing cells and check support before scoring."""
import pickle
import torch
import numpy as np
import pandas as pd
from e21_models import Model, valid
from e21_run import LOCAL as ORIGINAL, load, simulate
from e21_support import plans, Library, point, U
from e22_cross import inputs, DAYS
from study import RAD

LOCAL = ORIGINAL.with_name("fwav00-e23")
CELLS = ("A0", "B0", "H0", "A1", "B1", "H1")
NEW = ("A1", "B1", "H0")


def commands(prefix, u):
    a, b = plans(prefix)
    held = np.tile(u[0], (10, 1))
    result = {"A0": a, "B0": b, "H0": held}
    for label in "ABH":
        cmd = result[label + "0"].copy()
        cmd[:, 1:] = u[:, 1:]
        result[label + "1"] = cmd
    return result


def coverage(lib, t, prefix, mode, cmd, paths):
    start = point(prefix[5, :5], prefix[3, :5], cmd["A0"][0], prefix[4, 5:])
    idx = lib.find(mode, True, start)[:, 0]
    idx = idx[t[idx, 5, 5] * cmd["A0"][0, 0] > 0]
    donors = {}
    for c, u in cmd.items():
        donors[c] = idx[(abs(t[idx, 6:8, 5:] - u[1:3]) <= U).all((1, 2))]
        for m in "GN":
            p, ok, _ = paths[m + c]
            states = np.vstack((prefix[4:6, :5], p))
            hits = []
            for j in range(1, 10):
                if not ok and not valid(states[j + 1]):
                    break
                q = point(states[j + 1], states[j - 1], u[j], u[j - 1])
                hits.append(lib.find(mode, False, q))
            donors[m + c] = hits
    assert len(np.union1d(donors["A0"], donors["B0"])) >= 2
    return donors


def generate():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, t = inputs()
    df = load("data")[0]
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    for day in DAYS:
        dest = LOCAL / f"paths{day}"
        if dest.exists():
            continue
        fit = load(f"fit{day}")
        tr = df.loc[fit["train"]]
        assert day not in set(tr.day) and 26 not in set(tr.fid)
        np.testing.assert_array_equal(tr.index, df.index[df.day != day])
        models = {m: Model(fit, m) for m in "GN"}
        lib = Library(tr, t)
        sims, facts = load(f"sims{day}"), load(f"facts{day}")
        batch = {}
        for i, row in x[x.day == day].iterrows():
            k = int(row.idx)
            prefix = t[k, :6].copy()
            cmd = commands(prefix, t[k, 5:15, 5:].copy())
            old, ab = sims[i]
            np.testing.assert_array_equal(old, [cmd["A0"], cmd["B0"]])
            paths = {}
            for m, model in models.items():
                for a in "AB":
                    paths[m + a + "0"] = ab[m + a]
                paths[m + "H1"] = facts[i, m + "C"]
                paths[m + "F"] = facts[i, m + "F"]
                for c in NEW:
                    paths[m + c] = simulate(
                        model, prefix.copy(), row["mode"], cmd[c].copy(), fit["bounds"]
                    )
            neighbors = coverage(lib, t, prefix, row["mode"], cmd, paths) if row.S else None
            batch[i] = (k, row["mode"], cmd, paths, neighbors)
        with dest.open("xb") as file:
            pickle.dump(batch, file, protocol=5)
        print(day, len(batch) * 6, flush=True)


def read(day):
    with (LOCAL / f"paths{day}").open("rb") as file:
        return pickle.load(file)


def contrasts(y):
    for l in "01":
        y["M" + l] = (y["A" + l] + y["B" + l]) / 2
        y["p" + l] = y["H" + l] - y["M" + l]
        y["d" + l] = y["B" + l] - y["A" + l]
    for a in "MH":
        y["v" + a] = y[a + "1"] - y[a + "0"]
    y["i"] = y["p1"] - y["p0"]
    y["j"] = y["d1"] - y["d0"]
    np.testing.assert_allclose(y["i"], y["vH"] - y["vM"], atol=1e-9, rtol=1e-9)
    return y


def extract():
    x, _ = inputs()
    flags = []
    ends = []
    for day in DAYS:
        batch = read(day)
        assert set(batch) == set(x.index[x.day == day])
        bounds = load(f"fit{day}")["bounds"]
        for i, (k, mode, cmd, paths, neighbors) in batch.items():
            row = x.loc[i]
            assert (k, mode) == (row.idx, row["mode"])
            record = dict(origin=i, day=day, fid=row.fid, S=row.S)
            for m in "GN":
                y = {}
                for c in (*CELLS, "F"):
                    p, ok, out = paths[m + c]
                    assert ok == all(map(valid, p))
                    assert out == ((p[:, :4] < bounds[0]) | (p[:, :4] > bounds[1])).any()
                    y[c] = row.sign * np.float64(p[-1, 4]) / RAD if ok else np.nan
                record.update({m + key: v for key, v in contrasts(y).items()})
            for c in CELLS:
                f = dict(origin=i, day=day, cell=c, S=row.S, prefix=row.S and len(neighbors[c]) > 0)
                for m in "GN":
                    _, ok, out = paths[m + c]
                    f[m + "_fail"] = not ok
                    f[m + "_out"] = out
                    f[m + "_steps"] = row.S and ok and all(len(a) > 0 for a in neighbors[m + c])
                f["supported"] = f["prefix"] and f["G_steps"] and f["N_steps"]
                if row.S and c in ("A0", "B0"):
                    assert f["supported"]
                flags.append(f)
            ends.append(record)
    status = pd.DataFrame(flags)
    result = pd.DataFrame(ends).set_index("origin")
    result["S6"] = status.groupby("origin").supported.all()
    assert len(status) == 2484 and status.S.sum() == 942
    status.to_parquet(LOCAL / "status.parquet")
    result.to_parquet(LOCAL / "angles.parquet")
    print(status[status.S].groupby("cell").sum())
    print(result.groupby("day").S6.sum())


if __name__ == "__main__":
    generate()
    extract()
