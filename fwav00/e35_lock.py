"""Prepare exact pre-draw scores. Do not import or open E34 scoring data."""
import sys
from pathlib import Path
import numpy as np
from e34_lock import DAYS, COUNTS, BASE, BANK, LOCK, M, same
from e33_eval import geometry
from e35_solve import kl, optimize, linear, cert, potentials

LOCAL = LOCK.parent.with_name("fwav00-e35")
OUT = Path(__file__).with_name("diagnostics_e35")
READY = LOCAL / "before.npz"
ENDS = BASE / "ends.npz"


def freeze(path, **arrays):
    if path.exists():
        with np.load(path) as f:
            same(sorted(arrays), sorted(f.files))
            for key, v in arrays.items():
                same(v, f[key])
    else:
        with path.open("xb") as f:
            np.savez(f, **arrays)
        path.chmod(0o400)


def guard(event, args):
    if event == "open" and isinstance(args[0], str):
        p = Path(args[0])
        if (
            "fwav00-e" in str(p)
            and p.parent != LOCAL
            and p
            not in (
                LOCK,
                BASE / "support.npz",
                BASE / "plans.npz",
                ENDS,
                *BANK.values(),
            )
        ):
            raise PermissionError(p)


def load_raw(source):
    with np.load(source) as f:
        return f["raw"]


def prepare(source=ENDS):
    with np.load(LOCK) as f:
        a = {
            k: f[k]
            for k in ["day", "idx", "origin", "fid", "sign", "centers", "s", "w0", "wN"]
        }
    with np.load(BASE / "support.npz") as f:
        for k in ("day", "idx", "origin", "fid", "sign"):
            same(a[k], f[k])
        assert f["keep"].all()
    with np.load(BASE / "plans.npz") as f:
        same(a["origin"], f["origin"])
        n = f["n"]
    raw = load_raw(source)
    same(a["centers"], M)
    same(np.unique(a["day"]), DAYS)
    same(np.unique(a["day"], return_counts=True)[1], [11, 1, 44, 24, 34, 25, 8])
    assert len(set(a["fid"])) == 30 and 26 not in a["fid"]
    assert n.shape == (147, 27, 2) and raw.shape == (147, 3, 27, 2)
    assert n.dtype == raw.dtype == np.float64
    sn = np.empty((147, 21))
    sp = np.empty_like(sn)
    for d, count in zip(DAYS, COUNTS):
        with np.load(BANK[d]) as bank:
            days = bank["days"]
            assert set(days) == set(DAYS) - {d} and len(days) == count
            p = bank["p"]
            same(p, [1 / (6 * sum(days == v)) for v in days])
            e = np.column_stack((bank["inc"][0, :, 1], bank["q"]))
        rows = np.flatnonzero(a["day"] == d)
        h = np.empty((len(rows), count, 21))
        for j, i in enumerate(rows):
            pred = np.concatenate([n[i, None], raw[i]])
            scored = geometry(pred[None] + e[:, None, None, :], 8)[2]["F"]
            sn[i] = p @ scored[:, 0]
            h[j] = scored[:, 1:].mean(1)
            sp[i] = p @ h[j]
        a[f"h{d}"] = h
        a[f"p{d}"] = p
    np.testing.assert_allclose(a.pop("s"), sn, rtol=0, atol=1e-12)
    return dict(**a, sN=sn, sP=sp)


def main():
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    sys.addaudithook(guard)
    a = prepare()
    wp = np.empty_like(a["wN"])
    budgets = []
    for d in DAYS:
        i = a["day"] == d
        wn = a["wN"][i]
        sn, sp = a["sN"][i], a["sP"][i]
        same(a["w0"][i], np.full_like(wn, 1 / wn.size))
        k = max(0.0, kl(wn))
        budgets.append(k)
        cn = cert(sn, wn, k, potentials(sn, wn, k, 0.1), 0.1)
        lp = linear(sp)
        wp[i], cp = optimize(sp, k, lp)
        for tag, c in zip(("N", "P", "LP"), (cn, cp, lp[1])):
            for key, v in c.items():
                a[f"{tag}_{key}_{d}"] = v
        a[f"primal{d}"], a[f"dual{d}"] = lp[0], lp[3]
        print(d, k, cn["gap"], cp["gap"], cp["eta"])
    freeze(READY, **a, wP=wp, K=budgets)


if __name__ == "__main__":
    main()
