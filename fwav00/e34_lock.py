"""Stage 1. The only experiment inputs are S27 identities and N data."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path("/home/zn")
BASE = ROOT / "fwav00-e33"
LOCAL = ROOT / "fwav00-e34"
OUT = Path(__file__).with_name("diagnostics_e34")
LOCK = LOCAL / "pairing.npz"
DAYS = (6, 11, 12, 13, 15, 16, 18)
COUNTS = (221, 242, 177, 217, 194, 209, 222)
M = np.arange(5.0, 26.0)
BANK = {d: ROOT / f"fwav00-e32/bank{d}.npz" for d in DAYS}
same = np.testing.assert_array_equal


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, Path)):
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if "fwav00-e" in str(path) and path not in (
            LOCK,
            BASE / "plans.npz",
            BASE / "support.npz",
            *BANK.values(),
        ):
            raise PermissionError(path)


def scale(s):
    n = len(s)
    w = np.exp(s / 0.10)
    for iteration in range(1, 100001):
        w *= (1 / n) / w.sum(1, keepdims=True)
        w *= (1 / 21) / w.sum(0, keepdims=True)
        if max(abs(w.sum(1) - 1 / n).max(), abs(w.sum(0) - 1 / 21).max()) <= 1e-12:
            assert (w > 0).all()
            return w, iteration
    raise RuntimeError("Unconverged daily marginals")


def score(n, error, p):
    # Each row adds one common yaw/roll error to all leaves.
    end = n[None] + error[:, None]
    hit = (abs(end[:, None, None, :, 0] - (M[:, None] + [-4, 4])[..., None]) <= 2) & (
        abs(end[:, None, None, :, 1]) <= 10
    )
    feasible = hit.reshape(len(p), 21, 2, 3, 9).any(-1).all(2).any(-1)
    return p @ feasible


def build():
    with np.load(BASE / "support.npz") as f:
        meta = dict(f)
    assert meta.pop("keep").all()
    day = meta["day"]
    same(np.unique(day), DAYS)
    same(np.unique(day, return_counts=True)[1], [11, 1, 44, 24, 34, 25, 8])
    assert len(set(meta["fid"])) == 30 and 26 not in meta["fid"]
    assert len(set(meta["origin"])) == len(set(meta["idx"])) == 147
    with np.load(BASE / "plans.npz") as f:
        same(meta["origin"], f["origin"])
        n = f["n"]
    assert n.shape == (147, 27, 2) and n.dtype == np.float64
    scores = np.empty((147, 21))
    w0 = np.empty_like(scores)
    wn = np.empty_like(scores)
    it = []
    for d, count in zip(DAYS, COUNTS):
        rows = day == d
        with np.load(BANK[d]) as b:
            p = b["p"]
            days = b["days"]
            assert len(p) == count and set(days) == set(DAYS) - {d}
            same(p, [1 / (6 * sum(days == v)) for v in days])
            for key in ("origin", "idx"):
                assert not np.intersect1d(meta[key][rows], b[key]).size
            error = np.column_stack([b["inc"][0, :, 1], b["q"]])
        scores[rows] = [score(x, error, p) for x in n[rows]]
        w0[rows] = 1 / (21 * sum(rows))
        wn[rows], k = scale(scores[rows])
        it.append(k)
        additive = np.linspace(0, 0.5, sum(rows))[:, None] + np.linspace(0, 0.5, 21)
        for test in [np.full_like(additive, 0.4), additive]:
            np.testing.assert_allclose(scale(test)[0], w0[rows], atol=1e-14, rtol=0)
    assert scores.min() >= 0 and scores.max() <= 1 + 1e-14
    np.testing.assert_allclose(wn[day == 11], w0[day == 11], rtol=0, atol=1e-15)
    return dict(**meta, centers=M, s=scores, w0=w0, wN=wn, iterations=it)


if __name__ == "__main__":
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    sys.addaudithook(guard)
    # Exercise the guard without opening a scoring file.
    for name in ("ends.npz", "raw.npz", "offset.npz", "paths6.pkl"):
        try:
            sys.audit("open", str(BASE / name), "r", 0)
        except PermissionError:
            continue
        raise AssertionError(name)
    data = build()
    if not LOCK.exists():
        with LOCK.open("xb") as f:
            np.savez(f, **data)
        LOCK.chmod(0o400)
    with np.load(LOCK) as f:
        same(sorted(f.files), sorted(data))
        for k, v in data.items():
            same(f[k], v)
    print("N-only lock verified", LOCK, data["iterations"], data["wN"].min())
