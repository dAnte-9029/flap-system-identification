"""Signed, mode-specific calipers. Donor keys are (window index, step)."""
import numpy as np
from scipy.spatial import cKDTree
from study import RAD
from e21_models import Model

U = np.array([4 * RAD, 3 * RAD, 0.07])
LIMIT = np.r_[8 * RAD, 5 * RAD, 1, 0.6, 8 * RAD, 5 * RAD, U, U]


def plans(prefix):
    u = np.tile(prefix[5, 5:], (2, 10, 1))
    u[0, 1:, 0] = 0
    u[0, 1, 0] = u[0, 0, 0] / 2
    u[1, 3:, 0] = 0
    u[1, 3, 0] = u[1, 0, 0] / 2
    return u


def point(x, past, u, last):
    return np.concatenate([x[..., :4], (x - past)[..., [0, 4]], u, last], axis=-1)


class Library:
    def __init__(self, df, t):
        self.db = {}
        for mode, rows in df.groupby("mode"):
            idx = rows.index.to_numpy()
            i = np.repeat(idx, 10)
            j = np.tile(np.arange(10), len(idx))
            key = np.column_stack([df.loc[i, "block"], df.loc[i, "k"].values + j])
            unique = np.unique(key, axis=0, return_index=True)[1]
            for start in [True, False]:
                a, b = (idx, np.zeros_like(idx)) if start else (i[unique], j[unique])
                z = point(t[a, b + 5, :5], t[a, b + 3, :5], t[a, b + 5, 5:], t[a, b + 4, 5:])
                self.db[mode, start] = (cKDTree(z / LIMIT), z, a, b)

    def find(self, mode, start, q):
        tree, z, a, b = self.db[mode, start]
        ix = np.asarray(tree.query_ball_point(q / LIMIT, 1 + 1e-12, p=np.inf), dtype=int)
        ix = ix[(abs(z[ix] - q) <= LIMIT).all(1)]
        return np.column_stack([a[ix], b[ix]])


def candidates(prefix, mode, models, bounds):
    u = plans(prefix)
    paths = {}
    for m, model in models.items():
        for label, cmd in zip("AB", u):
            p, ok = model.rollout((prefix[:6, :5], prefix[:5, 5:]), mode, cmd)
            outside = ((p[:, :4] < bounds[0]) | (p[:, :4] > bounds[1])).any()
            paths[m + label] = (p, ok, outside)
        np.testing.assert_array_equal(paths[m + "A"][0][0], paths[m + "B"][0][0])
    return u, paths


def support(lib, t, prefix, mode, u, paths):
    q = point(prefix[5, :5], prefix[3, :5], u[0, 0], prefix[4, 5:])
    ids = lib.find(mode, True, q)[:, 0]
    ids = ids[t[ids, 5, 5] * u[0, 0, 0] > 0]
    donors = [np.sort(ids[(abs(t[ids, 6:8, 5:] - cmd[1:3]) <= U).all((1, 2))]) for cmd in u]
    both = all(map(len, donors)) and len(np.union1d(*donors)) >= 2
    status = dict(A=len(donors[0]), B=len(donors[1]), both=both)
    matches = {}
    for key, (p, ok, outside) in paths.items():
        cmd = u[int(key[1] == "B")]
        x = np.vstack([prefix[4:6, :5], p])
        hits = []
        for j in range(1, 10):
            if not ok and not np.isfinite(p[j - 1]).all():
                break
            query = point(x[j + 1], x[j - 1], cmd[j], cmd[j - 1])
            hits.append(lib.find(mode, False, query))
        matches[key] = hits
        status[key] = next((j for j, v in enumerate(hits, 1) if not len(v)), 0)
        status[key + "_fail"] = int(not ok)
        status[key + "_out"] = int(outside)
    status["valid"] = all(v[1] for v in paths.values())
    status["steps"] = status["valid"] and not any(status[k] for k in paths)
    status["S"] = both and status["steps"]
    return status, donors, matches
