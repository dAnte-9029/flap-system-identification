from concurrent.futures import ProcessPoolExecutor
from inputs import *
import frozen
import torch


def member(job):
    f, s = job
    ev = raw.fold.values == f
    rows = np.flatnonzero(sel[ev])
    selected = d.fold.values == f
    frame = d[selected]
    inputs = [x[selected] for x in histories]
    features = {k: v[selected] for k, v in wave.items()}
    reports = []
    out = {}
    for tag in ARMS:
        ck, pred = frozen.load(f, s, tag, stats[f], raw[ev])
        archive = pred[rows, 5:10]
        local, checks = frozen.replay(ck, tag, s, frame, inputs, features, archive)
        checks.update(frozen.reconcile(raw[ev], pred, labels[ev], tag, s, refs))
        reports.append(dict(fold=f, seed=s, arm=tag, n=len(rows), **checks))
        out[tag] = archive[:, :, 5:7].astype(float)
        if tag == "WD":
            out["local"] = local
    np.savez(f"local/{f}_{s}.npz", **out)
    return reports


if __name__ == "__main__":
    Path("local").mkdir(exist_ok=True)
    raw, sel, d, x, a, nn = roster()
    y, head, u, o = [
        np.load(checked(ARCH / f"train_{k}.npy"), mmap_mode="r")
        for k in ["y", "head", "u", "phase"]
    ]
    np.testing.assert_array_equal(o[sel], x[:, :2])
    histories = [y[sel, :26], head[sel], u[sel], o[sel]]
    labels = y[:, 31:36, 5:7]
    template = a[nn].mean(1)
    stats = {}
    audit = []
    pieces = []
    for f in range(3):
        base = torch.load(
            checked(sources[f"wide_17_fold{f}.pt"][0]), map_location="cpu", weights_only=False
        )
        assert base["fold"] == f and base["clock"] == clocks[f] and base["seed"] == 17
        stats[f] = base["stats"]
        assert abs(o[raw.fold != f, 1].mean(dtype=float) - contract.loc[f, 17].f0) < 1e-12
        i = d.fold.values == f
        w, c = waves(histories[0][i], o[sel][i], u[sel][i], x[i], a[i], template[i], clocks[f])
        pieces.append(w)
        audit.append(dict(fold=f, windows=i.sum(), selected_keys=keys(d[i]), **c))
    ix = np.argsort(np.concatenate([np.flatnonzero(d.fold == f) for f in range(3)]))
    wave = {k: np.concatenate([w[k] for w in pieces])[ix] for k in pieces[0]}
    d[["fold", "flight", "date"]].to_csv("local/d.csv", index=False)
    np.savez("local/wave.npz", **wave)
    np.save("local/labels.npy", labels[sel].astype(float))
    pd.DataFrame(audit).to_csv("support.csv", index=False)
    refs = frozen.references()
    with ProcessPoolExecutor(9) as pool:
        reports = sum(pool.map(member, [(f, s) for f in range(3) for s in SEEDS]), [])
    pd.DataFrame(reports).to_csv("replay.csv", index=False)
