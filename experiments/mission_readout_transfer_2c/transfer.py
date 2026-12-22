"""Nine independent target-fold jobs. No scoring or projection table access here."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import torch
import numpy as np
import pandas as pd

B2 = Path("../mission_harmonic_readout_2b")
cache = Path.cwd().parents[2] / "mission-harmonic-readout-2b/experiments" / B2.name / "local"
sys.path.insert(0, str(B2.resolve()))
import inputs as src
import frozen

seeds = src.SEEDS
groups = "BCKZ"
held = ["06 14 18 25", "11 15 23 27", "12 17 24 29"]


def roster():
    raw = pd.read_csv(src.checked(src.ARCH / "train.csv.gz"))
    assert raw.split.eq("train").all() and len(raw) == 32086
    assert src.keys(raw) == src.sources["train_ordered_keys"][1]
    assert not raw.duplicated(["key", "idx"]).any()
    identity = raw["flight log sha256 key date fold".split()].drop_duplicates()
    assert len(identity) == 73 and identity.nunique().tolist() == [73, 73, 73, 73, 12, 3]
    pd.testing.assert_frame_equal(
        raw.groupby(["fold", "date", "flight"]).size().reset_index(name="windows"),
        pd.read_csv(src.V / "support.csv"),
    )
    sel = np.load(src.CACHE / "locked.npz")["sel"]
    assert sel.dtype == bool and sel.shape == (32086,) and sel.sum() == 4082
    d = raw.iloc[np.flatnonzero(sel)].reset_index(drop=True)
    assert d.sort_values("t_us").groupby("flight").t_us.diff().min() > 1500000
    pd.testing.assert_frame_equal(d[["fold", "flight", "date"]], pd.read_csv(cache / "d.csv"))
    old = pd.read_csv(B2 / "support.csv").set_index("fold")
    for f in range(3):
        i = raw.fold == f
        ev = d[d.fold == f]
        assert set(ev.date) == {"2026-09-" + day for day in held[f].split()}
        assert len(ev) == old.loc[f, "windows"] == [848, 984, 2250][f]
        assert (
            src.keys(ev)
            == old.loc[f, "selected_keys"]
            == src.keys(raw[i].iloc[np.flatnonzero(sel[i])])
        )
        for k in ["date", "sha256", "flight", "log", "key"]:
            assert not set(raw[i][k]) & set(raw[~i][k])
        for s in seeds:
            c = src.contract.loc[f, s]
            assert (src.keys(raw[i]), src.keys(raw[~i]), i.sum(), (~i).sum()) == (
                c.eval_keys,
                c.fit_keys,
                c["eval"],
                c.fit,
            )
    return raw, sel, d


def periodic(hist, o, u, clock):
    angle = src.phase(o, u, clock)
    delta = angle - o[:, :1]
    v = hist[:, -1:-17:-1, src.CH].astype(float)
    mu = v.mean(1)
    dev = v - mu[:, None]
    theta = -0.04 * np.pi * o[:, 1, None].astype(float) * np.arange(16)
    H = src.harmonic(theta)
    P = src.harmonic(delta)
    C = H.conj().transpose(0, 2, 1) @ dev / 16
    Z = P[..., None] * C[:, None]
    G = src.split(H)
    kernel = mu[:, None] + (2 * src.split(P) @ G.transpose(0, 2, 1)) @ np.linalg.solve(
        2 * G @ G.transpose(0, 2, 1) + 0.16 * np.eye(16), dev
    )
    tile = lambda x: np.repeat(x[:, None], 5, axis=1)
    return dict(
        phase=angle,
        mu=tile(mu),
        psi=src.split(P),
        K=kernel,
        C=tile(src.split(C.reshape(len(C), 24))),
        Z=src.split(Z.reshape(len(Z), 5, 24)),
    )


def check_wave(hist, o, u, clock, wave, idx):
    # Independent real trigonometric expressions and eight-column primal kernel.
    maximum = 0
    for i in idx:
        v = hist[i, 10:, src.CH].T[::-1].astype(float)
        v -= v.mean(0)
        lag = 0.04 * np.pi * float(o[i, 1]) * np.outer(np.arange(16), np.arange(1, 5))
        a, b = np.cos(lag).T @ v / 16, np.sin(lag).T @ v / 16
        phi = wave["phase"][i] - o[i, 0]
        p = phi[:, None] * np.arange(1, 5)
        co, si = np.cos(p), np.sin(p)
        z = np.concatenate(
            [co[..., None] * a - si[..., None] * b, si[..., None] * a + co[..., None] * b], axis=1
        )
        G = np.sqrt(2) * np.c_[np.cos(lag), -np.sin(lag)]
        K = wave["mu"][i] + np.sqrt(2) * np.c_[co, si] @ np.linalg.solve(
            G.T @ G + 0.16 * np.eye(8), G.T @ v
        )
        maximum = max(
            maximum,
            abs(z.reshape(5, 48) - wave["Z"][i]).max(),
            abs(np.r_[a, b].ravel() - wave["C"][i]).max(),
            abs(K - wave["K"][i]).max(),
        )
    assert maximum < 1e-10, maximum
    return maximum


def samples(frame):
    return np.concatenate(
        [
            i[np.linspace(0, len(i) - 1, 4, dtype=int)]
            for i in frame.groupby("date").indices.values()
        ]
    )


@torch.inference_mode()
def forward(ck, frame, parts, wave, all_rows):
    net = frozen.Forecast(ck["arm"], ck["seed"], ck["f0"])
    net.load_state_dict(ck["network"], strict=True)
    net.eval()
    enc = frozen.encoder(ck)
    assert (net.gate[:, 5:10] == 1).all()
    tap = []

    def capture(cell, args):
        tap.append(args[0].reshape(-1, 24, 23)[:, 5:10].contiguous().numpy())

    net.cell.register_forward_pre_hook(capture)

    def run(i, k=10):
        y, head, u, o = [torch.from_numpy(v[i]) for v in parts]
        assert y.shape[1] == head.shape[1] == 26
        u[:, 26 + k :] = 0
        h, t = enc.encode_inputs(y, head, u, o, None)
        out = net(h, t, o)[:, 5:10] * enc.ys + enc.ym
        return out.numpy()[:, :, 5:7], tap.pop(), enc.angles(u, o)[:, 5:10].numpy()

    idx = samples(frame)
    check = run(idx)
    prefix = 0.0
    for k in range(6, 10):
        for aa, bb in zip(check, run(idx, k)):
            prefix = max(prefix, abs(aa[:, : k - 5] - bb[:, : k - 5]).max())
    ids = np.arange(len(frame)) if all_rows else idx
    wd, local, phase = [
        np.concatenate(z)
        for z in zip(*(run(i) for i in np.array_split(ids, int(np.ceil(len(ids) / 128)))))
    ]
    angle_err = abs(phase - wave["phase"][ids]).max()
    assert prefix <= 1e-6 and angle_err <= 1e-10
    return wd.astype(float), local, angle_err, prefix


def design(wd, local, wave):
    flat = lambda a: a.reshape(-1, a.shape[-1]).astype(float)
    B = np.column_stack([flat(a) for a in [wd, local, wave["psi"], wave["mu"]]])
    X = {"B": B, **{k: np.c_[B, flat(wave[k])] for k in "CKZ"}}
    assert [v.shape[1] + 1 for v in X.values()] == [40, 88, 46, 88]
    return X


def weights(frame):
    assert frame.date.nunique() == 8
    n = frame.groupby("flight").flight.transform("size")
    m = frame.groupby("date").flight.transform("nunique")
    w = np.repeat(1 / (8 * m * n * 5).to_numpy(), 5)
    assert abs(w.sum() - 1) < 1e-12
    return w


def ridge(X, r, w):
    keep = np.ptp(X, axis=0) != 0
    x = X[:, keep]
    mean = w @ x
    scale = np.maximum(np.sqrt(w @ ((x - mean) ** 2)), 1e-9)
    A = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    reg = 0.1 * np.eye(A.shape[1])[1:]
    root = np.sqrt(w[:, None])
    beta = np.linalg.lstsq(
        np.vstack([root * A, reg]), np.vstack([root * r, np.zeros((len(reg), 2))]), rcond=None
    )[0]
    return keep, mean, scale, beta


def apply(X, wd, params):
    keep, mean, scale, beta = params
    return wd + beta[0] + ((X[:, keep] - mean) / scale) @ beta[1:]


def fit(X, wd, y, w):
    assert np.isfinite(y).all() and y.shape == wd.shape
    return {k: ridge(X[k], y - wd, w) for k in groups}


def job(pair):
    f, s = pair
    ev = d.fold.values == f
    train = d[~ev]
    test = d[ev]
    base = stats[f]
    rows = raw.fold.values == f
    relative = np.flatnonzero(sel[rows])
    ck, arch = frozen.load(f, s, "WD", base, raw[rows])
    assert ck["clock"] == src.clocks[f] and ck["fold"] == f
    fit_inputs = [v[~ev] for v in histories]
    wave = features[f]
    wd, local, angle, prefix = forward(ck, train, fit_inputs, wave, True)
    X = design(wd, local, wave)
    wd = wd.reshape(-1, 2)
    w = weights(train)
    train_ids = np.flatnonzero(sel)[~ev]
    y = motion[train_ids, 31:36, 5:7].astype(float).reshape(-1, 2)
    params = fit(X, wd, y, w)
    path = Path(f"local/{f}_{s}")
    np.savez(
        path.with_suffix(".npz"), **{k + str(j): v for k in groups for j, v in enumerate(params[k])}
    )
    # No held-out design enters the fit. Load the matching frozen outputs only now.
    held_inputs = [v[ev] for v in histories]
    with np.load(cache / "wave.npz") as z:
        waves = {k: z[k][ev] for k in wave}
    rebuilt = periodic(held_inputs[0], held_inputs[3], held_inputs[2], ck["clock"])
    wave_diff = max(abs(waves[k] - rebuilt[k]).max() for k in waves)
    assert wave_diff < 1e-10
    checkwd, checklocal, angle2, prefix2 = forward(ck, test, held_inputs, waves, False)
    with np.load(cache / f"{f}_{s}.npz") as z:
        original = z["WD"]
        np.testing.assert_array_equal(original, arch[relative, 5:10, 5:7])
        idx = samples(test)
        replay = abs(original[idx] - checkwd).max()
        local_diff = abs(z["local"][idx] - checklocal).max()
        assert replay <= 6e-5 and local_diff <= 1e-5, (replay, local_diff)
        Xe = design(original, z["local"], waves)
        W = original.reshape(-1, 2)
        pred = {"WD": W, **{k: apply(Xe[k], W, params[k]) for k in groups}}
        _, F = frozen.load(f, s, "F", base, raw[rows])
        np.testing.assert_array_equal(z["F"], F[relative, 5:10, 5:7])
        pred["F"] = z["F"].reshape(-1, 2)
    assert all(np.isfinite(p).all() for p in pred.values())
    np.savez(str(path) + "_pred.npz", **pred)
    # NaN mask: only the eight training days can populate the target buffer.
    masked = np.full((len(d), 5, 2), np.nan)
    masked[~ev] = motion[np.flatnonzero(sel & ~rows), 31:36, 5:7]
    again = fit(X, wd, masked[~ev].reshape(-1, 2), w)
    beta_err = max(abs(again[k][-1] - params[k][-1]).max() for k in groups)
    pred_err = max(abs(apply(Xe[k], W, again[k]) - pred[k]).max() for k in groups)
    assert max(beta_err, pred_err) < 1e-12
    if (f, s) == (0, 17):
        np.savez("local/independent.npz", **X, **{"eval" + k: v for k, v in Xe.items()}, wd=wd, y=y)
    diagnostics = []
    for k in ["WD", *groups]:
        drop = "" if k == "WD" else " ".join(map(str, np.flatnonzero(~params[k][0]) + 1))
        fitted = wd if k == "WD" else apply(X[k], wd, params[k])
        diagnostics.append([f, s, k, drop, *(w @ ((y - fitted) ** 2))])
    return diagnostics, dict(
        fold=f,
        seed=s,
        fit=len(train),
        held=len(test),
        fit_keys=src.keys(train),
        held_keys=src.keys(test),
        sampler=ck["sample_sha"],
        delay=ck["clock"]["delay"],
        prefix=max(prefix, prefix2),
        phase=max(angle, angle2),
        fit_features=wave_checks[f],
        cache=wave_diff,
        replay=replay,
        local=local_diff,
        masked_beta=beta_err,
        masked_pred=pred_err,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    Path("local").mkdir(exist_ok=True)
    raw, sel, d = roster()
    motion, head, u, o = [
        np.load(src.checked(src.ARCH / f"train_{k}.npy"), mmap_mode="r")
        for k in ["y", "head", "u", "phase"]
    ]
    histories = [motion[sel, :26], head[sel], u[sel], o[sel]]
    stats, features, wave_checks = {}, {}, {}
    for f in range(3):
        base = torch.load(
            src.checked(src.sources[f"wide_17_fold{f}.pt"][0]),
            map_location="cpu",
            weights_only=False,
        )
        assert base["fold"] == f and base["clock"] == src.clocks[f] and base["seed"] == 17
        stats[f] = base["stats"]
        assert abs(o[raw.fold != f, 1].mean(dtype=float) - src.contract.loc[f, 17].f0) < 1e-12
        i = d.fold != f
        args = (histories[0][i], histories[3][i], histories[2][i], base["clock"])
        features[f] = periodic(*args)
        wave_checks[f] = check_wave(*args, features[f], samples(d[i]))
    print("Support and target-fold periodic features verified", wave_checks, flush=True)
    with ProcessPoolExecutor(9) as pool:
        result = list(pool.map(job, [(f, s) for f in range(3) for s in seeds]))
    pd.DataFrame([a for _, a in result]).to_csv("audit.csv", index=False)
    pd.DataFrame(
        sum([r for r, _ in result], []), columns="fold seed group dropped p q".split()
    ).to_csv("fit.csv", index=False)
    print("All nine predictions locked")
