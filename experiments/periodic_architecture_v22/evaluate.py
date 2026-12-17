"""Development only. Requires archived V2, V3, V6, V7, V10 and V17 worktrees."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
V11 = HERE.parent / "periodic_architecture_v11"
V17 = HERE.parent / "periodic_architecture_v17/results"
DEV = V17 / "development"
LOCAL17 = HERE.parents[2] / "periodic-v17"
sys.path[:0] = [str(HERE.parent / f"periodic_architecture_v{i}") for i in (8, 7, 3)]
from archives import population, digest, tree
from interactions import AXES, METRICS, SEEDS
from model_data import ExplicitPredictor
from prepare import ATT, CONTROLS

MODELS = ["tcn", "transformer"]
PERIODS = {25: "R05", 50: "R10", 100: "R20"}


def inventory(official, cache):
    rows = pd.read_csv(V17 / "matrix_180.csv").query(
        "configuration=='C1' and architecture in @MODELS")
    assert sorted(zip(rows.architecture, rows.seed, rows.train_steps)) == list(
        itertools.product(MODELS, SEEDS, [25, 50, 75, 100]))
    sources = {"II": (tree(2), official, cache), "III": (tree(3), official, cache),
               "XVII": (LOCAL17, DEV, LOCAL17 / "experiments/periodic_architecture_v17/local/development/predictions")}
    for phase, version in [("VII", 7), ("X", 10)]:
        folder = tree(version) / f"experiments/periodic_architecture_v{version}/results/development/supplement"
        sources[phase] = tree(version), folder, folder / "predictions"
    receipts = pd.concat([pd.read_csv(p / "predictions.csv") for p in
                          {s[1] for s in sources.values()}]).set_index("id", verify_integrity=True)
    for r in rows.itertuples():
        root, _, folder = sources[r.phase]
        weight = root / r.weight
        path = folder / (r.id + ".npy")
        entry = receipts.loc[r.id]
        assert r.id == f"{r.architecture}_C1_{r.seed}_n{r.train_steps}"
        assert digest(weight) == r.weight_sha256 == entry.weight_sha256
        assert digest(path) == entry.prediction_sha256
        yield r, weight, path


def inputs(native, official):
    record = json.loads((V11 / "results/development/inputs.json").read_text())
    assert record["scoped_only"] and record["population"] == "development"
    hashes = {(V11 / k).resolve(): v for k, v in record["files"].items()}

    def checked(path):
        assert digest(path) == hashes[path], path
        return path

    ids = pd.read_parquet(checked(native / "windows.parquet"))
    pd.testing.assert_frame_equal(ids, pd.read_parquet(official / "windows.parquet"))
    assert ids.window.nunique() == len(ids) == 2851 and ids.flight.nunique() == 27
    u = np.load(checked(native / "u.npy"))
    assert u.shape == (len(ids), 100, 4)
    source = native.parents[1] / "source/samples_validation.parquet"
    samples = pd.read_parquet(checked(source), columns=[
        "flight_id", "state_publication_us", *ATT, *CONTROLS]).groupby("flight_id")
    # Four independent histories on inclusive 20 ms grids, selected by publication.
    h = np.empty((4, len(ids), 21, 16), np.float32)
    clocks = [[None] * len(ids) for _ in "vw"]
    for trace, g in ids.groupby("trace"):
        with np.load(checked(native / f"{trace}.npz")) as z:
            d = dict(z)
        times = (g.decision_us.to_numpy()[None, :, None] +
                 np.arange(4)[:, None, None] * 500000 + np.arange(-20, 1) * 20000)
        s = samples.get_group(g.flight.iloc[0]).sort_values("state_publication_us")
        ci = s.state_publication_us.to_numpy().searchsorted(times, "right") - 1
        assert ci.min() >= 0
        quat = s[ATT].to_numpy()[ci][..., [1, 2, 3, 0]]
        rot = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix()[:, :, [0, 2]]
        h[:, g.index, :, 10:] = rot.reshape(*ci.shape, 6)
        h[:, g.index, :, 6:10] = s[CONTROLS].to_numpy()[ci]
        for j, ch in enumerate("vw"):
            pub = np.rint(d["pub" + ch] * 1e6).astype(np.int64)
            ix = pub.searchsorted(times, "right") - 1
            t, raw = d["t" + ch], d["raw" + ch]
            assert ix.min() >= 0 and d["good" + ch][ix].all()
            assert (pub[ix] <= times).all() and (t[ix] <= times * 1e-6 + 1e-12).all()
            h[:, g.index, :, 3*j:3*j+3] = raw[ix]
            for row in g.itertuples():
                dec = row.decision_us * 1e-6
                lo, hi = t.searchsorted([dec, dec + 2], "right")
                tau = t[lo:hi] - dec
                clocks[j][row.Index] = (tau, raw[lo:hi])
    np.testing.assert_array_equal(h[0], np.load(checked(native / "hRAW.npy")))
    return ids, h, u, clocks


@torch.inference_mode()
def predict(r, weight, path, h, u):
    device = next(i for i in range(torch.cuda.device_count())
                  if str(torch.cuda.get_device_properties(i).uuid) == r.device_uuid)
    torch.cuda.set_device(device)
    state = torch.load(weight, map_location="cpu", weights_only=True)["state"]
    net = ExplicitPredictor(r.architecture, state["mean"], state["scale"])
    net.load_state_dict(state)
    net.to(device).eval()
    full = np.load(path)
    assert full.shape == (len(u), 101, 6)
    paths = {100: full[None]}
    for n in (25, 50):
        segments = []
        for start in range(0, 100, n):
            history = h[start // 25]
            arrays = history, u[:, start:start+n], history[:, -1, :6]
            y = np.concatenate([net(*(torch.tensor(x[i:i+256], device=device)
                                      for x in arrays)).cpu().numpy()
                                for i in range(0, len(u), 256)])
            np.testing.assert_allclose(y[:, 0], arrays[-1], atol=2e-6)
            segments.append(y)
        paths[n] = np.stack(segments)
    errors = []
    for short, long in [(25, 50), (25, 100), (50, 100)]:
        delta = paths[short][::long//short] - paths[long][:, :, :short+1]
        errors.append(float(np.abs(delta).max()))
    print(r.id, "prefix max abs", errors, flush=True)
    assert max(errors) < 1e-5
    return paths


def projection(ids, clocks):
    groups = ids.groupby("flight", sort=True).indices
    support = pd.read_csv(DEV / "support.csv").set_index("flight").sort_index()
    assert list(groups) == support.index.tolist()
    maps = {}
    for j, ch in enumerate("vw"):
        sizes = np.array([len(t) for t, _ in clocks[j]])
        assert sizes.min() > 0
        np.testing.assert_array_equal([len(g) for g in groups.values()], support["windows_"+ch])
        np.testing.assert_array_equal([sizes[g].sum() for g in groups.values()], support["points_"+ch])
        tau = np.concatenate([t for t, _ in clocks[j]])
        target = np.concatenate([y for _, y in clocks[j]])
        win = np.repeat(np.arange(len(ids)), sizes)
        # Integer microseconds assign exact reset times to the preceding segment.
        us = np.rint(tau * 1e6).astype(np.int64)
        assert us.min() > 0 and us.max() <= 2000000
        for n in PERIODS:
            segment = (us - 1) // (n * 20000)
            pos = (tau * 50 - segment * n).clip(0, n)
            left = pos.astype(int).clip(max=n-1)
            maps[n, j] = segment, win, left, (pos-left)[:, None], target, sizes

    def score(paths, n):
        mse = np.empty((len(ids), 6))
        for j in range(2):
            seg, w, k, a, y, sizes = maps[n, j]
            sl = slice(3*j, 3*j+3)
            x = paths[seg, w, k, sl]
            pred = x + a * (paths[seg, w, k+1, sl] - x)
            sums = np.add.reduceat((pred-y)**2, sizes.cumsum()-sizes, axis=0)
            mse[:, sl] = sums / sizes[:, None]
        return np.stack([mse[g].mean(0) for g in groups.values()])
    return score, list(groups)


def main():
    native, official, cache = population("development")
    models = list(inventory(official, cache))
    ids, h, u, clocks = inputs(native, official)
    score, flights = projection(ids, clocks)
    ref = pd.read_parquet(DEV / "flight_seed_axis_mse.parquet")
    def ordered(frame):
        frame = frame.set_index("flight").sort_index()
        assert frame.index.tolist() == flights
        return frame[AXES].to_numpy()

    baseline = np.sqrt(ordered(ref.query("path=='raw_hold'")).mean(0))
    print("raw_hold", baseline)
    records = []
    max_diff = 0.
    for r, weight, path in models:
        for n, p in predict(r, weight, path, h, u).items():
            mse = score(p, n)
            if n == 100:
                old = ordered(ref.query("path=='C1_raw' and model==@r.architecture "
                                        "and seed==@r.seed and train_steps==@r.train_steps"))
                max_diff = max(max_diff, np.max(np.abs(mse-old)))
                np.testing.assert_allclose(mse, old, atol=1e-10, rtol=0)
            axes = np.sqrt(mse.mean(0))
            records.append([r.architecture, r.training_s, PERIODS[n], r.seed, *axes,
                            np.linalg.norm(axes[:3]), np.linalg.norm(axes[3:]),
                            (axes / baseline).mean()])
    keys = ["model", "training_s", "reset"]
    df = pd.DataFrame(records, columns=keys + ["seed"] + METRICS)
    assert len(df) == 72 and np.isfinite(df[METRICS]).all().all()
    avg = df.groupby(keys, as_index=False)[METRICS].mean().assign(seed="mean")
    assert len(avg) == 24
    out = pd.concat([df, avg], ignore_index=True).sort_values(keys, kind="stable")
    perf = pd.read_csv(DEV / "performance_and_ranks.csv").query(
        "model in @MODELS and path=='C1_raw'")
    errors = []
    for row in perf.itertuples():
        values = out.query("model==@row.model and training_s==@row.steps/50 and reset=='R20'")
        actual = values.set_index("seed").loc[[*SEEDS, "mean"], row.metric].to_numpy()
        errors.extend(abs(actual - [row.seed17, row.seed29, row.seed43, row.value]))
    assert len(errors) == 288 and max(errors) < 1e-10
    print("R20 maximum absolute errors (flight MSE, metrics)", max_diff, max(errors))
    print(avg.pivot(index=keys[:2], columns="reset", values="relative_score"))
    out.to_csv(HERE / "results.csv", index=False)


if __name__ == "__main__":
    main()
