from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
import pandas as pd
from pyulog import ULog

v = Path("../mission_propagation_cross_date_v25")
archive = Path("../mission_output/archive")
sources = {Path(k).name: (Path(k), h) for k, h in pd.read_csv(v / "sources.csv").values}


def check(p):
    assert sha256(p.read_bytes()).hexdigest() == sources[p.name][1], p
    return p


def keys(d):
    return sha256(d["key idx t_us date flight".split()].to_csv(index=False).encode()).hexdigest()


def grid(g):
    r = g.iloc[0]
    assert sha256(r.log.encode()).hexdigest()[:16] == r.key
    with np.load(check(sources[r.key + ".npz"][0])) as z:
        ix = g.idx.to_numpy()[:, None] + np.arange(-25, 51)
        t = z["time"][ix]
        np.testing.assert_array_equal(t, g.t_us.to_numpy()[:, None] + 20000 * np.arange(-25, 51))
        phase = z["phase"][ix].astype(float)
        age = z["age"][ix].astype(float)
        np.testing.assert_array_equal(phase[:, 25], o[g.index])
        np.testing.assert_array_equal(z["rates"][ix], y[g.index, :, 5:])
        np.testing.assert_allclose(z["ref"][ix - 1], u[g.index], atol=1e-6)
    path = Path("/home/zn/QgcLogs") / r.log
    assert sha256(path.read_bytes()).hexdigest() == r.sha256
    log = ULog(str(path), message_name_filter_list=["wing_phase", "vehicle_angular_velocity"])
    stats = dict(flight=r.flight, firmware=log.msg_info_dict["ver_sw"])
    for k in [
        "FLAP_RATIO",
        "IMU_GYRO_CUTOFF",
        "IMU_GYRO_NF0_FRQ",
        "IMU_GYRO_NF1_FRQ",
        "IMU_GYRO_DNF_EN",
    ]:
        stats[k] = log.initial_parameters.get(k)
    for topic in ["wing_phase", "vehicle_angular_velocity"]:
        d = log.get_dataset(topic).data
        a = d["timestamp"].astype("i8")
        b = d.get("timestamp_sample", a).astype("i8")
        e = np.maximum(a, b)
        assert (np.diff(e) >= 0).all() and (np.diff(a) >= 0).all()
        j = np.searchsorted(e, t, side="right") - 1
        ms = (t - np.minimum(a, b)[j]) / 1000
        assert j.min() >= 0 and ms.min() >= 0 and ms.max() <= 60
        stats[topic + "_max_ms"] = ms.max()
        stats[topic + "_sample"] = "timestamp_sample" in d
        if topic == "wing_phase":
            assert (d["phase_valid"][j] == 1).all()
            np.testing.assert_array_equal(
                phase, np.stack([d[k][j] for k in ["phase_rad", "flap_frequency_hz"]], -1)
            )
        else:
            np.testing.assert_allclose(ms, age * 1000, atol=1e-5)
            np.testing.assert_array_equal(
                y[g.index, :, 5:], np.stack([d[f"xyz[{i}]"][j] for i in range(3)], -1)
            )
    return g.index, phase, age, stats


if __name__ == "__main__":
    d = pd.read_csv(check(archive / "train.csv.gz"))
    assert (
        keys(d) == sources["train_ordered_keys"][1]
        and len(d) == 32086
        and d.split.eq("train").all()
        and d["mode"].eq(3).all()
    )
    assert not d.duplicated(["key", "idx"]).any()
    assert len(d[["flight", "key", "log", "sha256", "date", "fold"]].drop_duplicates()) == 73
    assert (d[["flight", "key", "log", "sha256"]].nunique() == 73).all()
    pd.testing.assert_frame_equal(
        d.groupby(["fold", "date", "flight"]).size().reset_index(name="windows"),
        pd.read_csv(v / "support.csv"),
    )
    for r in pd.read_csv(v / "contract.csv").query("seed==17").itertuples():
        a, b = d[d.fold != r.fold], d[d.fold == r.fold]
        assert (keys(a), keys(b), len(a), len(b)) == (r.fit_keys, r.eval_keys, r.fit, r.eval)
        assert (
            a.date.nunique() == 8
            and b.date.nunique() == 4
            and not set(a.date) & set(b.date)
            and not set(a.sha256) & set(b.sha256)
        )
    y, u, o = [np.load(check(archive / f"train_{k}.npy")) for k in ["y", "u", "phase"]]
    print("V25 roster, hashes, folds OK", flush=True)
    ph = np.empty((len(d), 76, 2))
    age = np.empty(ph.shape[:2])
    rows = []
    with ProcessPoolExecutor(24) as pool:
        for i, p, h, row in pool.map(grid, [g for _, g in d.groupby("flight")]):
            ph[i], age[i] = p, h
            rows.append(row)
    pd.DataFrame(rows).to_csv("timing.csv", index=False)
    import torch, json

    clocks = []
    for f in range(3):
        ck = torch.load(
            check(sources[f"wide_17_fold{f}.pt"][0]), map_location="cpu", weights_only=False
        )
        assert ck["fold"] == f and ck["seed"] == 17
        clocks.append(ck["clock"])
    Path("local").mkdir(exist_ok=True)
    Path("local/clocks.json").write_text(json.dumps(clocks))
    np.savez("local/grid.npz", ph=ph, age=age)
    print(clocks)
