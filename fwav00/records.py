"""FWAV 00. The only data entry point, restricted to trajectory v3 train."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyulog import ULog
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1]  # .worktrees/fwav-00 -> shared checkout
ID = "trajectory_v3_september_expanded"
SP = "vehicle_attitude_setpoint"
AIR = "airspeed_validated"
LOCAL = "vehicle_local_position"
TOPICS = [SP, AIR, LOCAL, "vehicle_attitude", "vehicle_angular_velocity", "vehicle_status", "wind"]


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"bad digest: {path}")


def latest(t, src):
    assert (np.diff(src) >= 0).all()
    i = src.searchsorted(t, side="right") - 1
    age = np.where(i >= 0, t - src[i.clip(0)], np.inf)
    return i.clip(0), age


def angles(q):
    norm = np.linalg.norm(q, axis=1)
    ok = np.abs(norm - 1) < .001
    out = np.full((len(q), 3), np.nan)
    out[ok] = Rotation.from_quat(q[ok][:, [1, 2, 3, 0]]).as_euler("xyz")
    return out.T


def flights():
    reg = yaml.safe_load((ROOT / "configs/data/trajectory_dataset_registry.yaml").read_text())
    entry = reg["datasets"][ID]
    mp = DATA / entry["manifest_path"]
    verify(mp, entry["manifest_sha256"])
    m = json.loads(mp.read_text())
    parts = m["split_contract"]["assignments"]
    train = parts["train"]
    assert m["dataset_id"] == ID and len(set(train)) == len(train) == 41
    assert all(set(train).isdisjoint(v) for k, v in parts.items() if k != "train")
    file = "samples_train.parquet"
    verify(mp.parent / file, m["artifact_sha256"][file])
    rows = pd.read_parquet(mp.parent / file)
    assert set(rows.split) == {"train"} and set(rows.log_id) == set(train)
    for name, f in rows.groupby("log_id"):
        path = next(Path(r) / name for r in m["source"]["roots"] if (Path(r) / name).exists())
        verify(path, m["source"]["ulog_sha256"][name])
        u = ULog(str(path), message_name_filter_list=TOPICS)
        topics = {d.name: d.data for d in u.data_list if d.multi_id == 0}
        t = f.timestamp_us.values.astype("i8")
        assert np.array_equal(t, topics[LOCAL]["timestamp"]) and np.all(np.diff(t) > 0)
        info = {"flight": name, "fw": str(u.msg_info_dict["ver_sw"])[:8]}
        for topic in TOPICS:
            data = topics[topic]
            ts = data["timestamp"].astype("i8")
            info[topic] = 1e6 / np.median(np.diff(ts))
            if "timestamp_sample" in data:
                assert (data["timestamp_sample"] <= ts).all(), (name, topic)
        a, r = topics[AIR], topics[SP]
        ai, aa = latest(t, a["timestamp"].astype("i8"))
        ri, ra = latest(t, r["timestamp"].astype("i8"))
        ref = np.column_stack([r[f"q_d[{j}]"][ri] for j in range(4)])
        rollsp, pitchsp, _ = angles(ref)
        thrust = r["thrust_body[0]"][ri]
        roll, pitch, yaw = angles(f[["attitude_q_"+j for j in "wxyz"]].values)
        v = f.true_airspeed_m_s.values
        src = a["airspeed_source"][ai]
        core = f.valid_core.values & (f.segment_id.values >= 0)
        assert np.allclose(v[core], a["true_airspeed_m_s"][ai][core], equal_nan=True)
        info["air_sources"] = str(np.unique(src[core]))
        info["pub_sample_ms"] = np.median(t - topics[LOCAL]["timestamp_sample"]) / 1000
        info["ref99_ms"] = np.percentile(ra[core],99) / 1000
        info["tas99_ms"] = np.percentile(aa[core],99) / 1000
        valid = (core & (ra <= 60000) & (aa <= 125000) & (src == 1)
                 & np.isfinite(rollsp + pitchsp + thrust + v) & (v > 0) & (v <= 30)
                 & (thrust >= 0) & (thrust <= 1) & (r["thrust_body[1]"][ri] == 0)
                 & (r["thrust_body[2]"][ri] == 0))
        frame = pd.DataFrame(dict(t=t, segment=f.segment_id.values, mode=f.nav_state.values,
                                  roll=roll, pitch=pitch, yaw=yaw, speed=v, climb=-f.velocity_ned_m_s_z.values,
                                  n=f.position_ned_m_x.values, e=f.position_ned_m_y.values,
                                  h=-f.position_ned_m_z.values, vn=f.velocity_ned_m_s_x.values,
                                  ve=f.velocity_ned_m_s_y.values, bank=rollsp, elev=pitchsp, thrust=thrust,
                                  sp_time=t-ra, valid=valid))
        # Keep native samples solely for auditing the smoothing of extrema.
        native = (a["timestamp"].astype("i8"), a["true_airspeed_m_s"], a["airspeed_source"])
        yield str(f.flight_date.iloc[0]), name, frame, info, native


def segments(f):
    cut = (~f.valid | f.segment.ne(f.segment.shift()) | f["mode"].ne(f["mode"].shift()) |
           f.t.diff().gt(50000)).cumsum()
    for _, seg in f[f.valid].groupby(cut):
        if len(seg) > 1:
            yield seg


def audit_records(records):
    audit = pd.DataFrame([r[3] for r in records])
    print(audit.describe().loc[["min","50%","max"]].T.round(2))
    print(audit.value_counts(["fw","air_sources"]))
    table = []
    for date, name, frame, _, _ in records:
        for s in segments(frame):
            table.append([date, name, s["mode"].iloc[0], (s.t.iloc[-1]-s.t.iloc[0])*1e-6])
    d = pd.DataFrame(table, columns=["date","log","mode","duration"])
    print(d.groupby(["date","mode"]).duration.sum().unstack().round())
    for t in [2,4,6,8,10]:
        x = d[d.duration >= t+1]
        print(t, len(x), x.log.nunique(), x.duration.sum().round(), ((x.duration-1)//t).sum())
    z = pd.concat([f[f.valid] for _,_,f,_,_ in records])
    z[["roll","pitch","bank","elev"]] *= 180/np.pi
    print(z.groupby("mode")[["speed","climb","roll","bank","pitch","elev","thrust"]].quantile([.05,.5,.95]).round(2))


if __name__ == "__main__":
    audit_records(list(flights()))
