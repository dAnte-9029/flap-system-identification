"""Audit controller publications against the original 76 grid times for train/dev."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pyulog import ULog

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP / "mission_execution_v14"))
from signals import RAW, GRID, FIELDS, EXEC, roster


ADDITIONAL = {
    'actuator_outputs': [f'output[{i}]' for i in (0, 1, 2, 4)],
    'rate_ctrl_terms': [f'{name}[{axis}]' for name in ('p_term','i_term','d_term','ff_term','output') for axis in range(3)],
}


def extract(split, additional=False):
    fields_by_topic = ADDITIONAL if additional else {topic: FIELDS[topic] for topic in EXEC}
    stem = split + ('_additional' if additional else '')
    frame = roster(split)
    if split == "dev":
        frame = frame.query("scope == 'new_mission'")
    cache = HERE / ".cache"
    cache.mkdir(exist_ok=True)
    out = np.full((len(frame), 76, sum(map(len, fields_by_topic.values()))), np.nan, dtype="f4")
    logs = []
    for log, ii in frame.groupby("log").indices.items():
        g = frame.iloc[ii]
        with np.load(GRID / (g.key.iloc[0] + ".npz")) as grid:
            t = grid['time'][g.idx.to_numpy()[:, None] + np.arange(-25, 51)]
        np.testing.assert_array_equal(t[:, 25], g.t_us)
        np.testing.assert_equal(np.diff(t), 20000)
        ulog = ULog(str(RAW / log), message_name_filter_list=list(fields_by_topic))
        ds = {s.name:s.data for s in ulog.data_list if s.multi_id == 0}
        col = 0
        for topic, fields in fields_by_topic.items():
            if topic not in ds:
                logs.extend(dict(date=g.date.iloc[0], log=log, topic=topic, field=f, history_coverage=0., future_coverage=0.) for f in fields)
                col += len(fields)
                continue
            d = ds[topic]
            pub = d['timestamp'].astype('i8')
            sample = d.get('timestamp_sample', pub).astype('i8')
            avail = np.maximum(pub, sample)
            order = np.argsort(avail, kind='stable')
            ind = np.searchsorted(avail[order], t, side='right') - 1
            j = order[ind.clip(0)]
            age = t - pub[j]
            valid = (ind >= 0) & (age >= 0) & (age <= 250000)
            for field in fields:
                values = d.get(field, np.full(len(pub), np.nan))[j]
                ok = valid & np.isfinite(values)
                out[ii, :, col] = np.where(ok, values, np.nan)
                logs.append(dict(date=g.date.iloc[0], log=log, firmware=ulog.msg_info_dict.get('ver_sw'), topic=topic,
                                 field=field, history_coverage=ok[:, :26].mean(), future_coverage=ok[:, 26:].mean(),
                                 hz=1e6 / np.median(np.diff(np.unique(pub))), age_p95_ms=np.quantile(age[:,26:], .95)/1000,
                                 sample_age_p95_ms=np.quantile(t[:,26:]-sample[j][:,26:], .95)/1000))
                col += 1
    np.save(cache / (stem + ".npy"), out)
    np.save(cache / (stem + "_rows.npy"), frame.index)
    pd.DataFrame(logs).to_csv(HERE / (stem + "_coverage.csv.gz"),index=False)

if __name__ == "__main__":
    for role in ("train", "dev"):
        extract(role, additional="--additional" in sys.argv)
