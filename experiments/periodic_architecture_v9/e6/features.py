"""Extend the V8 window table on each channel's archived native measurement clock."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
V8 = OUT.parent.parent / "periodic_architecture_v8"
sys.path.insert(0, str(V8))
from archives import population

FEATURES = ["strength", "harmonic_rms", "within_rms", "stability", "frequency_hz",
            "period_cv", "slow_range", "control_range", "motion_rms"]
KEY = ["flight", "window", "axis"]
POPS = ["development", "historical_holdout"]


def extract(pop):
    native = population(pop)[0]
    windows = pd.read_parquet(native / "windows.parquet")
    old = pd.read_parquet(V8 / f"{pop}_windows.parquet")
    records = []
    for trace, group in windows.groupby("trace"):
        with np.load(native / f"{trace}.npz") as data:
            for w in group.itertuples():
                decision = w.decision_us * 1e-6
                for ch, axes in (("v", ["vN", "vE", "vD"]), ("w", ["p", "q", "r"])):
                    t = data["t"+ch]
                    first, last = t.searchsorted([decision, decision+2], "right")
                    sl = slice(first, last)
                    phi = data["phi"+ch][sl]
                    raw = data["raw"+ch][sl]
                    fluct = raw - data["avg"+ch][sl]
                    design = np.column_stack([fn(k*phi) for k in (1, 2, 3)
                                              for fn in (np.cos, np.sin)])
                    fitted = design @ np.linalg.lstsq(design, fluct, rcond=None)[0]
                    boundaries = 2*np.pi*np.arange(np.ceil(phi[0]/(2*np.pi)),
                                                    np.floor(phi[-1]/(2*np.pi))+1)
                    duration = np.diff(np.interp(boundaries, phi, t[sl]))
                    assert len(duration) >= 1 and duration.min() > 0
                    for j, axis in enumerate(axes):
                        records.append((w.flight, w.window, axis,
                                        np.sqrt(np.mean(fitted[:,j]**2)),
                                        np.sqrt(np.mean(fluct[:,j]**2)),
                                        1/duration.mean(), raw[:,j].std()))
    extra = pd.DataFrame(records, columns=KEY+["harmonic_rms","within_rms","frequency_hz","motion_rms"])
    merged = old.merge(extra,on=KEY,validate="one_to_one")
    assert len(merged)==len(old)==len(windows)*6
    np.testing.assert_allclose((merged.harmonic_rms/merged.within_rms)**2,merged.strength,
                               rtol=1e-9,atol=1e-11)
    assert np.isfinite(merged[FEATURES]).all().all()
    merged.to_parquet(OUT/f"{pop}_windows.parquet", index=False)
    print(pop,len(windows),merged.flight.nunique(),"windows, flights; phase energy identity passed",flush=True)


if __name__ == "__main__":
    for pop in POPS:
        extract(pop)
