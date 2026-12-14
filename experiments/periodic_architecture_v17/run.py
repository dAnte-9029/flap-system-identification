"""Phase XVII adapter. Keep V3's optimizer, RNG, input layout and selection."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "local"
BASE = HERE.parents[2] / "periodic-dynamics-architecture-comparison-v3/experiments/periodic_architecture_v3/results"
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(OUT), FLAP_PERIODIC_NATIVE_CACHE=str(BASE/"native"))
sys.path.insert(0, str(HERE.parent/"periodic_architecture_v3"))
from study import CACHE, EXT, TARGET, physical_gpu, dump
from common import registry, MODELS, SEEDS
import numpy as np
import pandas as pd


def inputs(part, arm, n):
    from model_data import features
    assert n == 75
    root = EXT/part
    u = np.load(CACHE/part/"u.npy", mmap_mode="r")
    assert u.shape[1] == 100
    data = [*features(part, arm), u[:, :n]]
    for ch in "vw":
        size = np.load(OUT/f"{part}_{ch}.npy")
        width = size.max()
        mask = np.arange(width) < size[:, None]
        t, y = [np.load(root/f"{key}{ch}.npy", mmap_mode="r")[:, :width]
                for key in ("t", TARGET[arm])]
        data.extend([np.where(mask, t, 0), mask, np.where(mask[..., None], y, 0)])
    return data


def prepare():
    assert registry("velocity_rate")[0] == "velocity_rate_multistep_v1"
    OUT.mkdir(exist_ok=True)
    checks = {}
    for part, count in [("train", 10383), ("validation", 2851)]:
        ids = pd.read_parquet(CACHE/part/"windows.parquet")
        assert len(ids) == count and ids.window.is_unique
        for ch in "vw":
            lengths = np.load(EXT/part/f"length{ch}.npy")
            times = np.load(EXT/part/f"t{ch}.npy", mmap_mode="r")
            size = np.zeros(count, dtype=int)
            for trace, group in ids.groupby("trace"):
                with np.load(CACHE/part/f"{trace}.npz") as z:
                    t = z["t"+ch]
                    dec = group.decision_us.to_numpy()*1e-6
                    start = t.searchsorted(dec, "right")
                    end = t.searchsorted(dec+1.5, "right")
                    np.testing.assert_array_equal(t.searchsorted(dec+2, "right")-start, lengths[group.index, 2])
                    size[group.index] = end-start
                    for k in (0, -1):
                        i = group.index[k]
                        sl = slice(start[k], end[k])
                        np.testing.assert_array_equal(times[i,:size[i]], (t[sl]-dec[k]).astype("f"))
                        for key in ("RAW", "AVG"):
                            y = np.load(EXT/part/f"{key}{ch}.npy", mmap_mode="r")
                            np.testing.assert_array_equal(y[i,:size[i]], z[key.lower()+ch][sl].astype("f"))
            assert ((lengths[:,1] < size) & (size < lengths[:,2])).all()
            np.save(OUT/f"{part}_{ch}", size)
            checks[part+ch] = [int(size.min()), int(size.max())]
        data = inputs(part, "C2", 75)
        for ch, (t, mask, y) in zip("vw", [data[3:6], data[6:]]):
            np.testing.assert_array_equal(mask.sum(1), np.load(OUT/f"{part}_{ch}.npy"))
            assert (t[mask] > 0).all() and t.max() <= 1.5 and not t[~mask].any() and not y[~mask].any()
    dump(OUT/"data_ready.json", checks)
    (OUT/"interface_check.json").write_bytes((BASE/"interface_check.json").read_bytes())
    print(checks)


def worker(gpu):
    import train
    train.inputs = inputs
    for arm in ("C2", "C1", "C3"):
        for seed in SEEDS:
            for model in MODELS:
                if physical_gpu(model, seed) == gpu:
                    train.fit(model, arm, seed, 75, gpu, 144)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        worker(int(sys.argv[1]))
