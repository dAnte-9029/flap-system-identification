"""Cross-check deterministic prefixes, real product identities and aggregation."""
import numpy as np
import pandas as pd
from inputs import ARCH, CACHE, clocks, phase

d = pd.read_csv("local/d.csv")
with np.load("local/wave.npz") as w:
    a, b = w["C"].reshape(-1, 2, 24).transpose(1, 0, 2)
    c, s = np.repeat(w["psi"].reshape(-1, 2, 4), 6, axis=-1).transpose(1, 0, 2)
    x, y = w["Z"].reshape(-1, 2, 24).transpose(1, 0, 2)
    u, v = w["minus"].reshape(-1, 2, 24).transpose(1, 0, 2)
    err = max(
        abs(t).max()
        for t in [
            (x + u) / 2 - a * c,
            (u - x) / 2 - b * s,
            (y - v) / 2 - a * s,
            (y + v) / 2 - b * c,
        ]
    )
    assert err < 1e-10
    print("four product identities", err)
    mask = pd.read_csv(CACHE / "history.csv").selected
    origin = np.load(ARCH / "train_phase.npy")[mask]
    ref = np.load(ARCH / "train_u.npy")[mask]
    for f in range(3):
        i = d.fold.values == f
        for k in range(6, 11):
            changed = ref[i]
            changed[:, 26 + k :] = np.nan
            result = phase(origin[i], changed, clocks[f])
            np.testing.assert_array_equal(result[:, : k - 5], w["phase"][i, : k - 5])
    print("deterministic P2 prefixes passed, steps 6 to 10")
days = pd.read_csv("forecast_days.csv").set_index("date")
deleted = pd.read_csv("oracle_delete.csv")
maximum = 0.0
for row in deleted.itertuples():
    for arm in ["WD", "F"]:
        expected = days.drop(row.omit)[arm + "_" + row.axis].mean()
        maximum = max(maximum, abs(expected - getattr(row, arm)))
assert maximum < 1e-10
print("delete-day reference MSE aggregation", maximum)
