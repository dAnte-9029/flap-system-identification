"""Read the frozen E1–E3 windows and link each to its original continuous segment."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties

from records import flights, segments
from study import DT, H, HISTORY, N, E, ALT, prepare, windows

HERE = Path(__file__).resolve().parent
OUT = HERE / "diagnostics_e4_e5"
STEP_US = round(DT * 1e6)
FONT = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def dataset():
    records = list(flights())
    blocks = prepare(records)
    df, tapes = windows(blocks)
    assert len(df) == 850 and df.flight.nunique() == 41 and df.date.nunique() == 8
    assert df["class"].value_counts().to_dict() == {"low": 99, "mid": 296, "high": 455}
    assert df.index.equals(pd.RangeIndex(len(df))) and not df.duplicated(["flight", "us"]).any()
    OUT.mkdir(exist_ok=True)
    return records, blocks, df, tapes


def native_segments(records, df, tapes):
    seen = np.zeros(len(df), int)
    for _, name, frame, _, _ in records:
        part = df[df.flight == name]
        for seg in segments(frame):
            ts = seg.t.to_numpy()
            ids = part.index[part.us.between(ts[0], ts[-1])].to_numpy()
            if not len(ids):
                continue
            grid = df.us.to_numpy()[ids, None] + np.arange(H + 1) * STEP_US
            assert grid.min() - HISTORY * STEP_US >= ts[0] and grid.max() <= ts[-1]
            positions = ts.searchsorted(grid, side="right") - 1
            np.testing.assert_array_equal(seg[["n", "e", "h"]].values[positions],
                                          tapes[ids, HISTORY:, N:ALT+1])
            seen[ids] += 1
            yield ids, seg, grid, positions
    np.testing.assert_array_equal(seen, 1)


def verify_e3(table, condition, yaw=True):
    old = pd.read_csv(HERE / "diagnostics/e3_substitution.csv")
    old = old[(old.model == "M0") & (old.condition == condition)]
    cols = ["class", "date", "horizon_s", "windows", "flights"]
    metrics = ["right_m_mae"] + (["direction_mae_deg"] if yaw else [])
    current = table[table["class"].isin(old["class"])].set_index(cols).sort_index()
    reference = old.set_index(cols).sort_index()
    assert current.index.equals(reference.index)
    diff = (current[metrics] - reference[metrics]).abs()
    np.testing.assert_allclose(current[metrics], reference[metrics], rtol=0, atol=1e-8)
    print("E3", condition, "max discrepancy vs published CSV", diff.max().to_dict())


def save(frame, name):
    frame.to_csv(OUT / name, index=False, float_format="%.10g")
