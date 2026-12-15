from train import *
from prepare import registry, clocks


def targets(part):
    root = registry("velocity_rate")[1]
    ratios = {
        x["flight_id"]: x["transmission_ratio"]
        for x in json.loads((root / "flight_provenance.json").read_text())
        if x["split"] == part
    }
    enc = pd.read_parquet(root / f"native_encoder_count_{part}.parquet").groupby(
        "flight_id"
    )
    d = study.CACHE / part
    win = pd.read_parquet(d / "windows.parquet")
    h = model_data.inputs(part, "C1", 100)[0]
    out = np.full((len(win), 6), np.nan)
    for f, g in win.groupby("flight"):
        et, av, rev, _ = clocks(enc.get_group(f), ratios[f])
        assert np.all(np.diff(av) >= 0) and np.all(np.diff(et) > 0)
        for tr, block in g.groupby("trace"):
            with np.load(d / (tr + ".npz")) as z:
                a = dict(z)
            for r in block.itertuples():
                dec = r.decision_us * 1e-6
                last = min(av.searchsorted(dec), et.searchsorted(dec)) - 1
                if last < 1:
                    continue
                b = np.floor(rev[last])
                i = rev.searchsorted(b - 1) - 1
                if i < 0 or np.any(np.diff(et[i : last + 1]) > 0.05):
                    continue
                bounds = np.interp([b - 1, b], rev[i : last + 1], et[i : last + 1])
                if bounds[0] < dec - 0.4:
                    continue
                vals = []
                for ch, axis, k in [("v", 2, 1), ("w", 1, 2)]:
                    t = a["t" + ch]
                    lo, hi = t.searchsorted(bounds)
                    if hi - lo < 9 or np.max(a["pub" + ch][lo:hi]) >= dec:
                        break
                    phi = (
                        2
                        * np.pi
                        * np.interp(t[lo:hi], et[i : last + 1], rev[i : last + 1])
                    )
                    assert np.allclose(phi, a["phi" + ch][lo:hi], rtol=0, atol=1e-7)
                    X = np.column_stack([np.ones(len(phi)), projection.basis(phi, 3)])
                    if np.linalg.cond(X) > 20:
                        break
                    y = a["raw" + ch][lo:hi]
                    if ch == "v":
                        vals.extend(y[:, :2].mean(0))
                    vals.extend(
                        np.linalg.lstsq(X, y[:, axis], rcond=None)[0][
                            2 * k - 1 : 2 * k + 1
                        ]
                    )
                if len(vals) == 6:
                    out[r.Index] = vals
    print(part, np.isfinite(out[:, 0]).sum(), len(win), flush=True)
    np.save(
        WORK / (part + ".npy"),
        np.c_[out, h[:, [-3, -6, -11, -21], :6].reshape(len(h), -1)],
    )


if __name__ == "__main__":
    for part in ["train", "validation"]:
        targets(part)
