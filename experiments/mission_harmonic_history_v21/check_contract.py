"""Reconstruct each D2 transform and clock using its admitted training dates only."""
from network import *
from data import fit_stats


def main():
    d = Data("train")
    phase = v16.grid_phase(d.r)
    rows = []
    for fold in (None, 0, 1, 2):
        ix = d.r.fold != fold
        fit = d.r[ix].reset_index(drop=True)
        b = dict(y=d.y[ix], u=d.u[ix], phase=phase[ix], extra=np.zeros((ix.sum(), 76, 2), "f4"))
        stat = fit_stats(b)
        clock, _ = v16.fit_clock(b, fit)
        ck = checkpoint(weight("B1", 17, fold))
        ds = max(np.max(np.abs(np.array(stat[k]) - ck["stats"][k])) for k in stat)
        dc = max(abs(clock[k] - ck["clock"][k]) for k in clock)
        rows.append([fold, len(fit), fit.date.nunique(), ds, dc, clock["delay"]])
    df = pd.DataFrame(rows, columns="fold windows dates D2_max clock_max delay".split())
    print(df)
    assert df.D2_max.max() < 1e-7 and df.clock_max.max() < 1e-5
    df.to_csv("contract.csv", index=False)


if __name__ == "__main__":
    main()
