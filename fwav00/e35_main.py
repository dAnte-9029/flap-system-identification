"""Only the pre-draw lock is visible. No new samples on restart."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from e35_lock import READY, LOCAL, OUT, DAYS, freeze
from e35_solve import optimize

MAIN = LOCAL / "main.npz"


def sample(d, h, p, k):
    n = len(h)
    path = LOCAL / f"sample{d}.npz"
    if not path.exists():
        rng = np.random.Generator(np.random.PCG64(35000 + d))
        draws = rng.choice(len(p), size=(512, n), replace=True, p=p)
        w = np.empty((512, n, 21))
        certs = []
        for j, row in enumerate(draws):
            w[j], r = optimize(h[np.arange(n), row], k)
            certs.append(r)
        freeze(path, w=w, draws=draws, **pd.DataFrame(certs).to_dict("list"))
    with np.load(path) as f:
        return {key: f[key] for key in f.files}


def main():
    def restrict(event, args):
        if (
            event == "open"
            and isinstance(args[0], str)
            and "fwav00-e" in args[0]
            and Path(args[0]).parent != LOCAL
        ):
            raise PermissionError(args[0])

    sys.addaudithook(restrict)
    OUT.mkdir(exist_ok=True)
    rows = []
    draws = {}
    with np.load(READY) as a:
        for d, k in zip(DAYS, a["K"]):
            mask = a["day"] == d
            wn, wp, w0, sn, sp = [
                a[key][mask] for key in ("wN", "wP", "w0", "sN", "sP")
            ]
            A = (wn * sp).sum()
            B = (wp * sp).sum()
            base = (w0 * sp).sum()
            if len(wn) == 1:
                delta = sample_m = np.zeros(512)
                assert max(abs(B - A), abs(A - base)) < 1e-14
                A = B = base
            else:
                h = a[f"h{d}"]
                result = sample(d, h, a[f"p{d}"], k)
                H = h[np.arange(len(wn)), result["draws"]]
                delta = result["value"] - (H * wp).sum((1, 2))
                sample_m = (H * (wp - wn)).sum((1, 2))
            assert delta.min() >= -1e-10 and B >= A - 1e-10
            draws[f"delta{d}"] = delta
            draws[f"m{d}"] = sample_m
            I = delta.mean()
            L = float(a[f"LP_value_{d}"])
            rows.append(
                dict(
                    day=d,
                    n=len(wn),
                    K=k,
                    N_gain=((wn - w0) * sn).sum(),
                    base=base,
                    A=A,
                    B=B,
                    C=B + I,
                    M=B - A,
                    I=I,
                    D=I - (B - A),
                    variance=delta.var(ddof=1),
                    SE=delta.std(ddof=1) / np.sqrt(512),
                    sample_M=sample_m.mean(),
                    A_gain=A - base,
                    B_gain=B - base,
                    C_gain=B + I - base,
                    L_inf=L - base,
                    L_upper=float(a[f"LP_upper_{d}"]) - base,
                )
            )
            print(d, rows[-1]["D"], flush=True)
    daily = pd.DataFrame(rows)
    estimates = []
    for drop in (0, *DAYS):
        df = daily[daily.day != drop]
        se = np.sqrt(df.variance.sum() / 512) / len(df)
        estimates.append(
            dict(
                removed=drop,
                D=df.D.mean(),
                SE=se,
                threshold=3 * se + 1e-6,
                distance=abs(df.D.mean()) - 3 * se - 1e-6,
            )
        )
    tests = pd.DataFrame(estimates)
    freeze(MAIN, **draws, daily=daily.to_numpy(), tests=tests.to_numpy())
    daily.to_csv(OUT / "daily.csv", index=False)
    tests.to_csv(OUT / "stability.csv", index=False)
    print(daily.mean(), tests)


if __name__ == "__main__":
    main()
