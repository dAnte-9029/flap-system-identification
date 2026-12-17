"""Unbatched physical inference, including both networks for fixed mixtures."""
from types import SimpleNamespace
from network import *
from ridge import features
import time


def timing(fn):
    times = []
    for i in range(110):
        start = time.perf_counter_ns()
        fn()
        if i >= 10:
            times.append((time.perf_counter_ns() - start) / 1e6)
    return np.percentile(times, [50, 95])


@torch.inference_mode()
def main():
    d = Data("dev")
    x = raw(d, slice(1), "cpu")
    r = SimpleNamespace(y=d.y[:1, :26], phase=d.phase[:1], u=d.u[:1, :27])
    rows = []
    for s in SEEDS:
        models = [restore(n, s) for n in ["B0", "B1"]]
        costs = [sum(t.numel() for t in m.net.parameters()) for m in models]
        for j in range(2, 5):

            def mixture():
                a, b = [physical(m, x) for m in models]
                if j == 2:
                    return torch.cat([a[:, :10], b[:, 10:]], 1)
                if j == 4:
                    return (a + b) / 2
                return torch.lerp(a, b, torch.from_numpy(w)[None, :, None])

            rows.append([f"B{j}", s, sum(costs), 0, 16000, *timing(mixture)])
        for idx, m in enumerate(models):
            for mode in range(7):
                weights = []
                for k in range(10):
                    if mode == 0:
                        break
                    with np.load(L / f"R{mode}_{k}.npz") as f:
                        weights.append(dict(f))
                extra = 20 * (1 + len(weights[0]["mu"])) if weights else 0

                def corrected():
                    p = physical(m, x).numpy()
                    col = idx * 3 + SEEDS.index(s)
                    for k, u in enumerate(weights):
                        f = features(r, mode, k + 1, u["f0"])
                        c = ((f - u["mu"]) / u["sd"] @ u["coef"] + u["off"]).reshape(6, 2)[col]
                        p[0, k, 5:7] += c
                    if weights:
                        p[0, 10:14, 5:7] += np.array([0.896, 0.648, 0.352, 0.104])[:, None] * c
                    return p

                rows.append(
                    [f"B{idx}R{mode}", s, costs[idx], extra, 32000 if mode else 8000, *timing(corrected)]
                )
    pd.DataFrame(
        rows,
        columns="model seed base_parameters additional_coefficients base_updates_including_folds median_ms p95_ms".split(),
    ).to_csv("frozen_cost.csv", index=False)
    df = pd.read_csv("ridge_flights.csv.gz")
    for key, tab in zip(["dates", "seeds", "summary"], reduce(df)):
        tab.to_csv("ridge_" + key + ".csv")


if __name__ == "__main__":
    main()
