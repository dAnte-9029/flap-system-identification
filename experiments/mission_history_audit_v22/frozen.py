from audit22 import *
import time


def macro(d, x):
    days = {}
    for (day, flight), idx in d.groups.items():
        days.setdefault(day, []).append(x[idx].mean(0))
    return np.mean([np.mean(g, 0) for g in days.values()], 0)


@torch.inference_mode()
def replay(d, s, n):
    r = restore(n, s)
    model = r.net
    x = raw(d, slice(None), "cpu")
    h, t, o = encode(r, x)
    first = r.delay + 2
    assert first == 7
    if n == "F":
        theta = r.angles(x[2], o)
        alt = x[2].clone()
        alt[:, 27:, 2] = x[2][:, 26:27, 2]
        theta2 = r.angles(alt, o)
        delta = theta2 - theta
        assert delta[:, : first - 1].abs().max() == 0 and delta[:, first - 1].abs().max() > 0
        ta = t.clone()
        ta[:, :, 3:] = r.features(theta2)
        assert (torch.diff(theta) > 0).all()
        if s == 17:
            np.save(L22 / "cycles.npy", ((theta - o[:, :1]) / (2 * np.pi)).numpy())
    results = []
    for sl in np.array_split(np.arange(len(h)), 64):
        args = h[sl], t[sl], o[sl]
        if n == "W":
            results.append((model(*args[:2]) * r.ys + r.ym,))
            continue
        if n == "F":
            # Capture exact local condition, remove only H to obtain D directly.
            inputs = []

            def zero(module, args, out):
                inputs.append(args[0])
                return torch.zeros_like(out)

            handle = model.read.register_forward_hook(zero)
            b, dc = model.parts(*args)
            handle.remove()
            hc = nn.functional.pad(model.read(inputs[0]), (5, 1))
            ca = dc + nn.functional.pad(
                model.read(
                    torch.cat([model.periodic(h[sl], ta[sl], o[sl]), inputs[0][:, :, 48:]], 2)
                ),
                (5, 1),
            )
            c = dc + hc
            assert torch.equal(ca[:, : first - 1], c[:, : first - 1])
        else:
            b, c = model.parts(*args)
            dc = c if n == "WD" else torch.zeros_like(c)
            hc = c - dc
            ca = c

        def apply(corr):
            return torch.cat([b[:, :24] + model.gate * corr, b[:, 24:]], 1) * r.ys + r.ym

        base = b * r.ys + r.ym
        y = apply(c)
        if n == "WH":
            cols = [0, 1, 2, 3, 4, 7]
            assert torch.equal(base[:, :, cols], y[:, :, cols]) and torch.equal(
                base[:, 24:], y[:, 24:]
            )
        results.append((base, y, dc * r.ys, hc * r.ys, apply(dc), apply(ca)))
    vals = [torch.cat(v).numpy() for v in zip(*results)]
    diff = abs(vals[int(n != "W")] - np.load(pred(n, s))).max()
    assert diff < 6e-5
    checks.append([s, n, diff, prefix(r, x)])
    if n == "W":
        return vals[0]
    base, y, dc, hc, noH, hold = vals
    g = model.gate.numpy().astype(float)
    if n == "F":
        phase = delta.numpy()
        assert np.array_equal(y[:, :6], hold[:, :6]) and np.array_equal(y[:, 24:], hold[:, 24:])
        for key, (a, b) in {**m.bands, **m.leads}.items():
            z = phase[:, a:b]
            for j in [5, 6]:
                orig = y[:, a:b, j].astype(float)
                truth = d.y[:, 26 + a : 26 + b, j]

                def rms(v):
                    return np.mean(
                        [
                            np.mean(
                                [
                                    np.sqrt((v[idx] ** 2).mean())
                                    for (dt, _), idx in d.groups.items()
                                    if dt == date
                                ]
                            )
                            for date in d.r.date.unique()
                        ]
                    )

                alt = hold[:, a:b, j].astype(float)
                deleted = noH[:, a:b, j].astype(float)
                clock.append(
                    [
                        s,
                        key,
                        m.AXES[j],
                        rms(z),
                        abs(z).max(),
                        rms(alt - orig),
                        abs(alt - orig).max(),
                        rms(orig - truth),
                        rms(alt - truth) - rms(orig - truth),
                        rms(deleted - truth) - rms(orig - truth),
                    ]
                )
    if n in ("WD", "F", "WH", "S", "C"):
        resid = d.y[:, 26:50, 5:7].astype(float) - base[:, :24, 5:7]
        D, H = [v[:, :, 5:7].astype(float) for v in (dc, hc)]
        c = D + H
        gain = 2 * g * resid * c - g * g * c * c
        assert abs(gain - (resid**2 - (resid - g * c) ** 2)).max() < 1e-12
        parts = macro(
            d,
            np.stack(
                [
                    2 * resid * c,
                    c * c,
                    gain,
                    2 * resid * D,
                    D * D,
                    2 * resid * H,
                    H * H,
                    2 * D * H,
                    2 * g * (resid - g * D) * H - g * g * H * H,
                ],
                -1,
            ),
        )
        if n in ("S", "C"):
            parts[:, :, 3:] = np.nan  # combined totals only
        for k, v in enumerate(parts):
            for j, axis in enumerate("pq"):
                terms.append([n, s, (k + 1) * 20, axis, g[0, k, 0], *v[j]])
    return base


@torch.inference_mode()
def cost(s, d):
    ck = checkpoint(path("WH", s))
    r = restore("WH", s)
    x = raw(d, slice(1), "cpu")
    times = []
    for i in range(110):
        start = time.perf_counter_ns()
        physical(r, x)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return [
        s,
        sum(p.numel() for p in r.net.parameters()),
        pd.read_csv(L22 / f"WH_{s}.csv").seconds.iloc[-1],
        *ck["clips"][:, 1].tolist(),
        *np.percentile(times[10:], [50, 95]),
        digest(path("WH", s)),
        digest(pred("WH", s)),
    ]


if __name__ == "__main__":
    d = Data("dev")
    checks = []
    clock = []
    terms = []
    diffs = []
    for s in SEEDS:
        w = replay(d, s, "W")
        for n in ["WD", "WH", "F", "S", "C"]:
            b = replay(d, s, n)
            diff = b - w
            diffs.append(
                [
                    s,
                    n,
                    abs(diff).max(),
                    np.sqrt((diff**2).mean()),
                    *abs(diff[:, 5:10, 5:7]).max((0, 1)),
                ]
            )
            print(diffs[-1], flush=True)
    for name, rows, cols in [
        (
            "cost",
            [cost(s, d) for s in SEEDS],
            "seed parameters seconds W_clips H_clips median_ms p95_ms weight prediction",
        ),
        ("base", diffs, "seed model max rms p_main_max q_main_max"),
        ("replay", checks, "seed model replay_max prefix_max"),
        (
            "clock",
            clock,
            "seed band axis phase_rms phase_max output_rms output_max original hold_minus_original noH_minus_original",
        ),
        (
            "terms",
            terms,
            "model seed ms axis gate align energy gain D_align D2 H_align H2 twice_DH H_net",
        ),
    ]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(
            name + ".csv", index=False, float_format="%.10g"
        )
