from core24 import *

sys.path.insert(0, str(V22))
from frozen import macro
import time


@torch.inference_mode()
def evaluate(n, s):
    r = restore(n, s)
    ck = checkpoint(path(n, s))
    assert (ck["step"], ck["seed"], ck["fold"]) == (8000, s, None)
    assert ck["sample_sha"] == checkpoint(path("W", s))["sample_sha"]
    x = raw(d, slice(None), "cpu")
    count = sum(p.numel() for p in r.net.parameters() if p.requires_grad)
    single = [a[:1] for a in x]
    delays = []
    for i in range(110):
        start = time.perf_counter_ns()
        physical(r, single)
        delays.append((time.perf_counter_ns() - start) / 1e6)
    costs.append([n, s, count, *np.percentile(delays[10:], [50, 95])])
    h, t, o = encode(r, x)
    parts = []
    maxerr = 0.0
    tail = 0.0
    archive = np.load(pred(n, s))
    for ids in np.array_split(np.arange(len(h)), 64):
        args = h[ids], t[ids], o[ids]
        net = r.net
        if n == "W":
            b = net(*args[:2])
        else:
            if n in ("F", "F4", "S4", "S24"):
                captured = []

                def capture(mod, inp, out):
                    captured.append(out)
                    return torch.zeros_like(out)

                hook = net.read.register_forward_hook(capture)
                b, D = net.parts(*args)
                hook.remove()
                H = nn.functional.pad(captured[0], (5, 1))
                c = D + H
            else:
                b, c = net.parts(*args)
            if n in templates:
                torch.testing.assert_close(b, net.base(*args[:2]), atol=2e-6, rtol=1e-5)
        y = net(*args) if n != "W" else b
        if n != "W":
            assert torch.equal(y[:, :24], b[:, :24] + c * net.gate)
            tail = max(tail, (y[:, 24:] - b[:, 24:]).abs().max().item())
        vals = y.numpy().astype(float) * np.array(ck["stats"]["ys"]) + np.array(ck["stats"]["ym"])
        maxerr = max(maxerr, abs(vals - archive[ids]).max())
        base = b * r.ys + r.ym
        parts.append(
            [base.numpy()]
            + ([(D * r.ys).numpy(), (H * r.ys).numpy()] if n in ("F", "F4", "S4", "S24") else [])
        )
    assert maxerr < 6e-5 and tail == 0
    base, *corr = [np.concatenate(a) for a in zip(*parts)]
    if corr:
        D, H = [a[:, :, 5:7].astype(float) for a in corr]
        R = d.y[:, 26:50, 5:7].astype(float) - base[:, :24, 5:7]
        g = net.gate.numpy().astype(float)
        gain = 2 * g * R * (D + H) - g * g * (D**2 + H**2 + 2 * D * H)
        assert abs(gain - (R**2 - (R - g * (D + H)) ** 2)).max() < 1e-12
        a = macro(
            d, np.stack([D**2, H**2, 2 * D * H, (D + H) ** 2, 2 * R * D, 2 * R * H, gain], -1)
        )
        for k, row in enumerate(a):
            for j, axis in enumerate("pq"):
                terms.append([n, s, 20 * (k + 1), axis, g[0, k, 0], *row[j]])
    if n in ("F", "F4"):
        np.save(L / f"{n}_{s}_base.npy", base)
    diff = base - W if n != "W" else np.zeros_like(base)
    checks.append(
        [n, s, maxerr, prefix(r, x), tail, abs(diff).max(), *abs(diff[:, 5:10, 5:7]).max((0, 1))]
    )
    print(checks[-1], flush=True)
    return base


d = Data("dev")
terms = []
checks = []
costs = []
learning = []
files = []
for s in SEEDS:
    W = evaluate("W", s)
    for n in models:
        evaluate(n, s)
        if n in templates:
            ck = checkpoint(path(n, s))
            tab = pd.read_csv(L / f"{n}_{s}.csv")[["step", "l2", "seconds", "lr"]].copy()
            tab["model"] = n
            tab["seed"] = s
            for group, g in zip(["W", "local"], ck["norms"].numpy().reshape(2, 10, 800)):
                tab[group + "_norm"] = g.mean(1)
                tab[group + "_max"] = g.max(1)
                tab[group + "_clips"] = (g > 1).sum(1)
            learning.append(tab)
            files.append([n, s, digest(path(n, s)), digest(pred(n, s))])
pd.concat(learning).to_csv("learning.csv", index=False)
for file, rows, keys in [
    ("replay", checks, "model seed physical prefix tail Wmax p_main q_main"),
    ("terms", terms, "model seed ms axis gate D2 H2 twice_DH combined align_D align_H gain"),
    ("cost", costs, "model seed parameters median_ms p95_ms"),
    ("artifacts", files, "model seed weight prediction"),
]:
    pd.DataFrame(rows, columns=keys.split()).to_csv(
        file + ".csv", index=False, float_format="%.10g"
    )
