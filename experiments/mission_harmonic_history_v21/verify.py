"""Independent CPU checkpoint, full control-prefix and physical score checks."""
import time, hashlib
from network import *


@torch.no_grad()
def check(names):
    d = Data("dev")
    t = Data("train")
    rows = []
    corr = []
    output = os.environ.get("VERIFY_PART", "")
    suffix = "_" + output if output else ""
    dest = L if output else ROOT
    for name in names:
        for f in [None, 0, 1, 2]:
            if not weight(name, 17, f).exists():
                continue
            if os.environ.get("EVAL_ONLY") == "dev" and f is not None:
                continue
            if os.environ.get("EVAL_ONLY") == "fold" and f is None:
                continue
            data = d if f is None else t
            ids = np.arange(len(d.r)) if f is None else np.flatnonzero(t.r.fold == f)
            ix = np.linspace(0, len(ids) - 1, 36, dtype=int)
            for s in SEEDS:
                m = restore(name, s, f)
                x = raw(data, ids[ix], "cpu")
                y = physical(m, x)
                file = (
                    (V20 / "predictions" if name in ("B0", "B1") else L)
                    / f'{dict(B0="Full",B1="wide").get(name,name)}_{s}{"" if f is None else "_fold"+str(f)}.npy'
                )
                p = np.load(file, mmap_mode="r")[ix]
                np.testing.assert_allclose(y, p, rtol=1e-5, atol=6e-5)
                ref = checkpoint(weight("B1", s, f))
                ck = checkpoint(weight(name, s, f))
                for key in ("stats", "clock", "sample_sha"):
                    assert ck[key] == ref[key], key
                cut = torch.arange(50)
                z = [a[:1].expand(50, *a.shape[1:]).contiguous() for a in x]
                base = physical(m, z)
                z[2][:, 26:] += ((cut[:, None] < cut)[..., None]) * 0.2
                delta = (base - physical(m, z)).abs()
                err = delta[cut[:, None] >= cut].max().item()
                assert err < 1e-6
                tail = np.nan
                if isinstance(m.net, Forecast):
                    b, c = m.net.parts(*encode(m, x))
                    torch.testing.assert_close(b, m.net.base(*encode(m, x)[:2]))
                    if name.endswith("T1"):
                        for k, v in m.net.base.state_dict().items():
                            torch.testing.assert_close(v, ref["network"][k], rtol=0, atol=0)
                        full = data.pred(name, s)[ids, m.net.steps :]
                        tail = np.abs(full - data.pred("B1", s)[ids, m.net.steps :]).max()
                        assert tail < 6e-5
                    if f is None:
                        sums = np.zeros((m.net.steps, 8))
                        for ii in np.array_split(ids, 64):
                            _, c = m.net.parts(*encode(m, raw(d, ii, "cpu")))
                            sums += ((c * m.ys) ** 2).sum(0).numpy()
                        for j, val in enumerate(np.sqrt(sums / len(ids))):
                            corr.append(
                                [
                                    name,
                                    s,
                                    20 * (j + 1),
                                    float(m.net.gate[0, j, 0]),
                                    *val,
                                    *(val * (float(m.net.gate[0, j, 0]))),
                                ]
                            )
                times = []
                if f is None:
                    single = [a[:1] for a in x]
                    for i in range(110):
                        start = time.perf_counter_ns()
                        physical(m, single)
                        if i >= 10:
                            times.append((time.perf_counter_ns() - start) / 1e6)
                log = weight(name, s, f)
                log = (
                    L / (log.stem + ".csv")
                    if log.parent == L
                    else log.parents[1] / "logs" / (log.stem + ".csv")
                )
                cost = pd.read_csv(log).iloc[-1].seconds
                pre = (
                    pd.read_csv(V20 / "logs" / (weight("B1", s, f).stem + ".csv")).iloc[-1].seconds
                    if name.endswith("T1")
                    else 0
                )
                rows.append(
                    [
                        name,
                        s,
                        f,
                        len(ids),
                        abs(y.numpy() - p).max(),
                        err,
                        tail,
                        sum(a.numel() for a in m.net.parameters()),
                        cost,
                        pre,
                        np.median(times) if times else None,
                        np.percentile(times, 95) if times else None,
                        float(getattr(m.net, "speed", np.nan)),
                    ]
                )
        print(name, flush=True)
    pd.DataFrame(
        rows,
        columns="model seed fold n replay_max prefix_max tail_max parameters training_s pretrain_s cpu_median_ms cpu_p95_ms learned_speed".split(),
    ).to_csv(dest / ("verification_cost" + suffix + ".csv"), index=False)
    pd.DataFrame(
        corr, columns=["model", "seed", "ms", "gate", *AXES, *["effective_" + a for a in AXES]]
    ).to_csv(dest / ("corrections" + suffix + ".csv"), index=False)


def rotation():
    t = Data("train")
    x = raw(t, slice(32), "cpu")
    initial = None
    for arm, c in [("M3", 0), ("M4", 0), ("M5", 1), ("M6", -1), ("M7", 0)]:
        m = Forecast(arm + "_T2", 17, t.phase[:, 1].mean())
        if initial is None:
            initial = m.state_dict()
        for k, v in initial.items():
            assert torch.equal(v, m.state_dict()[k])
        if arm == "M7":
            continue
        h = x[0]
        o = x[3]
        y = h[:, -16:, [0, 1, 4, 5, 6, 7]].numpy()[:, ::-1].astype(float)
        y -= y.mean(1, keepdims=True)
        f = o[:, 1].numpy().astype(float) if arm != "M3" else np.full(32, float(m.f0))
        a = 0.04j * np.pi * f[:, None, None] * np.arange(1, 5)[None, :, None]
        z = np.exp(a * np.arange(16)) @ y / 16
        z = z[:, None] * np.exp(c * a[:, None] * np.arange(1, 16)[None, :, None, None])
        np.testing.assert_allclose(
            m.periodic(h, None, o), np.concatenate([z.real, z.imag], 2).reshape(32, 15, 48), atol=3e-6
        )


if __name__ == "__main__":
    rotation()
    check(sys.argv[1:])
