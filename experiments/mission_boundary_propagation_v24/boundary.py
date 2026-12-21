from core24 import *
from data import fit_stats
from run import kinematics

F = nn.functional
prefixes = ["W", "copy1", "copy2", "zero1", "zero2"]
pads = ["d1", "d2", "d4", "d8", "d16", "allpad"]


def forward(net, h, t, mode, record=False):
    core = net.base
    origin = h[:, -1, :8]
    ctx = torch.cat([origin, core.enc(h)[1][0]], 1)
    x = (
        core.project(torch.cat([ctx[:, None].expand(-1, 50, -1), t[:, :, :3]], 2))
        + core.phase(t[:, :, 3:])
    ).transpose(1, 2)
    count = int(mode[-1]) if mode.startswith(("copy", "zero")) else 0
    if count:
        pre = x[:, :, :1].expand(-1, -1, count)
        x = torch.cat([pre if mode.startswith("copy") else torch.zeros_like(pre), x], 2)
    features = []
    for block in core.layers:
        rep = mode in ("allpad", f"d{block.pad//2}")
        conv = block.conv(F.pad(x, (block.pad, 0), mode="replicate" if rep else "constant"))
        mix = x + block.mix(F.gelu(conv))
        y = block.norm(mix.transpose(1, 2)).transpose(1, 2)
        if record:
            features.extend([a.diff(dim=2).square().mean(1) for a in (x, conv, mix, y)])
        x = y
    z = origin[:, None] + core.output(x[:, :, count:].transpose(1, 2))
    taps = (
        (h.index_select(1, net.history_indices) * net.mask).flatten(1)[:, None].expand(-1, 50, -1)
    )
    z[:, :, 2:5] += net.readout(torch.cat([taps, taps * net.lead], 2))
    return z, torch.stack(features, -1) if record else None


def check_fold(d, f, s):
    ix = np.flatnonzero(d.r.fold != f)
    r = d.r.iloc[ix]
    assert not set(r.date) & set(d.r.date[d.r.fold == f])
    file = net.weight("B1", s, f)
    ck = checkpoint(file)
    b = dict(
        y=d.y[ix],
        u=d.u[ix],
        phase=v16.grid_phase(r.reset_index(drop=True)),
        extra=np.zeros((len(r), 76, 2), "f4"),
    )
    stats = fit_stats(b)
    clock, _ = v16.fit_clock(b, r.reset_index(drop=True))
    a = max(np.max(abs(np.array(stats[k]) - ck["stats"][k])) for k in stats)
    c = max(abs(clock[k] - ck["clock"][k]) for k in clock)
    rng = torch.Generator().manual_seed(s)
    sha = old.hashlib.sha256()
    for k in range(8000):
        size = (32 if k < 3200 else 128,)
        sha.update(torch.randint(len(ix), size, generator=rng).numpy().astype("<i8").tobytes())
        torch.randint(1, 51, size, generator=rng)
    print(f, a, c, sha.hexdigest() == ck["sample_sha"])
    assert a < 1e-7 and c < 1e-5 and sha.hexdigest() == ck["sample_sha"]
    return [
        digest(file),
        digest(file.parents[1] / "predictions" / file.with_suffix(".npy").name),
        sha.hexdigest(),
        a,
        c,
    ]


@torch.inference_mode()
def run(split, s):
    d = Data(split)
    modes = prefixes + (pads if split == "dev" else [])
    archive = d.pred("B1", s)
    out = {n: np.empty_like(archive) for n in modes}
    layers = []
    checks = []
    for f, ix in (
        [(None, np.arange(len(d.r)))] if split == "dev" else d.r.groupby("fold").indices.items()
    ):
        audit = check_fold(d, f, s) if f is not None else [""] * 5
        ref = net.restore("B1", s, f)
        for mode in modes:
            err = 0
            features = []
            for ids in np.array_split(ix, int(np.ceil(len(ix) / 256))):
                h, t, _ = encode(ref, raw(d, ids, "cpu"))
                y, z = forward(ref.net, h, t, mode, mode == "W" and f is None)
                if mode == "W":
                    err = max(err, float((y - ref.net(h, t)).abs().max()))
                out[mode][ids] = (y * ref.ys + ref.ym).numpy()
                if z is not None:
                    features.append(z.numpy())
            if features:
                values = np.concatenate(features)
                for (day, flight), j in d.groups.items():
                    for k, row in enumerate(np.sqrt(values[j].mean(0, dtype=float))):
                        for i, v in enumerate(row.reshape(5, 4)):
                            layers.append([day, flight, s, 20 * (k + 2), 2**i, *v])
            if mode == "W":
                delta = abs(out[mode][ix] - archive[ix]).max()
                print(split, s, f, err, delta, flush=True)
                assert err < 1e-6 and delta < 6e-5
                checks.append([split, s, f, len(ix), err, delta, *audit])
    if layers:
        pd.DataFrame(
            layers, columns="date flight seed ms dilation input conv mix norm".split()
        ).to_parquet(L / f"layers{s}.parquet")
    pd.DataFrame(
        checks,
        columns="split seed fold n original replay weight prediction sampler stats clock".split(),
    ).to_csv(L / f"{split}{s}.csv", index=False)
    if split == "dev":
        for n in ["F", "F4"]:
            out[n] = np.load(pred(n, s))
    rows = []
    for n, y in out.items():
        base = np.load(L / f"{n}_{s}_base.npy") if n in ("F", "F4") else None
        for (day, flight), ix in d.groups.items():
            true = d.y[ix, 25:].astype(float)
            whole = np.concatenate([true[:, :1], y[ix]], 1).astype(float)
            step = np.diff(whole, axis=1)
            kin = kinematics(whole)
            integral = 0.01 * (kin[:, 1:] + kin[:, :-1])
            residual = step[:, :, :2] - integral
            e = whole[:, 1:] - true[:, 1:]

            def rms(z):
                return np.sqrt((z * z).mean(0))

            vals = dict(
                speed=np.sqrt((e[:, :, 2:5] ** 2).sum(2).mean(0)),
                rate=np.sqrt((e[:, :, 5:] ** 2).sum(2).mean(0)),
                p=rms(e[:, :, 5]),
                q=rms(e[:, :, 6]),
            )
            for a, axis in enumerate(["R", "T"]):
                for key, z in zip(
                    ["step", "int", "C", "att", "inc"],
                    [step, integral, residual, e, step - np.diff(true, axis=1)],
                ):
                    vals[axis + key] = rms(z[:, :, a]) * 1000
                    if key in ("step", "int", "C"):
                        vals[axis + key + "mean"] = z[:, :, a].mean(0) * 1000
                if base is not None:
                    b = np.diff(np.concatenate([true[:, :1, a], base[ix, :, a]], 1), axis=1) * 1000
                    corr = step[:, :, a] * 1000 - b
                    vals[axis + "D"] = rms(corr)
                    vals[axis + "cross"] = 2 * (corr * b).mean(0)
                    vals[axis + "base"] = rms(b)
            if n == "W":
                om = kinematics(true)
                actual = np.diff(true, axis=1)[:, :, :2] - 0.01 * (om[:, 1:] + om[:, :-1])
                for j, axis in enumerate(["R", "T"]):
                    vals["true" + axis] = rms(actual[:, :, j]) * 1000
                for j in range(3):
                    vals[f"ref{j}"] = rms(np.diff(d.u[ix, 25:, j].astype(float), axis=1))
            rows.append(
                pd.DataFrame(
                    dict(
                        date=day, flight=flight, seed=s, model=n, ms=np.arange(20, 1001, 20), **vals
                    )
                )
            )
    pd.concat(rows).to_parquet(L / f"{split}{s}.parquet")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
