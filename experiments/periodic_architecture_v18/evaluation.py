from stats import *
from analysis13 import full
from evaluate12 import validate


def truth(arr):
    # Interpolate labels only between native observations inside the horizon.
    out = []
    for i in [3, 6]:
        t, mask, y = arr[i : i + 3]
        out.append(
            np.stack(
                [
                    np.stack(
                        [
                            np.interp(
                                np.arange(1, 101) * 0.02,
                                a[b],
                                col[b],
                                left=np.nan,
                                right=np.nan,
                            )
                            for col in c.T
                        ],
                        1,
                    )
                    for a, b, c in zip(t, mask, y)
                ]
            )
        )
    grid = np.concatenate([arr[1][:, None], np.concatenate(out, 2)], 1)
    return np.diff(grid, axis=1)


@torch.no_grad()
def replay(m, s, data, flights, dy):
    base = original(m, s).cuda()
    nets = {"Frozen": base}
    for v in MODES:
        snap = torch.load(
            WORK / f"{m}_{v}_{s}.pt", weights_only=True, map_location="cpu"
        )
        assert len(snap["rows"]) == 80
        net = build(original(m, s), v, s)
        net.load_state_dict(snap["best"]["state"])
        net.cuda().eval()
        for key, t in base.state_dict().items():
            if not key.startswith("increment."):
                assert torch.equal(t, net.state_dict()[key])
        torch.set_float32_matmul_precision("high")
        assert abs(validate(net, data, flights) - snap["best"]["score"]) < 1e-5
        torch.set_float32_matmul_precision("highest")
        nets[v] = net
    for v in ["Current", "Separate"]:
        net = build(original(m, s), v, s)
        net.encoder.requires_grad_(False)
        net.load_state_dict(
            torch.load(
                V13 / f"cache/{m}_{v}_{s}/best.pt",
                weights_only=True,
                map_location="cpu",
            )["state"]
        )
        nets["Joint" + v] = net.cuda().eval()
    paths = defaultdict(list)
    diag = defaultdict(list)
    for i in range(0, len(flights), 256):
        h, y, u = [t[i : i + 256] for t in data[:3]]
        for v, net in nets.items():
            paths[v].append(net(h, u, y).cpu().numpy())
        mem = base.encoder.initialize((h - base.mean) / base.scale, 100)
        state = (y - base.mean[:6]) / base.scale[:6]
        pred = defaultdict(list)
        past = []
        for cmd in ((u - base.mean[6:10]) / base.scale[6:10]).unbind(1):
            x = torch.cat([state, cmd], 1)
            z, mem = base.encoder.step(x, mem)
            for v in ["Frozen", *MODES]:
                net = nets[v]
                a = (
                    z
                    if not hasattr(net, "branch")
                    else net.branch(z, x, past, net.mode)
                )
                pred[v].append(0.1 * net.increment(a))
            past.append(x)
            state = state + pred["Frozen"][-1]
        for v, seq in pred.items():
            delta = (torch.stack(seq, 1) * base.scale[:6]).cpu().numpy()
            if v == "Frozen":
                np.testing.assert_allclose(
                    delta, np.diff(paths[v][-1], axis=1), atol=5e-6
                )
            diag[v].append(np.nanmean((delta - dy[i : i + 256]) ** 2, 1))
    rows = []
    for v, b in diag.items():
        a = pd.DataFrame(np.concatenate(b), columns=AXES).groupby(flights).mean()
        rows.append(
            a.rename_axis("flight")
            .reset_index()
            .melt("flight", var_name="axis", value_name="inc")
            .assign(network=m, variant=v, seed=s)
        )
    return {(m, v, s): np.concatenate(b) for v, b in paths.items()}, pd.concat(rows)


def evaluate():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    native = inputs.archives.population(DEV)[0]
    ids = pd.read_parquet(native / "windows.parquet")
    pd.testing.assert_frame_equal(ids, windows("validation"))
    arr = arrays("validation")
    dy = truth(arr)
    print("increment coverage", np.isfinite(dy).sum((0, 1)))
    data = [torch.tensor(t, device="cuda") for t in arr]
    paths = {}
    diag = []
    for m, s in itertools.product(["gru", "lstm"], SEEDS):
        p, d = replay(m, s, data, ids.flight.to_numpy(), dy)
        paths.update(p)
        diag.append(d)
        print(m, s, flush=True)
    projection.LOCAL = WORK
    _, x, info = projection.score(
        DEV, native, ids, np.stack(list(paths.values()), 2), "v18"
    )
    print(info)
    rows = []
    for i, (m, v, s) in enumerate(paths):
        for j, a in enumerate(AXES):
            df = (
                pd.DataFrame(x[:, j, i, :4], columns=["full", "total", "slow", "fixed"])
                .groupby(ids.flight)
                .mean()
                .reset_index()
            )
            rows.append(df.assign(network=m, variant=v, seed=s, axis=a))
    keys = ["flight", "network", "variant", "seed", "axis"]
    df = pd.concat(rows).merge(
        pd.concat(diag), how="left", on=keys, validate="one_to_one"
    )
    ref = (
        pd.read_parquet(V13 / "results/flight_seed.parquet")
        .query("network in ['gru','lstm'] and variant in ['RU','Current','Separate']")
        .copy()
    )
    ref.variant = ref.variant.replace(
        {"RU": "Frozen", "Current": "JointCurrent", "Separate": "JointSeparate"}
    )
    for c in ["full", "slow", "fixed"]:
        r = ref.set_index(keys)[c]
        d = df.set_index(keys).loc[r.index, c]
        print(c, (d - r).abs().max())
        np.testing.assert_allclose(d, r, rtol=0, atol=1e-10)
    df.to_parquet(OUT / "flight_seed.parquet", index=False)


def analyze():
    df = pd.read_parquet(OUT / "flight_seed.parquet")
    aux = full(df).reset_index()
    aux.to_csv(OUT / "aux.csv", index=False)
    vals = {}
    rows = []
    comparisons = [
        ("Original", "Frozen"),
        ("Wide", "Original"),
        ("Current", "Wide"),
        ("Separate", "Current"),
        ("Current", "JointCurrent"),
        ("Separate", "JointSeparate"),
    ]
    groups = defaultdict(list)
    for (m, v, a), g in df.groupby(["network", "variant", "axis"]):
        if a not in COMP:
            continue
        for met in ["main", "inc"] if g.inc.notna().all() else ["main"]:
            col = ("slow" if a in COMP[:2] else "fixed") if met == "main" else "inc"
            rmse = np.sqrt(
                W
                @ g.pivot(index="flight", columns="seed", values=col)
                .loc[FL, SEEDS]
                .values
            )
            vals[m, v, a, met] = rmse
            rows.append(
                dict(
                    network=m,
                    variant=v,
                    axis=a,
                    metric=met,
                    rmse=rmse[0].mean(),
                    **dict(zip(["seed17", "seed29", "seed43"], rmse[0])),
                )
            )
    for (m, v, a, met), r in vals.items():
        for lhs, rhs in comparisons:
            if lhs == v and (m, rhs, a, met) in vals:
                b = vals[m, rhs, a, met]
                groups[met].append(
                    (
                        dict(
                            network=m,
                            axis=a,
                            lhs=v,
                            rhs=rhs,
                            pct=100 * (r[0].mean() / b[0].mean() - 1),
                        ),
                        r - b,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "rmse.csv", index=False)
    inference(groups).to_csv(OUT / "readout_tests.csv", index=False)


if __name__ == "__main__":
    if "analyze" not in sys.argv:
        evaluate()
    analyze()
