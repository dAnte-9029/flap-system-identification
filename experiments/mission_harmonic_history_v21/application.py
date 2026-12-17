"""Resets operate in original-window coordinates until conversion at each origin."""
from network import *
from support import rotate, angles


def metadata(d):
    yaw = np.empty((len(d.r), 76))
    phase = np.empty((*yaw.shape, 2), "f4")
    for key, ii in d.r.groupby("key").indices.items():
        r = d.r.iloc[ii]
        ix = r.idx.to_numpy()[:, None] + np.arange(-25, 51)
        with np.load(v16.GRID_CACHE / (key + ".npz")) as g:
            np.testing.assert_array_equal(
                g["time"][ix], r.t_us.to_numpy()[:, None] + 20000 * np.arange(-25, 51)
            )
            np.testing.assert_allclose(g["ref"][ix - 1], d.u[ii], atol=1e-6)
            psi = angles(g["q"][ix])[2]
            yaw[ii] = psi - psi[:, 25:26]
            phase[ii] = g["phase"][ix]
    np.testing.assert_allclose(phase[:, 25], d.phase, atol=1e-6)
    np.testing.assert_allclose(np.sin(yaw[:, :26]), d.head[:, :, 0], atol=2e-6)
    return yaw, phase


def rate(y):
    phi, theta = y[..., 0], y[..., 1]
    assert np.min(np.abs(np.cos(theta))) > 0.1
    return (np.sin(phi) * y[..., 6] + np.cos(phi) * y[..., 7]) / np.cos(theta)


def restart(m, d, yaw, phase, ids, n, measured):
    y = d.y[ids, :26].copy()
    psi = yaw[ids, :26].copy()
    o = d.phase[ids]
    for k in range(0, 50, n):
        if measured:
            h = d.y[ids, k : k + 26].copy()
            a = yaw[ids, k : k + 26]
            o = phase[ids, k + 25]
        else:
            h = y[:, -26:].copy()
            a = psi[:, -26:]
        rot = a[:, -1:]
        h[:, :, 2:5] = rotate(h[:, :, 2:5], rot)
        head = np.stack([np.sin(a - rot), np.cos(a - rot)], 2).astype("f4")
        u = np.pad(d.u[ids, k : k + 26 + n], ((0, 0), (0, 50 - n), (0, 0)), mode="edge")
        x = list(map(torch.from_numpy, [h, head, u, o]))
        p = physical(m, x)[:, :n].numpy()
        p[:, :, 2:5] = rotate(p[:, :, 2:5], -rot)
        if not measured:
            z = rate(np.concatenate([y[:, -1:], p], 1))
            psi = np.column_stack([psi, psi[:, -1:] + 0.01 * np.cumsum(z[:, 1:] + z[:, :-1], 1)])
            demand = x[2][:, 26 - m.delay : 76 - m.delay, 2].double()
            freq = x[3][:, 1:2].double() * m.free + (m.bias + m.gain * demand) @ m.kernel.T
            o = torch.stack([m.angles(x[2], x[3])[:, n - 1], freq[:, n - 1]], 1).float().numpy()
        y = np.concatenate([y, p], 1)
    return y[:, 26:]


@torch.inference_mode()
def main(names):
    d = Data("dev")
    yaw, phase = metadata(d)
    for name in names:
        for s in SEEDS:
            path = L / f"app_{name}_{s}.parquet"
            if path.exists():
                continue
            m = restore(name, s)
            base = d.pred(name, s)
            rows = [d.score(base, name, s, bands).assign(mode="recorded")]
            for n in (10, 25):
                for obs in (True, False):
                    p = np.concatenate(
                        [
                            restart(m, d, yaw, phase, ix, n, obs)
                            for ix in np.array_split(np.arange(len(base)), 62)
                        ]
                    )
                    np.testing.assert_allclose(p[:, :n], base[:, :n], atol=6e-5, rtol=1e-5)
                    rows.append(
                        d.score(p, name, s, bands).assign(
                            mode=("measured" if obs else "self") + str(n * 20)
                        )
                    )

            def held(ix):
                x = raw(d, ix, "cpu")
                x[2][:, 26:] = x[2][:, 26:27].clone()
                return physical(m, x).numpy()

            p = np.concatenate([held(ix) for ix in np.array_split(np.arange(len(base)), 62)])
            rows.append(d.score(p, name, s, bands).assign(mode="held_mismatch"))
            responses = []
            for (date, flight), ii in d.groups.items():
                ids = ii[np.linspace(0, len(ii) - 1, min(16, len(ii)), dtype=int)]
                x = raw(d, ids, "cpu")
                ref = physical(m, x)
                for c in range(3):
                    for amp in (0.05, 0.1):
                        z = x[2].clone()
                        z[:, 36:, c] += amp * m.us[c]
                        delta = (physical(m, [*x[:2], z, x[-1]]) - ref).numpy()
                        assert abs(delta[:, :10]).max() < 1e-6
                        for j in range(10, 50):
                            responses.append(
                                [
                                    name,
                                    s,
                                    date,
                                    flight,
                                    c,
                                    amp,
                                    (j + 1) * 20,
                                    *delta[:, j].mean(0),
                                    *np.sqrt((delta[:, j] ** 2).mean(0)),
                                    *np.sqrt(((delta[:, j] - delta[:, j - 1]) ** 2).mean(0)),
                                ]
                            )
            pd.DataFrame(
                responses,
                columns=[
                    "model",
                    "seed",
                    "date",
                    "flight",
                    "control",
                    "sd",
                    "ms",
                    *AXES,
                    *["rms_" + a for a in AXES],
                    *["jump_" + a for a in AXES],
                ],
            ).to_parquet(L / f"resp_{name}_{s}.parquet")
            pd.concat(rows).to_parquet(path)
            print(path, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
