"""Replay only after all final models have been sealed."""
from e24_train import (
    DAYS,
    SEEDS,
    ROOT,
    DEST,
    CONFIG,
    complete,
    folder,
    load,
    fold,
    Motion,
    Cell,
    Simulator,
)
import json
import numpy as np
import pandas as pd
import torch
from e21_support import Library, point, plans
from e21_models import valid
from e22_cross import inputs
from e23_paths import read
from study import RAD


def simulator(d, s, fit):
    weights = torch.load(folder(d, s) / "final.pt", weights_only=True)
    nets = {"M": Motion(), "P": Cell(), "D": Cell()}
    for k, n in nets.items():
        n.load_state_dict(weights[k])
        n.eval()
    return Simulator(fit, nets["M"], {k: nets[k] for k in "PD"})


def history(a, mode):
    prefix = torch.tensor(a[None, :6], dtype=torch.float32)
    prefix[:, 5, 5:] = torch.nan
    return prefix, torch.tensor([[float(mode == 15)]])


def command(a):
    return torch.tensor(a[None], dtype=torch.float32)


def factual(sim, h, m, u, diagnostic):
    state = sim.reset(h, m)
    paths = {"P": [], "D": []}
    if diagnostic:
        paths["X"] = []
    for j, cmd in enumerate(u.unbind(1)):
        before = state[0][1]
        state, out, ok = sim.step(state, cmd)
        if diagnostic:
            if j < 3:
                branch = state[1]["D"]
            else:
                held = cmd.clone()
                held[:, 0] = u[:, 0, 0]
                branch = sim.turn("D", branch, before, state[0][1], held, m)
            out["X"] = torch.cat([state[0][1], branch[2]], 1)
        for key, x in out.items():
            paths[key].append(x)
        if not all(v.all() for v in ok.values()):
            break
    return {k: torch.stack(v, 1) for k, v in paths.items()}


def support(lib, mode, h, p, u):
    states = np.vstack((h[4:6, :5], p))
    hits = [True]  # E23 verified all three starting prefixes on S
    for j in range(1, 10):
        if j + 1 >= len(states) or not valid(states[j + 1]):
            hits.append(False)
        else:
            q = point(states[j + 1], states[j - 1], u[j], u[j - 1])
            hits.append(len(lib.find(mode, False, q)) > 0)
    return np.array(hits)


@torch.inference_mode()
def replay():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs = [complete(d, s) for d in DAYS for s in SEEDS]
    assert all(jobs)
    DEST.mkdir(exist_ok=True)
    pd.DataFrame(jobs).to_csv(DEST / "jobs.csv", index=False)
    (DEST / "config.json").write_text(json.dumps(CONFIG, indent=2) + "\n")
    events, t = inputs()
    x = events[["day", "fid", "mode", "idx", "S", "sign"]].copy()
    b = t[x.idx, 5:15, 5]
    near = abs(b - b[:, :1]) <= 4 * RAD
    x["mid"] = True
    x["main"] = near[:, :3].all(1)
    x["hold"] = near.all(1)
    x["deviate"] = x.main & ~x.hold
    x.to_pickle(ROOT / "events.pkl")
    np.save(ROOT / "truth", t[x.idx, 6:, :5])
    for d in DAYS:
        tr, _, fit = fold(d)
        lib = Library(tr, t)
        nets = {s: simulator(d, s, fit) for s in SEEDS}
        old = read(d)
        facts = load(f"facts{d}")
        rows = []
        for row in x[x.day == d].itertuples():
            i = row.Index
            a = t[row.idx]
            h, m = history(a, row.mode)

            def record(key, seed, p, u=None):
                p = np.asarray(p, dtype=float)
                fail = len(p) != 10 or not all(map(valid, p))
                lo, hi = fit["bounds"]
                outside = ((p[:, :4] < lo) | (p[:, :4] > hi)).any()
                hits = None if u is None else support(lib, row.mode, a[:6], p, u)
                rows.append(
                    dict(
                        origin=i,
                        day=d,
                        seed=seed,
                        kind=key,
                        path=p,
                        fail=fail,
                        outside=outside,
                        hits=hits,
                    )
                )

            for key in ["GF", "NF", "GC", "NC", "O"]:
                record(key, 0, facts[i, key][0])
            u = a[5:15, 5:].copy()
            c = u.copy()
            c[:, 0] = u[0, 0]
            for s, net in nets.items():
                for key, p in factual(net, h, m, command(u), row.deviate).items():
                    record(key + "F", s, p[0])
                for key, p in net.rollout(h, m, command(c)).items():
                    record(key + "C", s, p[0])
            if not row.S:
                continue
            k, mode, cmd, paths, neighbors = old[i]
            assert (k, mode) == (row.idx, row.mode)
            for label, plan in zip("ABH", (*plans(a[:6]), np.tile(a[5, 5:], (10, 1)))):
                np.testing.assert_array_equal(plan, cmd[label + "0"])
                assert len(neighbors[label + "0"])
                for key in "GN":
                    record(key + label, 0, paths[key + label + "0"][0], plan)
                for s, net in nets.items():
                    for key, p in net.rollout(h, m, command(plan)).items():
                        record(key + label, s, p[0], plan)
        frame = pd.DataFrame(rows)
        frame.to_pickle(ROOT / f"paths{d}.pkl")
        print(d, len(rows), frame.fail.sum(), frame.outside.sum(), flush=True)


if __name__ == "__main__":
    replay()
