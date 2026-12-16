"""Read only the allowed frozen arrays. Lock decisions before exchanging motion."""
import json
from pathlib import Path
import numpy as np
from e38_plan import TARGET, execute
from e38_replay import DAYS, get, read, directed, same

LOCAL = Path("/home/zn/fwav00-e39")
OUT = Path(__file__).resolve().with_name("diagnostics_e39")
REF = OUT.with_name("diagnostics_e38")
T = TARGET.ravel()


def store(name, **arrays):
    dest = LOCAL / (name + ".npz")
    if dest.exists():
        with np.load(dest) as prior:
            same(sorted(prior.files), sorted(arrays))
            for k, v in arrays.items():
                same(v, prior[k])
        return
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    tmp.chmod(0o400)
    tmp.replace(dest)


def inputs():
    common = get("common")
    settings = json.loads(str(get("settings")["config"]))
    assert (
        settings == json.loads((REF / "policy.json").read_text()) and common["passed"]
    )
    same(settings["targets"], TARGET)
    data, gate = read("data"), read("support")
    same(data["origin"], gate["origin"])
    ids = np.flatnonzero(gate["keep"])
    same(ids, np.flatnonzero(data["S"] & data["full"]))
    for key in ("origin", "day"):
        same(common[key], data[key][ids])
    day = common["day"]
    same(np.unique(day), [6, 11, 12, 13, 15, 16, 18])
    assert len(ids) == len(set(data["idx"][ids])) == len(set(common["origin"])) == 143
    assert len(set(data["fid"][ids])) == 30
    assert len(set(zip(data["fid"][ids], data["us"][ids]))) == 143
    assert all(len(set(day[data["fid"][ids] == f])) == 1 for f in set(data["fid"][ids]))
    sign = data["sign"][ids]
    same(sign, np.sign(data["t"][ids, 5, 5]))
    policies = []
    paths = []
    facts = []
    for d in DAYS:
        f = read(f"facts{d}")
        v = get(f"paths{d}")
        p = get(f"policy{d}")
        rows = ids[day == d]
        same(rows, v["rows"])
        same(p["origin"], data["origin"][rows])
        same(f["rows"], np.flatnonzero(data["full"] & (data["day"] == d)))
        mask = np.isin(f["rows"], rows)
        same(f["rows"][mask], rows)
        assert f["valid"][mask].all() and (v["step"] == -1).all()
        policies.append(p)
        paths.extend(v["paths"])
        facts.extend(f["paths"][mask])
    policy = {
        k: np.concatenate([p[k] for p in policies])
        for k in ["origin", "b", "kind", "theta", "A", "B"]
    }
    same(policy["origin"], common["origin"])
    assert (policy["b"] >= 0).all() and (policy["b"] < 36).all()
    same(policy["b"][:, ::2] // 12, policy["b"][:, 1::2] // 12)
    y = directed(data["t"][ids, 6:, :5], sign[:, None, None])
    fact = directed(facts, sign[:, None, None, None])
    raw = directed(paths, sign[:, None, None, None, None])
    same(raw[:, 0], common["n"])
    assert raw.shape == (143, 4, 36, 15, 2) and fact.shape == (143, 4, 15, 2)
    return day, policy, y, fact, raw


def main():
    LOCAL.mkdir(mode=0o700, exist_ok=True)
    day, p, y, fact, raw = inputs()
    i, t = np.indices(p["b"].shape)
    bank = p["b"] // 6
    n = raw[:, 0].reshape(143, 6, 6, 15, 2)[i, bank].reshape(-1, 6, 15, 2)
    decisions = dict(origin=p["origin"], B=p["b"] % 6 + 5)
    for mode in ["offset", "raw"]:
        exits = []
        for m in range(int(mode == "raw"), 4):
            active = raw[i, m, 6 * bank + 5, :, 0]
            if mode == "offset":
                active = active + (y[:, None, :, 0] - fact[:, m, None, :, 0])
            obs = active.reshape(-1, 15)
            result = execute(
                lambda a, j: obs[a, j],
                n,
                T[t].ravel(),
                p["kind"].reshape(-1, 5),
                p["theta"].reshape(-1, 5),
            )
            exits.append(result.reshape(i.shape) + 5)
        decisions[mode] = np.stack(exits, axis=1)
        ref = get(mode)
        same(decisions[mode][:, -3:], ref["A"])
        same(np.broadcast_to(decisions["B"][:, None], ref["B"].shape), ref["B"])
    store("decisions", **decisions)
    print("locked", len(day), np.unique(day, return_counts=True))


if __name__ == "__main__":
    main()
