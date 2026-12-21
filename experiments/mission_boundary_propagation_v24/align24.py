from core24 import *
from data import fit_stats

hashes = pd.read_csv(V22 / "sources.csv").set_index("source").sha256.to_dict()
for row in pd.read_csv(V23 / "artifacts.csv").itertuples():
    hashes[str(path(row.model, row.seed))] = row.weight
    hashes[str(pred(row.model, row.seed))] = row.prediction
sources = []


def verify(p):
    key = str(p).replace(str(HERE.parents[1]), str(old.L22.parents[2]))
    h = digest(p)
    assert h == hashes[key], p
    sources.append([p, h])


t, d = Data("train"), Data("dev")
assert not set(t.r.date) & set(d.r.date)
for data in (t, d):
    assert not data.r.duplicated(["key", "idx"]).any()
    for suffix in [".csv.gz"] + [
        "_" + k + ".npy" for k in ["phase", "head", "y", "u", "pos", "psi"]
    ]:
        verify(HERE.parent / "mission_output/archive" / (data.split + suffix))
    for key in data.r.key.unique():
        verify(v16.GRID_CACHE / (key + ".npz"))
    h = old.hashlib.sha256(
        data.r[["key", "idx", "t_us", "date", "flight"]].to_csv(index=False).encode()
    ).hexdigest()
    assert h == hashes[data.split + "_ordered_keys"] and h in Path("program.md").read_text()
    sources.append([data.split + "_ordered_keys", h])
b = dict(y=t.y, u=t.u, phase=v16.grid_phase(t.r), extra=np.zeros((len(t.r), 76, 2), "f4"))
stats = fit_stats(b)
clock, _ = v16.fit_clock(b, t.r)
rows = []
for s in SEEDS:
    ref = checkpoint(path("W", s))
    assert max(np.max(abs(np.array(stats[k]) - ref["stats"][k])) for k in stats) < 1e-7
    assert max(abs(clock[k] - ref["clock"][k]) for k in clock) < 1e-5
    for n in prior:
        verify(path(n, s))
        verify(pred(n, s))
        ck = checkpoint(path(n, s))
        assert all(ck[k] == ref[k] for k in ("clock", "stats", "sample_sha"))
        assert (ck["seed"], ck["fold"], ck["step"]) == (s, None, 8000)
        rows.append(score(d, n, s))
df = pd.concat(rows)
df.to_parquet(L / "old.parquet")
for n in prior:
    src, file, label = (V22, "seeds", "S") if n == "S24" else (V23, "effects_members", n)
    cols = m.metrics + ["p2", "q2"]
    x = (
        df[df.model == n]
        .groupby(["seed", "band", "date"])[cols]
        .mean()
        .groupby(["seed", "band"])
        .mean()
    )
    y = pd.read_csv(src / (file + ".csv"))
    diff = (x - y[y.model == label].set_index(["seed", "band"])[cols]).abs().values.max()
    print(n, diff)
    assert diff < 1e-8
pd.DataFrame(sources, columns=["source", "sha256"]).to_csv("sources.csv", index=False)
