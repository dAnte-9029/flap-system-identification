from audit22 import *
from data import fit_stats

t, d = Data("train"), Data("dev")
assert not set(t.r.date) & set(d.r.date)
hashes = pd.read_csv(V / "sha256.csv").set_index("file").sha256
sources = []


def verify(p):
    sha = digest(p)
    assert sha == hashes[str(p).replace(str(A.parents[1]), str(archive.parents[2]))], p
    sources.append([p, sha])


for data in (t, d):
    assert not data.r.duplicated(["key", "idx"]).any()
    for suffix in [".csv.gz"] + [
        "_" + k + ".npy" for k in ["phase", "head", "y", "u", "pos", "psi"]
    ]:
        verify(V.parent / "mission_output/archive" / (data.split + suffix))
    for key in data.r.key.unique():
        verify(v16.GRID_CACHE / (key + ".npz"))
    sources.append(
        [
            data.split + "_ordered_keys",
            hashlib.sha256(
                data.r[["key", "idx", "t_us", "date", "flight"]].to_csv(index=False).encode()
            ).hexdigest(),
        ]
    )
b = dict(y=t.y, u=t.u, phase=v16.grid_phase(t.r), extra=np.zeros((len(t.r), 76, 2), "f4"))
stat = fit_stats(b)
clock, _ = v16.fit_clock(b, t.r)
rows = []
for s in SEEDS:
    ref = checkpoint(path("W", s))
    ds = max(np.max(abs(np.array(stat[k]) - ref["stats"][k])) for k in stat)
    dc = max(abs(clock[k] - ref["clock"][k]) for k in clock)
    assert ds < 1e-7 and dc < 1e-5
    for n in list(names)[:-1]:
        verify(path(n, s))
        verify(pred(n, s))
        ck = checkpoint(path(n, s))
        assert all(ck[k] == ref[k] for k in ("clock", "stats", "sample_sha"))
        assert (ck["seed"], ck["fold"], ck["step"]) == (s, None, 8000)
        rows.append(d.score(d.pred(names[n], s), names[n], s))
    print(s, ds, dc, flush=True)
pd.DataFrame(sources, columns=["source", "sha256"]).to_csv("sources.csv", index=False)
df = pd.concat(rows)
df.to_parquet(L22 / "prior.parquet")
details = []
for file, tab in zip(["dates.csv.gz", "seeds.csv", "summary.csv"], m.reduce(df)):
    old = pd.read_csv(V / file, dtype={"band": str})
    old = old[(old.split == "dev") & old.model.isin(df.model)].set_index(tab.index.names)[m.metrics]
    diff = (tab - old).abs()
    print(file, diff.max().max())
    assert diff.notna().all().all() and diff.max().max() < 1e-8
    details.append(diff.max(axis=1).groupby("model").max().rename(file))
pd.concat(details, axis=1).to_csv("alignment.csv")
print(tab.xs("all", level="band")[["speed", "rate"]])
