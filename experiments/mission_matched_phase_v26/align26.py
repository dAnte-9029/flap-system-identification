from core26 import *
from data import fit_stats
import fit21, beats, scores, final_model, baselines, json, platform, matplotlib

with open("environment.txt", "w") as stream:
    print(
        platform.python_version(),
        torch.__version__,
        np.__version__,
        pd.__version__,
        matplotlib.__version__,
        file=stream,
    )
    for mod in (v24, prev, net, m, old, fit21, beats, scores, final_model, baselines):
        print(Path(mod.__file__).relative_to(root.parent), file=stream)
assert Path(fit21.__file__).parent == m.ROOT and Path(beats.__file__).parent == old.A
hashes = pd.read_csv(V24 / "sources.csv").set_index("source").sha256.to_dict()
for row in pd.read_csv(V24 / "artifacts.csv").itertuples():
    hashes[str(path("S4", row.seed))] = row.weight
    hashes[str(pred("S4", row.seed))] = row.prediction
sources = []


def verify(p):
    key = str(p).replace(str(root.parents[1]), str(v24.L.parents[2]))
    h = digest(p)
    assert hashes[key] == h, p
    sources.append([p.relative_to(old.trees), h])


t, d = Data("train"), Data("dev")
assert not set(t.r.date) & set(d.r.date)
for data in (t, d):
    assert not data.r.duplicated(["key", "idx"]).any()
    for suffix in [".csv.gz"] + [
        "_" + k + ".npy" for k in ["phase", "head", "y", "u", "pos", "psi"]
    ]:
        verify(root.parent / "mission_output/archive" / (data.split + suffix))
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
    verify(path("W", s))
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
cols = m.metrics + ["p2", "q2"]
df.model = df.model.map(alias)
group = df.set_index(["model", "date", "flight", "seed", "band"])[cols].astype(float)
member = (
    group.groupby(["model", "seed", "band", "date"])
    .mean()
    .groupby(["model", "seed", "band"])
    .mean()
)
avg = member.groupby(["model", "band"]).mean()
daily = group.groupby(["model", "date", "band"]).mean()
rows = []


def compare(a, b, label):
    assert a.index.is_unique and b.index.is_unique and set(a.index) == set(b.index)
    err = (a - b).abs().values.max()
    assert err < 1e-8
    rows.append([label, len(a), err])


for a, file in [
    (group, "effects_groups.csv.gz"),
    (member, "effects_members.csv"),
    (avg, "means.csv"),
]:
    ref = pd.read_csv(V24 / file, dtype={"band": str})
    v = ref[ref.model.isin(df.model)].set_index(a.index.names)[cols]
    compare(a, v, file)
    if a is group:
        compare(daily, v.groupby(["model", "date", "band"]).mean(), "date")
for k, a, b, expected in [
    ("24", "S24", "F", [0.021883, 0.020467]),
    ("4", "S4", "F4", [0.033861, 0.024382]),
]:
    delta = avg.loc[a] - avg.loc[b]
    print(k, delta.loc["120-200", ["p", "q"]])
    assert abs(delta.loc["120-200", ["p", "q"]] - expected).max() < 1e-6
    z = pd.read_csv(V24 / "effects_date.csv.gz")
    compare(
        daily.loc[a] - daily.loc[b],
        z[z.term == "advance" + k].set_index(["date", "band"])[cols],
        "date_A" + k,
    )
for k, v in [("clock", clock), ("stats", stats)]:
    sources.append(
        [
            k,
            hashlib.sha256(
                json.dumps(v, sort_keys=True, default=lambda a: np.asarray(a).tolist()).encode()
            ).hexdigest(),
        ]
    )
pd.DataFrame(sources, columns=["source", "sha256"]).to_csv("sources.csv", index=False)
pd.DataFrame(rows, columns=["table", "rows", "maxerr"]).to_csv("alignment.csv", index=False)
print(rows)
