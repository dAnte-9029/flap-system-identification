from core25 import *

sys.path.insert(0, str(V24))
from boundary import check_fold

assert Path(check_fold.__code__.co_filename).parent == V24
d = Data("train")
sources = []
sha = pd.read_csv(V21 / "sha256.csv").set_index("file").sha256.to_dict()
hashes = pd.read_csv(V24 / "sources.csv").set_index("source").sha256.to_dict()


def check(p):
    h = digest(p)
    key = str(p).replace(str(ROOT.parents[1]), str(old.trees / "mission-boundary-propagation-v24"))
    assert h == hashes.get(key, sha.get(str(p))), p
    sources.append([p, h])


def keys(r):
    return hashlib.sha256(
        r[["key", "idx", "t_us", "date", "flight"]].to_csv(index=False).encode()
    ).hexdigest()


assert keys(d.r) == hashes["train_ordered_keys"] and not d.r.duplicated(["key", "idx"]).any()
sources.append(["train_ordered_keys", keys(d.r)])
for suffix in [".csv.gz"] + ["_" + a + ".npy" for a in ["y", "phase", "head", "u", "pos", "psi"]]:
    check(ROOT.parent / "mission_output/archive" / ("train" + suffix))
for key in d.r.key.unique():
    check(v16.GRID_CACHE / (key + ".npz"))
members = pd.read_csv(V21 / "members.csv").set_index(["model", "seed", "fold"])
support = d.r.groupby(["fold", "date", "flight"]).size().rename("windows").reset_index()
assert len(support) == 73 and d.r.groupby("key").fold.nunique().max() == 1
support.to_csv("support.csv", index=False)
audit = []
for f, row in folds.iterrows():
    fit = d.r[d.r.fold != f]
    ev = d.r[d.r.fold == f]
    assert (len(fit), len(ev), fit.date.nunique()) == (row.fit_n, row.eval_n, 8)
    assert set(ev.date) == set(row.held_dates.split()) and not set(fit.flight) & set(ev.flight)
    f0 = d.phase[fit.index, 1].mean(dtype=float)
    assert abs(f0 - row.f0) < 1e-12
    for s in SEEDS:
        h, _, sampler, ds, dc = check_fold(d, f, s)
        ref = checkpoint(path("B1", s, f))
        assert h == sha[str(path("B1", s, f))]
        sources.append([path("B1", s, f), h])
        for n, arm in prior.items():
            item = members.loc[arm, s, f]
            assert item.weights == str(path(n, s, f)) and item.prediction == str(pred(n, s, f))
            check(path(n, s, f))
            check(pred(n, s, f))
            ck = checkpoint(path(n, s, f))
            assert (ck["arm"], ck["step"], ck["seed"], ck["fold"], ck["sample_sha"], ck["f0"]) == (
                arm,
                8000,
                s,
                f,
                sampler,
                f0,
            )
            assert item.sampler == sampler and all(
                ck[k] == ref[k] for k in ["stats", "clock", "sample_sha"]
            )
        audit.append([f, s, len(fit), len(ev), f0, keys(fit), keys(ev), sampler, ds, dc])
pd.DataFrame(
    audit, columns="fold seed fit eval f0 fit_keys eval_keys sampler stats clock".split()
).to_csv("contract.csv", index=False)
pd.DataFrame(sources, columns=["source", "sha256"]).to_csv("sources.csv", index=False)
df = pd.concat([score(d, n, s) for n in prior for s in SEEDS])
df.to_parquet(L / "old.parquet")
df.model = df.model.map(prior)
rows = []
for file, table in zip(["dates.csv.gz", "seeds.csv", "summary.csv"], m.reduce(df)):
    x = pd.read_csv(V21 / file, dtype={"band": str})
    y = x[(x.split == "train") & x.model.isin(prior.values())].set_index(table.index.names)
    diff = (table - y[m.metrics]).abs().values.max()
    print(file, diff)
    assert diff < 1e-8
    rows.append([file, len(table), diff])
v = table.xs("120-200", level="band").droplevel("split")
a = (v.loc[prior["S24"]] - v.loc[prior["F"]])[["p", "q"]]
print(a)
assert abs(a - [0.02293332, 0.02356087]).max() < 1e-8
pd.DataFrame(rows, columns=["file", "rows", "maxerr"]).to_csv("alignment.csv", index=False)
