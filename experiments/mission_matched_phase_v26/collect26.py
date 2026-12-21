from core26 import *

rows = [pd.read_csv(L / f"{n}_{s}.check.csv") for n in models for s in SEEDS]
v = pd.concat(rows, ignore_index=True)
assert len(v) == 24 and v.windows.sum() == 24 * 15727 and not v.duplicated(["model", "seed"]).any()
v.to_csv("replay.csv", index=False)
print(v.max(numeric_only=True))
print(v.groupby("model")[["psi_effect", "psi_grad"]].min())
print(pd.read_csv("cost.csv").groupby("model")[["median_ms", "p95_ms"]].median())
