from train import *

rows = []
for p in sorted(WORK.glob("*.pt")):
    a = torch.load(p, weights_only=True, map_location="cpu")
    rows.extend(a["rows"])
df = pd.DataFrame(rows)
print(df.groupby("member").size().value_counts())
for end in [40, 80]:
    if df.epoch.max() < end:
        break
    x = df.pivot(index="epoch", columns="member", values="validation").loc[:end]
    improve = 100 * (1 - x.tail(10).mean() / x.iloc[-20:-10].mean())
    print(end, (x.idxmin() > end - 10).sum(), improve.median(), (improve > 0).sum())
    print(improve.groupby(improve.index.str.split("_").str[1]).median())
assert len(df) == 24 * df.epoch.max() and df.member.nunique() == 24
df.to_csv(OUT / "curves.csv", index=False)
