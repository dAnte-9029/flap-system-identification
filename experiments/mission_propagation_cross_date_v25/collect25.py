from core25 import *

a = pd.concat(
    [
        pd.read_csv(L / (path(n, s, f).stem + ".check.csv"))
        for n in models
        for s in SEEDS
        for f in range(3)
    ],
    ignore_index=True,
)
assert len(a) == 54 and a.windows.sum() == 32086 * 18
a.to_csv("replay.csv", index=False)
print(a.max(numeric_only=True), a.probe.sum())
print(a.groupby("model").coeff.max())
for n in ["effects", "beats"]:
    v = pd.read_csv(n + ".csv.gz")
    if n == "effects":
        v = v.query("band=='120-200' and metric in ['p','q','p2','q2']")
    else:
        v = v.query(
            "metric in ['total','sync','sync_after_line','mean2','residual'] and term in ['J_advance','J_total','J_static','LH','A24','A4']"
        )
    v.to_csv(n + "_primary.csv", index=False)
x = pd.read_csv(V24 / "effects.csv.gz")
x.query(
    "band in ['120','140','160','180','200','120-200'] and metric in ['p','q'] and term in ['advance24','advance4','J_advance','J_total','J_static']"
).to_csv("development_reference.csv", index=False)
rows = []
for f, s in itertools.product(range(3), SEEDS):
    diff = abs(np.load(pred("F4", s, f)) - np.load(pred("F", s, f)))
    rows.append([f, s, diff[:, 23].max(), diff[:, 24:].max()])
pd.DataFrame(rows, columns=["fold", "seed", "at480", "from500"]).to_csv("exit.csv", index=False)
