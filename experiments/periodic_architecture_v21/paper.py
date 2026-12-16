"""Make the development figure and paired table from E34."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
data = pd.read_csv(root / "intervals.csv")
axes = ["vN", "vE", "vD", "p", "q", "r"]
models = ["tcn", "transformer"]
keys = ["A", "B", "MSE"]
dev = data.query("population=='development' and period=='full'").set_index(
    ["axis", "model", "metric"]
).sort_index()
fig, panels = plt.subplots(2, 3, figsize=(8, 4.5))
rows = []
for axis, panel in zip(axes, panels.flat):
    panel.axhline(0, lw=.8, color="#78828d")
    row = [axis]
    for x, model in enumerate(models):
        group = dev.loc[axis, model].loc[keys]
        row.extend(group.delta)
        for j, (color, marker) in enumerate(zip(["#12699b", "#cc5027", "#162a32"], "osD")):
            r = group.iloc[j]
            panel.errorbar(x+.19*(j-1), r.delta,
                           yerr=[[r.delta-r.lo], [r.hi-r.delta]],
                           color=color, fmt=marker, ms=4, lw=1.2, capsize=3,
                           label=[r"$\Delta A$",r"$\Delta B$",r"$\Delta$ MSE"][j] if x==0 else None)
    rows.append(row)
    panel.set_title(axis, fontsize=11, weight="bold")
    panel.set_xlim(-.48, 1.48)
    panel.set_xticks([0,1], ["TCN", "Transformer"])
    panel.tick_params(labelsize=8)
    panel.spines[["top","right"]].set_visible(False)
panels[0,0].set_ylabel(r"Change  $(\mathrm{m/s})^2$")
panels[1,0].set_ylabel(r"Change  $(\mathrm{rad/s})^2$")
fig.legend(*panels[0,0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=[0,0,1,.92])
fig.savefig(root/"propagation.pdf",metadata={"CreationDate":None})
with (root/"comparison.tex").open("w") as f:
    print(r"""\begin{table*}
\centering
\caption{Development, 2 s node mean. Changes from 0.5 s to 2 s training in $(\mathrm{m/s})^2$ for velocity and $(\mathrm{rad/s})^2$ for body rates.}
\begin{tabular}{lrrrrrr}
\hline
 & \multicolumn{3}{c}{TCN} & \multicolumn{3}{c}{Transformer} \\
Axis & $\Delta A$ & $\Delta B$ & $\Delta$ MSE & $\Delta A$ & $\Delta B$ & $\Delta$ MSE \\
\hline""",file=f)
    for axis,*values in rows:
        print(" & ".join([axis]+[f"{v:.4f}" for v in values]),r"\\",file=f)
    print(r"""\hline
\end{tabular}
\end{table*}""",file=f)
