from stats import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#203345",
        "text.color": "#203345",
        "axes.edgecolor": "#acb5bf",
    }
)
labels = ["$v_N$ · beat mean", "$v_E$ · beat mean", "$v_D$ · H1", "$q$ · H2"]


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(WORK / (name + ".png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


def retention_plot():
    df = pd.read_csv(OUT / "ridge_points.csv").query("feature=='head'")
    fig, axs = plt.subplots(2, 4, figsize=(11.8, 5.5), sharex=True)
    colors = [
        "#7a8493",
        "#2171b5",
        "#d45921",
        "#019374",
        "#9256a2",
        "#2171b5",
        "#d45921",
    ]
    for j, (a, title) in enumerate(zip(COMP, labels)):
        for i, p in enumerate(["P1", "extra"]):
            ax = axs[i, j]
            ax.grid(axis="y", alpha=0.24)
            for m, name, color in zip(
                MODELS + ["gruRC", "lstmRC"],
                ["MLP", "GRU", "LSTM", "TCN", "Transformer", "GRU RC", "LSTM RC"],
                colors,
            ):
                d = df.query("model==@m and probe==@p and axis==@a").sort_values("step")
                ax.plot(
                    d.step * 0.02,
                    d.R2,
                    "--" if m.endswith("RC") else "-",
                    marker="o",
                    ms=3,
                    lw=1.6,
                    c=color,
                    label=name,
                )
            ax.set_ylim(
                *(
                    [(0.44, 1.02), (-0.17, 0.26)][j // 2]
                    if not i
                    else [(-0.035, 0.33), (-0.05, 0.26)][j // 2]
                )
            )
            if not i:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(
                    ["Feature alone · $R^2$", "Added value · $\\Delta R^2$"][i]
                )
            ax.set_xticks([0, 0.2, 0.5, 1, 1.98], ["0", ".2", ".5", "1", "1.98"])
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=7,
        frameon=False,
        bbox_to_anchor=(0.5, 0.945),
    )
    fig.suptitle(
        "Retention of Historical Motion Information", weight="bold", fontsize=14
    )
    fig.supxlabel("Time of input to the increment head (s)", fontsize=10)
    fig.tight_layout(rect=(0, 0.025, 1, 0.885))
    save(fig, "E26")


def performance():
    df = pd.read_csv(OUT / "rmse.csv").query("metric=='main'")
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.8))
    variants = ["Frozen", *MODES, "JointCurrent", "JointSeparate"]
    colors = [
        "#7a8493",
        "#425972",
        "#2776b5",
        "#078477",
        "#cf5c29",
        "#078477",
        "#cf5c29",
    ]
    for i, m in enumerate(["gru", "lstm"]):
        for j, a in enumerate(COMP):
            ax = axs[i, j]
            d = (
                df.query("network==@m and axis==@a")
                .set_index("variant")
                .loc[variants]
                .rmse
            )
            x = 100 * (d.values / d.iloc[0] - 1)
            ax.axvline(0, color="#a3aeb9", lw=1)
            for k, (v, c) in enumerate(zip(x, colors)):
                ax.plot([0, v], [k, k], lw=1.4, color=c)
                ax.scatter(
                    v,
                    k,
                    facecolors=c if k < 5 else "white",
                    edgecolors=c,
                    s=40,
                    zorder=3,
                )
                ax.text(
                    1.03,
                    k,
                    f"{d.iloc[k]:.4f}  {v:+.1f}%",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=8,
                )
            ax.axhline(4.5, lw=0.7, c="#dce1e7")
            ax.set_ylim(6.6, -0.6)
            ax.set_xlim(min(-1, x.min() * 1.12), max(1, x.max() * 1.12))
            ax.set_yticks(
                range(7),
                ["Frozen", *MODES, "V13 Current", "V13 Separate"] if j == 0 else [],
            )
            ax.tick_params(axis="y", length=0)
            ax.locator_params(axis="x", nbins=3)
            if not j:
                ax.set_ylabel(m.upper(), weight="bold", fontsize=11)
            if not i:
                ax.set_title(
                    labels[j] if j < 2 else ["$v_D$ · fixed", "$q$ · fixed"][j - 2],
                    loc="left",
                )
    fig.suptitle(
        "Effects of Output Readout on Prediction Performance",
        fontsize=14,
        weight="bold",
    )
    fig.supxlabel(
        "Change from frozen RMSE (%)     •     Values show RMSE (m/s or rad/s) and relative change",
        fontsize=10,
    )
    fig.subplots_adjust(
        left=0.11, right=0.90, wspace=1.08, hspace=0.32, top=0.86, bottom=0.12
    )
    save(fig, "E27")


if __name__ == "__main__":
    retention_plot()
    if (OUT / "rmse.csv").exists():
        performance()
