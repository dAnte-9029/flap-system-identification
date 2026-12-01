"""Plot the measured development residual energy against the V1 reference."""
from v16 import *
import matplotlib.pyplot as plt


def main():
    data = pd.read_parquet(OUT / 'spectrum.parquet')
    for axis in 'pqr':
        data[axis] *= data.n
    total = data.groupby(['model','band'])[['p','q','r']].sum()
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout='constrained')
    for a, panel in zip('pqr', axes):
        energy = total[a].unstack('model')
        energy = energy.loc[list(__import__('analyze').BANDS)]
        (energy / energy['HistorySkip'].sum()).plot.bar(ax=panel, rot=20)
        panel.set(title=a, ylabel='Energy / total V1 residual energy', xlabel='Frequency band')
        if a != 'r':
            panel.get_legend().remove()
        else:
            panel.legend(fontsize=6)
    fig.savefig(HERE / 'figures/spectrum.png', dpi=150)


if __name__ == '__main__':
    main()
