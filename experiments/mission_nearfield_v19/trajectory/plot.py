"""Display additive components and matched autocorrelation profiles."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent

def plot():
    tags=['frozen']+(['joint'] if (HERE/'joint_components.csv').exists() else [])
    c=pd.concat([pd.read_csv(HERE/f'{tag}_components.csv') for tag in tags])
    l=pd.concat([pd.read_csv(HERE/f'{tag}_lags.csv') for tag in tags])
    x=c.query("axis=='vector' and band=='wave'").set_index('model')
    cols=['closure_mse','diagonal','off_diagonal','twice_closure_product']
    x=x.loc[[model for model in ['V2','rate_propagation','causal','joint_direct','joint_prop','joint_prop_pos'] if model in x.index],cols]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    ax=axes[0]
    (1000*(x-x.loc['V2'])).plot.bar(ax=ax,width=.78)
    ax.axhline(0,lw=.6,c='k')
    ax.set_ylabel('Change vs V2 ($10^{-3}$ m$^2$)')
    ax.set_xlabel('')
    ax.tick_params(axis='x',rotation=25)
    ax.legend(['Measured closure','Time-diagonal','Cross-time','Closure interaction'],fontsize=7)
    ax.set_title('Contributions to displacement MSE')
    ax=axes[1]
    for model in x.index:
        z=l.query("model==@model and axis=='vy'")
        ax.plot(z.lag_ms,z.pearson,label=model)
    ax.set_ylabel('Within-flight lag correlation')
    ax.set_xlabel('Lag (ms)');ax.legend(fontsize=7)
    ax.set_title('Rightward velocity error')
    fig.tight_layout()
    fig.savefig(HERE/'trajectory_components.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    plot()
