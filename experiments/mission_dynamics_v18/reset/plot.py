"""Display an unselected median-index development flight example and all-flight paired effects."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
axis = ['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r']
labels = ['roll (rad)','pitch (rad)','forward (m/s)','right (m/s)','down (m/s)','p (rad/s)','q (rad/s)','r (rad/s)']


def main():
    with np.load(HERE/'examples_17.npz') as arc:
        ids = sorted(int(k.split('_')[0]) for k in arc.files if k.endswith('target'))
        win = ids[len(ids)//2]
        y = arc[f'{win}_target'][51:]
        fig, axs = plt.subplots(4,2,figsize=(10,9),sharex=True)
        for j, ax in enumerate(axs.flat):
            for value, name in [(y,'measured'), *[(arc[f'{win}_25_{m}_original'],m) for m in ('R0','R1','R2','R3','R4')]]:
                ax.plot(np.arange(520,1001,20),value[:,j],label=name,lw=1.8 if name=='measured' else 1.0)
            ax.set_ylabel(labels[j])
        axs[-1,0].set_xlabel('Absolute lead (ms)')
        axs[-1,1].set_xlabel('Absolute lead (ms)')
        axs[0,0].legend(ncol=3,fontsize=8)
        fig.suptitle(f'500-ms reset, original clock, seed 17, development row {win}')
        fig.tight_layout(); fig.savefig(HERE/'waveforms.png',dpi=140)
    df = pd.concat([pd.read_parquet(p) for p in sorted(HERE.glob('lead_mse_*.parquet'))])
    df = df.query("reset_ms == 500 and B == 'full' and clock == 'original'").copy()
    df['velocity'] = np.sqrt(df[axis[2:5]].sum(axis=1))
    df['angular'] = np.sqrt(df[axis[5:]].sum(axis=1))
    values = df.groupby(['absolute_step','model','seed','date'])[['velocity','angular']].mean().groupby(['absolute_step','model']).mean().reset_index()
    fig, axs = plt.subplots(1,2,figsize=(9,3.3))
    for name,g in values.groupby('model'):
        for ax, metric, unit in zip(axs,['velocity','angular'],['m/s','rad/s']):
            ax.plot(g.absolute_step*20,g[metric],label=name); ax.set(xlabel='Absolute lead (ms)',ylabel=f'{metric} RMSE ({unit})')
    axs[0].legend(ncol=2); fig.tight_layout();fig.savefig(HERE/'reset_leads.png',dpi=140)


if __name__ == '__main__':
    main()
