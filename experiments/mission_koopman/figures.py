import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import OUT


def main():
    steps=pd.read_csv(OUT/'steps.csv').query("frame=='local' and h==16 and amplitude>0")
    windows=pd.read_csv(OUT/'matched_curves.csv.gz').query("frame=='local' and h==16 and model=='koopman' and mode=='logged'")
    colors=['#2264a8','#c05c20','#198574']
    fig,axes=plt.subplots(3,3,figsize=(12,8),sharex=True)
    for j,(control,output,c) in enumerate(zip(['roll_sp','pitch_sp','thrust'],['roll','pitch','vD'],colors)):
        step=steps[steps.input==control]
        factor=180/np.pi if output!='vD' else 1
        unit='deg' if output!='vD' else 'm/s'
        axes[0,j].plot(step.time,step[output]*factor,color=c)
        axes[0,j].set_title(f'{control} → {output}')
        axes[0,j].set_ylabel(f'Analytic step ({unit})')
        for row,sgn in [(1,1),(2,-1)]:
            side=windows[(windows.input==control)&(windows.sign==sgn)]
            curves=side.groupby('time').mean(numeric_only=True)
            ax=axes[row,j]
            ax.plot(curves.index,curves['obs_'+output]*factor,label='PX4 measured',color='#30363d')
            ax.plot(curves.index,curves['pred_'+output]*factor,label='Koopman',color=c)
            ax.set_ylabel(f'Event − match ({unit})')
            ax.set_title('Positive natural change' if sgn==1 else 'Negative natural change',fontsize=10)
            if row==2: ax.set_xlabel('Time from origin (s)')
        for ax in axes[:,j]:
            ax.axhline(0,lw=.6,color='#777')
            ax.grid(alpha=.16)
    axes[1,0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT/'response.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
