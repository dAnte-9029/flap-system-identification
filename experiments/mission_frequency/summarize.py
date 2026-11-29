import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from study import OUT, V3_LOCAL, load_data, load_net, z0, decode, observations, groups


@torch.no_grad()
def smoothing():
    torch.set_num_threads(1)
    (tr,v),stats=load_data('local','cpu')
    _,ft=observations(tr)
    phase,fv=observations(v)
    truth=(np.unwrap(phase,axis=1)[:,-1]-phase[:,0])/(2*np.pi)
    rows=[]
    for seed in (17,23,42):
        for step in (1600,3200):
            net=load_net('koopman',seed,step,stats)
            with np.load(V3_LOCAL/f'phase_head_{seed}_{step}.npz') as head:
                train_est=decode(z0(net,tr),head)[:,2]
                val_est=decode(z0(net,v),head)[:,2]
            slope,bias=np.polyfit(ft,train_est,1)
            for name,estimate in [('measured',fv),('affine_shrink',slope*fv+bias),('z0',val_est)]:
                for flight,ix in groups(v):
                    rows.append(dict(seed=seed,step=step,case=name,flight=flight,slope=slope,
                                     rmse=np.mean((estimate[ix]-truth[ix])**2)**.5))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'frequency_shrinkage.csv',index=False)
    print(df.query('step==3200').groupby('case')[['slope','rmse']].mean())


def main():
    q=pd.read_csv(OUT/'q_metrics.csv')
    summary=q.groupby(['step','case']).mean(numeric_only=True)
    summary.to_csv(OUT/'q_summary.csv')
    y=summary.loc[3200]
    l=pd.read_csv(OUT/'lags.csv').query("form=='change'")
    p=pd.read_csv(OUT/'pitch_paths.csv').query("step==3200 and model=='koopman'").groupby('k').mean(numeric_only=True)
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.7),layout='constrained')
    for name,label in [('C','Decoded past mean'),('C2','Future mean oracle'),('D','Phase oracle'),('thrust','Thrust-driven')]:
        axes[0].plot([.2,.5,1],y.loc[name,['q_10','q_25','q_50']].to_numpy(dtype=float),'.-',label=label)
    axes[0].set(xlabel='Horizon (s)',ylabel='Pitch-rate endpoint RMSE (rad/s)')
    for (part,channel),g in l.groupby(['split','input']):
        s=g.groupby('lag_s').r.mean()
        axes[1].plot(s.index,s,color={'pitch':'#28568b','thrust':'#b74826'}[channel],ls='-' if part=='validation' else '--',label=f'{channel}, {part}')
    axes[1].set(xlabel='Lag (s), positive = command leads',ylabel='Change correlation')
    for col,label in [('only_physical','Physical only'),('from_By_via_h','Physical input, via hidden'),('from_Bh','Input into hidden'),('total','Total')]:
        axes[2].plot(.02*p.index,p[col],label=label)
    axes[2].set(xlabel='Time from pitch step (s)',ylabel='Pitch response (deg)')
    for ax in axes:
        ax.grid(alpha=.17)
        ax.legend(fontsize=7,frameon=False)
    fig.savefig(OUT/'diagnostics.png',dpi=170)
    plt.close(fig)
    smoothing()


if __name__=='__main__': main()
