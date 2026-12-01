from v16 import *
import matplotlib.pyplot as plt
from support import rotate
def main():
    b,r=data('dev'); rows=[];diag=[]
    for name in (COMBINED,AB_PHASE,'frozen','rank6','calibrated','control16','control24','limited24'):
        for seed in SEEDS:
            p=archived(name,seed) if name in (COMBINED,AB_PHASE) else np.load(PRED/f'{name}_{seed}.npy',mmap_mode='r')
            if name==AB_PHASE:
                z=np.load(V15/'predictions'/f'{name}_{seed}_correction.npz')
                for (scope,day,flight),ix in r.groupby(['scope','date','flight']).indices.items():
                    change=p[ix,10,5:]-p[ix,9,5:]
                    measured=b['y'][ix,36,5:]-b['y'][ix,35,5:]
                    without=p[ix,10,5:]-z['base'][ix,9]
                    for k in range(10):
                        for a,axis in enumerate('pqr'):
                            d=z['delta'][ix,k,a]
                            diag.append((scope,day,flight,seed,k+1,axis,len(ix),d.mean(),np.mean(d*d)**.5,np.mean(abs(change[:,a])),np.mean(abs(without[:,a])),np.mean(abs(measured[:,a])),np.mean((change[:,a]-measured[:,a])**2)**.5))
            for (scope,day,flight),ix in r.groupby(['scope','date','flight']).indices.items():
                e=(p[ix]-b['y'][ix,26:])**2
                pos=np.square((.02*rotate(p[ix,:,2:5],-b['psi'][ix])).cumsum(1)-b['pos'][ix]).sum(-1)
                for label,sl in [('wave',slice(None)),('20–100',slice(0,5)),('120–200',slice(5,10)),('220–500',slice(10,25)),('520–1000',slice(25,50)),*[(str(k*20),slice(k-1,k)) for k in range(1,51)]]:
                    ax=np.sqrt(e[:,sl].mean((0,1),dtype='f8'))
                    rows.append((name,seed,scope,day,flight,label,len(ix),*ax,np.linalg.norm(ax[2:5]),np.linalg.norm(ax[5:]),np.sqrt(pos[:,sl].mean())))
    cols=[*AXES,'v_vec','w_vec','position']
    f=pd.DataFrame(rows,columns=['model','seed','scope','date','flight','horizon','n',*cols])
    f.to_parquet(OUT/'candidate_flight.parquet',index=False)
    dates=f.groupby(['model','seed','scope','date','horizon'])[cols].mean().reset_index()
    dates.to_parquet(OUT/'candidate_dates.parquet',index=False)
    summary=dates.groupby(['model','scope','horizon'])[cols].mean().reset_index()
    summary.to_csv(OUT/'candidate_summary.csv',index=False)
    pd.DataFrame(diag,columns='scope date flight seed lead axis n mean_delta rms_delta boundary_jump internal_jump measured_jump boundary_error'.split()).to_csv(OUT/'correction.csv.gz',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,key in zip(axes,('p','q','w_vec')):
        for name,g in summary.query("scope=='new_mission'").groupby('model'):
            g=g[g.horizon.str.isdigit()].assign(ms=lambda d:d.horizon.astype(int)).sort_values('ms')
            ax.plot(g.ms,g[key],label=name)
        ax.set(xlabel='Lead (ms)',ylabel=key+' RMSE (rad/s)')
    axes[-1].legend(fontsize=6);fig.savefig(HERE/'figures/candidate_leads.png',dpi=150)
    n=pd.read_parquet(OUT/'neighbors.parquet');n=n.query("axis=='p' and k==4 and first>1")
    n=n.assign(sse=n.knn_mse*n.n,raw=n.v2_mse*n.n)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(mode,g) in zip(axes,n.groupby('control')):
        for (support,first),j in g[g.threshold.isin(['all','common90'])].groupby(['threshold','first']):
            vals=j.groupby('rep')[['sse','raw']].sum()
            ax.plot(vals.index,100*(1-vals.sse/vals.raw),marker='o',label=f'{support}, {first*20} ms onward')
        ax.axhline(0,color='grey',ls=':');ax.set(title=mode,xlabel='Neighbor representation N1–N9',ylabel='p skill vs V2 (%)');ax.legend(fontsize=7)
    fig.savefig(HERE/'figures/neighbors.png',dpi=150)
    ph=pd.read_parquet(OUT/'phase.parquet').query("model==@AB_PHASE")
    g=ph.groupby(['date','seed','variant','axis','ms']).rmse.mean().groupby(['variant','axis','ms']).mean()
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,axis in zip(axes,'pqr'):
        for v in ('native','oracle','constant','mask800'):
            ax.plot(g[v,axis].index,g[v,axis],label=v)
        ax.set(xlabel='Lead (ms)',ylabel=axis+' RMSE (rad/s)')
    axes[-1].legend();fig.savefig(HERE/'figures/phase.png',dpi=150)
if __name__=='__main__':main()
