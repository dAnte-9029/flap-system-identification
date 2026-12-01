"""Local roll-increment diagnostics and representative, independently selected windows."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from h2_probe import HERE,V16,AB_PHASE,data
from v16 import strata


def main():
    batch,roster=data('train')
    labels,amplitude,jump=strata(roster,batch['y'][:,:26],batch['y'][:,26:])
    days=sorted(roster.date.unique())
    selected=[]
    for day,kind in zip([days[0],days[3],days[7],days[-1]],['ordinary','large','abrupt','ordinary']):
        ids=np.flatnonzero((roster.date==day)&(labels==kind))
        feature=jump if kind=='abrupt' else amplitude
        j=ids[np.argsort(feature[ids])[len(ids)//2]]
        selected.append(dict(archive_row=j,date=day,kind=kind,flight=roster.flight[j],native_index=roster.idx[j]))
    fig,axes=plt.subplots(4,2,figsize=(10,10),layout='constrained')
    moments=[]
    for fold in range(3):
        arc=np.load(V16/'predictions'/f'{AB_PHASE}_fold{fold}.npz')
        pred=arc['pred'];ids=arc['rows'];truth=batch['y'][ids,26:]
        aux=np.load(HERE/'predictions'/f'h2_conditional_fold{fold}.npz')
        np.testing.assert_array_equal(ids,aux['rows'])
        prev=batch['y'][ids,25,0,None]
        dp=np.diff(np.column_stack([prev,pred[:,:,0]]),axis=1)
        dy=np.diff(np.column_stack([prev,truth[:,:,0]]),axis=1)
        ep=truth[:,:,5]-pred[:,:,5]
        np.testing.assert_array_less(np.abs(dy).max(),np.pi)
        for (day,flight),ix in roster.iloc[ids].groupby(['date','flight']).indices.items():
            for k in range(50):
                a=dy[ix,k].astype('f8');b=dp[ix,k].astype('f8');r=ep[ix,k].astype('f8')
                moments.append((fold,day,flight,k+1,len(ix),a.sum(),b.sum(),r.sum(),a@a,b@b,r@r,a@b,a@r,b@r))
        for pos,row in enumerate(selected):
            j=np.flatnonzero(ids==row['archive_row'])
            if not len(j): continue
            j=j.item()
            ax,bx=axes[pos]
            t=np.arange(1,51)*20
            for val,name,col in [(truth[j,:,5],'measured','#000000'),(pred[j,:,5],'V2','#666666'),
                                  (pred[j,:,5]+aux['pred_all'][j],'predicted other axes','#dc7b20'),
                                  (pred[j,:,5]+aux['truth_roll'][j],'measured roll increment (Oracle)','#1766aa')]:
                ax.plot(t,val,label=name,color=col)
            for val,label,col in [(dy[j],'measured','#111111'),(dp[j],'V2','#dc7b20')]:
                bx.plot(t,val,label=label,color=col)
            ax.set(ylabel='p (rad/s)',title=f"{row['date']} · {row['kind']}")
            bx.set(ylabel='Roll increment (rad)',title=f"Native index {row['native_index']}")
            for axis in (ax,bx):
                axis.axvline(200,color='gray',linestyle=':')
    for ax in axes[-1]:
        ax.set_xlabel('Lead (ms)')
    axes[0,0].legend(fontsize=7);axes[0,1].legend(fontsize=7)
    fig.savefig(HERE/'figures/h2_waves.png',dpi=160)
    pd.DataFrame(selected).to_csv(HERE/'results/h2_waves.csv',index=False)
    cols='fold date flight k n a b r aa bb rr ab ar br'.split()
    fr=pd.DataFrame(moments,columns=cols)
    fr.to_parquet(HERE/'results/h2_roll_moments.parquet',index=False)
    groups=fr.assign(lead=pd.cut(fr.k,[0,10,25,50],labels=['near','mid','late'])).groupby('lead',observed=True)
    for label,g in groups:
        s=g[cols[4:]].sum()
        def corr(a,b,ab):
            return (s[ab]-s[a]*s[b]/s.n)/np.sqrt((s[a+a]-s[a]**2/s.n)*(s[b+b]-s[b]**2/s.n))
        print(label,'corr(measured,pred roll increment)',corr('a','b','ab'),'corr(measured, p residual)',corr('a','r','ar'),
              'corr(pred, p residual)',corr('b','r','br'),'roll increment RMS ratio',np.sqrt(s.bb/s.aa))


if __name__=='__main__':
    main()
