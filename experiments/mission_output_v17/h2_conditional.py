"""Matched marginal contribution beyond uncompressed history/control/hidden features."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from h2_probe import HERE,V16,AB_PHASE,AUX,data


def main():
    batch,roster=data('train')
    rng=np.random.default_rng(17)
    projection=np.linalg.qr(rng.normal(size=(32,7)))[0].astype('f4')
    records=[]
    for fold in range(3):
        arc=np.load(V16/'predictions'/f'{AB_PHASE}_fold{fold}.npz')
        ids=arc['rows'];frame=roster.iloc[ids].reset_index(drop=True)
        days=frame.groupby('date').indices; flights=frame.groupby(['date','flight']).indices
        p=arc['pred'];y=batch['y'][ids,26:];hidden=np.load(HERE/'.h2cache'/f'hidden{fold}.npy',mmap_mode='r')
        past=np.column_stack([batch['y'][ids,:26].reshape(len(ids),-1),batch['head'][ids].reshape(len(ids),-1),
                              batch['u'][ids,:26].reshape(len(ids),-1),arc['ctx']])
        predsave={}
        weights={}
        for k in range(50):
            raw=np.column_stack([past,batch['u'][ids,26:27+k].reshape(len(ids),-1),hidden[:,k],p[:,:k+1,5]])
            att=batch['y'][ids,25,:][:,AUX]
            curr=p[:,k][:,AUX]
            dp=curr-(att if not k else p[:,k-1][:,AUX])
            dy=y[:,k][:,AUX]-(att if not k else y[:,k-1][:,AUX])
            dz=(hidden[:,k]-hidden[:,max(0,k-1)])@projection
            feature=np.column_stack([dp,dy,dy-dp,dz])
            channels=['roll','pitch','q','r','vx','vy','vD']
            groups={f'{key}_{name}':[offset+j] for offset,key in [(0,'pred'),(7,'truth'),(14,'error')]
                    for j,name in enumerate(channels)}
            groups.update({f'{key}_all':np.arange(offset,offset+7) for offset,key in
                           [(0,'pred'),(7,'truth'),(14,'error'),(21,'hidden')]})
            groups['pred_except_roll']=np.arange(1,7)
            groups['base']=[]
            # Fit unpenalized intercept + same standardized ridge cost per coefficient.
            # The block inverse gives exactly the same coefficients as each full fit.
            ncommon=raw.shape[1]
            target=y[:,k,5]-p[:,k,5]
            x=np.column_stack([raw,feature,target,np.ones(len(target),'f4')])
            sums={}
            for date,j in days.items():
                val=x[j].astype('f8')
                sums[date]=val.T@val
            total=sum(sums.values())
            pred={g:np.empty(len(ids),'f4') for g in groups}
            for date,j in days.items():
                train=total-sums[date];n=train[-1,-1]
                mu=train[:-1,-1]/n
                cov=train[:-1,:-1]/n-np.outer(mu,mu)
                scale=np.sqrt(np.maximum(np.diag(cov),1e-10));scale[-1]=1
                cov/=scale[:,None]*scale
                c=cov[:ncommon,:ncommon].copy()
                c.flat[::ncommon+1]+=.05
                solver=cho_factor(c,check_finite=False)
                rhs=cov[:ncommon,ncommon:]
                coeff=cho_solve(solver,rhs,check_finite=False)
                tail=cov[ncommon:,ncommon:] -rhs.T@coeff
                normalized=(x[j,:-2]-mu[:-1])/scale[:-1]
                base=mu[-1]+normalized[:,:ncommon]@coeff[:,-1]
                residualized=normalized[:,ncommon:] - normalized[:,:ncommon]@coeff[:,:-1]
                for g,cols in groups.items():
                    if not len(cols):
                        pred[g][j]=base
                        a=coeff[:, -1]/scale[:ncommon]
                        weights[f"{date}_{k}_{g}"]=np.r_[mu[-1]-mu[:ncommon]@a,a].astype("f4")
                        continue
                    sub=tail[np.ix_(cols,cols)].copy()
                    sub.flat[::len(cols)+1]+=.05
                    gain=np.linalg.solve(sub,tail[cols,-1])
                    pred[g][j]=base+residualized[:,cols]@gain
                    selected=np.r_[np.arange(ncommon),ncommon+np.asarray(cols)]
                    a=np.r_[coeff[:,-1]-coeff[:,cols]@gain,gain]/scale[selected]
                    intercept=mu[-1]-mu[selected]@a
                    weights[f"{date}_{k}_{g}"]=np.r_[intercept,a].astype("f4")
                    np.testing.assert_allclose(intercept+x[j[0],selected]@a,pred[g][j[0]],atol=1e-5)
            for g,delta in pred.items():
                for (date,flight),ix in flights.items():
                    e=target[ix].astype('f8')
                    v=e-delta[ix];base_e=e-pred['base'][ix]
                    records.append((fold,date,flight,k+1,g,len(ix),e@e,base_e@base_e,v@v))
                if g in ('base','pred_roll','truth_roll','pred_all','truth_all'):
                    if g not in predsave:
                        predsave[g]=np.empty((len(ids),50),'f4')
                    predsave[g][:,k]=delta
            if k+1 in (1,10,25,50): print(fold,k+1,flush=True)
        np.savez_compressed(HERE/"weights"/f"h2_conditional_fold{fold}.npz",hidden_projection=projection,**weights)
        np.savez_compressed(HERE/'predictions'/f'h2_conditional_fold{fold}.npz',rows=ids,**predsave)
    columns='fold date flight lead arm n raw_sse common_sse sse'.split()
    d=pd.DataFrame(records,columns=columns)
    d.to_parquet(HERE/'results/h2_conditional_flight.parquet',index=False)
    d['horizon']=pd.cut(d.lead,[0,10,25,50],labels=['near','mid','late'])
    g=d.groupby(['arm','date','horizon'],observed=True)[columns[5:]].sum().reset_index()
    g['skill']=1-g.sse/g.raw_sse;g['increment']=1-g.sse/g.common_sse
    g.to_csv(HERE/'results/h2_conditional_dates.csv',index=False)
    total=g.groupby(['arm','horizon'],observed=True)[columns[5:]].sum()
    total['skill']=1-total.sse/total.raw_sse
    total['increment']=1-total.sse/total.common_sse
    total['wins_common']=g.assign(win=g.increment>0).groupby(['arm','horizon'],observed=True).win.sum()
    total.to_csv(HERE/'results/h2_conditional_summary.csv')


if __name__=='__main__':
    main()
