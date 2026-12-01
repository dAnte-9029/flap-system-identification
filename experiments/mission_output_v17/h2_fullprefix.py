"""Direct full-prefix readouts with a width-matched temporal hidden control."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from h2_probe import HERE,V16,AB_PHASE,AUX,data


def main():
    batch,roster=data('train')
    proj=np.linalg.qr(np.random.default_rng(17).normal(size=(32,7)))[0].astype('f4')
    records=[]
    for fold in range(3):
        ar=np.load(V16/'predictions'/f'{AB_PHASE}_fold{fold}.npz')
        rows=ar['rows'];pr=ar['pred'];actual=batch['y'][rows,26:];frame=roster.iloc[rows].reset_index(drop=True)
        hidden=np.load(HERE/'.h2cache'/f'hidden{fold}.npy',mmap_mode='r')
        # Compute sufficient statistics once. Each solve below selects only columns
        # at times <= k, plus the single p target used exclusively as a response.
        blocks={
            'history':np.column_stack([batch['y'][rows,:26].reshape(len(rows),-1),
                         batch['head'][rows].reshape(len(rows),-1),batch['u'][rows,:26].reshape(len(rows),-1),ar['ctx']]),
            'u':batch['u'][rows,26:],'p':pr[:,:,5],'hidden':hidden,'other':pr[:,:,AUX],
            'measured':actual[:,:,AUX],'projected':hidden@proj,
            'residual':actual[:,:,5]-pr[:,:,5], 'one':np.ones((len(rows),1),'f4')}
        col={};start=0
        for name,v in blocks.items():
            dim=np.prod(v.shape[1:]);col[name]=np.arange(start,start+dim).reshape(v.shape[1:]);start+=dim
        x=np.column_stack([v.reshape(len(rows),-1) for v in blocks.values()])
        days=frame.groupby('date').indices
        s={}
        for day,ii in days.items():
            v=x[ii].astype('f8')
            s[day]=v.T@v
        total=sum(s.values());files={}
        for day,j in days.items():
            train=total-s[day];n=train[-1,-1]
            mu=train[:,-1]/n
            cov=train/n-np.outer(mu,mu)
            sd=np.sqrt(np.maximum(np.diag(cov),1e-10))
            cov/=sd[:,None]*sd
            for k in range(50):
                common=np.concatenate([col['history'],col['u'][:k+1].ravel(),col['p'][:k+1],col['hidden'][k]])
                target=col['residual'][k]
                groups={'common':np.array([],dtype=int),'pred7':col['other'][:k+1].ravel(),
                        'true7':col['measured'][:k+1].ravel(),'hidden7':col['projected'][:k+1].ravel(),
                        'pred_roll':col['other'][:k+1,0],'true_roll':col['measured'][:k+1,0]}
                for arm,extra in groups.items():
                    fields=np.r_[common,extra]
                    gram=cov[np.ix_(fields,fields)].copy()
                    gram.flat[::len(fields)+1]+=.05
                    w=cho_solve(cho_factor(gram,check_finite=False),cov[fields,target],check_finite=False)
                    w*=sd[target]/sd[fields]
                    b=mu[target]-mu[fields]@w
                    files[f'{day}_{k}_{arm}']=np.r_[b,w].astype('f4')
                    err=x[j,target].astype('f8')
                    delta=x[np.ix_(j,fields)]@w+b
                    for flight,ix in frame.iloc[j].groupby('flight').indices.items():
                        e=err[ix];z=e-delta[ix]
                        records.append((fold,day,flight,k+1,arm,len(ix),e@e,z@z))
            print(fold,day,flush=True)
        np.savez_compressed(HERE/'weights'/f'h2_fullprefix_fold{fold}.npz',projection=proj,**files)
    d=pd.DataFrame(records,columns='fold date flight lead arm n raw_sse sse'.split())
    d.to_parquet(HERE/'results/h2_fullprefix_flight.parquet',index=False)
    d['horizon']=pd.cut(d.lead,[0,10,25,50],labels=['near','mid','late'])
    days=d.groupby(['arm','date','horizon'],observed=True)[['n','raw_sse','sse']].sum().reset_index()
    common=days[days.arm=='common'][['date','horizon','sse']].rename(columns={'sse':'common_sse'})
    days=days.merge(common,on=['date','horizon']);days['increment']=1-days.sse/days.common_sse
    days.to_csv(HERE/'results/h2_fullprefix_dates.csv',index=False)
    g=days.groupby(['arm','horizon'],observed=True)
    t=g[['sse','raw_sse','common_sse']].sum()
    t['increment']=1-t.sse/t.common_sse;t['skill']=1-t.sse/t.raw_sse
    t['wins']=g.increment.apply(lambda x:(x>0).sum())
    t.to_csv(HERE/'results/h2_fullprefix_summary.csv')


if __name__=='__main__':
    main()
