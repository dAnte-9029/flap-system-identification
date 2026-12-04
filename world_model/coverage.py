"""Support for naturally held references and factual command changes on Mission development."""
import torch
import numpy as np
import pandas as pd
from frozen import load,rollout
from mission_windows import AX,OUT,ARCH,collect

def main():
    r,b=collect('dev',50)
    u=b['u'][:,26:]
    us=np.load(ARCH/'train_u.npy',mmap_mode='r')[:,26].std(0)
    m=load('Full',17).cuda()
    counts=[]; errors=[]; events=[]
    for q in [5,10,25]:
        # First whole block and complete 1 s blockwise-hold episode.
        center=np.repeat(u[:,::q],q,axis=1)
        delta=(abs(u-center)/us).max(2)
        for n in [q,50]:
            span=delta[:,:n].max(1)
            for date,g in r.groupby('date'):
                v=g.index
                counts.append([date,q*20,n*20,len(v),int((span[v]<=.1).sum()),int((span[v]==0).sum()),r.loc[v[span[v]<=.1],'flight'].nunique()])
            chosen=[]
            for _,g in r[span<=.1].sort_values('t_us').groupby('flight'):
                j=g.index.to_numpy()
                chosen.extend(j[np.linspace(0,len(j)-1,min(4,len(j)),dtype=int)])
            if not chosen: continue
            ids=np.array(chosen)
            sub={k:a[ids] for k,a in b.items()}
            yp=rollout(m,sub,q,n,dev='cuda')[0][:,-1]
            yh=rollout(m,sub,q,n,held=True,dev='cuda')[0][:,-1]
            gt=sub['y'][:,25+n]
            for date,g in r.loc[ids].reset_index(drop=True).groupby('date'):
                v=g.index
                pairs=[('factual_error',yp[v]-gt[v]),('held_minus_factual',yh[v]-yp[v])]
                exact=v[span[ids[v]]==0]
                if len(exact):pairs.append(('exact_hold_error',yh[exact]-gt[exact]))
                for kind,d in pairs:
                    errors.append([date,q*20,n*20,kind,len(d),*np.sqrt((d**2).mean(0))])
    # Distinct changes in each coordinate, all counts include overlapping original windows.
    du=(u[:,:10].mean(1)-b['u'][:,25])/us
    for c,ch in enumerate(['roll','pitch','thrust']):
        others=np.max(abs(np.delete(du,c,axis=1)),axis=1)
        for sign in [-1,1]:
            for date,g in r.groupby('date'):
                j=g.index[(sign*du[g.index,c]>.1)]
                ix=j[others[j]<=.1]
                d=b['y'][ix,35]-b['y'][ix,25]
                events.append([ch,sign,date,len(g),len(j),len(ix),r.loc[ix,'flight'].nunique(),*(d.mean(0) if len(ix) else np.full(8,np.nan))])
    pd.DataFrame(counts,columns=['date','block_ms','ms','windows','near','exact','flights_near']).to_csv(OUT/'natural_hold_coverage.csv',index=False)
    pd.DataFrame(errors,columns=['date','block_ms','ms','metric','n',*AX]).to_csv(OUT/'natural_hold_checks.csv',index=False)
    pd.DataFrame(events,columns=['channel','sign','date','windows','change','isolated','flights_isolated',*AX]).to_csv(OUT/'changes.csv',index=False)
if __name__=='__main__': main()
