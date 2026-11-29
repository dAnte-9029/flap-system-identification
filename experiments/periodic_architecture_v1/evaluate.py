"""Flight-balanced validation on exact native timestamps and identical slow labels."""
import argparse
import sys
import numpy as np
import pandas as pd
from common import CACHE,OUT,MODELS,SEEDS,TASKS,HORIZONS,AXES,mean_cycle,dump
from diagnose import beats,powers

def evaluate(pilot=False):
    folder=CACHE/"validation"
    pairs=[(m,s) for m in (["mlp"] if pilot else MODELS) for s in ([17] if pilot else SEEDS)]
    count=len(pairs)+1
    paths={t:np.stack([np.load(OUT/"predictions"/f"{m}_{t}_{s}.npy") for m,s in pairs],axis=2) for t in TASKS}
    win=pd.read_parquet(folder/"windows.parquet")
    # Member axis first in output tables, last column uses the matching origin-persistence path.
    member_names=[*pairs,("persistence",0)]
    metrics=[];bands=[];max_identity=0.;native_counts=[]
    for fid,frame in win.groupby("flight"):
        sums=np.zeros((3,4,2,count,6));freq=np.zeros((4,5,count,6));nbeat=np.zeros((4,2),int)
        nobs=np.zeros((4,2),int); nw=len(frame)
        for trace,df in frame.groupby("trace"):
            with np.load(folder/(trace+".npz")) as resource:
                a={k:resource[k] for k in resource.files}
            for row in df.itertuples():
                dec=row.decision_us*1e-6
                for j,ch in enumerate("vw"):
                    axis=slice(3*j,3*j+3)
                    t=a["t"+ch];lo=t.searchsorted(dec,"right");hi=t.searchsorted(dec+2,"right")
                    sample=slice(lo,hi);tt=t[sample];tau=tt-dec
                    raw=a["raw"+ch][sample];avg=a["avg"+ch][sample];left=a["left"+ch][sample]
                    pos=(tau*50).clip(0,100);kk=pos.astype(int).clip(max=99);mix=(pos-kk)[:,None,None]
                    preds=[]
                    for task in TASKS:
                        traj=paths[task][row.Index,:,:,axis]
                        pred=traj[kk]+mix*(traj[kk+1]-traj[kk])
                        hold=traj[0,0];preds.append(np.concatenate([pred,np.broadcast_to(hold,(len(tt),1,3))],axis=1))
                    # Left support may predate the decision. The prefix contains exclusively
                    # published historical observations. All post-origin motion comes from the rollout.
                    start=max(0,t.searchsorted(left.min(),"right")-1)
                    assert (a["pub"+ch][start:lo]<=dec+1e-12).all()
                    historical=a["raw"+ch][start:lo]
                    prefix=np.broadcast_to(historical[:,None,:],(len(historical),count,3))
                    full=np.concatenate((prefix,preds[0]),axis=0)
                    # Prefix means are discarded. The future rows use the original native left edges.
                    edges=np.r_[t[start:lo],left]; clock=t[start:hi]
                    filtered=mean_cycle(clock,full.reshape(len(clock),-1),edges)[lo-start:].reshape(len(tt),count,3)
                    identity=mean_cycle(clock,a["raw"+ch][start:hi],edges)[lo-start:]
                    max_identity=max(max_identity,np.max(abs(identity-avg)))
                    errors=np.stack([preds[0]-raw[:,None],preds[1]-avg[:,None],filtered-avg[:,None]])
                    sq=errors**2
                    for h,H in enumerate(HORIZONS):
                        ok=tau<=H+1e-10;end=np.argmin(abs(tau-H))
                        if abs(tau[end]-H)>.01201:raise ValueError("endpoint outside native tolerance")
                        sums[:,h,0,:,axis]+=sq[:,ok].mean(1)
                        sums[:,h,1,:,axis]+=sq[:,end]
                        nobs[h,j]+=ok.sum()
                    byh=np.zeros((4,5,count,3));num=np.zeros(4,int)
                    for sl,w,q in beats(tt,a["phi"+ch][sample]):
                        # Include fully observed cycles only. Require the right crossing inside the horizon.
                        band=powers(errors[0,sl],w,q)
                        for h,H in enumerate(HORIZONS):
                            if tau[sl.stop]<=H+1e-10:
                                byh[h]+=band;num[h]+=1
                    for h in np.flatnonzero(num):
                        freq[h,:,:,axis]+=byh[h]/num[h];nbeat[h,j]+=1
        sums/=nw
        for i,(model,seed) in enumerate(member_names):
            for k,task in enumerate(("RAW","AVG","RAW_to_AVG")):
                for h,H in enumerate(HORIZONS):
                    for e,scope in enumerate(("full","endpoint")):
                        metrics.append(dict(flight=fid,model=model,seed=seed,path=task,horizon=H,scope=scope,windows=nw,**dict(zip(AXES,sums[k,h,e,i]))))
            for h,H in enumerate(HORIZONS):
                for j,ch in enumerate("vw"):
                    if not nbeat[h,j]:continue
                    for b,label in enumerate(("trend","h1","h2","h3","remaining")):
                        for k in range(3*j,3*j+3):
                            bands.append(dict(flight=fid,model=model,seed=seed,horizon=H,axis=AXES[k],band=label,windows=int(nbeat[h,j]),mse=freq[h,b,i,k]/nbeat[h,j]))
        for h,H in enumerate(HORIZONS):
            native_counts.append(dict(flight=fid,horizon=H,windows=nw,velocity_points=int(nobs[h,0]),rate_points=int(nobs[h,1]),spectral_windows_v=int(nbeat[h,0]),spectral_windows_w=int(nbeat[h,1])))
    assert max_identity<2e-6
    directory=OUT/"pilot" if pilot else OUT
    directory.mkdir(exist_ok=True)
    metrics=pd.DataFrame(metrics)
    assert np.isfinite(metrics[AXES]).all().all() and (metrics[AXES]>=0).all().all()
    metrics.to_parquet(directory/"flight_mse.parquet",index=False)
    pd.DataFrame(bands).to_parquet(directory/"flight_bands.parquet",index=False)
    pd.DataFrame(native_counts).to_csv(directory/"native_support.csv",index=False)
    dump(directory/"evaluation_check.json",dict(members=2*len(pairs),max_same_operator_identity_error=float(max_identity),paired_windows=len(win),flights=win.flight.nunique(),native_endpoints_tolerance_s=.012))
    print("frozen evaluation",directory,len(metrics),max_identity,flush=True)
if __name__=="__main__":evaluate("--pilot" in sys.argv)
