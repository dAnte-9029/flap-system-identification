"""Common native points and paired windows for primary, extrapolation and clock-sensitivity scores."""
import json
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from protocol import *
from diagnose import powers,beats

PAIRS=[(m,s) for m in MODELS for s in SEEDS]
MEASURES=[(scope,0.,h) for scope in ("full","endpoint") for h in HORIZONS]+[("interval",.5,1.),("interval",1.,2.)]

def trajectory(path,w,j,pos):
    k=pos.astype(int).clip(max=99)
    pts=path[w,:,:,3*j:3*j+3]
    return pts[k]+(pos-k)[:,None,None]*(pts[k+1]-pts[k])

def filtered_prediction(t,x,left,lo,hi,rawpred,dec,pub,valid):
    # Only pre-decision values can enter the prefix; no observation after origin enters a prediction.
    left=np.where(valid,left,t[lo:hi]-.01)
    start=max(0,t.searchsorted(left.min(),"right")-1)
    start=min(start,lo)
    assert (pub[start:lo]<=dec+1e-12).all()
    hist=np.broadcast_to(x[start:lo,None,:],(lo-start,rawpred.shape[1],3))
    # Include a truth column to verify/apply exactly the same quadrature.
    future=np.concatenate([rawpred,x[lo:hi,None,:]],axis=1)
    pre=np.concatenate([hist,x[start:lo,None,:]],axis=1)
    combined=np.concatenate([pre,future])
    clock=t[start:hi];edges=np.r_[t[start:lo],left]
    means=mean_cycle(clock,combined.reshape(len(clock),-1),edges)[lo-start:].reshape(future.shape)
    return means[:,:-1,:],means[:,-1,:]

def evaluate(stage):
    a=stage in ("A","I","A24")
    directory=ORIGINAL/"predictions" if stage=="I" else OUT/"predictions"/stage
    arms=["RAW","AVG"] if a else ["B1","AVG"]
    paths={arm:np.stack([np.load(directory/f"{m}_{arm}_{s}.npy") for m,s in PAIRS],axis=2) for arm in arms}
    ids=pd.read_parquet(CACHE/"validation/windows.parquet")
    info=pd.read_parquet(OUT/"validation_history_support.parquet")
    np.testing.assert_array_equal(ids.window,info.window)
    rows=[];support_rows=[];frequency_rows=[];identity=0.
    for f,fg in ids.groupby("flight"):
        sums={};counts=defaultdict(lambda:np.zeros(2,dtype=int));points=defaultdict(lambda:np.zeros(2,dtype=int))
        band_sum=np.zeros((4,5,len(PAIRS)+1,6));band_count=np.zeros((4,2),int)
        for trace,wins in fg.groupby("trace"):
            with np.load(CACHE/"validation"/(trace+".npz")) as z: data={k:z[k] for k in z.files}
            for row in wins.itertuples():
                ix=row.Index;dec=row.decision_us*1e-6
                for j,ch in enumerate("vw"):
                    t=data["t"+ch];x=data["raw"+ch];y=data["avg"+ch]
                    lo=t.searchsorted(dec,"right");hi=t.searchsorted(dec+2,"right");tt=t[lo:hi];tau=tt-dec
                    pos=(tau*50).clip(0,100);allpts=np.ones(len(tt),bool)
                    pred={arm:trajectory(paths[arm],ix,j,pos) for arm in arms}
                    axis=slice(3*j,3*j+3)
                    yavg=y[lo:hi];yraw=x[lo:hi]
                    slow_hold=np.broadcast_to(paths["AVG"][ix,0,:1,axis],(len(tt),1,3))
                    def add(variant,results,valid):
                        errors={name:(pr-truth[:,None,:])**2 for name,(pr,truth) in results.items()}
                        for scope,l,h in MEASURES:
                            interval=(tau>l)&(tau<=h+1e-10)
                            if scope=="endpoint":
                                end=int(np.argmin(abs(tau-h)))
                                if abs(tau[end]-h)>.01201:raise ValueError("native endpoint mismatch")
                                if not valid[end]:continue
                                use=slice(end,end+1);n_native=1
                            else:
                                use=valid&interval;n_native=int(use.sum())
                                if not n_native:continue
                            key=(variant,scope,l,h)
                            counts[key][j]+=1;points[key][j]+=n_native
                            for name,sq in errors.items():
                                k=(name,*key)
                                if k not in sums:sums[k]=np.zeros((sq.shape[1],6))
                                sums[k][:,axis]+=sq[use].mean(0)
                    if not a:
                        add("moving",{"B1":(pred["B1"],yavg),"B2":(pred["AVG"],yavg),"slow_hold":(slow_hold,yavg)},allpts)
                        continue
                    raw_hold=np.broadcast_to(paths["RAW"][ix,0,:1,axis],(len(tt),1,3))
                    rawpred=np.concatenate([pred["RAW"],raw_hold],axis=1)
                    left=data["left"+ch][lo:hi];pub=data["pub"+ch]
                    fil,truth=filtered_prediction(t,x,left,lo,hi,rawpred,dec,pub,allpts)
                    identity=max(identity,float(np.abs(truth-yavg).max()))
                    main={"RAW_to_AVG":(fil[:,:-1],yavg),"AVG":(pred["AVG"],yavg),"slow_hold":(slow_hold,yavg)}
                    add("moving",{**main,"RAW":(pred["RAW"],yraw),"raw_hold":(raw_hold,yraw)},allpts)
                    if stage=="A24":continue
                    wholly_predicted=t.searchsorted(left,"right")-1>=lo
                    add("post_only",main,wholly_predicted)
                    if info.period_valid.iat[ix]:
                        fixed=tt-info.known_period.iat[ix]
                        enough=(np.arange(lo,hi)-t.searchsorted(fixed,"left")+1>=4)&(fixed>=t[0])
                        if enough.any():
                            ff,fy=filtered_prediction(t,x,fixed,lo,hi,rawpred,dec,pub,enough)
                            for variant,label in [("known_period",fy),("known_readout",yavg)]:
                                add(variant,{"RAW_to_AVG":(ff[:,:-1],label),"AVG":(pred["AVG"],label),"slow_hold":(slow_hold,label)},enough)
                    if stage=="A":
                        by_h=np.zeros((4,5,len(PAIRS)+1,3));num=np.zeros(4,int)
                        for sl,ww,q in beats(tt,data["phi"+ch][lo:hi]):
                            energies=powers(rawpred[sl]-yraw[sl,None,:],ww,q)
                            hit=tau[sl.stop]<=np.asarray(HORIZONS)+1e-10
                            by_h[hit]+=energies;num[hit]+=1
                        for h in np.flatnonzero(num):
                            band_sum[h,:,:,axis]+=by_h[h]/num[h];band_count[h,j]+=1
        for key,den in counts.items():
            var,scope,l,h=key
            support_rows.append(dict(flight=f,variant=var,scope=scope,start=l,horizon=h,windows_v=den[0],windows_w=den[1],points_v=points[key][0],points_w=points[key][1]))
        for k,v in sums.items():
            name,var,scope,l,h=k;den=counts[k[1:]]
            den=np.repeat(den,3);val=np.divide(v,den,out=np.full_like(v,np.nan),where=den>0)
            pairs=[("persistence",0)] if name.endswith("_hold") else PAIRS
            for (m,s),axes in zip(pairs,val):
                rows.append(dict(flight=f,variant=var,path=name,scope=scope,start=l,horizon=h,model=m,seed=s,**dict(zip(AXES,axes))))
        if stage=="A":
            for h,H in enumerate(HORIZONS):
                for j,ch in enumerate("vw"):
                    if not band_count[h,j]:continue
                    for b,label in enumerate(("trend","h1","h2","h3","remaining")):
                        for i,(m,seed) in enumerate(PAIRS+[("persistence",0)]):
                            for ax in range(3*j,3*j+3):
                                frequency_rows.append(dict(flight=f,horizon=H,axis=AXES[ax],band=label,model=m,seed=seed,mse=band_sum[h,b,i,ax]/band_count[h,j],windows=band_count[h,j]))
    assert identity<2e-6
    out=OUT/stage;out.mkdir(exist_ok=True)
    result=pd.DataFrame(rows);result.to_parquet(out/"flight_mse.parquet",index=False)
    pd.DataFrame(support_rows).to_csv(out/"support.csv",index=False)
    if frequency_rows:pd.DataFrame(frequency_rows).to_parquet(out/"flight_bands.parquet",index=False)
    if stage=="I":
        prior=pd.read_parquet(LEGACY/"results/flight_mse.parquet")
        old=prior[(prior.model!="persistence")&prior.scope.isin(["full","endpoint"])]
        keys=["flight","model","seed","path","scope","horizon"]
        new=result[(result.variant=="moving")&(result.model!="persistence")&(result.scope!="interval")]
        assert len(old)==len(new)
        np.testing.assert_allclose(old.set_index(keys).sort_index()[AXES],new.set_index(keys).sort_index()[AXES],rtol=2e-9,atol=2e-11)
    dump(out/"check.json",dict(stage=stage,windows=len(ids),flights=ids.flight.nunique(),moving_target_identity_error=identity,rows=len(rows)))
if __name__=="__main__":evaluate(sys.argv[1])
