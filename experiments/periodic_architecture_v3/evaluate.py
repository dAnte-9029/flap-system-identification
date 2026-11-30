import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from study import *
from forecast import pathfile
from score import filtered_prediction, trajectory

MEASURES=[(kind,0.,h) for kind in ("full","endpoint") for h in HORIZONS]
MEASURES += [("interval",l,h) for l,h in zip([0.,.2,.5,1.],HORIZONS)]
MEASURES += [("cache_boundary",.4,.6),("cache_boundary",.6,.8)]

def evaluate(stage,epoch,*,training_steps=None,prediction_file=pathfile,destination=None,compare_phase_ii_best=True,
             member_pairs=None,native_dir=None,period_file=None):
    c=stage in ("II","C")
    sizes=training_steps if training_steps is not None else ((25,50,100) if stage=="C" else (25,))
    pairs=member_pairs if member_pairs is not None else [(m,s,n) for m in MODELS for s in SEEDS for n in sizes]
    arms=list(MAPPING) if c else ["D1","D2"]
    paths={arm:np.stack([np.load(prediction_file(stage,epoch,m,arm,s,n)) for m,s,n in pairs],axis=2) for arm in arms}
    native_dir=native_dir or CACHE/"validation"
    ids=pd.read_parquet(native_dir/"windows.parquet")
    info=pd.read_parquet(period_file or V2/"results/validation_history_support.parquet")
    np.testing.assert_array_equal(ids.window,info.window);rows=[];support=[];maxerr=0.
    for flight,frame in ids.groupby("flight"):
        sums={};counts=defaultdict(lambda:np.zeros(2,int));points=defaultdict(lambda:np.zeros(2,int))
        for trace,group in frame.groupby("trace"):
            with np.load(native_dir/(trace+".npz")) as z:data={k:z[k] for k in z.files}
            for row in group.itertuples():
                i=row.Index;dec=row.decision_us*1e-6
                for j,ch in enumerate("vw"):
                    t=data["t"+ch];raw=data["raw"+ch];avg=data["avg"+ch]
                    lo=t.searchsorted(dec,"right");hi=t.searchsorted(dec+2,"right")
                    tt=t[lo:hi];tau=tt-dec;pos=(tau*50).clip(0,100)
                    pr={a:trajectory(paths[a],i,j,pos) for a in arms}
                    axis=slice(3*j,3*j+3)
                    hold=paths["C3" if c else "D1"][i,0,:1,axis][None]
                    windows=[]
                    for kind,l,h in MEASURES:
                        if kind=="endpoint":
                            k=np.argmin(abs(tau-h));assert abs(tau[k]-h)<=.01201
                            windows.append(np.array([k]))
                        else:windows.append(np.flatnonzero((tau>l)&(tau<=h+1e-10)))
                    def add(variant,truth,values,valid=None):
                        sq={key:(pred-target[:,None,:])**2 for key,(pred,target) in values.items()}
                        sq["slow_hold"]=(hold-truth[:,None,:])**2
                        for (scope,l,h),indices in zip(MEASURES,windows):
                            used=indices if valid is None else indices[valid[indices]]
                            if not len(used):continue
                            k=(variant,scope,l,h)
                            counts[k][j]+=1;points[k][j]+=len(used)
                            for name,x in sq.items():
                                key=(name,*k)
                                if key not in sums:sums[key]=np.zeros((x.shape[1],6))
                                sums[key][:,axis]+=x[used].mean(0)
                    y=avg[lo:hi];x=raw[lo:hi]
                    if not c:
                        add("moving",y,{a:(pr[a],y) for a in arms});continue
                    left=data["left"+ch][lo:hi];pub=data["pub"+ch];allok=np.ones(len(tt),bool)
                    fil,observed=filtered_prediction(t,raw,left,lo,hi,pr["C1"],dec,pub,allok)
                    maxerr=max(maxerr,float(abs(observed-y).max()))
                    cm={"C1_avg":(fil,y),"C2":(pr["C2"],y),"C3":(pr["C3"],y)}
                    add("moving",y,{**cm,"C1_raw":(pr["C1"],x),"raw_hold":(paths["C1"][i,0,:1,axis][None],x)})
                    add("post_only",y,cm,t.searchsorted(left,"right")-1>=lo)
                    if info.period_valid.iat[i]:
                        fixed=tt-info.known_period.iat[i]
                        ok=(np.arange(lo,hi)-t.searchsorted(fixed,"left")+1>=4)&(fixed>=t[0])
                        if ok.any():
                            ff,fy=filtered_prediction(t,raw,fixed,lo,hi,pr["C1"],dec,pub,ok)
                            for variant,target in (("known_period",fy),("known_readout",y)):
                                add(variant,target,{"C1_avg":(ff,target),"C2":(pr["C2"],target),"C3":(pr["C3"],target)},ok)
        for k,den in counts.items():
            var,scope,l,h=k
            support.append(dict(flight=flight,variant=var,scope=scope,start=l,horizon=h,windows_v=den[0],windows_w=den[1],points_v=points[k][0],points_w=points[k][1]))
        for key,values in sums.items():
            name,var,scope,l,h=key
            denom=np.repeat(counts[key[1:]],3)
            mse=np.divide(values,denom,out=np.full_like(values,np.nan),where=denom>0)
            labels=[("persistence",0,0)] if name.endswith("hold") else pairs
            for (m,s,n),v in zip(labels,mse):
                rows.append(dict(flight=flight,path=name,model=m,seed=s,train_steps=n,variant=var,scope=scope,start=l,horizon=h,**dict(zip(AXES,v))))
    dest=destination or OUT/f"{stage}_{epoch}";dest.mkdir(exist_ok=True);df=pd.DataFrame(rows)
    df.to_parquet(dest/"flight_mse.parquet",index=False);pd.DataFrame(support).to_csv(dest/"support.csv",index=False)
    assert maxerr<2e-6
    if compare_phase_ii_best and c and epoch==144:
        keys=["flight","model","seed","scope","start","horizon","variant"]
        for path,oldstage,oldpath in [("C1_raw","A","RAW"),("C1_avg","A","RAW_to_AVG"),("C2","B","B1"),("C3","A","AVG")]:
            ref=pd.read_parquet(V2/f"results/{oldstage}/flight_mse.parquet")
            ref=ref[(ref.path==oldpath)&ref.model.isin(MODELS)].set_index(keys)[AXES].sort_index()
            subset=df[(df.path==path)&(df.train_steps==25)].set_index(keys)[AXES]
            assert ref.index.is_unique and subset.index.is_unique
            np.testing.assert_allclose(subset.loc[ref.index],ref,atol=2e-10,rtol=2e-8)
    dump(dest/"verification.json",dict(flights=ids.flight.nunique(),windows=len(ids),rows=len(df),raw_to_avg_identity=maxerr))
if __name__=="__main__":evaluate(sys.argv[1],int(sys.argv[2]))
