"""Nested projections on complete measured cycles of the native V8 forecasts."""
from pathlib import Path
import sys
import json
import itertools
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
V8=OUT.parents[1]/"periodic_architecture_v8"
sys.path.insert(0,str(V8))
from decomposition import population,members,predictions,trajectory,filtered_prediction,AXES

NAMES=["slow","fixed","between","higher","remainder"]
PAIRS=list(itertools.combinations(range(5),2))
METRICS=["total",*NAMES,*[NAMES[i]+"_x_"+NAMES[j] for i,j in PAIRS]]
TAU=2*np.pi


def design(phase,order):
    angle=phase[:,None]*np.arange(1,order+1)
    return np.stack((np.cos(angle),np.sin(angle)),axis=-1).reshape(len(phase),2*order)


def supported(phi,time,left,right,t0):
    duration=right-left
    grid_count=int(np.ceil((right-t0)*50)-np.ceil((left-t0)*50))
    n=len(phi)
    if n<2:return 0
    native_rate=1/np.median(np.diff(time))
    max_step=max(np.diff(np.r_[np.floor(phi[0]/TAU)*TAU,phi,(np.floor(phi[0]/TAU)+1)*TAU]))
    upper=min((min(n,grid_count)-4)//2,int(np.floor(min(native_rate,50)*duration/2)))
    for k in range(upper,0,-1):
        if k/duration>=min(native_rate,50)/2 or k*max_step>=np.pi:continue
        mat=design(phi,k)
        if np.linalg.matrix_rank(mat)==2*k and np.linalg.cond(mat)<=30:return k
    return 0


def fit(mat,y):
    c=np.linalg.lstsq(mat,y,rcond=None)[0]
    return mat@c,c


def beats(phi,time,t0):
    edges=np.arange(np.ceil(phi[0]/TAU),np.floor(phi[-1]/TAU)+1,dtype=int)
    times=np.interp(edges*TAU,phi,time)
    result=[]
    for i,e in enumerate(edges[:-1]):
        ix=np.flatnonzero((phi>=e*TAU)&(phi<(e+1)*TAU))
        order=supported(phi[ix],time[ix],times[i],times[i+1],t0)
        result.append((e,ix,order,times[i+1]-times[i]))
    return result


def cv_gain(p,signals,accepted):
    # Hold alternate native samples out of every beat, in both directions.
    blocks=[]
    for cycle,ix,_,_ in accepted:
        X=design(p[ix],3)
        if any(len(part)<8 or np.linalg.cond(part)>30 for part in (X[::2],X[1::2])):continue
        blocks.append((X,signals[ix].reshape(len(ix),-1)))
    if len(blocks)<2:return None
    gain=np.zeros(48)
    n=0
    for fold in (0,1):
        global_x=np.concatenate([x[fold::2] for x,y in blocks])
        global_y=np.concatenate([y[fold::2] for x,y in blocks])
        c=fit(global_x,global_y)[1]
        for x,y in blocks:
            xtrain,ytrain=x[fold::2],y[fold::2]
            test=x[1-fold::2]
            obs=y[1-fold::2]
            fixed=test@c-obs
            varying=test@fit(xtrain,ytrain)[1]-obs
            gain+=(fixed**2-varying**2).sum(0)
            n+=len(test)
    return gain.reshape(16,3)/n


def split(p,signals,slow,accepted,k):
    ix=np.concatenate([b[1] for b in accepted])
    yy=signals[ix].reshape(len(ix),-1)
    fixed=fit(design(p[ix],k),yy)[0]
    varying=[];high=[];coefs=[]
    for cycle,sub,order,period in accepted:
        y=signals[sub].reshape(len(sub),-1)
        mat=design(p[sub],order)
        local,c=fit(mat[:,:2*k],y)
        extra,cc=fit(mat,y) if order>k else (local,c)
        varying.append(local);high.append(extra);coefs.append((cycle,order,period,c,cc))
    varying=np.concatenate(varying)
    high=np.concatenate(high)
    components=[slow[ix],*[x.reshape(-1,16,3) for x in (fixed,varying-fixed,high-varying,yy-high)]]
    errors=[c[:,1:]-c[:,:1] for c in components]
    raw=(slow[ix]+signals[ix])
    total=raw[:,1:]-raw[:,:1]
    np.testing.assert_allclose(sum(errors),total,atol=1e-11,rtol=1e-11)
    terms=[e**2 for e in errors]+[2*errors[i]*errors[j] for i,j in PAIRS]
    mse=np.stack([(total**2).mean(0)]+[x.mean(0) for x in terms],axis=-1)
    discrepancy=float(np.max(abs(mse[:,:,0]-mse[:,:,1:].sum(-1))))
    assert discrepancy<=1e-10
    energies=np.stack([np.mean(c[:,0]**2,0) for c in components],axis=-1)
    return mse,energies,coefs,discrepancy


def run(pop,smoke=False):
    models=members().query("arm=='C1' and train_steps==100")
    assert len(models)==15
    native,_,_=population(pop)
    windows=pd.read_parquet(native/"windows.parquet")
    paths=np.stack([np.load(predictions(pop,r.extra)/(r.id+".npy")) for r in models.itertuples()],axis=2)
    directory=OUT/pop
    directory.mkdir(exist_ok=True)
    records=[];truth=[];screen=[];cvs=[];max_error=0
    for fi,(flight,group) in enumerate(windows.groupby("flight",sort=True)):
        coeffs=[]
        for trace,rows in group.groupby("trace"):
            with np.load(native/(trace+".npz")) as z:data=dict(z)
            for row in rows.itertuples():
                t0=row.decision_us*1e-6
                for j,ch in enumerate("vw"):
                    clock=data["t"+ch]
                    lo,hi=clock.searchsorted([t0,t0+2],"right")
                    time=clock[lo:hi];p=data["phi"+ch][lo:hi]
                    assert np.all(np.diff(p)>0) and np.all(data["good"+ch][lo:hi])
                    allbeats=beats(p,time,t0)
                    primary=[b for b in allbeats if b[2]>=3]
                    for cycle,ix,order,period in allbeats:
                        screen.append((flight,trace,row.window,ch,cycle,len(ix),period,order,len(primary)>=2))
                    if len(primary)<2:continue
                    raw=data["raw"+ch]
                    pred=trajectory(paths,row.Index,j,((time-t0)*50).clip(0,100))
                    avg,measured=filtered_prediction(clock,raw,data["left"+ch][lo:hi],lo,hi,pred,t0,data["pub"+ch],np.ones(len(p),bool))
                    np.testing.assert_allclose(measured,data["avg"+ch][lo:hi],atol=2e-6)
                    slow=np.concatenate([measured[:,None],avg],axis=1)
                    signals=np.concatenate([raw[lo:hi,None],pred],axis=1)-slow
                    cv=cv_gain(p,signals,primary)
                    if cv is not None:cvs.append((flight,row.window,j,cv))
                    high_set=[b for b in primary if b[2]>3]
                    for variant,k,used in (("primary",3,primary),("low2",2,primary),("high_support",3,high_set)):
                        if len(used)<2:continue
                        mse,energy,co,err=split(p,signals,slow,used,k)
                        max_error=max(max_error,err)
                        records.append((flight,row.window,j,variant,mse))
                        truth.append((flight,row.window,j,variant,energy))
                        if variant!="primary":continue
                        for cycle,order,period,c,cc in co:
                            coeffs.append((trace,row.window,ch,cycle,order,period,c.ravel().astype("f"),cc.ravel().astype("f")))
                        if row.Index==0:
                            import matplotlib.pyplot as plt
                            sub=2 if ch=="v" else 1
                            fig,axs=plt.subplots(3,1,figsize=(8,8),layout="constrained")
                            selected=[(0,"observed")]+[(m+1,r.model) for m,r in enumerate(models.itertuples()) if r.seed==17 and r.model in ("tcn","transformer")]
                            for index,name in selected:
                                for _,ix,_,_ in used:
                                    axs[0].plot(time[ix]-t0,(signals+slow)[ix,index,sub],color={"tcn":"C0","transformer":"C1","observed":"black"}[name],label=name if ix is used[0][1] else None)
                                arr=np.stack([b[3].reshape(3,2,16,3)[1,:,index,sub] for b in co])
                                axs[1].plot([b[0] for b in co],np.linalg.norm(arr,axis=1),".-",label=name)
                                axs[2].plot([b[0] for b in co],np.rad2deg(np.arctan2(arr[:,1],arr[:,0])),".",label=name)
                            axs[0].set(xlabel="Forecast time (s)",ylabel=AXES[3*j+sub])
                            axs[1].set(ylabel="Order 2 amplitude",xlabel="Encoder cycle")
                            axs[2].set(ylabel="Order 2 phase (deg)",xlabel="Encoder cycle")
                            axs[0].legend()
                            fig.savefig(directory/f"{ch}_waveform.pdf")
                            plt.close(fig)
                if smoke:
                    print("small-window pass",pop,row.window,"max closure",max_error)
                    return
        pd.DataFrame(coeffs,columns=["trace","window","channel","cycle","order","period","B_coeff","C_coeff"]).to_parquet(directory/f"coeff_{fi:02}.parquet",compression="zstd",index=False)
    def write_blocks():
        frames=[];energy=[];crossval=[]
        for j in range(2):
            selected=[r for r in records if r[2]==j]
            keys=pd.DataFrame([(r[0],r[1],r[3]) for r in selected],columns=["flight","window","variant"])
            arr=np.stack([r[4] for r in selected])
            en=np.stack([r[4] for r in truth if r[2]==j])
            for a in range(3):
                axis=AXES[3*j+a]
                energy.append(pd.concat([keys.assign(axis=axis),pd.DataFrame(en[:,a],columns=NAMES)],axis=1))
                for m,member in enumerate(models.itertuples()):
                    frame=keys.assign(axis=axis,model=member.model,seed=member.seed)
                    frames.append(pd.concat([frame,pd.DataFrame(arr[:,m,a],columns=METRICS)],axis=1))
            g=[r for r in cvs if r[2]==j]
            if g:
                key=pd.DataFrame([(r[0],r[1]) for r in g],columns=["flight","window"])
                vals=np.stack([r[3] for r in g])
                for a in range(3):
                    crossval.append(pd.concat([key.assign(axis=AXES[3*j+a]),pd.DataFrame(vals[:,:,a],columns=["observed",*models.id])],axis=1))
        df=pd.concat(frames,ignore_index=True)
        # Partition the released window measurements by variant for convenient access.
        for variant,g in df.groupby("variant"):
            g.to_parquet(directory/f"windows_{variant}.parquet",compression="zstd",index=False)
        pd.concat(energy).to_parquet(directory/"truth.parquet",compression="zstd",index=False)
        pd.concat(crossval).to_parquet(directory/"crossfit.parquet",compression="zstd",index=False)
    write_blocks()
    pd.DataFrame(screen,columns=["flight","trace","window","channel","cycle","samples","period","max_order","window_has_two_order3"]).to_parquet(directory/"screen.parquet",compression="zstd",index=False)
    print(pop,"admission checked",len(screen),"beat occurrences; maximum closure",max_error,flush=True)


if __name__=="__main__":run(sys.argv[1],len(sys.argv)>2)
