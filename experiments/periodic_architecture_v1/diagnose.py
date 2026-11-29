"""Native-clock harmonic projections, controlled component injection and event diagnostics."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import lombscargle
from common import CACHE,OUT,AXES,mean_cycle,ranges,dump

def beats(t,phi):
    cycle=np.floor(phi/(2*np.pi)).astype(int)
    cuts=np.flatnonzero(np.diff(cycle)!=0)+1
    for l,h in zip(cuts[:-1],cuts[1:]):
        if h-l<10 or cycle[h]-cycle[l]!=1:continue
        tt=t[l:h];p=phi[l:h];c=cycle[l]*2*np.pi
        lo=np.interp(c,phi[l-1:l+1],t[l-1:l+1]);hi=np.interp(c+2*np.pi,phi[h-1:h+1],t[h-1:h+1])
        if np.max(np.diff(np.r_[c,p,c+2*np.pi]))>=np.pi/3:continue
        weight=np.diff(np.r_[lo,(tt[:-1]+tt[1:])*.5,hi])/(hi-lo)
        X=np.column_stack([np.ones(len(p)),(tt-tt.mean())/(hi-lo),*[f(k*p) for k in (1,2,3) for f in (np.cos,np.sin)]])
        design=X*np.sqrt(weight[:,None])
        if np.linalg.cond(design)>=100:continue
        yield slice(l,h),weight,np.linalg.qr(design)[0]

def powers(x,w,q):
    # x [points,...], adapt the ordered QR decomposition from failure_analysis/models/score.py
    z=x.reshape(len(w),-1)*np.sqrt(w[:,None]);coef=q.T@z
    power=np.vstack([(coef.reshape(4,2,-1)**2).sum(1),((z-q@coef)**2).sum(0)])
    np.testing.assert_allclose(power.sum(0),np.square(z).sum(0),rtol=2e-6,atol=1e-8)
    return power.reshape(5,*x.shape[1:])

def diagnostic():
    folder=CACHE/"validation"
    ids=pd.read_parquet(folder/"windows.parquet");cmd=np.load(folder/"u.npy",mmap_mode="r")
    fig,axs=plt.subplots(3,4,figsize=(15,8),layout="constrained")
    harmonic=[];injection=[];event=[];sampling=[]
    for ni,(fid,members) in enumerate(ids.groupby("flight",sort=True)):
        # One origin per flight selected by the largest recorded 0.2 s command change,
        # temporally anchored on its largest changed channel. Motion is never used to select it.
        u=cmd[members.index];change=np.abs(u[:,20:70]-u[:,10:60])
        i,event_step,k=np.unravel_index(change.argmax(),change.shape)
        ev=members.iloc[i];et=ev.decision_us*1e-6+(event_step+20)*.02
        for trace,windows in members.groupby("trace"):
            with np.load(folder/(trace+".npz")) as a:
                for ch,axes in zip("vw",(AXES[:3],AXES[3:])):
                    t,raw,avg,phi,left,ok=[a[k+ch] for k in ("t","raw","avg","phi","left","good")]
                    for start,stop in ranges(ok):
                        tt=t[start:stop];x=raw[start:stop];y=avg[start:stop];p=phi[start:stop]
                        if len(tt)<10 or tt[-1]-tt[0]<2:continue
                        sampling.append([fid,ch,len(tt),1/np.median(np.diff(tt)),np.median(1/(tt-left[start:stop]))])
                        for sl,ww,q in beats(tt,p):
                            pw=powers(np.stack((x[sl],y[sl]),axis=1),ww,q)
                            harmonic.append([fid,ch,pw])
                        # Apply the same linear operator to injected components, adapting the
                        # varying harmonic waveform and 200 ms sine-squared pulse from separation/run.py.
                        for stride in (1,2,5):
                            ix=np.arange(start,stop,stride);time=t[ix];phase=phi[ix];low=left[ix]
                            mid=time[len(time)//2]
                            d=time-mid
                            signal=np.column_stack([np.sin(phase),np.sin(2*phase+.4),np.cos(3*phase-.2),
                                (.5+np.clip(d/.5,0,1))*(np.sin(phase)+.35*np.sin(2*phase+.4)+.2*np.cos(3*phase-.2)),
                                np.where((d>=0)&(d<=.2),np.sin(np.pi*np.clip(d/.2,0,1))**2,0),
                                (lambda z:z*z*(3-2*z))(np.clip(d/.5,0,1))])
                            filt=mean_cycle(time,signal,low)
                            support=(np.arange(len(ix))-time.searchsorted(low)+1>=4)&np.isfinite(filt).all(1)
                            region=(abs(d)<.8)
                            for name,idx in zip(("h1","h2","h3","varying","pulse","ramp"),range(6)):
                                active=region&support
                                ss=signal[active,idx];ff=filt[active,idx]
                                defined=len(ss) and ss@ss>1e-9
                                injection.append(dict(flight=fid,ch=ch,stride=stride,component=name,available=active.sum()/max(1,region.sum()),gain=np.sqrt(ff@ff/(ss@ss)) if defined else np.nan,
                                    peak=np.max(ff) if defined else np.nan,peak_delay_s=d[active][np.argmax(ff)]-.1 if defined and name=="pulse" else np.nan))
                        if ev.trace==trace and tt[0]<et-.25 and tt[-1]>et+.65:
                            before=(tt>=et-.25)&(tt<et);after=(tt>=et+.4)&(tt<et+.65)
                            r=x[after].mean(0)-x[before].mean(0);s=y[after].mean(0)-y[before].mean(0)
                            for axis,v,w in zip(axes,r,s):event.append(dict(flight=fid,axis=axis,control=k,command_change=change[i,event_step,k],time_s=et,raw_change=v,avg_change=w))
                        if ni==0 and trace==members.iloc[0].trace and tt[0]<=members.iloc[0].decision_us*1e-6<=tt[-1]-1.9:
                            t0=members.iloc[0].decision_us*1e-6
                            use=(tt>=t0-.4)&(tt<=t0+2)
                            time=tt[use]-t0; freq=np.linspace(.45,min(28,.48/np.median(np.diff(tt))),140)
                            for j,axis in enumerate(axes):
                                left_ax=axs[j,0 if ch=="v" else 2];right=axs[j,1 if ch=="v" else 3]
                                for values,label in ((x,"RAW"),(y,"AVG")):
                                    series=values[use,j];left_ax.plot(time,series,label=label,lw=1)
                                    power=lombscargle(time,series-series.mean(),2*np.pi*freq)*2/len(series)
                                    right.semilogy(freq,np.maximum(power,1e-10),lw=1)
                                left_ax.set_ylabel(axis+(" (m/s)" if ch=="v" else " (rad/s)"));right.set_ylabel("native LS power")
    for ax in axs[-1,[0,2]]:ax.set_xlabel("time from origin (s)")
    for ax in axs[-1,[1,3]]:ax.set_xlabel("frequency (Hz)")
    axs[0,0].legend();fig.savefig(OUT/"native_time_spectrum.png",dpi=150);plt.close(fig)
    rows=[]
    h=pd.DataFrame(harmonic,columns=["flight","ch","power"])
    for (fid,ch),g in h.groupby(["flight","ch"]):
        p=np.mean(np.stack(g.power),axis=0)
        for b,band in enumerate(("trend","h1","h2","h3","remaining")):
            for j,axis in enumerate(AXES[:3] if ch=="v" else AXES[3:]):
                rows.append(dict(flight=fid,axis=axis,band=band,beats=len(g),raw_power=p[b,0,j],avg_power=p[b,1,j]))
    pd.DataFrame(rows).to_csv(OUT/"diagnostic_harmonics.csv",index=False)
    pd.DataFrame(event).to_csv(OUT/"diagnostic_events.csv",index=False)
    pd.DataFrame(injection).to_csv(OUT/"diagnostic_injection.csv",index=False)
    pd.DataFrame(sampling,columns=["flight","channel","native_points","native_hz","beat_hz"]).to_csv(OUT/"diagnostic_sampling.csv",index=False)
    print("diagnostic complete",len(rows),len(event),len(injection))

if __name__=="__main__":diagnostic()
