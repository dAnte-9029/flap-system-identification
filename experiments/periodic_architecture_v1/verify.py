import numpy as np
import pandas as pd
import torch
from model import Predictor
from common import MODELS,TASKS,OUT,CACHE,mean_cycle,dump

def main():
    torch.set_num_threads(1)
    t=np.arange(150)*.01
    left=t-.2
    ramp=mean_cycle(t,t[:,None],left)
    np.testing.assert_allclose(ramp[30:,0],t[30:]-.1,atol=2e-12)
    wave=np.sin(10*np.pi*t)[:,None]
    np.testing.assert_allclose(mean_cycle(t,wave,left)[30:],0,atol=1e-12)
    parts={}
    for split in ("train","validation"):
        d=CACHE/split
        win=pd.read_parquet(d/"windows.parquet");assert win.window.is_unique
        h={task:np.load(d/("h"+task+".npy"),mmap_mode="r") for task in TASKS}
        np.testing.assert_array_equal(h["RAW"][:,:,6:],h["AVG"][:,:,6:])
        assert len(win)==len(h["RAW"])==len(np.load(d/"u.npy",mmap_mode="r"))
        for i in np.linspace(0,len(win)-1,30,dtype=int):
            row=win.iloc[i];origin=row.decision_us*1e-6
            with np.load(d/(row.trace+".npz")) as a:
                for k,ch in enumerate("vw"):
                    times=a["t"+ch]; pub=a["pub"+ch];ix=pub.searchsorted(origin+np.arange(-20,1)*.02+1e-12,"right")-1
                    assert (pub[ix]<=origin+1e-11).all()
                    last=ix[-1]; assert last==times.searchsorted(origin,"right")-1
                    # Truncating all future motion reproduces the historical AVG inputs.
                    avg=mean_cycle(times[:last+1],a["raw"+ch][:last+1],np.nan_to_num(a["left"+ch][:last+1],nan=-1.))
                    np.testing.assert_allclose(avg[ix],h["AVG"][i,:,3*k:3*k+3],atol=2e-6)
        parts[split]=set(win.flight)
    assert parts["train"].isdisjoint(parts["validation"])
    for m in MODELS:
        net=Predictor(m,torch.zeros(16),torch.ones(16)).eval()
        hist=torch.randn(3,21,16);u=torch.randn(3,25,4)
        with torch.no_grad():
            before=net(hist,u)
            u[:,10:]+=9.
            torch.testing.assert_close(before[:,:11],net(hist,u)[:,:11])
            torch.testing.assert_close(before[:,0],hist[:,-1,:6])
    dump(OUT/"preflight.json",dict(causal_network_prefixes=5,native_history_prefixes=120,analytic_checks=["linear_ramp","sinusoid"],train_flights=len(parts["train"]),validation_flights=len(parts["validation"])))
if __name__=="__main__":main()
