"""Small synthetic development check. No actual training samples."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import run_1b as r
import model,score
from checks import synthetic

def smoke(tmp):
    r.here=model.here=score.here=tmp
    r.local=score.local=tmp
    score.config=dict(score.config,draws=40)
    checks=synthetic()
    rng=np.random.default_rng(7)
    n=60
    r.m=pd.DataFrame(dict(flight=np.arange(n)//5,fold=np.arange(n)//20,
        segment=0,date=np.arange(n)//5,t_us=np.tile(np.arange(5)*2000000,12)))
    r.y=rng.normal(size=(n,76,8))
    r.u=rng.normal(size=(n,76,3))
    r.ph=np.broadcast_to(np.stack([np.arange(76)*.42,np.full(76,3.)],1),(n,76,2))
    r.coef,r.short=r.quality()
    r.old=model.donors(r.m,r.y,r.u,r.ph)
    r.clocks=[dict(delay=d,p=.94,bias=3,gain=.01) for d in [5,5,4]]
    predictions={}
    for f in range(3):
        _,_,rows=r.one((f,0))
        for method,case,arm,j,p,*_ in rows:
            arr=predictions.setdefault('_'.join([method,case,arm]),np.full((n,50,p.shape[1]),np.nan))
            arr[j]=p[:,None]
    assert len(predictions)==41
    np.savez(tmp/'locked.npz',**predictions)
    score.score(r.m,r.y,r.ph,checks)
    print('synthetic pipeline',max(checks.values()))

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        smoke(Path(d))
