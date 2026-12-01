"""Independent comparison at the normal ExplicitPredictor entry point for new members."""
import sys
import numpy as np
import pandas as pd
import torch
from middle import MIDDLE
from shared import ROOT
from diagnostics import model_for
from archives import predictions,population

def compare(pop,device):
    native=population(pop)[0]
    raw,avg,u=[np.load(native/(k+".npy"),mmap_mode="r") for k in ("hRAW","hAVG","u")]
    records=[]
    for r in MIDDLE.itertuples():
        net=model_for(r,device)
        archive=np.load(predictions(pop,r.extra)/(r.id+".npy"),mmap_mode="r")
        hist=avg if r.arm=="C3" else raw
        init=(raw if r.arm=="C1" else avg)[:,-1,:6]
        maximum=0.
        with torch.inference_mode():
            for start in range(0,len(u),256):
                stop=start+256
                out=net(*(torch.tensor(x[start:stop],device=device) for x in (hist,u,init))).cpu().numpy()
                expected=archive[start:stop]
                np.testing.assert_allclose(out,expected,atol=2e-4,rtol=1e-4)
                maximum=max(maximum,float(abs(out-expected).max()))
        records.append((pop,r.id,len(archive),archive.size,maximum))
    result=pd.DataFrame(records,columns=["population","member","windows","scalars","max_abs"])
    result.to_csv(ROOT/"e8"/(pop+"_forecast_check.csv"),index=False)
    print(pop,len(result),"members;",result.scalars.sum(),"individual output values; maximum absolute difference",result.max_abs.max())
if __name__=="__main__":compare(*sys.argv[1:])
