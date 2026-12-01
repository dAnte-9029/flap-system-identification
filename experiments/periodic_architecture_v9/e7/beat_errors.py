"""Decode the released per-beat coefficients into physical amplitude/phase/change errors."""
from analyze import AXES,OUT,members
import argparse
import numpy as np
import pandas as pd


def decode(path,window,axis,fit):
    model=members().query("arm=='C1' and train_steps==100").id.tolist()
    j=AXES.index(axis)
    channel="vw"[j//3]
    part=pd.read_parquet(path,filters=[("window","==",window),("channel","==",channel)]).sort_values("cycle")
    result=[]
    prev=None
    for r in part.itertuples():
        n=3 if fit=="B" else r.order
        c=np.asarray(getattr(r,fit+"_coeff")).reshape(n,2,16,3)[:,:,:,j%3]
        amp=np.linalg.norm(c,axis=1)
        phase=np.arctan2(c[:,1],c[:,0])
        delta=c[:,:,1:]-c[:,:,:1]
        adjacent=np.full((n,15),np.nan)
        if prev is not None and r.cycle==prev[0]+1:
            common=min(n,len(prev[1]))
            adjacent[:common]=np.linalg.norm(delta[:common]-prev[1][:common],axis=1)
        for k in range(n):
            for m,name in enumerate(model):
                result.append((window,axis,r.cycle,k+1,fit,name,amp[k,0],amp[k,m+1],abs(amp[k,m+1]-amp[k,0]),np.rad2deg(abs(np.angle(np.exp(1j*(phase[k,m+1]-phase[k,0]))))),adjacent[k,m]))
        prev=r.cycle,delta
    return pd.DataFrame(result,columns=["window","axis","cycle","order","fit","member","observed_amplitude","predicted_amplitude","amplitude_mae","phase_mae_deg","adjacent_coefficient_change_mae"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("population")
    parser.add_argument("coefficient_file")
    parser.add_argument("window")
    parser.add_argument("axis",choices=AXES)
    parser.add_argument("fit",choices=["B","C"])
    args=parser.parse_args()
    print(decode(OUT/args.population/args.coefficient_file,args.window,args.axis,args.fit).to_csv(index=False),end="")
