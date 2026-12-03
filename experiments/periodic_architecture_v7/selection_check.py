"""Recover each selected validation loss using its stored trajectory on the original native targets."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from train_matrix import HERE, SOURCE, BASE, OUTPUT
sys.path.insert(0,str(SOURCE))
from model_data import inputs,stats
from study import CACHE

def main(output=OUTPUT, steps=100):
    selected=pd.read_csv(output/"supplemental_models.csv")
    flights=pd.read_parquet(CACHE/"validation/windows.parquet").flight
    out=[]
    for arm,rows in selected.groupby("arm"):
        hist,origin,controls,*native=inputs("validation",arm,steps)
        _,scale=stats(arm)
        for row in rows.itertuples():
            path=output/"development/supplement/predictions"/(row.id+".npy")
            traj=np.load(path,mmap_mode="r")
            np.testing.assert_allclose(traj[:,0,:],origin,atol=2e-6)
            loss=0.
            for i,(t,mask,y) in enumerate((native[:3],native[3:])):
                pos=np.clip(t*50,0,steps)
                left=pos.astype(int).clip(max=steps-1)
                b=np.arange(len(t))[:,None]
                axes=slice(3*i,3*i+3)
                l=traj[b,left,axes];r=traj[b,left+1,axes]
                pred=l+(pos-left)[:,:,None]*(r-l)
                sq=((pred-y)/scale[axes])**2
                loss=loss+.5*(sq.mean(axis=2)*mask).sum(axis=1)/mask.sum(axis=1)
            recomputed=pd.Series(loss).groupby(flights.to_numpy()).mean().mean()
            out.append(dict(id=row.id,archived=row.selection_loss,recomputed=recomputed,
                            abs_difference=abs(recomputed-row.selection_loss)))
    pd.DataFrame(out).to_csv(output/"validation_selection_check.csv",index=False)
if __name__=="__main__": main()
