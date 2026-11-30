"""Describe angular waveform failure modes without conflating amplitude and phase."""
from diagnostics import HERE,OUT,array,roster,rms,SEEDS,AXES,closure
import numpy as np
import pandas as pd

def main():
    ix=roster('dev').query("scope=='new_mission'").index.to_numpy()
    y=array('dev_y')[ix,26:];origin=array('dev_y')[ix,25:26]
    rows=[];closure_links=[]
    for seed in SEEDS:
        pred=array(f'dev_HistorySkip_{seed}')[ix]
        path=np.concatenate([origin,pred],1)
        for axis in range(5,8):
            x=pred[:,:,axis];obs=y[:,5:45,axis]
            t=obs-obs.mean(1,keepdims=True)
            corr=[]
            for shift in range(-5,6):
                a=x[:,5+shift:45+shift]
                a=a-a.mean(1,keepdims=True)
                corr.append((a*t).mean(1)/(a.std(1)*t.std(1)).clip(1e-10))
            corr=np.array(corr)
            ratio=x[:,5:45].std(1)/t.std(1).clip(1e-8)
            scale=(corr[5]>=.5)&(ratio<.8)
            offset=(~scale)&(corr.max(0)>=.5)&(corr.max(0)-corr[5]>=.2)&(ratio>=.8)&(ratio<=1.25)
            missed=(~scale)&(~offset)&(corr.max(0)<.3)&(ratio<.8)
            for key,mask in [('aligned_attenuated',scale),('timing_near_amplitude',offset),('weak_even_after_shift',missed),('other',~(scale|offset|missed))]:
                rows.append(dict(seed=seed,axis=AXES[axis],kind=key,fraction=mask.mean(),energy=((x[:,5:45]-obs)[mask]**2).sum()/((x[:,5:45]-obs)**2).sum()))
        for k in (5,25,50):
            defect=closure(path,k)
            phi=path[:,k:,0];th=path[:,k:,1]
            u,v=(defect/(.02*k)).transpose(2,0,1)
            proj=np.stack([u*np.cos(th)**2,u*np.cos(th)*np.sin(th)*np.sin(phi)+v*np.cos(phi),u*np.cos(th)*np.sin(th)*np.cos(phi)-v*np.sin(phi)],-1)
            rate_err=np.concatenate([origin[:,:,5:]*0,y[:,:,5:]-pred[:,:,5:]],1)
            integ=np.concatenate([rate_err[:,:1]*0,np.cumsum(.5*(rate_err[:,:-1]+rate_err[:,1:]),1)],1)
            target=(integ[:,k:]-integ[:,:-k])/k
            for j in range(3):
                a=proj[:,:,j].flatten(); b=target[:,:,j].flatten()
                closure_links.append(dict(seed=seed,k=k,axis=AXES[5+j],corr=np.corrcoef(a,b)[0,1],unit_gain_rmse=rms(a-b),raw_rmse=rms(b)))
    pd.DataFrame(rows).to_csv(OUT/'wave_shape.csv',index=False)
    pd.DataFrame(closure_links).to_csv(OUT/'closure_links.csv',index=False)
if __name__=='__main__':main()
