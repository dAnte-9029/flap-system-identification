"""Frozen V20 Full rolling one-step test on Mission development flights."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]/'mission-history-mechanism-v21/experiments'
sys.path.insert(0,str(SRC/'mission_final_v20'))
from final_model import load_final
from verify_models import arrays,args
OUT=HERE/'results'
AX=['roll','pitch','vx','vy','vD','p','q','r']
CHANNEL=['roll','pitch','thrust']

def rotate(y,angle):
    """Change velocity components to axes rotated by angle around Down."""
    y=y.clone()
    x,v=y[...,2].clone(),y[...,3].clone()
    y[...,2]=angle.cos()*x+angle.sin()*v
    y[...,3]=-angle.sin()*x+angle.cos()*v
    return y

def interactive(m,h,hd,u,origin):
    # Work in the latest predicted heading frame at each new issue time.
    cum=h.new_zeros(len(h)); path=[]
    for k in range(50):
        past=u[:,k:k+26]
        cmd=u[:,26+k:27+k]
        tape=torch.cat([past,cmd.expand(-1,50,-1)],1)
        y=m(h,hd,tape,origin,None)[:,0]
        old=h[:,-1]
        yawrate=(old[:,6]*old[:,0].sin()+old[:,7]*old[:,0].cos())/old[:,1].cos()
        da=.02*yawrate
        path.append(rotate(y,-cum))
        cum=cum+da
        motion=torch.cat([h[:,1:],y[:,None]],1)
        h=rotate(motion,da[:,None])
        angles=torch.atan2(hd[:,1:,0],hd[:,1:,1])-da[:,None]
        angles=torch.cat([angles,angles.new_zeros(len(h),1)],1)
        hd=torch.stack([angles.sin(),angles.cos()],-1)
        demand=tape[:,26-m.delay,2].double()
        hz=origin[:,1]*m.free[0]+(m.bias+m.gain*demand)*m.kernel[0,0]
        angle=origin[:,0]+np.pi*.02*(origin[:,1]+hz)
        origin=torch.stack([angle,hz],1).float()
    return torch.stack(path,1)

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    base=SRC/'mission_output/archive'
    df=pd.read_csv(base/'dev.csv.gz').query("scope=='new_mission'")
    ids=np.concatenate([g.index[np.linspace(0,len(g)-1,min(4,len(g)),dtype=int)] for _,g in df.groupby('flight')])
    train=np.load(base/'train_u.npy',mmap_mode='r')[:,26,:]
    sd=train.std(0,dtype='d'); lo,hi=np.quantile(train,[.01,.99],axis=0)
    ins=arrays('dev')
    h,head,u,o,_=args(ins,ids)
    y=torch.tensor(ins[0][ids,26:])
    ref=u[:,26].numpy()
    rows=[]; coverage=[]; effects=[]; replay=[]
    for c,name in enumerate(CHANNEL):
        change=(u[:,26:36,c].mean(1)-u[:,25,c]).numpy()
        for fl,g in df.loc[ids].groupby('flight'):
            ix=np.flatnonzero(df.loc[ids].flight.values==fl)
            coverage.append([fl,name,len(ix),lo[c],hi[c],ref[ix,c].min(),ref[ix,c].max(),sum(change[ix]>.1*sd[c]),sum(change[ix]<-.1*sd[c])])
    for seed in [17,23,42]:
        m=load_final(seed)
        fixed=m(h,head,u,o,None)
        pred=interactive(m,h,head,u,o)
        for model,p in [('fixed',fixed),('step',pred),('hold',h[:,-1:].expand_as(y))]:
            for fl,ix in df.loc[ids].groupby('flight').indices.items():
                for n in [5,10,25,50]:
                    err=(p[ix,n-1]-y[ix,n-1]).numpy()
                    rows.append([seed,fl,model,n*20,len(ix),np.isfinite(p[ix,:n].numpy()).all((1,2)).mean(),*np.sqrt((err**2).mean(0))])
        tape=u.clone()
        tape[:,26:]=u[:,26:27].expand(-1,50,-1)
        basepred=m(h,head,tape,o,None)
        # Changes in factual prediction error under the recorded joint reference.
        for fl,ii in df.loc[ids].groupby('flight').indices.items():
            for n in [5,10,25,50]:
                for label,prediction in [('recorded',fixed),('held',basepred)]:
                    err=(prediction[ii,n-1]-y[ii,n-1]).numpy()
                    replay.append([seed,fl,n*20,label,*np.sqrt((err**2).mean(0))])
        for c,name in enumerate(CHANNEL):
            eps=.1*sd[c]
            ok=((ref>=lo)&(ref<=hi)).all(1)&(ref[:,c]-eps>=lo[c])&(ref[:,c]+eps<=hi[c])
            plus=tape.clone();minus=tape.clone()
            plus[:,26:,c]+=eps;minus[:,26:,c]-=eps
            response=(m(h,head,plus,o,None)-m(h,head,minus,o,None))/(2*eps)
            for fl,ii in df.loc[ids].groupby('flight').indices.items():
                ix=ii[ok[ii]]
                if not len(ix): continue
                for n in [5,10,25,50]:
                    effects.append([seed,fl,name,20*n,len(ix),eps,*response[ix,n-1].mean(0).numpy()])
    pd.DataFrame(replay,columns=['seed','flight','ms','tape',*AX]).to_csv(OUT/'mission_reference_replay.csv',index=False)
    pd.DataFrame(rows,columns=['seed','flight','model','ms','n','finite',*AX]).to_csv(OUT/'mission_rollout.csv',index=False)
    pd.DataFrame(coverage,columns=['flight','channel','n','train_q01','train_q99','dev_min','dev_max','positive_change','negative_change']).to_csv(OUT/'mission_coverage.csv',index=False)
    pd.DataFrame(effects,columns=['seed','flight','channel','ms','n','epsilon',*AX]).to_csv(OUT/'mission_gains.csv',index=False)
if __name__=='__main__': main()
