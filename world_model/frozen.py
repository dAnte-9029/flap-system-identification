"""Block-wise autonomous V20 rollout in changing issue-heading coordinates."""
import numpy as np
import pandas as pd
import torch
from mission_windows import SRC,OUT,AX,ARCH,collect,Support,rotate
import sys
sys.path.insert(0,str(SRC/'mission_final_v20'))
from final_model import load_final,build_arm,v16
from verify_models import wrapper,checkpoint
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
DT=.02
def load(arm,seed):
    if arm=='Full':return load_final(seed)
    if arm=='wide':
        ck=checkpoint(SRC/'mission_final_v20/weights'/f'wide_{seed}.pt')
        m=wrapper(build_arm(arm,seed),ck['stats'],ck['clock']);m.net.load_state_dict(ck['network'])
    else:
        path=SRC/('mission_output' if arm=='P0' else 'mission_phase_tcn')/'weights'/f'{arm}_{seed}_8000.pt'
        m=v16.fit.Predictor(v16.fit.network(arm),arm)
        ck=checkpoint(path);m.net.load_state_dict(ck['network'])
    return m.eval()

def turn(y,a):
    z=y.clone()
    z[...,2]=a.cos()*y[...,2]+a.sin()*y[...,3]
    z[...,3]=-a.sin()*y[...,2]+a.cos()*y[...,3]
    return z

@torch.inference_mode()
def rollout(m,b,block,n,held=False,dev='cpu',probe=None):
    tensor=lambda x:torch.as_tensor(x,device=dev)
    h=tensor(b['y'][:,:26]); ang=tensor(b['yaw'][:,:26]); o=tensor(b['phase'][:,25])
    u=tensor(b['u'][:,:26+n]).clone();cum=torch.zeros_like(ang[:,-1])
    if probe is not None:u[:,26:]=probe
    ys=[]; yaws=[]; used=[]
    for k in range(0,n,block):
        q=min(n-k,block);cmd=u[:,26+k:26+k+q].clone()
        if held:cmd=cmd[:,:1].expand_as(cmd)
        u[:,26+k:26+k+q]=cmd.clone()
        tape=torch.cat([u[:,k:k+26],cmd,cmd[:,-1:].expand(-1,50-q,-1)],1)
        head=torch.stack([ang.sin(),ang.cos()],-1)
        pred=m(h,head,tape,o,None)[:,:q]
        prev=torch.cat([h[:,-1:],pred[:,:-1]],1)
        rate=(prev[:,:,6]*prev[:,:,0].sin()+prev[:,:,7]*prev[:,:,0].cos())/prev[:,:,1].cos()
        da=DT*rate.cumsum(1)
        ys.append(turn(pred,-cum[:,None]));yaws.append(cum[:,None]+da);used.append(cmd)
        h=turn(torch.cat([h,pred],1)[:,-26:],da[:,-1:])
        ang=torch.cat([ang,da],1)[:,-26:]-da[:,-1:]
        cum=cum+da[:,-1]
        dem=tape[:,26-m.delay:26-m.delay+q,2].double()
        hz=o[:,1:2]*m.free[:q]+(m.bias+m.gain*dem)@m.kernel[:q,:q].T
        prevhz=torch.cat([o[:,1:2],hz[:,:-1]],1)
        o=torch.stack([o[:,0]+DT*np.pi*(hz+prevhz).sum(1),hz[:,-1]],1).float()
    return tuple(torch.cat(v,1).cpu().numpy() for v in (ys,yaws,used))

def scores(r,b,p,yaw,u,sup,arm,seed,block,mode,mask=None):
    n=p.shape[1]; initial=b['y'][:,25:26]
    # NED displacement in axes fixed at the initial yaw; trapezoidal integration.
    vel=p[:,:,2:5].astype('d')
    pos=.01*np.cumsum(vel+np.concatenate([initial[:,:,2:5],vel[:,:-1]],1),1)
    err=p-b['y'][:,26:26+n]
    dy=np.arctan2(np.sin(yaw-b['yaw'][:,26:26+n]),np.cos(yaw-b['yaw'][:,26:26+n]))
    dp=pos-b['pos'][:,26:26+n]
    state=p.copy();state[:,:,2:5]=rotate(p[:,:,2:5],yaw)
    before=np.concatenate([initial,state[:,:-1]],1)
    out=sup.outside(np.concatenate([before,u],2))
    rows=[]
    for ns in [5,10,25,50,100,200,400]:
        if ns>n:continue
        valid=b['n']>=ns
        if mask is not None:valid &=mask[:,ns-1]
        for (date,fl),g in r[valid].groupby(['date','flight']):
            i=g.index.to_numpy();j=ns-1
            v=np.column_stack([err[i,j],np.linalg.norm(dp[i,j],axis=1),dy[i,j]]).astype('d')
            finite=np.isfinite(p[i,:ns]).all((1,2))&np.isfinite(v).all(1)
            # Retain divergent paths in group errors instead of dropping their rows.
            v=np.where(np.isfinite(v),v,np.inf)
            rows.append([arm,seed,block*20,mode,ns*20,date,fl,len(i),finite.mean(),out[i,:ns].any(1).mean(),*np.sqrt(np.mean(v*v,0))])
    return rows

def main():
    torch.set_num_threads(2)
    r,b=collect('dev',400,4)
    np.testing.assert_allclose(b['y'][:,:76],np.load(ARCH/'dev_y.npy',mmap_mode='r')[r.archive_row],atol=1e-5)
    sup=Support();rows=[];effects=[];holdrows=[]
    n=400; u=b['u'][:,26:]
    phold=np.broadcast_to(b['y'][:,25:26],b['y'][:,26:].shape)
    rows+=scores(r,b,phold,np.zeros_like(b['yaw'][:,26:]),u,sup,'hold',0,0,'factual')
    # Measured heading hold for this baseline is zero relative to the origin.
    for arm in ['Full','P0','P2','wide']:
        for seed in ([17,23,42] if arm=='Full' else [17]):
            m=load(arm,seed).cuda()
            blocks=[1,5,10,25,50] if arm=='Full' else [5,10,25]
            for block in blocks:
                count=50 if block==50 else n
                p,y,t=rollout(m,b,block,count,dev='cuda')
                rows+=scores(r,b,p,y,t,sup,arm,seed,block,'native' if block==50 else 'factual')
                if arm=='Full' and block<50:
                    held,hy,ht=rollout(m,b,block,50,True,dev='cuda')
                    change=(abs(ht-u[:,:50])/sup.us).max(2)
                    near=np.maximum.accumulate(change,axis=1)<=.1
                    exact=np.maximum.accumulate(change,axis=1)==0
                    rows+=scores(r,b,held,hy,ht,sup,arm,seed,block,'exact_hold',exact)
                    rows+=scores(r,b,p[:,:50],y[:,:50],t[:,:50],sup,arm,seed,block,'near_factual',near)
                    for j in [4,9,24,49]:
                        v=near[:,j]
                        if v.any():holdrows.append([seed,block*20,(j+1)*20,v.sum(),exact[:,j].sum(),*np.sqrt(((p[v,j]-held[v,j])**2).mean(0))])
                    if block in (10,25):
                        src=torch.as_tensor(u[:,:1],device='cuda')
                        for c in range(3):
                            e=np.zeros(3,'f');e[c]=.1*sup.us[c]
                            lo,hi=np.quantile(np.load(ARCH/'train_u.npy',mmap_mode='r')[:,26],[.01,.99],axis=0)
                            ok=((u[:,0]-e>=lo)&(u[:,0]+e<=hi)).all(1)
                            off=torch.tensor(e,device='cuda')
                            plus=rollout(m,b,block,50,dev='cuda',probe=src+off)[0]
                            minus=rollout(m,b,block,50,dev='cuda',probe=src-off)[0]
                            for j in [9,49]:
                                for date,g in r[ok].groupby('date'):
                                    effects.append([seed,block*20,c,(j+1)*20,date,len(g),*((plus[g.index,j]-minus[g.index,j])/(2*e[c])).mean(0)])
            print(arm,seed,flush=True)
    pd.DataFrame(rows,columns=['arm','seed','block_ms','mode','ms','date','flight','n','finite','exit',*AX,'position','heading']).to_csv(OUT/'flight.csv.gz',index=False)
    pd.DataFrame(effects,columns=['seed','block_ms','channel','ms','date','n',*AX]).to_csv(OUT/'response.csv',index=False)
    pd.DataFrame(holdrows,columns=['seed','block_ms','ms','near','exact',*AX]).to_csv(OUT/'hold_tapes.csv',index=False)
if __name__=='__main__':main()
