"""Measure the joint-neighbor diagnostic on actual four-second logged reference prefixes."""
from actions import OUT,roster,read,features,Decoder
from mission_windows import collect
from block_dynamics import load,turn
from task import Task
from environment import Environment
import torch
import numpy as np
import pandas as pd

@torch.no_grad()
def main():
    ids,_=Task('dev','cuda').evaluation()
    r,b=collect('dev',200)
    ix=r.index[r.archive_row.isin(ids)&(b['n']>=200)].to_numpy()
    env=Environment(load('Full',17),'dev',len(ix),'C',record=True)
    d=env.dyn
    d.reset(r.archive_row.values[ix]);seq=[];sta=[]
    for k in range(0,200,10):
        cmd=torch.tensor(b['u'][ix,26+k:36+k],device='cuda')
        previous=d.hist_u[:,-1]; state0=d.h[:,-1].clone()
        seq.append(env.seq.outside(features(previous.cpu().numpy(),cmd.cpu().numpy())))
        y,yaw,_=d.step(cmd)
        state=torch.cat([state0[:,None],turn(y,yaw)[:,:-1]],1)
        sta.append(env.joint.outside(torch.cat([state,cmd],2).cpu().numpy()).any(1))
    seq=np.stack(seq,1);sta=np.stack(sta,1)
    df=r.loc[ix,['archive_row','date','flight']].copy()
    for name,mask in [('sequence',seq),('state',sta)]:
        df[name+'_ever']=mask.any(1);df[name+'_fraction']=mask.mean(1)
    df.to_csv(OUT/'factual_support.csv',index=False)
    # Short finite task is terminal; a 6 s continuing objective is trust-truncated at 4 s.
    records=[]
    for length in [4.,6.]:
        e=Environment(d.m,'train',64,'C',task_seconds=length)
        obs=e.reset();assert obs.shape==(64,20)
        for j in range(20):
            obs,reward,done,m=e.step(torch.zeros((64,6),device='cuda'))
            if j==0:live=torch.ones_like(done)
            for key in ['failed','completed','truncated']:
                if j==19:records.append([length,key,int((live&m[key]).sum())])
            assert not ((m['failed'].int()+m['completed'].int()+m['truncated'].int())>1).any()
            if length==4.:assert not m['truncated'].any()
            if length==6.:assert not m['completed'].any()
            live &= ~done
        assert not live.any()
    pd.DataFrame(records,columns=['task_seconds','last_step_reason','count']).to_csv(OUT/'termination_check.csv',index=False)
if __name__=='__main__': main()
