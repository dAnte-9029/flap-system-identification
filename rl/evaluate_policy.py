"""Fixed development tasks, same policy parameters across dynamics, metrics through termination."""
import sys
import numpy as np
import pandas as pd
import torch
from learn import PPO,LOCAL
from actions import OUT
from block_dynamics import load
from environment import Environment
from task import Task

@torch.no_grad()
def run(arm,seed):
    torch.set_num_threads(2)
    ids,goals=Task('dev','cuda').evaluation()
    model=load(arm,seed)
    rows=[];traces=[]; paired=[]
    fixed_error=None; fixed_ok=None
    for kind,stage in [('A','fixed')]+[(k,s) for k in 'ABC' for s in (['initial','trained'] if (arm,seed)==('Full',17) else ['trained'])]:
        env=Environment(model,'dev',len(ids),kind,record=True)
        policy=None if stage=='fixed' else PPO.load(LOCAL/(kind+('_initial' if stage=='initial' else '')),device='cpu')
        obs=env.reset(ids,goals)
        active=np.ones(len(ids),bool);n=np.zeros(len(ids),int)
        path_errors=np.zeros((len(ids),20)); clean=np.zeros((len(ids),20),bool)
        sums={k:np.zeros(len(ids)) for k in ['cross2','path2','height2','head2','smooth2','return','progress','endpoint','state_exit','seq_exit','failed','completed','truncated']}
        for j in range(20):
            a=np.zeros((len(ids),env.decoder.dim),'f') if policy is None else policy.predict(obs.cpu().numpy(),deterministic=True)[0]
            obs,reward,done,m=env.step(torch.tensor(a,device='cuda'),fixed=policy is None)
            n[active]+=1
            path_errors[:,j]=m['path2']
            clean[:,j]=active & ~m['state_exit'] & ~m['seq_exit']
            for k in ['cross2','path2','height2','head2','smooth2']:sums[k][active]+=m[k][active]
            for k in ['state_exit','seq_exit']:
                sums.setdefault(k+'_blocks',np.zeros(len(ids)))[active]+=m[k][active]
                sums[k][active]=np.maximum(sums[k][active],m[k][active])
            for k in ['failed','completed','truncated']:sums[k][active]=m[k].cpu().numpy()[active]
            sums['return'][active]+=reward.cpu().numpy()[active]
            for k in ['progress','endpoint']:sums[k][active]=m[k][active]
            if active[0]:traces.append([arm,seed,kind,stage,(j+1)*.2,*m['position'][0],*m['target'][0],env.speed[0].item()])
            active &= ~done.cpu().numpy()
            # Terminal slots do not re-enter the cohort or propagate divergent states.
            if not active.any():break
            env.replace(~active)
        assert (n>0).all() and not active.any()
        clean=np.logical_and.accumulate(clean,axis=1)
        if stage=='fixed':fixed_error=path_errors.copy();fixed_ok=clean.copy()
        common=clean & fixed_ok
        for i,ix in enumerate(ids):
            r=env.task.roster.loc[ix]
            ok=common[i]
            paired.append([arm,seed,kind,stage,int(ix),r.flight,r.date,ok.sum()*.2,
                           np.sqrt(path_errors[i,ok].mean()) if ok.any() else np.nan,
                           np.sqrt(fixed_error[i,ok].mean()) if ok.any() else np.nan])
            rows.append(dict(arm=arm,seed=seed,kind=kind,stage=stage,origin=int(ix),flight=r.flight,date=r.date,seconds=n[i]*.2,clean_seconds=clean[i].sum()*.2,
                             **{k:np.sqrt(v[i]/n[i]) if k.endswith('2') else v[i]/n[i] if k.endswith('_blocks') else v[i] for k,v in sums.items()}))
    pd.DataFrame(paired,columns=['arm','seed','kind','stage','origin','flight','date','common_seconds','path','fixed_path']).to_csv(OUT/f'paired_{arm}{seed}.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(OUT/f'episodes_{arm}{seed}.csv.gz',index=False)
    pd.DataFrame(traces,columns=['arm','seed','kind','stage','time','x','y','z','target_yaw','target_down','target_speed']).to_csv(OUT/f'trace_{arm}{seed}.csv',index=False)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
