"""Resolve each planned member to its actual step, archive, rows, and verification."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from analyze_v21 import OUT,V20,ALIAS,checkpoint,tag,support
from inventory import jobs

def sources(arm,seed,fold,action):
    name=tag(arm,seed,fold)
    if action=='train':
        return OUT/'weights'/f'{name}.pt',OUT/'predictions'/f'{name}.npy',OUT/'logs'/f'{name}.csv'
    old=ALIAS[arm]
    key=tag(old,seed,fold)
    pred=V20/'predictions'/f'{key}.npy'
    if old=='Full' and (fold is None or seed==17):
        key=tag('joint_direct',seed,fold)
        src=V20.parent/'mission_nearfield_v19'
    elif old=='C':
        src=V20.parent/'mission_phase_tcn'
        key=f'P2_{seed}_8000'
        pred=V20.parent/'mission_output/archive'/f'dev_P2_{seed}.npy'
    elif old=='AC':
        src=V20.parent/'mission_output_v15'
        key=f'HistorySkipPhase_{seed}_8000'
        pred=src/'predictions'/f'HistorySkipPhase_{seed}.npy'
    else:
        src=V20
    return src/'weights'/f'{key}.pt',pred,src/'logs'/(key.removesuffix('_8000')+'.csv')

def main():
    out=[]
    for arm,seed,fold,phase,action in jobs():
        wt,pred,log=sources(arm,seed,fold,action)
        ck=checkpoint(wt)
        split,frame=support(fold)
        name=tag(arm,seed,fold)
        assert pred.exists() and ck['step']==8000
        assert ck['seed']==seed and ck.get('fold')==fold
        verify=pd.read_csv(OUT/'checks'/f'{name}.csv').iloc[0]
        assert verify.windows==len(frame)
        sha=ck['sample_sha']
        if action=='train':
            logs=pd.read_csv(log)
            assert (logs.step.to_numpy()==np.arange(400,8001,400)).all() and np.isfinite(logs.l2).all()
            assert np.load(pred,mmap_mode='r').shape==(len(frame),50,8)
        rel=lambda p: os.path.relpath(p,OUT)
        out.append(dict(phase=phase,action=action,arm=arm,seed=seed,split=split,held_fold=fold,
                        windows=len(frame),step=ck['step'],sample_sha=sha,weight=rel(wt),prediction=rel(pred),
                        log=rel(log) if log.exists() else '',scores='scores/'+name+'.parquet',
                        replay_max=verify.replay_max,prefix_max=verify.prefix_max))
    df=pd.DataFrame(out)
    assert df.groupby(['split','seed','held_fold'],dropna=False).sample_sha.nunique().eq(1).all()
    df.to_csv(OUT/'completed_manifest.csv',index=False)
    probe=pd.read_csv(OUT/'tables/resume_probe.csv').iloc[0]
    logs=pd.read_csv(OUT/'logs'/(probe.member+'.csv'))
    assert len(logs)==20 and int(logs.step.iloc[-1])==8000 and np.isclose(logs.loc[logs.step==probe.restored_step,'l2'].iloc[0],probe.l2)
    print(df.groupby(['action','split']).size(),len(df),'contracts passed')
if __name__=='__main__':main()
