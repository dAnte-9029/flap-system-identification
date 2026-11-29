"""Common prediction metrics on all grid points and fixed full-training losses."""
import argparse
import numpy as np
import pandas as pd
import torch

from dynamics import AXES, RESULT, STEPS, plan, prior, restore
from common import full_scores, groups
from evaluate import velocity_ned


def predict(net,bundle,tape):
    return torch.cat([net(h,u)[:,:,:8] for h,u in zip(bundle['x'][:,:26].split(128),tape.split(128))])


@torch.inference_mode()
def evaluate_arm(model,seed,steps,bundles,stats,clock):
    train,val=bundles
    train_tape,val_tape=(plan(model,b,clock) for b in bundles)
    actual=val['y'][:,26:].numpy()
    displacement=val['pos'][:,1:].numpy()-val['pos'][:,:1].numpy()
    summary,curves,losses,records=[],[],[],[]
    for step in steps:
        net,ck=restore(model,seed,step,stats)
        tags=dict(model=model,seed=seed,step=step)
        pred=predict(net,val,val_tape)*stats[1]+stats[0]
        fit_pred=predict(net,train,train_tape)
        se=(fit_pred-train['target']).double().square()
        for flight,ix in groups(train):
            loss=se[ix].mean((0,1)).numpy()
            losses.append(dict(**tags,flight=flight,n=len(ix),**dict(zip(AXES,loss))))
        err=(pred.numpy()-actual).astype(float)
        pos_err=np.cumsum(.02*velocity_ned(pred.numpy(),val)[:,:,2:5],axis=1)-displacement
        for flight,ix in groups(val):
            rms=np.mean(err[ix]**2,axis=0)**.5
            pos=(pos_err[ix]**2).sum(2).mean(0)**.5
            for k in range(50):
                curves.append(dict(**tags,flight=flight,k=k+1,n=len(ix),**dict(zip(AXES,rms[k])),
                                   v_vec=np.linalg.norm(rms[k,2:5]),w_vec=np.linalg.norm(rms[k,5:]),
                                   position_vec=pos[k]))
        for row in full_scores(pred.numpy(),val,model,'logged'):
            summary.append(dict(row,seed=seed,step=step))
        record=dict(**tags,seconds=ck['seconds'],parameters=sum(p.numel() for p in net.parameters()))
        if model in ('M5','M6') and step in (1600,3200):
            old=torch.load(prior.HERE/'weights'/f'{model}_{seed}_{step}.pt',weights_only=True,map_location='cpu')
            record['v6_max_weight_diff']=max((p-old['model'][k]).abs().max().item() for k,p in net.state_dict().items())
        records.append(record)
    dest=RESULT/'parts'
    dest.mkdir(exist_ok=True,parents=True)
    for name,rows in [('per_flight',summary),('time_grid',curves),('full_train',losses),('checkpoint',records)]:
        pd.DataFrame(rows).to_csv(dest/f'{name}_{model}_{seed}.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',help='MODEL:SEED')
    args=parser.parse_args()
    torch.set_num_threads(1)
    bundles,stats=prior.load_split('cpu')
    clock=prior.PhaseClock(stats)
    for run in args.runs:
        model,seed=run.split(':')
        evaluate_arm(model,int(seed),STEPS,bundles,stats,clock)
