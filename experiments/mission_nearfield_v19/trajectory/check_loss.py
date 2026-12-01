"""Verify contract equivalence and calibrate the magnitude on frozen training OOF trajectories."""
from diagnose import array,EXP
from position_loss import DT, POSITION_WEIGHT, local_displacement, fit_position_scale, position_loss
import numpy as np
import pandas as pd
import torch


def check():
    pos=array('train_pos')
    psi=array('train_psi')
    y=array('train_y')
    local=local_displacement(pos,psi)
    out=[]
    for i in range(3):
        z=np.load(EXP/'mission_angular_v16/predictions'/f'HistorySkipDenseHeadPhase_fold{i}.npz')
        rows=z['rows']
        p=z['pred']
        train=np.ones(len(pos),bool)
        train[rows]=False
        scale=fit_position_scale(local[train],y[train,25,2:5])
        ck=torch.load(EXP/'mission_angular_v16/weights'/f'HistorySkipDenseHeadPhase_fold{i}.pt',map_location='cpu',weights_only=False)
        stats=ck['stats']
        full,aux=0.,0.
        max_diff=0.
        for beg in range(0,len(rows),256):
            ii=rows[beg:beg+256]
            v=p[beg:beg+len(ii)]
            physical=torch.tensor(v)
            direction=psi[ii]
            ned=np.stack([v[:,:,2]*np.cos(direction)-v[:,:,3]*np.sin(direction),
                          v[:,:,2]*np.sin(direction)+v[:,:,3]*np.cos(direction),v[:,:,4]],axis=-1)
            old=np.sum((np.cumsum(DT*ned,axis=1)-pos[ii])**2,axis=-1)
            new=np.sum((np.cumsum(DT*v[:,:,2:5],axis=1)-local[ii])**2,axis=-1)
            max_diff=max(max_diff,np.abs(old-new).max())
            e=(v-y[ii,26:])/np.array(stats['ys'])
            full+=len(ii)*np.mean(e**2*np.array(stats['weights']))
            aux+=len(ii)*position_loss(physical,torch.tensor(local[ii]),torch.tensor(scale)).item()
        assert max_diff<.0001
        batch=torch.tensor(p[:3],requires_grad=True)
        position_loss(batch,torch.tensor(local[rows[:3]]),torch.tensor(scale)).backward()
        grad=batch.grad
        assert grad.isfinite().all() and grad[:,:,2:5].abs().sum()>0
        assert grad[:,:,:2].count_nonzero()==0 and grad[:,:,5:].count_nonzero()==0
        out.append(dict(fold=i,windows=len(rows),loss=full/len(rows),aux=aux/len(rows),
                        weighted_ratio=POSITION_WEIGHT*aux/full,rotation_mse_max_diff=max_diff,
                        scale_x=scale[0],scale_y=scale[1],scale_down=scale[2]))
    frame=pd.DataFrame(out)
    frame.to_csv('loss_check.csv',index=False)
    print(frame)
if __name__=='__main__':
    check()
