from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
V15=HERE.parent/'mission_output_v15'
sys.path.insert(0,str(V15))
from dense_head import AB_PHASE, build
from phase_combination import COMBINED, fit, data, HistoryModel, Predictor
from inputs import GRID_CACHE, array, roster
from metrics import AXES, SEEDS, score, summaries
from analyze import strata
from frequency import fit as fit_clock
import training
OUT=HERE/'results'
PRED=HERE/'predictions'
def ck(name,seed):
    return torch.load(V15/'weights'/f'{name}_{seed}_8000.pt',map_location='cpu',weights_only=False)
def wrapper(name,seed,stats,clock,frozen=False):
    torch.manual_seed(seed)
    net=HistoryModel('full') if name==COMBINED else build(AB_PHASE)
    if frozen:
        net.baseline.load_state_dict(ck(COMBINED,seed)['network'])
        net.baseline.requires_grad_(False)
    model=Predictor(net,'P2')
    from scoring import Deploy
    # Deploy builds buffers for exactly the supplied fold-local clock.
    local=Deploy(net,'P2','D2',stats,clock)
    for key in ('free','kernel','ym','ys','um','us','em','es'):
        getattr(model,key).copy_(getattr(local,key))
    model.delay,model.bias,model.gain=local.delay,local.bias,local.gain
    return model.cuda().eval()
def archived(name,seed):
    if name in ('P0','HistorySkip'):
        return array(f'dev_{name}_{seed}')
    return np.load(V15/'predictions'/f'{name}_{seed}.npy',mmap_mode='r')
def original(name,seed):
    c=ck(name,seed)
    m=wrapper(name,seed,c['stats'],c['clock'])
    m.net.load_state_dict(c['network'])
    return m
def grid_phase(r):
    phase=np.empty((len(r),76,2),'f4')
    for key,ii in r.groupby('key').indices.items():
        with np.load(GRID_CACHE/(key+'.npz')) as z:
            i=r.iloc[ii].idx.to_numpy()
            np.testing.assert_array_equal(z['time'][i],r.iloc[ii].t_us)
            phase[ii]=z['phase'][i[:,None]+np.arange(-25,51)]
    return phase
@torch.inference_mode()
def forward(m,b,hold=False):
    pred=[]; context=[]
    for start in range(0,len(b['y']),256):
        chunk={k:v[start:start+256] for k,v in b.items()}
        args=fit.input_args(chunk)
        if hold:
            args[2][:,26:]=args[2][:,26:27].clone()
        h,t=m.encode_inputs(*args)
        base=m.net if isinstance(m.net,HistoryModel) else m.net.baseline
        context.append(base.base.enc(h)[1][0].cpu().numpy())
        pred.append((m.net(h,t)*m.ys+m.ym).cpu().numpy())
    return np.concatenate(pred),np.concatenate(context)
