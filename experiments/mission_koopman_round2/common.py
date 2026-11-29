from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mission_koopman'))
from experiment import ROOT, Model, load_data, AXES
from evaluate import event_features, scores, velocity_ned, INPUTS

ORIGINAL=ROOT/'.worktrees/mission-koopman-v1/experiments/mission_koopman/results'
OUT=HERE/'results'
LOCAL_AXES=['roll','pitch','v_forward','v_right','vD','p','q','r']


def groups(bundle):
    return [(f,g.index.to_numpy()) for f,g in bundle['rows'].groupby('log_id')]


def restore(kind, stats):
    ck=torch.load(ORIGINAL/f'local_{kind}_16.pt',map_location='cpu',weights_only=True)
    assert ck['steps']==1600
    for a,b in zip(stats,ck['stats']):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    net=Model(kind,16)
    net.load_state_dict(ck['model'])
    return net.eval()


@torch.no_grad()
def rollout(net,bundle,commands):
    return torch.cat([net(x,u) for x,u in zip(bundle['x'][:,:26].split(128),commands.split(128))])


def physical(z,stats):
    return (z[:,:,:8]*stats[1]+stats[0]).detach().numpy()


def full_scores(values,bundle,kind,mode):
    return scores(values,bundle['y'][:,26:].numpy(),bundle,'local',kind,16,mode,
                  np.ones(len(values),dtype=bool),'all')
