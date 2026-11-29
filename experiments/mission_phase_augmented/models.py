"""Causal fixed-grid phase generator and phase-forced Koopman predictors."""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mission_koopman_round2'))
from common import ROOT, Model, load_data
from supplemental import rate

CFG = yaml.safe_load((HERE/'research.yaml').read_text())
ARTIFACT_DIR = Path(os.environ.get('MISSION_PHASE_ARTIFACTS',HERE)).resolve()
RESULT = ARTIFACT_DIR/'results'
WEIGHTS = ARTIFACT_DIR/'weights'
COLUMNS = {'M3':slice(0,2), 'M4':slice(2,4), 'M5':slice(0,4), 'M6':slice(0,4)}


def load_split(device):
    bundles, stats = load_data('local',device)
    for bundle in bundles:
        origins = []
        for cache, rows in bundle['rows'].groupby('cache',sort=False):
            i = rows.origin_index.to_numpy()
            with np.load(ROOT/cache) as data:
                origins.append(np.stack((data['phase_rad'][i],data['state_features'][i,11]),-1))
        bundle['origin_phase_hz'] = torch.as_tensor(np.concatenate(origins),device=device)
    return bundles, stats


class PhaseClock(nn.Module):
    def __init__(self, stats):
        super().__init__()
        prof = pd.read_csv(HERE/CFG['frequency']['profile'])
        chosen = prof.loc[prof.train_mse.idxmin()]
        self.delay = int(chosen.delay)
        p = float(chosen.p)
        self.bias, self.gain = float(chosen.bias), float(chosen.gain)
        self.dt = CFG['dt']
        steps = torch.arange(CFG['future_steps'],dtype=torch.float64)
        lag = steps[:,None]-steps
        impulse = torch.where(lag>=0,(1-p)*p**lag.clamp_min(0),0.)
        self.register_buffer('impulse',impulse)
        self.register_buffer('free',p**(steps+1))
        self.register_buffer('mean',stats[2][2].detach().double().cpu())
        self.register_buffer('scale',stats[3][2].detach().double().cpu())

    def forward(self, history, plan, origin):
        demand = torch.cat((history[:,-self.delay:,-1],plan[:,:-self.delay,2]),dim=1)
        thrust = demand.double()*self.scale+self.mean
        freq = origin[:,1:2].double()*self.free+(self.bias+self.gain*thrust)@self.impulse.T
        previous = torch.cat((origin[:,1:2],freq[:,:-1]),dim=1)
        phase = origin[:,:1]+torch.cumsum((np.pi*self.dt)*(freq+previous),dim=1)
        return torch.stack((phase.cos(),phase.sin(),(2*phase).cos(),(2*phase).sin()),dim=-1).to(history.dtype)


def extend_inputs(layer, width):
    expanded = nn.Linear(layer.in_features+width,layer.out_features,bias=layer.bias is not None)
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:,:layer.in_features].copy_(layer.weight)
        if layer.bias is not None:
            expanded.bias.copy_(layer.bias)
    return expanded


def make(model_id):
    net = Model('nonlinear' if model_id=='M6' else 'koopman',CFG['hidden'])
    if model_id in COLUMNS:
        width = COLUMNS[model_id].stop-COLUMNS[model_id].start
        net.input = extend_inputs(net.input,width)
        if model_id=='M6':
            net.residual[0] = extend_inputs(net.residual[0],width)
    return net


def inputs(model_id, commands, features):
    if model_id in COLUMNS:
        return torch.cat((commands, features[:,:,COLUMNS[model_id]]),dim=-1)
    return commands


def weight_path(model_id, seed, step):
    if model_id in ('M0','M1','M2'):
        return HERE/'weights'/f'M0_{seed}_{step}.pt'
    return WEIGHTS/f'{model_id}_{seed}_{step}.pt'


class Predictor(nn.Module):
    """Normalized causal H26 history and U50 plan to eight physical outputs in the origin frame."""
    def __init__(self, model_id, net, stats, head=None):
        super().__init__()
        self.model_id = model_id
        self.net = net
        self.clock = PhaseClock(stats) if model_id!='M0' else None
        self.register_buffer('mean_y',stats[0].clone())
        self.register_buffer('scale_y',stats[1].clone())
        # M1 uses only two second-harmonic coefficients for q; M2 uses a 4 x 8 matrix.
        self.register_buffer('head',head)

    def forward(self, history, commands, origin_phase_hz):
        xi = self.clock(history,commands,origin_phase_hz) if self.clock is not None else None
        rollout = self.net(history,inputs(self.model_id,commands,xi))
        y = rollout[:,:,:8]*self.scale_y+self.mean_y
        if self.model_id=='M1':
            y[:,:,6] += xi[:,:,2:]@self.head
        if self.model_id=='M2':
            y = y+xi@self.head
        return y


def restore(model_id,seed,step,stats=None,head=None):
    ck = torch.load(weight_path(model_id,seed,step),weights_only=True,map_location='cpu')
    expected = 'koopman' if model_id in ('M0','M1','M2') else model_id
    assert (ck['kind'],ck['seed'],ck['steps'])==(expected,seed,step)
    if stats is None:
        stats = ck['stats']
    for a,b in zip(ck['stats'],stats):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    net = make(model_id)
    net.load_state_dict(ck['model'])
    if model_id in ('M1','M2') and head is None:
        head = torch.load(WEIGHTS/f'{model_id}_head_{seed}_{step}.pt',weights_only=True)
    return Predictor(model_id,net,stats,head).eval(),ck
