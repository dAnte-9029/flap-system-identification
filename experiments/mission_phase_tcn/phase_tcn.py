"""Round 11 interface. Only history, origin observations and planned controls enter forward."""
import os
import sys
from pathlib import Path

HOME_DIR = Path(__file__).resolve().parent
V10 = HOME_DIR.parent / 'mission_expanded'
sys.path.insert(0, str(V10))
from scoring import Deploy, settings, input_args, scope, evaluate_model
from model import gpu, torch, np, pd, tensor, nn, make, rate
import importlib.util
spec = importlib.util.spec_from_file_location("expanded_training", V10 / "train.py")
expanded_training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(expanded_training)
sampling_plan = expanded_training.sampling_plan
from paths import AXES, SEEDS
import data

data.DATA = Path(os.environ.get('MISSION_V10_BUNDLES',
    '/home/zn/flap-system-identification/.worktrees/mission-expanded-v10/experiments/mission_expanded/.data'))
RESULT = HOME_DIR / 'results'
VARIANTS = ('P0','P1','P2','P3','P4')

def dataset(split):
    roster = data.rows()
    selected = roster[(roster.split == split) & (roster['mode'] == 3)].copy()
    selected['scope'] = scope(selected)
    batch, frame = data.load(selected)
    if split == 'train':
        assert (len(frame), frame.date.nunique(), frame.flight.nunique()) == (32086,12,73)
    else:
        new = frame[frame.scope == 'new_mission']
        assert (len(new), new.date.nunique(), new.flight.nunique()) == (15727,5,34)
    return batch, frame

def arm(name):
    return 'D1' if name == 'TransformerD1' else 'D2'

def network(name):
    return make('TCNphase' if name in VARIANTS else 'Transformerphase')

class Predictor(Deploy):
    def __init__(self, net, variant):
        super().__init__(net, variant, arm(variant), *settings(arm(variant)))
        self.variant = variant
        mask = {'P0':[0,0,0,0], 'P2':[1,1,0,0], 'P3':[0,0,1,1]}
        self.register_buffer('mask4', torch.tensor(mask.get(variant,[1,1,1,1])))
        self.register_buffer('time_grid', .02*torch.arange(1,51,dtype=torch.float64))

    def prepare(self,y,head,u,origin, extra):
        un=(u-self.um)/self.us
        h=torch.cat([(y-self.ym)/self.ys,head,un[:,:26]],-1)
        return h, un[:,26:]

    def angles(self,u,origin,hold=False):
        # Thrust plan begins at column 26. Each output uses the previous interval's plan.
        if hold or self.variant=='P4':
            return origin[:,:1].double()+2*np.pi*origin[:,1:2].double()*self.time_grid
        demand=u[:,26-self.delay:76-self.delay,2].double()
        hz=origin[:,1:2].double()*self.free+(self.bias+self.gain*demand)@self.kernel.T
        prev=torch.cat([origin[:,1:2],hz[:,:-1]],1)
        return origin[:,:1]+torch.cumsum(.02*np.pi*(hz+prev),1)

    def features(self,angle, shift1=0.,shift2=0.):
        a=angle+shift1
        b=2*angle+shift2
        return torch.stack([a.cos(),a.sin(),b.cos(),b.sin()],-1).float()*self.mask4

    def encode_inputs(self,y,head,u,origin,extra):
        h,un=self.prepare(y,head,u,origin,extra)
        if self.variant=='P0':
            phase=un.new_zeros((len(u),50,4))
        else:
            phase=self.features(self.angles(u,origin))
        return h,torch.cat([un,phase],-1)

    def forward(self,y,head,u,origin,extra):
        h,tape=self.encode_inputs(y,head,u,origin,extra)
        return self.net(h,tape)*self.ys+self.ym

def checkpoint(name,seed,k):
    if name.startswith('Transformer') and k==4800:
        return V10/'weights'/f'{arm(name)}_Transformerphase_S0_{seed}_{k}.pt'
    return HOME_DIR/'weights'/f'{name}_{seed}_{k}.pt'

def restore(name,seed,k):
    model=Predictor(network(name),name).cuda().eval()
    ck=torch.load(checkpoint(name,seed,k),map_location='cpu',weights_only=False)
    model.net.load_state_dict(ck['network'])
    return model
