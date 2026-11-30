"""Export shared physical-unit inputs, labels and aligned frozen outputs."""
from baseline import ROOT, V11, fit, checkpoint
from phase_tcn import data, Deploy, make, settings, input_args, Predictor, network
import torch
import numpy as np

ARCH = ROOT / 'archive'
MODELS = ('P0','P2','TransformerD1','TransformerD2','M5','M6')

def load_net(name, seed):
    if name in MODELS[-2:]:
        model = Deploy(make(name), name, 'D2', *settings('D2'))
        path = fit.V10 / 'weights' / f'D2_{name}_S0_{seed}_4800.pt'
    else:
        model = Predictor(network(name), name)
        path = checkpoint(name, seed, 8000) if name == 'P0' else V11 / 'weights' / f'{name}_{seed}_8000.pt'
    model.net.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['network'])
    return model.cuda().eval()

@torch.inference_mode()
def predict(model, b):
    args = input_args(b)
    return torch.cat([model(*[x[i:i+256] for x in args]) for i in range(0,len(args[0]),256)]).cpu().numpy()

def shared(split, b, r):
    r.to_csv(ARCH / f'{split}.csv.gz',index=False)
    for k in ('y','head','u','pos','psi','phase'):
        arr = b[k]
        if k == 'head': arr = arr[:,:26]
        if k == 'phase': arr = arr[:,25]
        np.save(ARCH / f'{split}_{k}.npy',arr)

if __name__ == '__main__':
    fit.gpu()
    b,r=fit.dataset('dev')
    shared('dev',b,r)
    for name in MODELS:
        for seed in fit.SEEDS:
            pred=predict(load_net(name,seed),b)
            assert np.isfinite(pred).all()
            np.save(ARCH / f'dev_{name}_{seed}.npy',pred)
