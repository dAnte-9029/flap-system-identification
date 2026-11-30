"""Continue the three archived P0 models using the original V11 trainer."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V11 = ROOT.parent / 'mission_phase_tcn'
sys.path.insert(0, str(V11))
import fit

def checkpoint(name, seed, step):
    folder = V11 if step <= 4800 else ROOT
    return folder / 'weights' / f'{name}_{seed}_{step}.pt'

if __name__ == '__main__':
    fit.gpu()
    fit.HOME_DIR = ROOT
    fit.RESULT = ROOT / 'results'
    fit.checkpoint = checkpoint
    train, roster = fit.dataset('train')
    dev, evaluation = fit.dataset('dev')
    args = fit.input_args(dev)
    for seed in fit.SEEDS:
        fit.fit('P0', seed, 8000, train, roster, dev, evaluation, args)
        load = lambda path: fit.torch.load(path, map_location='cpu', weights_only=False)
        p0 = load(checkpoint('P0', seed, 8000))
        p2 = load(V11 / 'weights' / f'P2_{seed}_8000.pt')
        assert p0['sample_sha'] == p2['sample_sha']
        assert fit.torch.equal(p0['sampler_plan_final_rng'], p2['sampler_plan_final_rng'])
