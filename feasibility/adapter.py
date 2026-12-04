"""Physical-unit batched inference for the frozen V10 RAW members."""
from pathlib import Path
import hashlib
import sys
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
TREES = HERE.parents[1]
FULL = TREES / 'periodic-dynamics-architecture-comparison-v10'
ARCHIVE = HERE.parent / 'experiments/periodic_architecture_v10/results'
sys.path.insert(0, str(FULL / 'experiments/periodic_architecture_v2'))
from learner import ExplicitPredictor


class Adapter:
    def __init__(self, row):
        path = FULL / row.weight
        assert str(path) == row.local_weight_path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.weight_sha256
        state = torch.load(path, map_location='cpu', weights_only=True)['state']
        self.net = ExplicitPredictor(row.architecture, state['mean'], state['scale']).eval()
        self.net.load_state_dict(state)
        self.mean, self.scale = self.net.mean, self.net.scale

    def reset(self, history, steps):
        if history.shape[1:] != (21, 16) or steps < 1:
            raise ValueError('expected batch x 21 x 16 history and positive episode capacity')
        h = (history-self.mean)/self.scale
        return h[:, -1, :6], self.net.encoder.initialize(h, steps)

    def step(self, state, command):
        x, mem = state
        u = (command-self.mean[6:10])/self.scale[6:10]
        z, mem = self.net.encoder.step(torch.cat([x, u], 1), mem)
        x = x + .1*self.net.increment(z)
        return (x, mem), x*self.scale[:6]+self.mean[:6]

    @torch.inference_mode()
    def rollout(self, history, tape):
        state = self.reset(history, tape.size(1))
        path = []
        for cmd in tape.unbind(1):
            state, y = self.step(state, cmd)
            path.append(y)
        return torch.stack(path, 1)

    def paired(self, history, tape, offset):
        return self.rollout(history, tape+offset), self.rollout(history, tape-offset)


def members():
    df = pd.read_csv(ARCHIVE/'matrix_135.csv').merge(
        pd.read_csv(ARCHIVE/'local_weight_paths.csv'), on=['id', 'weight_sha256'], validate='one_to_one')
    df = df.query("configuration=='C1' and train_steps==100 and training_s==2 and architecture in ['gru','tcn','transformer']").sort_values(['architecture','seed'])
    assert list(df.seed)==[17,29,43]*3 and df.normalization_sha256.nunique()==1
    return df
