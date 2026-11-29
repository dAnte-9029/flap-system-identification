"""Numerical checks for origin-only phase and the affine phase-forced recurrence."""
import sys
import numpy as np
import pandas as pd
import torch

from models import CFG, HERE, COLUMNS, Model, PhaseClock, inputs, load_split, make
sys.path.insert(0,str(HERE.parent/'mission_frequency_timing'))
from delay import predict_delay
sys.path.insert(0,str(HERE.parent/'mission_frequency'))
import study as v4


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    bundles,stats = load_split('cpu')
    clock = PhaseClock(stats)
    profile = pd.read_csv(HERE/CFG['frequency']['profile'])
    m = profile.loc[profile.train_mse.idxmin()].to_dict()
    m['delay'] = int(m['delay'])
    for bundle in bundles:
        h = bundle['x'][:,:26]
        u = bundle['future']
        origin = bundle['origin_phase_hz']
        xi = clock(h,u,origin)
        # Raw reference used only in the check. Only index 25 of f, and column 0 of phi are used.
        raw,f,phi = v4.load_windows(bundle)
        expected = phi[:,:1]+v4.integrate(predict_delay(m,raw,f[:,25]),f[:,25])
        np.testing.assert_allclose(xi.numpy(),np.concatenate((v4.cs(expected),v4.cs(2*expected)),-1),atol=2e-6,rtol=0)
        changed = u.clone()
        changed[:,10:,2] += 2
        torch.testing.assert_close(clock(h,changed,origin)[:,:14],xi[:,:14],atol=0,rtol=0)
        assert not torch.equal(clock(h,changed,origin)[:,14:],xi[:,14:])
        for mid in COLUMNS:
            torch.manual_seed(17)
            net = make(mid)
            torch.manual_seed(17)
            base = Model('nonlinear' if mid=='M6' else 'koopman',16)
            cmd = inputs(mid,u[:5],xi[:5])
            torch.testing.assert_close(net(h[:5],cmd),base(h[:5],u[:5]),atol=2e-6,rtol=1e-6)
            net.input.weight[:,3:].normal_(std=.03)
            z = torch.cat((h[:5,-1,:8],net.encode(h[:5])),1)
            states = []
            for a in cmd.unbind(1):
                residual = net.residual(torch.cat((z,a),-1)) if mid=='M6' else 0
                z = z+net.drift(z)+net.input(a)+residual
                states.append(z)
            torch.testing.assert_close(net(h[:5],cmd),torch.stack(states,1),atol=3e-5,rtol=2e-5)
    print('Phase matches v5 on both splits. Delayed plan indexing and explicit 50-step recurrences passed.')


if __name__=='__main__':
    main()
