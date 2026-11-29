"""Check time alignment, frame equivalence, closed-form convolution and input causality."""
import json

import numpy as np
import torch

from experiment import OUT, Model, load_data, rotate


def main():
    torch.set_num_threads(1)
    (tn,vn),_ = load_data('ned','cpu')
    (tl,vl),_ = load_data('local','cpu')
    results = {}
    for ned,loc in [(tn,tl),(vn,vl)]:
        assert ned['rows'].window_id.equals(loc['rows'].window_id)
        back = rotate(loc['y'][:,:,2:5].numpy(),-loc['psi'].numpy())
        err = float(np.abs(back-ned['y'][:,:,2:5].numpy()).max())
        assert err < 3e-6
        np.testing.assert_allclose(loc['heading'][:,25],np.tile([0,1],(len(back),1)),atol=1e-6)
        assert torch.equal(loc['future'],loc['x'][:,26:,-3:])
        results[str(ned['rows'].partition.iloc[0])] = dict(windows=len(back),flights=ned['rows'].log_id.nunique(),
            max_inverse_rotation_m_s=err,dates=sorted(ned['rows'].log_id.str.split('/').str[0].unique()))
    def ck(frame,kind):
        m=Model(kind,16).eval()
        m.load_state_dict(torch.load(OUT/f'{frame}_{kind}_16.pt',weights_only=True,map_location='cpu')['model'])
        return m
    x,u=vl['x'][:4,:26],vl['future'][:4]
    with torch.no_grad():
        for kind in ['koopman','nonlinear','autonomous']:
            m=ck('local',kind)
            pred=m(x,u)
            alt=u.clone();alt[:,12:]+=1
            assert torch.equal(pred[:,:12],m(x,alt)[:,:12])
            if kind=='autonomous': assert torch.equal(pred,m(x,alt))
            if kind=='koopman':
                z=torch.cat((x[:,-1,:8],m.encode(x)),dim=1)
                seq=[]
                for uk in u.unbind(1):
                    z=z+m.drift(z)+m.input(uk)
                    seq.append(z)
                err=(pred-torch.stack(seq,1)).abs().max().item()
                assert err<1e-4
                results['parallel_vs_serial_max_normalized']=err
    results['prefix_and_autonomous_input_invariance']='passed'
    (OUT/'checks.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
