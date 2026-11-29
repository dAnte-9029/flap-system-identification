"""Transport the train-fitted origin phase readout along the frozen model's own rollout."""
import numpy as np
import pandas as pd
import torch

from common import OUT,ROOT,groups,load_data,restore,rollout
from frozen import phase_rows


def origin_phase(bundle):
    batches=[]
    for path,g in bundle['rows'].groupby('cache',sort=False):
        with np.load(ROOT/path) as f: batches.append(f['phase_rad'][g.origin_index])
    return np.concatenate(batches)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    (train,val),s=load_data('local','cpu')
    rows=[]
    phi=origin_phase(train)
    future,_=phase_rows(val)
    for kind in ['koopman','nonlinear']:
        m=restore(kind,s)
        x=train['x'][:,:26]
        z=torch.cat((x[:,-1,:8],m.encode(x)),dim=1).numpy().astype(float)
        center=z.mean(0); scale=z.std(0)
        design=(z-center)/scale
        for name,u in [('logged',val['future']),('all_hold',val['future'][:,:1].expand_as(val['future']))]:
            zv=(rollout(m,val,u).numpy()-center)/scale
            for n in [1,2]:
                target=np.stack((np.cos(n*phi),np.sin(n*phi)),axis=-1)
                intercept=target.mean(0)
                w=np.linalg.lstsq(design,target-intercept,rcond=None)[0]
                pred=zv@w+intercept
                obs=np.stack((np.cos(n*future),np.sin(n*future)),axis=-1)
                for flight,ix in groups(val):
                    err=np.square(pred[ix]-obs[ix]).sum((0,2))
                    ref=np.square(obs[ix]-intercept).sum((0,2))
                    for k,r2 in enumerate(1-err/ref):
                        rows.append(dict(model=kind,drive=name,harmonic=n,flight=flight,time=(k+1)*.02,r2=r2))
    pd.DataFrame(rows).to_csv(OUT/'phase_transport.csv',index=False)


if __name__=='__main__': main()
