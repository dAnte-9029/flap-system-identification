"""Quantify phase association at initialization and the factual forcing of the frozen oscillatory pair."""
import numpy as np
import pandas as pd
import torch

from common import OUT,ROOT,INPUTS,LOCAL_AXES,load_data,restore,groups,rollout
from frozen import phase_rows,bands


def wing_projection(x,phi):
    """Variance explained jointly by sin and cos at the observed origin phase."""
    x=x-x.mean(0,keepdims=True)
    h=np.column_stack((np.cos(phi),np.sin(phi)))
    h-=h.mean(0)
    fitted=h@np.linalg.lstsq(h,x,rcond=None)[0]
    return (fitted**2).sum()/(x**2).sum()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    (_,bundle),stats=load_data('local','cpu')
    net=restore('koopman',stats)
    A=np.eye(24)+net.drift.weight.numpy()
    lam,V=np.linalg.eig(A); W=np.linalg.inv(V)
    hz=np.angle(lam)/(2*np.pi*.02)
    phase,freq=phase_rows(bundle)
    j=np.argmin(abs(hz-np.median(freq)))
    assert hz[j]>0
    hist=bundle['x'][:,:26]
    z0=torch.cat((hist[:,-1,:8],net.encode(hist)),dim=-1).numpy()
    a0=z0@W[j];phi0=[]
    for path,rows in bundle['rows'].groupby('cache',sort=False):
        with np.load(ROOT/path) as f: phi0.extend(f['phase_rad'][rows.origin_index])
    phi0=np.array(phi0)
    pairs=[]
    coord=np.stack((a0.real,a0.imag),axis=-1)
    for flight,ix in groups(bundle):
        pairs.append(dict(flight=flight,frequency=hz[j],phase_r2=wing_projection(coord[ix],phi0[ix]),
                          phase2_r2=wing_projection(coord[ix],2*phi0[ix])))
    pd.DataFrame(pairs).to_csv(OUT/'mode_phase.csv',index=False)
    # Reconstruct the entire mode coordinate, splitting linear superposition into five terms.
    u=bundle['future'].numpy()
    b=W[j]@net.drift.bias.numpy()
    B=W[j]@net.input.weight.numpy()
    output=V[:8,j]*stats[1].numpy()
    terms={}
    terms['initial']=a0[:,None]*lam[j]**np.arange(1,51)
    for channel,force in [(c,u[:,:,k]*B[k]) for k,c in enumerate(INPUTS)]+[('bias',np.broadcast_to(b,u.shape[:2]))]:
        series=np.empty(force.shape,dtype=complex)
        current=np.zeros(len(u),dtype=complex)
        for k in range(50):
            current=lam[j]*current+force[:,k]
            series[:,k]=current
        terms[channel]=series
    actual=rollout(net,bundle,bundle['future']).numpy()@W[j]
    np.testing.assert_allclose(sum(terms.values()),actual,atol=2e-5)
    rows=[]
    for channel,seq in terms.items():
        # Report within-window variation, removing a constant modal output offset.
        decoded=2*np.real((seq-seq.mean(1,keepdims=True))[:,:,None]*output)
        for flight,ix in groups(bundle):
            rows.append(dict(flight=flight,component=channel,**dict(zip(LOCAL_AXES,np.sqrt((decoded[ix]**2).mean((0,1)))))))
    pd.DataFrame(rows).to_csv(OUT/'mode_factual_drive.csv',index=False)


if __name__=='__main__':
    main()
