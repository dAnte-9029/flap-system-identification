"""Train-only linear diagnostic readout of logged origin phase from frozen coordinates."""
import numpy as np
import pandas as pd
import torch
from common import ROOT,OUT,load_data,restore,groups


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    bundles,stats=load_data('local','cpu')
    net=restore('koopman',stats)
    rows=[]
    xy=[]
    for bundle in bundles:
        x=bundle['x'][:,:26]
        coords=torch.cat((x[:,-1,:8],net.encode(x)),dim=1).numpy()
        phi=[]
        for path,g in bundle['rows'].groupby('cache',sort=False):
            with np.load(ROOT/path) as f: phi.extend(f['phase_rad'][g.origin_index])
        xy.append((coords,np.asarray(phi)))
    for name,sl in [('physical',slice(0,8)),('hidden',slice(8,None)),('both',slice(None))]:
        x,phi=xy[0]; xv,phiv=xy[1]
        X=x[:,sl].astype(float); center=X.mean(0); scale=X.std(0).clip(1e-8)
        X=(X-center)/scale
        val=(xv[:,sl]-center)/scale
        for k in [1,2]:
            y=np.stack((np.cos(k*phi),np.sin(k*phi)),1)
            target=np.stack((np.cos(k*phiv),np.sin(k*phiv)),1)
            intercept=y.mean(0)
            w=np.linalg.lstsq(X,y-intercept,rcond=None)[0]
            predicted=val@w+intercept
            for flight,ix in groups(bundles[1]):
                err=((predicted[ix]-target[ix])**2).sum()
                ref=((intercept-target[ix])**2).sum()
                rows.append(dict(readout=name,harmonic=k,flight=flight,r2=1-err/ref))
    pd.DataFrame(rows).to_csv(OUT/'phase_readout.csv',index=False)


if __name__=='__main__':
    main()
