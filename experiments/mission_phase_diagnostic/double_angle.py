"""Use the algebraic double of a train-decoded fundamental phase as a nonlinear information probe."""
import numpy as np
import pandas as pd
import torch
from scipy.fft import dct
from run import OUT, load_net, load_data, groups, observations, fit, decode, cs, rollout, z0


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    (tr,v),s=load_data('local','cpu')
    pt,_=observations(tr)
    pv,_=observations(v)
    rows=[]; paths=[]
    co=pd.read_csv(OUT/'coefficients.csv').set_index(['seed','step'])
    for seed in (17,23,42):
        for step in (1600,3200):
            net=load_net('koopman',seed,step,s)
            ab=co.loc[(seed,step),['a','b']].to_numpy()
            fixed=fit(z0(net,tr),cs(pt[:,0]))
            ref=cs(2*pt[:,0]).mean(0)
            for drive in ['logged','hold']:
                series=[]
                for bundle in [tr,v]:
                    u=bundle['future']
                    if drive=='hold': u=u[:,:1].expand_as(u)
                    series.append(rollout(net,bundle,u).numpy())
                zt,zv=series
                base_q=zv[:,:,6]*s[1][6].item()+s[0][6].item()
                for method in ['fixed','horizon']:
                    second=[]
                    for k in range(50):
                        head=fixed if method=='fixed' else fit(zt[:,k],cs(pt[:,k+1]))
                        xy=decode(zv[:,k],head)
                        second.append(cs(2*np.arctan2(xy[:,1],xy[:,0])))
                    f2=np.stack(second,axis=1)
                    err=(v['y'][:,26:,6].numpy()-base_q)-f2@ab
                    mseband=np.square(dct(err,axis=1,norm='ortho')[:,12:22]).sum(1)/50
                    truth=cs(2*pv[:,1:])
                    for flight,ix in groups(v):
                        r2=1-np.square(f2[ix]-truth[ix]).sum((0,2))/np.square(truth[ix]-ref).sum((0,2))
                        for k in [9,24,49]:
                            rows.append(dict(step=step,seed=seed,drive=drive,method=method,flight=flight,k=k+1,r2=r2[k]))
                        if drive=='logged':
                            paths.append(dict(step=step,seed=seed,method=method,flight=flight,
                                rmse=np.sqrt(np.square(err[ix]).mean()),band_mse=mseband[ix].mean(),
                                endpoint=np.sqrt(np.square(err[ix,-1]).mean())))
    for name,data in [('double_angle_probe',rows),('double_angle_q',paths)]:
        pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    print(pd.DataFrame(rows).query('step==3200').groupby(['drive','method','k']).r2.mean().unstack())
    print(pd.DataFrame(paths).query('step==3200').groupby('method')[['rmse','band_mse','endpoint']].mean())


if __name__=='__main__':main()
