"""Scales and full-training-objective gradients at the archived checkpoints."""
import numpy as np
import pandas as pd
import torch
from engine import AXES,MAIN,RESULTS,SEEDS,V7,loss_weights,v7
from common import groups


def gradient_audit(net,model,b,clock,stats,seed,step):
    net.eval()
    tape=v7.plan(model,b,clock)
    pars=list(net.named_parameters())
    enc=np.concatenate([np.full(p.numel(),name.startswith(('enc.','base.enc.'))) for name,p in pars])
    H=b['x'][:,:26]; target=b['target']
    offsets=torch.arange(26)
    times=torch.randint(1,51,(len(H),),generator=torch.Generator().manual_seed(812))
    sums=np.zeros((9,len(enc)))
    for idx in torch.arange(len(H)).split(96):
        out=net(H[idx],tape[idx])
        se=(out[:,:,:8]-target[idx]).square().mean((0,1))
        k=times[idx]
        latent=(out[torch.arange(len(idx)),k-1,8:]-net.encode(b['x'][idx[:,None],k[:,None]+offsets])).square().mean()
        for j,term in enumerate([*se.unbind(),latent]):
            g=torch.autograd.grad(term,[p for _,p in pars],retain_graph=j<8,allow_unused=True)
            sums[j]+=len(idx)/len(H)*np.concatenate([(t if t is not None else torch.zeros_like(p)).detach().numpy().ravel()
                                                      for t,(_,p) in zip(g,pars)])
    cosrows=[]; weights=[]
    for name,mask in [('encoder',enc),('propagation',~enc)]:
        axes=sums[:,mask]; norm=np.linalg.norm(axes,axis=1)
        unit=axes/np.maximum(norm,1e-30)[:,None]
        labels=AXES+['consistency']
        meta=dict(model=model,seed=seed,step=step,group=name)
        for i,label in enumerate(labels):
            for j,other in enumerate(labels):
                cosrows.append(dict(meta,axis=label,other=other,norm=norm[i],cosine=unit[i]@unit[j]))
        for loss in ('L0','L1','L2'):
            w=loss_weights(b,stats,loss).numpy()
            physical=w@axes[:8]/8
            horizontal=w[2:4]@axes[2:4]/8
            latent=.1*axes[-1]
            weights.append(dict(meta,loss=loss,physical_norm=np.linalg.norm(physical),
                 horizontal_norm=np.linalg.norm(horizontal),latent_norm=np.linalg.norm(latent),
                 latent_physical_cosine=(latent@physical)/max(1e-30,np.linalg.norm(latent)*np.linalg.norm(physical)),
                 horizontal_rest_cosine=(horizontal@(physical-horizontal))/max(1e-30,np.linalg.norm(horizontal)*np.linalg.norm(physical-horizontal))))
    return cosrows,weights


def main():
    (tr,va),s=v7.prior.load_split('cpu')
    y=tr['y'].double()
    arrays=[y.mean((0,1)),y.std((0,1),unbiased=False),y.square().mean((0,1)).sqrt(),s[1]]
    scale=pd.DataFrame(dict(axis=AXES,**{k:t.numpy() for k,t in zip(['mean','std_population','rms','original_scale'],arrays)}))
    for l in ('L0','L1','L2'):
        scale[l]=loss_weights(tr,s,l).numpy()
    scale.to_csv(RESULTS/'scale.csv',index=False)
    orig=pd.read_csv(V7/'results/fixed_split_losses.csv').query('model in @MAIN')
    parts=[]
    for loss in ('L0','L1','L2'):
        contrib=orig[AXES]*scale[loss].to_numpy()/8
        out=orig[['model','step','seed','split']].copy()
        out['evaluated_objective']=loss
        out['physical']=contrib.sum(axis=1)
        for a in AXES:
            out[a+'_contribution']=contrib[a]
            out[a+'_share']=contrib[a]/out.physical
        parts.append(out)
    pd.concat(parts).to_csv(RESULTS/'original_loss_contributions.csv',index=False)
    clock=v7.prior.PhaseClock(s)
    cosrows=[]; weights=[]
    for m in MAIN:
        for seed in SEEDS:
            for step in (1600,3200):
                c,w=gradient_audit(v7.restore(m,seed,step,s)[0],m,tr,clock,s,seed,step)
                cosrows+=c; weights+=w
    pd.DataFrame(cosrows).to_csv(RESULTS/'gradient_directions.csv',index=False)
    pd.DataFrame(weights).to_csv(RESULTS/'gradient_balance.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
