"""Evaluate trained objective components on complete fixed support for both data splits."""
import json
import numpy as np
import pandas as pd
import torch
from engine import AXES,MAIN,RESULTS,V7,loss_weights,v7
from compare import data,restore


@torch.inference_mode()
def main():
    bundles,stats=v7.prior.load_split('cpu')
    clock=v7.prior.PhaseClock(stats)
    threshold=json.loads((V7/'results/p_thresholds.json').read_text())['abs_grid_delta_p_rad_s']
    train_rate=(bundles[0]['y'][:,25:,5].diff(dim=1).abs()>=threshold).float().mean()
    rows=[]
    frame=data().query('model in @MAIN')
    for (m,l,sc,seed),g in frame.groupby(['model','loss','schedule','seed']):
        for step in (1600,3200):
            net,_=restore(m,l,sc,seed,step)
            for split,b in zip(('train','validation'),bundles):
                w=loss_weights(bundles[0],stats,l)
                tape=v7.plan(m,b,clock)
                k=torch.randint(1,51,(len(tape),),generator=torch.Generator().manual_seed(812))
                summed=torch.zeros(8,dtype=torch.float64); latent=0.
                for ix in torch.arange(len(tape)).split(128):
                    z=net(b['x'][ix,:26],tape[ix])
                    se=(z[:,:,:8]-b['target'][ix]).square()*w
                    if l.endswith('event'):
                        flags=b['y'][ix,25:,5].diff(dim=1).abs()>=threshold
                        se[:,:,5]*=(1.+flags.float())/(1.+train_rate)
                    summed+=se.double().mean((0,1))*len(ix)
                    target=net.encode(b['x'][ix[:,None],k[ix,None]+torch.arange(26)])
                    latent+=(z[torch.arange(len(ix)),k[ix]-1,8:]-target).square().double().mean().item()*len(ix)
                contributions=(summed/len(tape)/8).numpy()
                latent=.1*latent/len(tape)
                total=contributions.sum()
                rows.append(dict(model=m,loss=l,schedule=sc,seed=seed,step=step,split=split,
                         **dict(zip(AXES,contributions)),physical=total,weighted_latent=latent,
                         latent_over_physical=latent/total,horizontal_share=contributions[2:4].sum()/total))
    pd.DataFrame(rows).to_csv(RESULTS/'fixed_objectives.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
