"""Exact normalized local derivatives on the chronological middle window of each flight."""
import sys
from diagnostics import AXES, model_for,rollout
from archives import HERE,members,population
import pandas as pd
import numpy as np
import torch


def run(pop,smoke=False):
    native,_,_=population(pop)
    ids=pd.read_parquet(native/"windows.parquet").sort_values(["flight","decision_us"])
    sample=ids.groupby("flight").nth(0) if smoke else pd.concat([g.iloc[[len(g)//2]] for _,g in ids.groupby("flight")])
    raw,avg,u=[torch.tensor(np.load(native/(k+".npy"),mmap_mode="r")[sample.index]) for k in ("hRAW","hAVG","u")]
    out=HERE/"sensitivity"/pop
    out.mkdir(exist_ok=True,parents=True)
    for row in members().query("train_steps in [25,100]").itertuples():
        dest=out/(row.id+".parquet")
        if dest.exists() and not smoke:continue
        net=model_for(row,"cpu").requires_grad_(False)
        h=raw if row.arm in ("C1","C2") else avg
        if row.arm.startswith("D"):
            res=(raw-avg)[:,:,:6]
            h=torch.cat([h,res if row.arm=="D2" else torch.zeros_like(res)],-1)
        z=((h-net.mean)/net.scale).requires_grad_()
        nu=(u-net.mean[6:10])/net.scale[6:10]
        init=((raw if row.arm=="C1" else avg)[:,-1,:6]-net.mean[:6])/net.scale[:6]
        full=rollout(net,z,nu,init)
        direct=rollout(net,z,nu,init,fixed=full.detach())
        rows=[]
        def save(mode,k,a,values,offset):
            for i,(flight,win) in enumerate(zip(sample.flight,sample.window)):
                rows.append((flight,win,mode,k,a,offset,values[i].tolist()))
        for mode,path in (("direct",direct),("full",full)):
            for k in (1,10,25,50,100):
                for a,axis in enumerate(AXES):
                    grad=torch.autograd.grad(path[:,k,a].sum(),z,retain_graph=True)[0]
                    save(mode,k,axis,grad[:,:,:6].norm(dim=-1).detach().numpy(),0)
                    if row.arm.startswith("D"):
                        save(mode+"_residual",k,axis,grad[:,:,16:].norm(dim=-1).detach().numpy(),0)
        with torch.no_grad():
            for start,end in ((0,7),(7,14),(14,21)):
                changed=z.detach().clone()
                if row.arm.startswith("D"):
                    changed[:,start:end,16:]=0
                    mode="residual_removed"
                else:
                    # Move only the six motion channels along the observed RAW-minus-AVG direction.
                    changed[:,start:end,:6]-=.1*(raw-avg)[:,start:end,:6]/net.scale[:6]
                    mode="local_residual_direction"
                diff=rollout(net,changed,nu,init)-full
                for a,axis in enumerate(AXES):
                    save(mode,100,axis,diff[:,1:,a].numpy(),start)
        if smoke:return
        pd.DataFrame(rows,columns=["flight","window","mode","step","axis","offset","values"]).to_parquet(dest,index=False)
        print(pop,row.id,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1],len(sys.argv)>2)
