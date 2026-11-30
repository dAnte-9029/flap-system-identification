"""Measure direct TCN cache support with step contexts fixed, and contrast closed rollout gradients."""
import torch
import pandas as pd
from model_data import ExplicitPredictor,features
from study import *
def main():
    torch.set_num_threads(1);records=[]
    for seed in SEEDS:
        ck=torch.load(snapshot("tcn","C2",seed,25,144),weights_only=True,map_location="cpu")
        state=ck["state"];net=ExplicitPredictor("tcn",state["mean"],state["scale"]);net.load_state_dict(state);net.eval()
        h0,i0=features("validation","C2");sel=np.linspace(0,len(h0)-1,6,dtype=int)
        hist=torch.tensor(h0[sel],requires_grad=True);init=torch.tensor(i0[sel])
        u=torch.tensor(np.load(CACHE/"validation/u.npy",mmap_mode="r")[sel]);steps=u.size(1)
        z=(hist-net.mean)/net.scale;nu=(u-net.mean[6:10])/net.scale[6:10]
        memory=net.encoder.initialize(z,steps)
        capacities=[len(c) for c in memory]
        d=[block.dilation for block in net.encoder.layers]
        assert capacities==[2*x for x in d]
        full=net(hist,u,init);lag=sum(capacities)
        for n in range(1,steps+1):
            frozen_state=(full[:,n-1].detach()-net.mean[:6])/net.scale[:6]
            hidden,memory=net.encoder.step(torch.cat((frozen_state,nu[:,n-1]),1),memory)
            if n>lag+2 and n not in (50,100):continue
            grad=torch.autograd.grad(net.increment(hidden)[:,2].sum(),hist,allow_unused=True,retain_graph=True)[0]
            measure=np.zeros(21) if grad is None else grad[:,:,:6].abs().amax((0,2)).numpy()
            hit=np.flatnonzero(measure>1e-12)-20
            expected=np.arange(max(n-lag,-20),1)
            np.testing.assert_array_equal(hit,expected)
            propagated=torch.autograd.grad(full[:,n,2].sum(),hist,retain_graph=True)[0][:,:,:6]
            records.append(dict(seed=seed,step=n,time_s=.02*n,cache_lengths=str(capacities),theory_nodes=len(expected),
                                measured_nodes=len(hit),history_nodes=" ".join(map(str,hit)),direct_max=measure.max(),closed_max=float(propagated.abs().max())))
    pd.DataFrame(records).to_csv(OUT/"tcn_direct_support.csv",index=False)
if __name__=="__main__":main()
