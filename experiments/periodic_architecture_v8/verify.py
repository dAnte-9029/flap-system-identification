"""Executable contracts for autonomous, oracle, and direct-history paths."""
import torch
from diagnostics import model_for,rollout
from archives import members, population
import numpy as np


def verify():
    torch.set_num_threads(1)
    rows=members().query("train_steps==25 and arm=='C1' and seed==17")
    native=population("development")[0]
    for row in rows.itertuples():
        net=model_for(row,"cpu").requires_grad_(False)
        h,u=[torch.tensor(np.load(native/(k+".npy"),mmap_mode="r")[:2]) for k in ("hRAW","u")]
        initial=h[:,-1,:6]
        z=((h-net.mean)/net.scale).requires_grad_()
        nu=(u-net.mean[6:10])/net.scale[6:10]
        start=(initial-net.mean[:6])/net.scale[:6]
        auto=rollout(net,z,nu,start)
        torch.testing.assert_close(auto*net.scale[:6]+net.mean[:6],net(h,u,initial))
        fixed=rollout(net,z,nu,start,fixed=auto.detach())
        torch.testing.assert_close(auto,fixed)
        local=rollout(net,z,nu,start,auto.detach(),1)
        torch.testing.assert_close(auto,local)
        truth=auto.detach()+.25
        changed=rollout(net,z,nu,start,truth,5)
        torch.testing.assert_close(changed[:,:6],auto[:,:6])
        memory=net.encoder.initialize(z,100)
        for i in range(6):
            state=truth[:,i] if i==5 else auto[:,i]
            hidden,memory=net.encoder.step(torch.cat([state,nu[:,i]],1),memory)
        torch.testing.assert_close(changed[:,6],truth[:,5]+.1*net.increment(hidden))
        if row.model=="tcn":
            # V3 receptive_field.py derives the support from the per-dilation cache lengths.
            capacity=sum(2*block.dilation for block in net.encoder.layers)
            for n in (1,10,25,30):
                grad=torch.autograd.grad(fixed[:,n,2].sum(),z,retain_graph=True)[0]
                hits=np.flatnonzero(grad[:,:,:6].abs().amax((0,2)).numpy()>1e-12)-20
                np.testing.assert_array_equal(hits,np.arange(max(n-capacity,-20),1))
        if row.model in ("tcn","transformer"):
            last=30 if row.model=="tcn" else 62
            grad=torch.autograd.grad(fixed[:,last+1,4].sum(),z)[0]
            assert grad.abs().max()==0
        print(row.model,"passed")
if __name__=="__main__":verify()
