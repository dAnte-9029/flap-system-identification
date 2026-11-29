"""Explicit motion history and independently supplied rollout origin; Phase I weights are compatible."""
import torch
from protocol import *
from model import Predictor

class ExplicitPredictor(Predictor):
    def forward(self,history,commands,initial):
        h=(history-self.mean)/self.scale
        u=(commands-self.mean[6:10])/self.scale[6:10]
        memory=self.encoder.initialize(h,u.size(1))
        state=(initial-self.mean[:6])/self.scale[:6]
        path=[state]
        for command in u.unbind(1):
            z,memory=self.encoder.step(torch.cat((state,command),1),memory)
            state=state+.1*self.increment(z)
            path.append(state)
        return torch.stack(path,1)*self.scale[:6]+self.mean[:6]

def native_loss(net,data):
    history,initial,commands,*targets=data
    path=net(history,commands,initial)
    total=0.
    for ch,(t,mask,y) in enumerate((targets[:3],targets[3:])):
        pos=(t*50).clamp(0,25)
        left=pos.long().clamp_max(24)
        idx=left[:,:,None].expand(-1,-1,3)
        series=path[:,:,3*ch:3*ch+3]
        pred=torch.lerp(series.gather(1,idx),series.gather(1,idx+1),(pos-left)[:,:,None])
        sq=((pred-y)/net.scale[3*ch:3*ch+3]).square().mean(-1)
        total=total+(sq*mask).sum(1)/mask.sum(1)
    return total*.5

def inputs(split,arm):
    import numpy as np
    hist,target=ARMS[arm];folder=CACHE/split
    def read(key):return np.load(folder/(key+".npy"),mmap_mode="r")
    h=read("h"+hist)
    start=(h if hist==target else read("h"+target))[:,-1,:6]
    return [h,start,read("u")[:,:25]]+[read(k+ch) for ch in "vw" for k in ("t","m",target)]

def check():
    import numpy as np
    from train_member import loss_items
    from protocol import dump
    torch.set_num_threads(1)
    b1=inputs("validation","B1"); b2=inputs("validation","AVG")
    for a,b in zip(b1[1:],b2[1:]):np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(b1[0][:,:,6:],b2[0][:,:,6:])
    assert not np.array_equal(b1[0][:,:,:6],b2[0][:,:,:6])
    batch=[[torch.tensor(x[:8]) for x in group] for group in (b1,b2)]
    records={}
    for m in MODELS:
        ck=torch.load(LEGACY/"results/members"/f"{m}_AVG_17/best.pt",weights_only=True,map_location="cpu")
        state=ck["state"]
        old=Predictor(m,state["mean"],state["scale"]);net=ExplicitPredictor(m,state["mean"],state["scale"])
        for mod in (old,net):mod.load_state_dict(state);mod.eval()
        with torch.no_grad():
            h,init,u,*rest=batch[1]
            p=net(h,u,init);q=old(h,u)
            torch.testing.assert_close(p,q,rtol=0,atol=0)
            torch.testing.assert_close(native_loss(net,batch[1]),loss_items(old,[h,u,*rest]),rtol=0,atol=0)
            h1=batch[0][0];test=net(h1,u,init)
            torch.testing.assert_close(test[:,0],init,atol=2e-6,rtol=1e-6)
            assert (test[:,1:]-p[:,1:]).abs().max()>0
        records[m]=dict(params=sum(x.numel() for x in net.parameters()),b2_prediction_max_error=0,b2_native_loss_max_error=0)
    dump(OUT/"interface_check.json",records)

if __name__=="__main__":check()
