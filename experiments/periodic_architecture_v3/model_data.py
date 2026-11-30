import torch
from study import *
from learner import ExplicitPredictor
def features(part,arm):
    raw=np.load(CACHE/part/"hRAW.npy",mmap_mode="r")
    avg=np.load(CACHE/part/"hAVG.npy",mmap_mode="r")
    h=raw if HISTORY[arm]=="RAW" else avg
    if arm.startswith("D"):
        extra=raw[:,:,:6]-avg[:,:,:6] if arm=="D2" else np.zeros_like(avg[:,:,:6])
        h=np.concatenate((avg,extra),axis=-1)
    initial=(raw if TARGET[arm]=="RAW" else avg)[:,-1,:6]
    return h,initial

def inputs(part,arm,n):
    base=CACHE/part;target=TARGET[arm]
    h,initial=features(part,arm)
    out=[h,initial,np.load(base/"u.npy",mmap_mode="r")[:,:n]]
    for ch in "vw":
        if n==25:
            out.extend(np.load(base/(k+ch+".npy"),mmap_mode="r") for k in ("t","m",target))
        else:
            folder=EXT/part
            size=np.load(folder/("length"+ch+".npy"))[:,{50:1,100:2}[n]]
            width=size.max();use=np.arange(width)<size[:,None]
            t=np.load(folder/("t"+ch+".npy"),mmap_mode="r")[:,:width]
            y=np.load(folder/(target+ch+".npy"),mmap_mode="r")[:,:width]
            out.extend((np.where(use,t,0),use,np.where(use[:,:,None],y,0)))
    return out

def stats(arm):
    with np.load(EXT/"statistics.npz") as a:
        mean,scale=a["mean"],a["scale"]
        if arm.startswith("D"):
            mean=np.r_[mean,np.zeros(6,"f")]
            scale=np.r_[scale,a["res_scale"]]
    return mean,scale

def native_loss(net,data):
    history,initial,commands,*targets=data
    path=net(history,commands,initial);n=commands.size(1)
    total=0.
    for ch,(t,mask,y) in enumerate((targets[:3],targets[3:])):
        pos=(t*50).clamp(0,n)
        left=pos.long().clamp_max(n-1)
        idx=left[:,:,None].expand(-1,-1,3)
        series=path[:,:,3*ch:3*ch+3]
        pred=torch.lerp(series.gather(1,idx),series.gather(1,idx+1),(pos-left)[:,:,None])
        sq=((pred-y)/net.scale[3*ch:3*ch+3]).square().mean(-1)
        total=total+(sq*mask).sum(1)/mask.sum(1)
    return total*.5

def check():
    from learner import native_loss as previous_loss
    torch.set_num_threads(1)
    d1=inputs("validation","D1",25);d2=inputs("validation","D2",25)
    np.testing.assert_array_equal(d1[0][:,:,:16],d2[0][:,:,:16]);assert not d1[0][:,:,16:].any()
    for a,b in zip(d1[1:],d2[1:]):np.testing.assert_array_equal(a,b)
    raw=np.load(CACHE/"validation/hRAW.npy")
    np.testing.assert_allclose(d2[0][:,:,:6]+d2[0][:,:,16:],raw[:,:,:6],atol=2e-6)
    records=[]
    for m in MODELS:
        for arm in ("C1","C2","C3","D1","D2"):
            mean,scale=stats(arm);torch.manual_seed(17)
            net=ExplicitPredictor(m,torch.tensor(mean),torch.tensor(scale)).eval()
            data=[torch.tensor(x[:5]) for x in inputs("validation",arm,25)]
            hist,init,u=data[:3];long=torch.tensor(np.load(CACHE/"validation/u.npy")[:5])
            with torch.no_grad():
                p=net(hist,long,init)
                for n in (10,25,50):
                    torch.testing.assert_close(net(hist,long[:,:n],init),p[:,:n+1],atol=1e-6,rtol=1e-6)
                torch.testing.assert_close(native_loss(net,data),previous_loss(net,data),atol=0,rtol=0)
                torch.testing.assert_close(init,p[:,0],atol=2e-6,rtol=1e-6)
            records.append(dict(model=m,arm=arm,params=sum(x.numel() for x in net.parameters())))
        assert records[-1]["params"]==records[-2]["params"]
    dump(OUT/"interface_check.json",records)
if __name__=="__main__":check()
