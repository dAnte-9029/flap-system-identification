"""Window-batched exact Jacobian row norms and finite interventions, reduced within flight."""
from sensitivity import *
from collections import defaultdict


def full_history(pop,device,smoke=False):
    torch.backends.cudnn.enabled=False
    native,_,_=population(pop)
    ids=pd.read_parquet(native/"windows.parquet")
    raw,avg,u=[torch.tensor(np.load(native/(k+".npy")),device=device) for k in ("hRAW","hAVG","u")]
    out=HERE/"history"/pop
    out.mkdir(exist_ok=True,parents=True)
    for row in members().query("train_steps in [25,100]").itertuples():
        dest=out/(row.id+".parquet")
        if dest.exists():continue
        net=model_for(row,device).requires_grad_(False)
        results=[]
        flights,codes=np.unique(ids.flight,return_inverse=True)
        counts=np.bincount(codes)
        acc={}
        batch=384 if row.model=="transformer" else 768
        for lo in range(0,len(ids),batch):
                ix=np.arange(lo,min(lo+batch,len(ids)))
                weights=torch.as_tensor((codes[ix]==np.arange(len(flights))[:,None]).astype("f"),device=device)
                h=raw[ix] if row.arm in ("C1","C2") else avg[ix]
                res=(raw[ix]-avg[ix])[:,:,:6]
                if row.arm.startswith("D"):
                    h=torch.cat([h,res if row.arm=="D2" else torch.zeros_like(res)],-1)
                z=((h-net.mean)/net.scale).requires_grad_()
                nu=(u[ix]-net.mean[6:10])/net.scale[6:10]
                init=((raw if row.arm=="C1" else avg)[ix,-1,:6]-net.mean[:6])/net.scale[:6]
                full=rollout(net,z,nu,init)
                direct=rollout(net,z,nu,init,fixed=full.detach())
                def add(key,val):
                    total=weights@val.detach()
                    acc[key]=total if key not in acc else acc[key]+total
                for mode,path in (("direct",direct),("full",full)):
                    for k in (1,10,25,50,100):
                        for a,axis in enumerate(AXES):
                            grad=torch.autograd.grad(path[:,k,a].sum(),z,retain_graph=True)[0]
                            for name,channels in ([("motion",slice(0,6)),("residual",slice(16,None))] if row.arm.startswith("D") else [("motion",slice(0,6))]):
                                mass=grad[:,:,channels].norm(dim=-1)
                                add((mode,k,axis,name,0),mass)
                with torch.no_grad():
                    for start,end in ((0,7),(7,14),(14,21)):
                        changed=z.detach().clone()
                        if row.arm.startswith("D"):
                            changed[:,start:end,16:]=0
                            mode="residual_removed"
                        else:
                            changed[:,start:end,:6]-=.1*res[:,start:end]/net.scale[:6]
                            mode="local_residual_direction"
                        diff=(rollout(net,changed,nu,init)-full).abs()
                        for a,axis in enumerate(AXES):
                            add((mode,100,axis,"motion",start),diff[:,1:,a])
                del full,direct,path
                if smoke:return
        for key,val in acc.items():
            means=val.cpu().numpy()/counts[:,None]
            for flight,count,mean in zip(flights,counts,means):
                results.append((flight,count,*key,mean.tolist()))
        pd.DataFrame(results,columns=["flight","windows","mode","step","axis","channel","offset","values"]).to_parquet(dest,index=False)
        print(row.id,flush=True)


if __name__=="__main__":full_history(*sys.argv[1:3],smoke=len(sys.argv)>3)
