"""Offline state interventions at fixed command and decision time."""
import sys
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from archives import HERE, members, population, predictions
sys.path.insert(0,str(HERE.parent/"periodic_architecture_v3"))
from model_data import ExplicitPredictor
from prepare import ATT,CONTROLS
from study import AXES


def tapes(pop):
    native,_,_=population(pop)
    ids=pd.read_parquet(native/"windows.parquet")
    raw,avg,u=[np.load(native/(k+".npy")) for k in ("hRAW","hAVG","u")]
    source=native.parents[1]/"source"/("samples_"+native.name+".parquet")
    samples=pd.read_parquet(source,columns=["flight_id","state_publication_us",*ATT,*CONTROLS]).groupby("flight_id")
    future={k:np.empty((len(ids),100,16),"f") for k in ("raw","avg")}
    truth={k:np.empty((len(ids),101,6),"f") for k in future}
    for trace,g in ids.groupby("trace"):
        with np.load(native/(trace+".npz")) as data:
            nodes=g.decision_us.to_numpy()[:,None]*1e-6+np.arange(101)*.02
            samp=samples.get_group(g.flight.iloc[0]).sort_values("state_publication_us")
            ix=np.searchsorted(samp.state_publication_us*1e-6,nodes[:,1:]+1e-12,"right")-1
            assert ix.min()>=0
            quat=samp[ATT].to_numpy()[ix][:,:,[1,2,3,0]]
            attitude=Rotation.from_quat(quat.reshape(-1,4)).as_matrix()[:,:,[0,2]].reshape(len(g),100,6)
            extra=np.concatenate([samp[CONTROLS].to_numpy()[ix],attitude],-1)
            for j,ch in enumerate("vw"):
                t=data["t"+ch]
                published=data["pub"+ch].searchsorted(nodes[:,1:]+1e-12,"right")-1
                assert np.all(data["good"+ch][published])
                for key,h in (("raw",raw),("avg",avg)):
                    vals=data[key+ch]
                    sl=slice(3*j,3*j+3)
                    future[key][g.index,:,sl]=vals[published]
                    future[key][g.index,:,6:]=extra
                    truth[key][g.index,:,sl]=np.stack([np.interp(nodes,t,vals[:,a]) for a in range(3)],axis=-1)
                    truth[key][g.index,0,sl]=h[g.index,-1,sl]
    return ids,raw,avg,u,future,truth


def rollout(net,h,u,initial,truth=None,period=0,history=None,kick=None,fixed=None):
    memory=net.encoder.initialize(h,u.size(1))
    state=initial
    path=[state]
    for i,command in enumerate(u.unbind(1)):
        if period and i and i%period==0:
            state=truth[:,i]
            if history is not None:
                memory=net.encoder.initialize(history[:,i:i+21],u.size(1)-i)
        if kick is not None and i==kick[0]:
            state=state+kick[1]
        context=state if fixed is None else fixed[:,i]
        z,memory=net.encoder.step(torch.cat([context,command],1),memory)
        state=(state if fixed is None else context)+.1*net.increment(z)
        path.append(state)
    return torch.stack(path,1)


def model_for(row,device):
    state=torch.load(row.path,weights_only=True,map_location="cpu")["state"]
    net=ExplicitPredictor(row.model,state["mean"],state["scale"])
    net.load_state_dict(state)
    return net.to(device).eval()


def run(pop,device,smoke=False):
    ids,raw,avg,commands,future,truth=tapes(pop)
    base=HERE/"diagnostics"/pop
    base.mkdir(parents=True,exist_ok=True)
    for row in members().query("arm in ['C1','C2','C3'] and train_steps in [25,100]").itertuples():
        dest=base/(row.id+".parquet")
        if dest.exists() and not smoke:continue
        net=model_for(row,device)
        hk="avg" if row.arm=="C3" else "raw"
        tk="raw" if row.arm=="C1" else "avg"
        h=avg if hk=="avg" else raw
        archived=np.load(predictions(pop,row.extra)/(row.id+".npy"),mmap_mode="r")
        rows=[]
        # Bound device memory while amortizing all time-step operations over windows.
        for lo in range(0,len(ids),256):
            sl=slice(lo,min(lo+(3 if smoke else 256),len(ids)))
            def tensor(x):return torch.as_tensor(x[sl],device=device)
            hist=(tensor(h)-net.mean)/net.scale
            u=(tensor(commands)-net.mean[6:10])/net.scale[6:10]
            t=(tensor(truth[tk])-net.mean[:6])/net.scale[:6]
            start=t[:,0]
            tape=torch.cat([hist,(tensor(future[hk])-net.mean)/net.scale],1)
            with torch.inference_mode():
                auto=rollout(net,hist,u,start)
                np.testing.assert_allclose((auto*net.scale[:6]+net.mean[:6]).cpu().numpy(),archived[sl],atol=2e-4,rtol=1e-4)
                def record(mode,diff):
                    sq=diff.square().cpu().numpy()
                    for i in range(10):
                        a=pd.DataFrame(sq[:,1+10*i:11+10*i].mean(1),columns=AXES)
                        a["flight"]=ids.flight.iloc[sl].values
                        a["step_end"]=10*(i+1)
                        a["mode"]=mode
                        rows.append(a)
                record("autonomous",(auto-t)*net.scale[:6])
                for period in (1,5,10,25,50):
                    for encoded in ([False] if period==1 else [False,True]):
                        pred=rollout(net,hist,u,start,t,period,tape if encoded else None)
                        record(f"reset_{period}_"+("history" if encoded else "state"),(pred-t)*net.scale[:6])
                for step in (0,25):
                    delta=torch.ones_like(start)*.01/np.sqrt(6)
                    pert=rollout(net,hist,u,start,kick=(step,delta))
                    record(f"kick_{step}",(pert-auto)/.01)
            if smoke:return
        pd.concat(rows).groupby(["flight","mode","step_end"])[AXES].mean().reset_index().to_parquet(dest,index=False)
        print(pop,row.id,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:3],smoke=len(sys.argv)>3)
