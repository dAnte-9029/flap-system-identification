"""Issue-time-only three-knot phase calibration with zero correction through 200 ms."""
from phase_task import *


def knots(device):
    t=torch.arange(1,51,device=device)*.02
    return torch.stack([torch.minimum((t-.2)/.2,(.7-t)/.3).clamp(0,1),
                        torch.minimum((t-.4)/.3,(1.-t)/.3).clamp(0,1),
                        ((t-.7)/.3).clamp(0,1)])


def origin_features(b):
    return torch.cat([b["x"][:,0,:8],b["u"][:,0]],dim=1)


def shift(x,coef,bias,basis):
    return 1.5*torch.tanh(x@coef+bias)@basis


@torch.no_grad()
def smooth_forecast(model, state, variant, motion_history, heading_history, controls, phase_history):
    """Issue-time forecast. The knot values need only the current reference and past phase."""
    h,u=model.prepare(motion_history,heading_history,controls,phase_history[:,-1],None)
    native,x=clock_inputs(model,controls,phase_history)
    if variant=="S0":
        angle=native
    else:
        def param(key):
            return torch.as_tensor(state[key],device=x.device)
        features=torch.cat([x[:,0,:8],u[:,0]],dim=1)
        standardized=(features-param("mu"))/param("sd")
        angle=native+shift(standardized,param(variant+"_w"),param(variant+"_b"),param("basis"))
    return predict(model,{"h":h,"u":u},angle),angle


def fitheads(model,batch):
    x=origin_features(batch)
    mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-5)
    x=(x-mu)/sd
    basis=knots(x.device)
    obs=angle_error(batch["measured"]-batch["native"])
    baseline=batches(model,batch,batch["native"])
    phase_scale=obs[:,10:].square().mean().clamp_min(1e-6)
    motion_scale=(baseline[:,10:,5:]-batch["y"][:,10:,5:]).square().mean().clamp_min(1e-6)
    state={"mu":mu,"sd":sd,"basis":basis}
    history=[]
    for mode in ("S1","S2"):
        coef=torch.zeros(11,3,device=x.device,requires_grad=True)
        bias=torch.zeros(3,device=x.device,requires_grad=True)
        opt=torch.optim.Adam([coef,bias],lr=.008)
        rng=np.random.default_rng(17)
        for step in range(400):
            ix=rng.integers(len(x),size=128)
            delta=shift(x[ix],coef,bias,basis)
            if mode=="S1":
                loss=(delta[:,10:]-obs[ix,10:]).square().mean()/phase_scale
            else:
                b=at(batch,ix)
                yp=predict(model,b,b["native"]+delta)
                loss=(yp[:,10:,5:]-b["y"][:,10:,5:]).square().mean()/motion_scale
            penalized=loss+.05*coef.square().sum(0).mean()
            opt.zero_grad()
            penalized.backward()
            opt.step()
            if step+1 in (200,320):
                for pg in opt.param_groups: pg["lr"]*=.4
            if (step+1)%40==0:history.append((mode,step+1,loss.item(),penalized.item()))
        state[mode+"_w"]=coef.detach(); state[mode+"_b"]=bias.detach()
    return state, history


def run(model,train,val,roster,ids,stage,fold,seed,tag,table,logs):
    model.requires_grad_(False)
    state,hist=fitheads(model,train)
    np.savez_compressed(ROOT/"weights"/f"h1s_{tag}.npz",**{k:v.cpu().numpy() for k,v in state.items()})
    logs.extend((tag,*line) for line in hist)
    x=(origin_features(val)-state["mu"])/state["sd"]
    corrections={}
    for mode in ("S0","S1","S2"):
        delta=torch.zeros_like(val["native"]) if mode=="S0" else shift(x,state[mode+"_w"],state[mode+"_b"],state["basis"])
        assert delta[:,:10].abs().max()==0
        yhat=scores(table,stage,fold,seed,roster,val,model,val["native"]+delta,mode)
        if mode=="S0": baseline=yhat
        else:
            torch.testing.assert_close(yhat[:,:10],baseline[:,:10],atol=1e-5,rtol=1e-5)
            corrections[mode]=delta.cpu().numpy()
    np.savez_compressed(ROOT/"predictions"/f"h1s_{tag}.npz",rows=ids,**corrections)
    print(tag,flush=True)


def main():
    from phase_summary import pool
    fit.gpu()
    b,r,ids=dataset("train")
    logs=[];metrics=[]
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse-oof",action="store_true",help="Reuse the completed unchanged twelve-day evaluation")
    if parser.parse_args().reuse_oof:
        metrics.append(pd.read_parquet(ROOT/"results/h1s_calibration.parquet").query("name=='oof'"))
        old=pd.read_csv(ROOT/"logs/h1s_optimization.csv")
        logs.extend(old[old.tag.str.startswith("fold")].itertuples(index=False,name=None))
    else:
        for f in range(3):
            model,_=fold_model(f)
            ix=np.flatnonzero(r.fold==f)
            rr=r.iloc[ix].reset_index(drop=True)
            buf=prepare(model,{k:v[ix] for k,v in b.items()})
            for day,val in rr.groupby("date").indices.items():
                train=np.flatnonzero(rr.date!=day)
                run(model,at(buf,train),at(buf,val),rr.iloc[val].reset_index(drop=True),ids[ix[val]],
                    "oof",f,17,f"fold{f}_{day}",metrics,logs)
    dates=pool(pd.concat(metrics))
    qualifying=[]
    for mode in ("S1","S2"):
        improvements=[]
        for horizon,metric in [("520–1000","p"),("1000","w_vec")]:
            d=dates[dates.horizon==horizon].pivot(index="date",columns="variant",values=metric)
            wins=(d[mode]<d.S0).sum()
            improvements.append(d[mode].mean()<d.S0.mean() and wins>len(d)/2)
            print(mode,horizon,metric,d.mean().round(6).to_dict(),wins,"of",len(d),flush=True)
        qualifying.append(all(improvements))
    if any(qualifying):
        dev,dr,di=dataset("dev")
        for seed in SEEDS:
            m=original(AB_PHASE,seed)
            run(m,prepare(m,b),prepare(m,dev),dr,di,"dev",-1,seed,f"dev{seed}",metrics,logs)
    pd.DataFrame(logs,columns="tag variant step loss penalized".split()).to_csv(ROOT/"logs/h1s_optimization.csv",index=False)
    df=pd.concat(metrics)
    df.to_parquet(ROOT/"results/h1s_calibration.parquet",index=False)
    pool(df).to_csv(ROOT/"results/h1s_dates.csv.gz",index=False)


if __name__=="__main__": main()
