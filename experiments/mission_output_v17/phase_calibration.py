"""Freeze V2 and compare three objectives on identical per-lead phase corrections."""
from phase_task import *

STEPS = 400


def solve(model, train, stats, tag):
    x=train["x"]
    mu=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-5)
    z=(x-mu)/sd
    target=angle_error(train["measured"]-train["native"])
    # C1 uses the original V16 closed-form penalized phase residual regression.
    zm=z.transpose(0,1).double()
    offset=target.mean(0)
    ridge=.05*len(z)*torch.eye(z.shape[-1],device=z.device)
    w=torch.linalg.solve(zm.mT@zm+ridge,zm.mT@(target-offset).T.double().unsqueeze(-1)).squeeze(-1).float()
    heads={"C1":(w,offset)}
    weights=torch.as_tensor(stats["weights"],device=x.device,dtype=x.dtype)/model.ys.square()
    native=batches(model,train,train["native"])
    motion_scale=((native-train["y"]).square()*weights).mean().clamp_min(1e-7)
    phase_scale=target.square().mean().clamp_min(1e-7)
    log=[]
    for variant in ("C2","C3"):
        coef=torch.zeros_like(w,requires_grad=True)
        bias=torch.zeros_like(offset,requires_grad=True)
        opt=torch.optim.Adam([coef,bias],lr=.008)
        rng=np.random.default_rng(17)
        for step in range(STEPS):
            ix=rng.integers(len(x),size=128)
            sub=at(train,ix)
            dphi=(z[ix]*coef).sum(-1)+bias
            pred=predict(model,sub,sub["native"]+dphi)
            motion=((pred-sub["y"]).square()*weights).mean()/motion_scale
            phase=(dphi-target[ix]).square().mean()/phase_scale
            # Same ridge strength convention as C1 (phase-normalized parameter penalty).
            penalty=.05*coef.square().sum(-1).mean()/phase_scale
            loss=(motion if variant=="C2" else .5*(phase+motion))+penalty
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step+1 in (200,320):
                for group in opt.param_groups: group["lr"]*=.4
            if (step+1)%40==0:
                log.append(dict(tag=tag,variant=variant,step=step+1,loss=loss.item(),phase=phase.item(),motion=motion.item()))
        heads[variant]=(coef.detach(),bias.detach())
    heads["C0"]=(torch.zeros_like(w),torch.zeros_like(offset))
    state={"mu":mu.cpu().numpy(),"sd":sd.cpu().numpy()}
    for label,(coef,bias) in heads.items():
        state[label+"_w"]=coef.cpu().numpy()
        state[label+"_b"]=bias.cpu().numpy()
    np.savez_compressed(ROOT/"weights"/f"h1_{tag}.npz",**state)
    return mu,sd,heads,log


def run(model, stats, train, val, r, ids, scope, fold, seed, tag, tables, logs):
    model.requires_grad_(False)
    mu,sd,heads,history=solve(model,train,stats,tag)
    logs.extend(history)
    shifts={}
    for variant,(coef,bias) in heads.items():
        delta=(((val["x"]-mu)/sd)*coef).sum(-1)+bias
        angle=val["native"]+delta
        scores(tables,scope,fold,seed,r,val,model,angle,variant)
        if variant!="C0": shifts[variant]=delta.cpu().numpy()
    np.savez_compressed(ROOT/"predictions"/f"h1_{tag}.npz",rows=ids,**shifts)
    print("completed",tag,flush=True)


def main():
    fit.gpu()
    batch,roster,rows=dataset("train")
    dev,dr,devrows=dataset("dev")
    tables=[];logs=[]
    for fold in range(3):
        model,stats=fold_model(fold)
        idx=np.flatnonzero(roster.fold==fold)
        rr=roster.iloc[idx].reset_index(drop=True)
        b=prepare(model,{k:v[idx] for k,v in batch.items()})
        ref=np.load(V16/"predictions"/f"{AB_PHASE}_fold{fold}.npz")
        np.testing.assert_array_equal(idx,ref["rows"])
        np.testing.assert_allclose(batches(model,b,b["native"]).cpu().numpy(),ref["pred"],atol=1.5e-5)
        for date,held in rr.groupby("date").indices.items():
            fitrows=np.flatnonzero(rr.date!=date)
            assert rr.iloc[fitrows].date.nunique()==3 and len(set(rr.flight.iloc[held])&set(rr.flight.iloc[fitrows]))==0
            run(model,stats,at(b,fitrows),at(b,held),rr.iloc[held].reset_index(drop=True),rows[idx[held]],
                "oof",fold,17,f"fold{fold}_{date}",tables,logs)
    for seed in SEEDS:
        model=original(AB_PHASE,seed)
        stats=ck(AB_PHASE,seed)["stats"]
        train=prepare(model,batch); val=prepare(model,dev)
        run(model,stats,train,val,dr,devrows,"dev",-1,seed,f"dev{seed}",tables,logs)
    pd.concat(tables).to_parquet(ROOT/"results/h1_calibration.parquet",index=False)
    pd.DataFrame(logs).to_csv(ROOT/"logs/h1_optimization.csv",index=False)


if __name__=="__main__": main()
