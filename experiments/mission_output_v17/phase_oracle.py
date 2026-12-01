"""Physical phase Jacobian, segment replacements and bounded, low-dimensional task Oracles."""
import matplotlib.pyplot as plt
from phase_task import *

TARGET = [4, 5, 6, 7]
STRATA = ["ordinary", "large", "abrupt"]


def sample(r, labels):
    # Up to six temporally distributed origins in every flight-condition cell.
    picks = []
    for ii in r.assign(kind=labels).groupby(["flight","kind"]).indices.values():
        picks.extend(ii[np.linspace(0,len(ii)-1,min(6,len(ii)),dtype=int)])
    return np.sort(picks)


@torch.no_grad()
def jacobian(model, b):
    # Centered finite differences at the native clock. One column per input phase.
    n = len(b["y"]); phi = b["native"]
    result = torch.empty(n, 50, 4, 50, device=phi.device)
    step = .005
    for j in range(50):
        offset = torch.zeros_like(phi)
        offset[:, j] = step
        plus = batches(model,b,phi+offset)[:,:,TARGET]
        minus = batches(model,b,phi-offset)[:,:,TARGET]
        result[:, :, :, j] = (plus-minus)/(2*step)
    return result


def task_oracle(model, b, family):
    # Constant phase, constant frequency error on original clock, or smooth 3-knot spline.
    t = torch.linspace(.02,1,50,device=b["native"].device)
    if family == "bias":
        basis = torch.ones(1,50,device=t.device)
    elif family == "hz":
        basis = t[None]  # equivalent to a constant offset of coefficient/(2*pi) Hz
    else:
        basis = torch.stack([(1-2*t).clamp_min(0),1-(2*t-1).abs(),(2*t-1).clamp_min(0)])
    coeff = torch.zeros(len(b["y"]),len(basis),device=t.device,requires_grad=True)
    optimizer = torch.optim.Adam([coeff], lr=.075)
    # Per-origin late angular SSE; all predictions (including unoptimized axes) are evaluated.
    for _ in range(36):
        phi = b["native"] + (1.5*coeff.tanh()) @ basis
        yhat = predict(model,b,phi)
        loss = (yhat[:,10:,5:] - b["y"][:,10:,5:]).square().mean((1,2))
        optimizer.zero_grad()
        loss.sum().backward()
        optimizer.step()
    return ((1.5*coeff.tanh()) @ basis).detach()


def main():
    fit.gpu()
    b,r,rows=dataset("dev")
    labels,_,_=strata(r,b["y"][:,:26],b["y"][:,26:])
    ids=sample(r,labels)
    metrics=[]; sens=[]; bands=[]
    truth=np.load(V16/"predictions/phase_inputs.npz")
    np.testing.assert_array_equal(truth["rows"], rows)
    np.testing.assert_allclose(truth["measured"],b["phase"][:,26:,0],atol=1e-6)
    for name in (COMBINED, AB_PHASE):
        m=original(name,17).requires_grad_(False)
        batch=prepare(m,b)
        q=at(batch,ids); rr=r.iloc[ids].reset_index(drop=True)
        p=q["native"]; meas=q["measured"]; err=angle_error(meas-p)
        nat=batches(m,q,p); y=q["y"]
        np.testing.assert_allclose(nat.cpu().numpy(),archived(name,17)[rows[ids]],atol=1.5e-5)
        j=jacobian(m,q)
        kidx=torch.arange(50,device=p.device)
        future=kidx[None,:]>kidx[:,None]
        assert j.permute(0,2,1,3)[:,:,future].abs().max()<1e-5
        current=j[:,kidx,:,kidx].permute(1,0,2)
        lag_energy=j.square().sum(-1)-current.square()
        response=(j*err[:,None,None,:]).sum(-1)
        residual=y[:,:,TARGET]-nat[:,:,TARGET]
        phase_abs=err.abs()
        # Sensitivity is evaluated per output; for sensitivity vs error use only causal j<=k pairs.
        for (day,flight,kind),ii in rr.assign(kind=labels[ids]).groupby(["date","flight","kind"]).indices.items():
            for rank,k in enumerate(range(50)):
                jj=j[ii,k,:,:k+1]
                pe=phase_abs[ii,:k+1]
                gain=response[ii,k]
                e=residual[ii,k]
                row=pd.DataFrame(dict(axis=[AXES[a] for a in TARGET],current_j2=current[ii,k].square().mean(0).cpu().numpy(),
                          past_j2=lag_energy[ii,k].mean(0).cpu().numpy(), response_sse=gain.square().sum(0).cpu().numpy(),
                          residual_sse=e.square().sum(0).cpu().numpy(), response_dot=(gain*e).sum(0).cpu().numpy(),
                          weighted_phase_rad=(jj.square()*pe[:,None,:]).sum((0,2)).cpu().numpy(),
                          j2_sum=jj.square().sum((0,2)).cpu().numpy(), phase_rad=pe.mean().item(),n=len(ii),
                          lead=k+1,date=day,flight=flight,kind=kind,model=name))
                sens.append(row)
        np.savez_compressed(ROOT/"predictions"/f"h1_jacobian_{name}.npz",rows=rows[ids],jacobian=j.cpu().numpy(),
                            native=p.cpu().numpy(), measured=meas.cpu().numpy(), target_axes=TARGET)
        for a,label in enumerate(TARGET):
            mag=j[:,:,a].square().mean(0).sqrt().cpu().numpy()
            bands.append((name,AXES[label],mag))
        # Exact segment interventions on the full five-date roster.
        calib=np.load(V16/"weights/clock.npz")
        w=torch.tensor(calib["coef"],device=p.device); offset=torch.tensor(calib["bias"],device=p.device)
        delta=(batch["x"].double()*w).sum(-1)+offset
        native=batch["native"]; allerr=angle_error(batch["measured"]-native)
        for mode,lo,hi in [("native",0,0),("true_all",0,50),("true_near",0,10),("true_mid",10,25),("true_late",25,50),("C1_archived",0,0)]:
            angle=native.clone()
            angle[:,lo:hi]+=allerr[:,lo:hi]
            if mode=="C1_archived": angle+=delta.float()
            scores(metrics,name,-1,17,r,batch,m,angle,mode)
        if name==AB_PHASE:
            # Common-support metrics for the Oracles and the original/true clocks.
            for mode,angle in [("sub_native",p),("sub_true",p+err)]:
                scores(metrics,name,-1,17,rr,q,m,angle,mode)
            variants={}
            for family in ("bias","smooth","hz"):
                shifts=[]
                for i in range(0,len(rr),128):
                    shifts.append(task_oracle(m,at(q,slice(i,i+128)),family))
                shift=torch.cat(shifts)
                variant=f"sub_{family}"
                scores(metrics,name,-1,17,rr,q,m,p+shift,variant)
                variants[family]=shift.cpu().numpy()
            np.savez_compressed(ROOT/"predictions/h1_task_oracles.npz",rows=rows[ids],native=p.cpu().numpy(),
                                measured=meas.cpu().numpy(),**variants)
    pd.concat(metrics).to_parquet(ROOT/"results/h1_interventions.parquet",index=False)
    pd.concat(sens).to_parquet(ROOT/"results/h1_jacobian.parquet",index=False)
    fig,panels=plt.subplots(2,4,figsize=(13,6),layout="constrained")
    for (name,axis,mag),ax in zip(bands,panels.flat):
        im=ax.imshow(mag,origin="lower",extent=[.01,1.01,.01,1.01],aspect="auto")
        fig.colorbar(im,ax=ax,shrink=.7)
        ax.set(title=f"{'A+C' if name==COMBINED else 'V2'} · {axis}",xlabel="Input phase (s)",ylabel="Output lead (s)")
    fig.savefig(ROOT/"figures/h1_jacobian.png",dpi=140)
    print("flight-stratified Jacobian origins",len(ids),flush=True)


if __name__=="__main__": main()
