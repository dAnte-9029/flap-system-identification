"""At native phase, compare clock changes in the output-sensitive directions."""
from phase_task import *


def main():
    fit.gpu()
    batch,r,rows=dataset("dev")
    truth=batch["y"][:,26:,4:8]
    labels,_,_=strata(r,batch["y"][:,:26],batch["y"][:,26:])
    vals=[]; bins=[]; oracles=[]
    for model in (COMBINED, AB_PHASE):
        archive=np.load(ROOT/"predictions"/f"h1_jacobian_{model}.npz")
        lookup=pd.Series(np.arange(len(rows)),index=rows)
        ix=lookup.loc[archive["rows"]].to_numpy()
        frame=r.iloc[ix].reset_index(drop=True).assign(kind=labels[ix])
        y=truth[ix]
        pred=archived(model,17)[archive["rows"],:,4:8]
        residual=y-pred
        j=archive["jacobian"]
        phase=archive["native"]; err=np.angle(np.exp(1j*(archive["measured"]-phase)))
        shifts={"true":err}
        fitted=np.load(ROOT/"predictions/h1_dev17.npz")
        np.testing.assert_array_equal(rows,fitted["rows"])
        shifts["C1"]=fitted["C1"][ix]
        if model==AB_PHASE:
            shifts.update({v:fitted[v][ix] for v in ("C2","C3")})
            oracle=np.load(ROOT/"predictions/h1_task_oracles.npz")
            np.testing.assert_array_equal(archive["rows"],oracle["rows"])
            for v in ("bias","smooth","hz"):
                shifts[v]=oracle[v]
        for k in range(50):
            total=(j[:,k]**2).sum(-1)
            # Fit no selector: percentile bins are descriptive support for the frozen Jacobian.
            for a,axis in enumerate(["vD","p","q","r"]):
                lo,hi=np.quantile(total[:,a],[.25,.75])
                for kind,mask in [("low",total[:,a]<=lo),("high",total[:,a]>=hi)]:
                    for date,ii in frame.groupby("date").indices.items():
                        ii=ii[mask[ii]]
                        if not len(ii): continue
                        coeff=j[ii,k,a,:k+1]**2
                        error=np.abs(err[ii,:k+1])
                        bins.append((model,k+1,axis,kind,date,len(ii),coeff.sum(),(coeff*error).sum(),error.mean()))
            for variant,delta in shifts.items():
                induced=np.einsum("baj,bj->ba",j[:,k],delta)
                angle_target=err[:,k]
                angle_shift=delta[:,k]
                for keys,ii in frame.groupby(["date","kind"]).indices.items():
                    for a,axis in enumerate(["vD","p","q","r"]):
                        response=induced[ii,a]; e=residual[ii,k,a]
                        vals.append((model,k+1,axis,variant,*keys,len(ii),response@response,e@e,response@e))
                    x=angle_shift[ii]; t=angle_target[ii]
                    oracles.append((model,k+1,variant,*keys,len(ii),x@x,t@t,x@t,np.abs(x-t).sum()))
    pd.DataFrame(vals,columns="model lead axis variant date kind n change_sse residual_sse dot".split()).to_parquet(ROOT/"results/h1_direction.parquet",index=False)
    pd.DataFrame(bins,columns="model lead axis bin date n j2 weighted_mae plain_mae".split()).to_parquet(ROOT/"results/h1_sensitivity_bins.parquet",index=False)
    pd.DataFrame(oracles,columns="model lead variant date kind n shift_sse phase_error_sse dot physical_mae_sum".split()).to_parquet(ROOT/"results/h1_clock_direction.parquet",index=False)


if __name__=="__main__": main()
