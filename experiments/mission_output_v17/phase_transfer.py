"""Transfer each original three-day calibrator with its own frozen fold backbone to the five new dates."""
from phase_task import *
from phase_smooth import origin_features
from phase_summary import pool


def main():
    fit.gpu()
    b,r,rows=dataset("dev")
    tables=[]
    for f in range(3):
        model,_=fold_model(f)
        buf=prepare(model,b)
        baseline=[]
        scores(baseline,"dev_transfer",f,17,r,buf,model,buf["native"],"S0")
        for source in sorted((ROOT/"weights").glob(f"h1s_fold{f}_*.npz")):
            omitted_day=source.stem.split("_")[-1]
            state=np.load(source)
            x=origin_features(buf)
            def param(key):return torch.as_tensor(state[key],device=x.device)
            x=(x-param("mu"))/param("sd")
            tables.extend([v.assign(fit_omitted=omitted_day) for v in baseline])
            for mode in ("S1","S2"):
                knots=1.5*torch.tanh(x@param(mode+"_w")+param(mode+"_b"))
                delta=knots@param("basis")
                assert delta[:,:10].abs().max()==0
                output=[]
                scores(output,"dev_transfer",f,17,r,buf,model,buf["native"]+delta,mode)
                tables.extend([v.assign(fit_omitted=omitted_day) for v in output])
            print(f,omitted_day,flush=True)
    df=pd.concat(tables)
    df.to_parquet(ROOT/"results/h1s_transfer.parquet",index=False)
    days=pd.concat([pool(g).assign(fit_omitted=key) for key,g in df.groupby("fit_omitted")])
    days.to_csv(ROOT/"results/h1s_transfer_dates.csv.gz",index=False)
    for hr,col in [("520–1000","p"),("1000","w_vec")]:
        d=days.query("horizon==@hr").pivot(index=["fold","date","fit_omitted"],columns="variant",values=col)
        group=d.groupby("fold").mean()
        print(hr,group.round(6),flush=True)
        print("wins across five dates (averaged over 12 heads)",d.groupby("date").mean().lt(d.groupby("date").S0.mean(),axis=0).sum().to_dict(),flush=True)
        by_head=d.groupby(["fold","fit_omitted"]).mean()
        print("paired means improved across fitted heads",by_head.lt(by_head.S0,axis=0).sum().to_dict(),flush=True)


if __name__=="__main__": main()
