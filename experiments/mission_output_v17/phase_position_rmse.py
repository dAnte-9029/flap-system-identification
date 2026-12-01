"""Reconstruct five-date phase-only predictions without targets and integrate physical velocity."""
from phase_task import *
from phase_smooth import smooth_forecast
from support import rotate


def main():
    fit.gpu()
    b,r,rows=dataset("dev")
    args=fit.input_args(b)
    actual=b["y"][:,26:]
    phase=torch.as_tensor(b["phase"][:,:26],device=args[0].device)
    records=[]
    for seed in SEEDS:
        m=original(AB_PHASE,seed).requires_grad_(False)
        for table,modes,forecast in [("h1",("C0","C1","C2","C3"),calibrated_forecast),
                                     ("h1s",("S1","S2"),smooth_forecast)]:
            state=np.load(ROOT/"weights"/f"{table}_dev{seed}.npz")
            path=np.load(ROOT/"predictions"/f"{table}_dev{seed}.npz")
            np.testing.assert_array_equal(rows,path["rows"])
            for mode in modes:
                pred=[]
                for i in range(0,len(rows),256):
                    sl=slice(i,i+256)
                    a=[v[sl] for v in args[:3]]
                    y,angle=forecast(m,state,mode,*a,phase[sl])
                    native=m.angles(a[2],phase[sl,-1]).float()
                    if mode!="C0":
                        np.testing.assert_allclose((angle-native).cpu().numpy(),path[mode][sl],atol=6e-6)
                    if i==0 and mode.startswith("S"):
                        for lead in (1,10,25,49):
                            ctl=a[2].clone()
                            ctl[:,26+lead:]+=2
                            z,ph=forecast(m,state,mode,a[0],a[1],ctl,phase[sl])
                            torch.testing.assert_close(y[:,:lead],z[:,:lead],atol=1e-5,rtol=1e-5)
                    pred.append(y.cpu().numpy())
                y=np.concatenate(pred)
                pos=np.square((.02*rotate(y[:,:,2:5],-b["psi"])).cumsum(1)-b["pos"]).sum(-1)
                for (date,flight),ix in r.groupby(["date","flight"]).indices.items():
                    result={"name":mode,"date":date,"flight":flight,"seed":seed,"n":len(ix)}
                    for tag,select in [("wave",slice(None)),("end",-1)]:
                        records.append(dict(**result,horizon=tag,position=np.sqrt(pos[ix,select].mean()),
                                            angular=np.sqrt(np.square(y[ix,select,5:]-actual[ix,select,5:]).sum(-1).mean())))
    frame=pd.DataFrame(records)
    frame.to_csv(ROOT/"results/h1_integrals.csv.gz",index=False)
    print(frame.groupby(["name","horizon","date","seed"])[["position","angular"]].mean().groupby(["name","horizon"]).mean().round(6))


if __name__=="__main__": main()
