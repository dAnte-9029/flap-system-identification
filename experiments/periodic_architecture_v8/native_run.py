from diagnostics import *
from native_scores import NativeScores


def native_run(pop,device):
    ids,raw,avg,commands,future,truth=tapes(pop)
    scorer=NativeScores(ids,population(pop)[0])
    out=HERE/"native"/pop
    out.mkdir(parents=True,exist_ok=True)
    for row in members().query("arm in ['C1','C2','C3'] and train_steps in [25,100]").itertuples():
        dest=out/(row.id+".parquet")
        if dest.exists() and "--refresh" not in sys.argv:continue
        net=model_for(row,device)
        hk="avg" if row.arm=="C3" else "raw"
        tk="raw" if row.arm=="C1" else "avg"
        archive=np.load(predictions(pop,row.extra)/(row.id+".npy"),mmap_mode="r")
        records=[]
        for lo in range(0,len(ids),512):
            sl=slice(lo,min(lo+512,len(ids)))
            def tensor(x):return torch.as_tensor(x[sl],device=device)
            h=(tensor(avg if hk=="avg" else raw)-net.mean)/net.scale
            u=(tensor(commands)-net.mean[6:10])/net.scale[6:10]
            t=(tensor(truth[tk])-net.mean[:6])/net.scale[:6]
            with torch.inference_mode():
                for k in (0,1):
                    pred=(rollout(net,h,u,t[:,0],t,k)*net.scale[:6]+net.mean[:6]).cpu().numpy() if k else archive[sl]
                    errors=scorer.score(pred,truth[tk][sl],k,row.arm,range(sl.start,sl.stop),True)
                    for (kind,end),values in errors.items():
                        frame=pd.DataFrame(values,columns=AXES).assign(end=end,readout=kind,mode="local" if k else "autonomous",flight=ids.flight.iloc[sl].values)
                        records.append(frame)
        pd.concat(records).groupby(["flight","end","readout","mode"])[AXES].mean().reset_index().to_parquet(dest,index=False)
        print(row.id,flush=True)


if __name__=="__main__":native_run(*sys.argv[1:3])
