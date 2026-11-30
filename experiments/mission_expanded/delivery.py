"""Final fixed-support costs, weight index and comparable normalized errors."""
from train import *

@torch.inference_mode()
def main():
    device=gpu();b,r=dev()
    idx=np.flatnonzero(r.scope.to_numpy()=='new_mission')
    ids=idx[np.linspace(0,len(idx)-1,64,dtype=int)]
    args=[x[ids] for x in input_args(b)]
    cases=[];models={}
    for arm,name,sc in jobs():
        for seed in SEEDS:
            steps=[1600,3200,4800]+([5600] if arm=='mixed' else [])
            for k in steps:
                file=path(f'{arm}_{name}_{sc}_{seed}',k)
                cases.append(dict(arm=arm,model=name,schedule=sc,seed=seed,step=k,path=str(file.relative_to(HERE)),
                                  sha256=digest(file),bytes=file.stat().st_size))
            if sc!='S0' or arm not in ('D2','mixed'):continue
            ck=torch.load(file,map_location='cpu',weights_only=False)
            net=make(name,arm=='mixed').cuda().eval();net.load_state_dict(ck['network'])
            models[arm,name,seed]=Deploy(net,name,arm,*settings(arm)).cuda().eval()
    pd.DataFrame(cases).to_csv(OUT/'weights.csv',index=False)
    # Interleave architectures and seeds on the same hardware and the same raw input windows.
    timings={key:[] for key in models};rng=np.random.default_rng(10)
    for i in range(64):
        for j in rng.permutation(len(models)):
            key=list(models)[j];model=models[key];sample=[arg[i:i+1] for arg in args]
            torch.cuda.synchronize();start=time.perf_counter_ns();model(*sample);torch.cuda.synchronize()
            if i>=8:timings[key].append((time.perf_counter_ns()-start)/1e6)
    pd.DataFrame([dict(arm=arm,model=name,seed=seed,warmup=8,repeats=56,median_ms=np.median(v),p90_ms=np.quantile(v,.9),
                       parameters=sum(p.numel() for p in models[arm,name,seed].parameters()),device=device) for (arm,name,seed),v in timings.items()]).to_csv(OUT/'interleaved_cost.csv',index=False)
    m=pd.read_csv(OUT/'metrics_flight.csv.gz').query("horizon=='wave' and arm!='simple'").copy()
    m['physical_mse']=0.
    for arm,group in m.groupby('arm'):
        stat,_=settings(arm);m.loc[group.index,'physical_mse']=((group[AXES].to_numpy()/stat['ys'])**2*np.array(stat['weights'])).mean(1)
    m[['arm','model','schedule','step','seed','scope','date','flight','n','physical_mse']].to_csv(OUT/'validation_objective.csv.gz',index=False)
if __name__=='__main__':main()
