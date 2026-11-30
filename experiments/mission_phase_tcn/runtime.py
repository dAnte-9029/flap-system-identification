"""Interleaved batch-one timing with raw deployable inputs and a full 50-step horizon."""
from phase_tcn import *
import time

@torch.inference_mode()
def main():
    uuid=gpu()
    b,r=dataset('dev')
    eligible=np.flatnonzero(r.scope=='new_mission')
    indices=eligible[np.linspace(0,len(eligible)-1,48,dtype=int)]
    args=input_args({k:v[indices] for k,v in b.items()})
    nets={}
    for n in (*VARIANTS,'TransformerD1','TransformerD2','M5','M6','AngTanh','GRU','TCN','Transformer','M5_balanced','M5_D1_S2','M5_D2_S2'):
        for seed in SEEDS:
            if n in VARIANTS or n.startswith('TransformerD'):
                if not checkpoint(n,seed,4800).exists():continue
                model=restore(n,seed,4800)
            else:
                sched='S2' if n.endswith('_S2') else 'S0'
                a='balanced' if n=='M5_balanced' else 'D1' if n=='M5_D1_S2' else 'D2'
                key=n.split('_')[0]
                net=make(key)
                ck=torch.load(V10/'weights'/f'{a}_{key}_{sched}_{seed}_4800.pt',map_location='cpu',weights_only=False)
                net.load_state_dict(ck['network'])
                model=Deploy(net,key,a,*settings(a)).cuda().eval()
            nets[n,seed]=model
    names=list(nets);rng=np.random.default_rng(11);times={name:[] for name in names}
    for i in range(48):
        args1=[x[i:i+1] for x in args]
        for j in rng.permutation(len(names)):
            name=names[j]
            torch.cuda.synchronize();t=time.perf_counter_ns();nets[name](*args1);torch.cuda.synchronize()
            if i>=8:times[name].append((time.perf_counter_ns()-t)/1e6)
    pd.DataFrame([dict(model=n,seed=s,parameters=sum(p.numel() for p in nets[n,s].parameters()),
                 median_ms=np.median(v),p90_ms=np.quantile(v,.9),device=uuid,repeats=40) for (n,s),v in times.items()]).to_csv(RESULT/'runtime.csv',index=False)

if __name__=='__main__':main()
