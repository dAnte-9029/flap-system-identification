from evaluation import *
import time, os,platform
def load(arm,seed):
    exp=OUT.parent
    if arm in ('Base','C','TransformerD2'):
        name={'Base':'P0','C':'P2'}.get(arm,arm)
        root=exp/('mission_output' if arm=='Base' else 'mission_phase_tcn')
        path=root/'weights'/f'{name}_{seed}_8000.pt'
        ck=checkpoint(path)
        net=v16.fit.network(name)
        variant=name
        seconds=ck['train_s']
    elif arm in ('GRUcontext','Transformer'):
        path=OUT/'weights'/f'{arm}_{seed}_8000.pt'
        ck=checkpoint(path)
        net=build_arm(arm,seed)
        variant='P0'
        seconds=ck['train_s']
    elif arm=='V2':
        path=V15/'weights'/f'{v16.AB_PHASE}_{seed}_8000.pt'
        ck=checkpoint(path)
        net=build_arm('V2',seed)
        variant='P2'
        seconds=ck['train_s']
    else:
        root=V19 if arm=='Full' else OUT
        tag=f'joint_direct_{seed}' if arm=='Full' else f'{arm}_{seed}'
        path=root/'weights'/f'{tag}.pt'
        ck=checkpoint(path)
        net=build_arm(arm,seed)
        seconds=pd.read_csv(root/'logs'/f'{tag}.csv').seconds.iloc[-1]
        variant='P0' if arm in ('GRU','LSTM','MLP') else 'P2'
    net.load_state_dict(ck['network'])
    m=wrapper(net,ck['stats'],ck['clock']).eval()
    m.variant=variant
    if arm in ('TransformerD2','M5'):
        m.mask4.fill_(1)
    return m,path,seconds

@torch.inference_mode()
def main(arms=None):
    v16.fit.gpu()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    a=args(arrays('dev'),np.flatnonzero(v16.roster('dev').scope=='new_mission')[:1])
    rows=[]
    for arm in arms or ('GRUcontext','Transformer','Base','C','V2','Full','wide','mlp','GRU','LSTM','MLP','M5','TransformerD2'):
        for seed in SEEDS:
            m,path,seconds=load(arm,seed)
            for device in ('cpu','cuda'):
                m=m.to(device)
                inp=[x.to(device) if x is not None else None for x in a]
                for _ in range(20):m(*inp)
                sync=torch.cuda.synchronize if device=='cuda' else lambda:None
                sync()
                tm=[]
                for _ in range(120):
                    ts=time.perf_counter_ns()
                    m(*inp)
                    sync()
                    tm.append((time.perf_counter_ns()-ts)/1e6)
                rows.append((arm,seed,device,sum(p.numel() for p in m.net.parameters() if p.requires_grad),sum(p.numel()*p.element_size() for p in m.net.parameters()),path.stat().st_size,seconds,*np.percentile(tm,[50,95])))
    result=pd.DataFrame(rows,columns='arm seed device parameters parameter_bytes checkpoint_bytes train_s median_ms p95_ms'.split())
    if arms:
        previous=pd.read_csv(OUT/'benchmark.csv')
        result=pd.concat([previous[~previous.arm.isin(arms)],result])
    result.to_csv(OUT/'benchmark.csv',index=False)
if __name__=='__main__':
    import sys
    main(sys.argv[1:])
