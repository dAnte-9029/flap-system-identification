"""CPU replay, structural and prefix checks for all completed V19 archives, including date folds.

Run again as additional train.py jobs finish. A per-model result is written only
after its checks pass. Pass --refresh to remeasure existing artifacts.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from nearfield import HERE, GATE, STEPS, DenseEight, LocalHead, NearField, v16
from scoring import Deploy

OUT = HERE/'results'/'cpu_verify'


def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def frozen(seed,fold):
    if fold is None:
        ck=v16.ck(v16.AB_PHASE,seed)
        return ck,ck['clock']
    ck=checkpoint(v16.HERE/'weights'/f'{v16.AB_PHASE}_fold{fold}.pt')
    clock=json.loads((v16.OUT/f'clock{fold}.json').read_text())
    return ck,clock


def wrapper(net,stats,clock):
    m=v16.Predictor(net,'P2').eval()
    params=Deploy(net,'P2','D2',stats,clock)
    for key in ('ym','ys','um','us','em','es','kernel','free'):
        getattr(m,key).copy_(getattr(params,key))
    m.delay,m.gain,m.bias=params.delay,params.gain,params.bias
    return m


def fresh(seed,propagate):
    torch.manual_seed(seed)
    return NearField(v16.build(v16.AB_PHASE).baseline,LocalHead(propagate))


def arrays(split):
    return [v16.array(f'{split}_{key}') for key in ('y','head','u','phase')]


def args(inputs,ids):
    y,h,u,o=inputs
    return [torch.from_numpy(np.array(v[ids],copy=True)) for v in (y[:,:26],h,u,o)]+[None]


def provenance(path):
    st=path.stat()
    return [st.st_size,st.st_mtime_ns]


def support(fold,roster):
    if fold is None:
        return np.flatnonzero(roster.scope=='new_mission')
    test=np.flatnonzero(roster.fold==fold)
    learn=np.flatnonzero(roster.fold!=fold)
    assert not set(roster.iloc[test].date)&set(roster.iloc[learn].date)
    with np.load(v16.PRED/f'{v16.AB_PHASE}_fold{fold}.npz') as z:
        np.testing.assert_array_equal(test,z['rows'])
    return test


def check_models(tag,m,a,expected,rows,inputs):
    delta=0.
    for first in range(0,len(rows),256):
        ids=rows[first:first+256]
        p=m(*args(inputs,ids)).numpy()
        ref=expected[first:first+len(ids)]
        np.testing.assert_allclose(p,ref,atol=5e-5,rtol=1e-5)
        delta=max(delta,float(np.max(np.abs(p-ref))))
    pred=m(*a)
    prefix=0.
    for last in (1,5,10,25,49):
        changed=list(a)
        changed[2]=a[2].clone()
        # Change all controls strictly after the last scored output interval.
        changed[2][:,26+last:]+=m.us*3
        diff=float((m(*changed)[:,:last]-pred[:,:last]).abs().max())
        prefix=max(prefix,diff)
    assert prefix==0,(tag,prefix)
    return delta,prefix


def latency(m,a):
    one=[None if t is None else t[:1].contiguous() for t in a]
    for _ in range(12):
        m(*one)
    times=[]
    for _ in range(80):
        start=time.perf_counter_ns()
        m(*one)
        times.append((time.perf_counter_ns()-start)/1e6)
    return tuple(float(np.quantile(times,q)) for q in (.5,.9))


@torch.inference_mode()
def run_one(tag,model,expected,rows,inp,stamp,counts,config,refresh):
    path=OUT/f'{tag}.json'
    if path.exists() and not refresh:
        saved=json.loads(path.read_text())
        # Bump the protocol version if a check or timing method changes.
        if (saved['stamp']==stamp and saved['cpu_id']==config['cpu_id']
                and saved.get('protocol',1)==config['protocol']):
            return
    # Same deterministic development row for latency across development arms.
    a=args(inp,rows[np.linspace(0,len(rows)-1,13,dtype=int)])
    calls=0
    hook=None
    if isinstance(model.net,NearField):
        assert sum(isinstance(mod,(LocalHead,DenseEight)) for mod in model.net.modules())==1
        if isinstance(model.net.head,DenseEight):
            assert tuple(model.net.head.weight.shape)==(10,8,216)
            assert dict(model.net.head.named_children())=={}
            assert set(dict(model.net.head.named_parameters()))=={'weight','bias'}
        else:
            assert tuple(model.net.head.weight.shape)==(10,8,248)
        torch.testing.assert_close(model.net.head.gate.flatten(),GATE,atol=0,rtol=0)
        assert not any(type(mod).__name__=='DenseCorrection' for mod in model.net.modules())
        def count(*_):
            nonlocal calls
            calls+=1
        hook=model.net.head.register_forward_hook(count)
        model(*a)
        hook.remove()
        assert calls==1
        h,t=model.encode_inputs(*a)
        torch.testing.assert_close(model.net(h,t)[:,STEPS:],model.net.base(h,t)[:,STEPS:],rtol=0,atol=0)
    delta,prefix=check_models(tag,model,a,expected,rows,inp)
    median,p90=latency(model,a)
    data=dict(tag=tag,windows=len(rows),parameters=sum(p.numel() for p in model.net.parameters()),
              head_parameters=sum(p.numel() for p in model.net.head.parameters()) if calls else 0,
              unified_head_calls=calls,archive_max_abs=delta,prefix_max_abs=prefix,
              median_ms=median,p90_ms=p90,stamp=stamp,**counts,**config)
    path.write_text(json.dumps(data,indent=2)+'\n')
    print(tag,len(rows),delta,median,flush=True)


@torch.inference_mode()
def main(refresh):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cpu=min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{cpu})
    from hashlib import sha256
    config=dict(protocol=1,cpu_id=cpu,cpu_threads=1,batch=1,warmup=12,repeats=80,
                machine=platform.machine(),torch=str(torch.__version__),
                script=sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest())
    OUT.mkdir(exist_ok=True)
    data={s:(v16.roster(s),arrays(s)) for s in ('train','dev')}
    jobs=[]
    for path in sorted((HERE/'weights').glob('*.pt')):
        pred=HERE/'predictions'/f'{path.stem}.npy'
        if pred.exists() and (HERE/'results'/f'{path.stem}_gate.csv').exists():
            jobs.append((path,pred))
    controls={(17,None),(23,None),(42,None)}
    controls.update((17,int(path.stem.rsplit('fold',1)[1])) for path,_ in jobs if '_fold' in path.stem)
    for seed,fold in sorted(controls,key=lambda k:(k[0],-1 if k[1] is None else k[1])):
        ck,clock=frozen(seed,fold)
        r,inp=data['dev' if fold is None else 'train']
        rows=support(fold,r)
        v2=wrapper(v16.build(v16.AB_PHASE),ck['stats'],clock)
        v2.net.load_state_dict(ck['network'])
        if fold is None:
            predfile=v16.V15/'predictions'/f'{v16.AB_PHASE}_{seed}.npy'
            wfile=v16.V15/'weights'/f'{v16.AB_PHASE}_{seed}_8000.pt'
            expected=np.load(predfile,mmap_mode='r')[rows]
        else:
            predfile=v16.PRED/f'{v16.AB_PHASE}_fold{fold}.npz'
            wfile=v16.HERE/'weights'/f'{v16.AB_PHASE}_fold{fold}.pt'
            with np.load(predfile) as archive:
                expected=archive['pred']
            assert set(ck['dates']).isdisjoint(r.iloc[rows].date) and len(ck['dates'])==8
        suffix='' if fold is None else f'_fold{fold}'
        scope=dict(seed=seed,fold=fold,days=r.iloc[rows].date.nunique(),flights=r.iloc[rows].flight.nunique())
        run_one(f'V2_{seed}'+suffix,v2,expected,rows,inp,[provenance(wfile),provenance(predfile)],scope,config,refresh)
    for path,pred in jobs:
        ck=checkpoint(path)
        seed,fold=ck['seed'],ck['fold']
        assert ck['step']==8000
        base,clock=frozen(seed,fold)
        assert ck['stats']==base['stats'] and ck['clock']==clock
        if fold is None:
            assert ck['sample_sha']==base['sample_sha']
        r,inp=data['dev' if fold is None else 'train']
        rows=support(fold,r)
        a=args(inp,rows[:6])
        # Same initialization path as joint training; the frozen probes also
        # initialize LocalHead with equal seeds, independently of propagation.
        direct,prop=[fresh(seed,p) for p in (False,True)]
        for key,value in direct.state_dict().items():
            torch.testing.assert_close(value,prop.state_dict()[key],atol=0,rtol=0)
        for propagate in (False,True):
            torch.manual_seed(seed)
            local=LocalHead(propagate)
            if not propagate:
                frozen_head={k:v.clone() for k,v in local.state_dict().items()}
            else:
                for k,v in local.state_dict().items():
                    torch.testing.assert_close(v,frozen_head[k],atol=0,rtol=0)
        m=wrapper(prop if 'prop' in ck['arm'] else direct,ck['stats'],ck['clock'])
        h,t=m.encode_inputs(*a)
        torch.testing.assert_close(prop(h,t)[:,0],direct(h,t)[:,0],atol=1e-6,rtol=1e-6)
        if ck['arm']=='joint_dense8':
            torch.manual_seed(seed)
            m.net=NearField(v16.build(v16.AB_PHASE).baseline,DenseEight()).eval()
        m.net.load_state_dict(ck['network'])
        scope=dict(seed=seed,fold=fold,days=r.iloc[rows].date.nunique(),flights=r.iloc[rows].flight.nunique())
        run_one(path.stem,m,np.load(pred,mmap_mode='r'),rows,inp,[provenance(path),provenance(pred)],scope,config,refresh)
    rows=[json.loads(p.read_text()) for p in sorted(OUT.glob('*.json'))]
    pd.DataFrame(rows).drop(columns=['stamp','script']).to_csv(HERE/'results'/'cpu_verify.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refresh',action='store_true')
    main(parser.parse_args().refresh)
