from common import *
import pandas as pd
import time


def load(n,f,s,device):
    path = O/f'{n}-{f}-{s}'
    state = torch.load(path/'state.pt',map_location='cpu',weights_only=False)
    info = json.loads((path/'done.json').read_text())
    assert state['step']==info['updates']==len(state['records'])==8000
    assert state['offset']==info['windows']==716800 and np.isfinite(state['records']).all()
    net = model(n,s)
    net.load_state_dict(state['model'])
    return net.to(device).eval(),info


def effects(rows,y,p):
    a,b = y[:,25:],p[:,25:]
    u,v = [z-z.mean(1,keepdims=True) for z in (a,b)]
    w = np.stack([(b-a).mean(1),(u*u).mean(1),(v*v).mean(1),(u*v).mean(1)],1)
    group = rows.groupby(['date','flight']).indices
    return np.stack([np.mean([w[i].mean(0) for (d,_),i in group.items() if d==day],0)
                     for day in sorted(rows.date.unique())])


def predict(net,data,mu,scale):
    parts = []
    bad = 0
    for a,b in zip(*(z.split(128) for z in data)):
        parts.append(net(a,b)*scale+mu)
        if hasattr(net,'bad'):
            bad += net.bad.item()
    out = torch.cat(parts).cpu().numpy()
    assert np.isfinite(out).all()
    return out,bad/(156*len(out))


@torch.inference_mode()
def evaluate(m,lock,gpu):
    for f in range(3):
        c = lock[str(f)]
        keys = m.keys(f,support='dense')
        i = m.positions(f,'eval',keys)
        mask = m.ts[i]
        ts = keys[mask]
        assert ts.equals(m.keys(f)) and len(i)==[6658,7756,17672][f]
        y = m.labels(ts)
        args = m.y[i],m.u[i],m.phase[i]
        dense = features(*args,c,device='cuda')
        held = features(*(v[mask] for v in args),c,True,'cuda')
        x,a = [z[mask] for z in dense]
        assert torch.equal(a[:,:27],held[1][:,:27])
        assert torch.equal(a[:,:27+c['clock']['delay'],3:],held[1][:,:27+c['clock']['delay'],3:])
        flat = x[:,25:].expand_as(x).contiguous(),a
        mu,sd = [torch.tensor(c[k][2:],device='cuda') for k in ('center','state_scale')]
        for j,(n,g,s) in enumerate(members):
            if g!=f or j%2!=gpu:
                continue
            path = O/f'{n}-{f}-{s}'
            if (path/'scores.npz').exists():
                continue
            net,info = load(n,f,s,'cuda')
            results = {}
            for mode,data in [('dense',dense),('flat',flat),('held',held)]:
                p,bad = predict(net,data,mu,sd)
                np.save(path/(mode+'.npy'),p)
                results[mode+'_guard'] = bad
                if mode=='dense':
                    results['dense'] = score.score(m,f,keys,p,'dense')
                    base = p[mask]
                    results['TS'] = score.score(m,f,ts,base)
                    results['moments'] = effects(m.rows.iloc[i[mask]],y,base)
                else:
                    if mode=='held':
                        results['first_diff'] = abs(p[:,0]-base[:,0]).max()
                        torch.testing.assert_close(torch.from_numpy(p[:,0]),torch.from_numpy(base[:,0]),
                                                   rtol=2e-4,atol=2e-4)
                    results[mode] = score.score(m,f,ts,p)
                    results[mode+'_change'] = score.risk(m.rows.iloc[i[mask]],p.astype(float)-base)
            results['dates'] = sorted(m.rows.iloc[i[mask]].date.unique())
            np.savez(path/'scores.npz',**results)
            print(path.name,results['first_diff'],flush=True)


@torch.inference_mode()
def bench(m,lock):
    rows = []
    c = lock['0']
    i = m.positions(0,'train',m.keys(0,'train'))[:128]
    for device,b in [('cpu',1),('cuda',1),('cuda',128)]:
        sync = torch.cuda.synchronize if device=='cuda' else lambda:None
        args = m.y[i[:b]],m.u[i[:b]],m.phase[i[:b]]
        mu,sd = [torch.tensor(c[k][2:],device=device) for k in ('center','state_scale')]
        for n in C['main']+['POEM']:
            net,_ = load(n,0,17,device)
            def prep():
                return features(*args,c,device=device)
            fixed = prep()
            def forward(data):
                return net(*data)*sd+mu
            row = dict(device=device,batch=b,model=n)
            for key,fn in [('features',prep),('network',lambda:forward(fixed)),('total',lambda:forward(prep()))]:
                for _ in range(10):
                    fn()
                sync()
                samples = []
                for _ in range(100):
                    start = time.perf_counter()
                    fn()
                    sync()
                    samples.append(1000*(time.perf_counter()-start))
                for q in (50,95):
                    row[key+str(q)] = np.percentile(samples,q)
            rows.append(row)
    pd.DataFrame(rows).to_csv(D/'cost.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    m = t.Mission()
    lock = json.loads((D/'lock.json').read_text())
    if sys.argv[1]=='bench':
        bench(m,lock)
    else:
        gpu = int(sys.argv[1])
        torch.cuda.set_device(0)
        evaluate(m,lock,gpu)
