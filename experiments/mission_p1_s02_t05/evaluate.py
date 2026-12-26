import sys
import time
import pandas as pd
from design import *


def load(n,f,s,device):
    path = (O if n in names else old)/f'{n}-{f}-{s}'
    state = torch.load(path/'state.pt',map_location='cpu',weights_only=False)
    info = json.loads((path/'done.json').read_text())
    assert state['step']==info['updates']==len(state['records'])==8000
    assert state['offset']==info['windows']==716800 and np.isfinite(state['records']).all()
    assert all(v['step'].item()==8000 for v in state['opt']['state'].values())
    net = model(n,s)
    net.load_state_dict(state['model'])
    return net.to(device).eval(),info


def predict(net,data,c):
    mu,sd = [torch.tensor(c[k][2:],device='cuda') for k in ('center','state_scale')]
    return torch.cat([net(*batch)*sd+mu for batch in zip(*(a.split(128) for a in data))]).cpu().numpy()


@torch.inference_mode()
def evaluate(m,lock):
    for f in range(3):
        c = lock[str(f)]
        keys = m.keys(f,support='dense')
        i = m.positions(f,'eval',keys)
        mask = m.ts[i]
        ts = keys[mask]
        assert ts.equals(m.keys(f)) and len(i)==[6658,7756,17672][f]
        rows = m.rows.iloc[i[mask]]
        args = m.y[i],m.u[i],m.phase[i]
        for n in names+['J-static','J']:
            if n in names:
                dense = features(n,*args,c,'cuda',coef=m.coef[i])
            for s in C['seeds']:
                path = O/f'{n}-{f}-{s}'
                if (path/'scores.npz').exists():
                    continue
                path.mkdir(exist_ok=True)
                net,info = load(n,f,s,'cuda')
                assert info['stream']==c['streams'][str(s)]['sha256']
                results = dict(dates=sorted(rows.date.unique()))
                if n in names:
                    p = predict(net,dense,c)
                    results['dense'] = score.score(m,f,keys,p,'dense')
                    np.save(path/'dense.npy',p)
                else:
                    src = old/path.name
                    p = np.load(src/'dense.npy')
                base = p[mask].astype(float)
                results['TS'] = score.score(m,f,ts,base)
                if n not in names:
                    with np.load(src/'scores.npz') as z:
                        np.testing.assert_allclose(results['TS'],z['TS'],rtol=1e-10)
                if n in ('G','J-static','J'):
                    modes = ([('rot',False,False,True),('common',False,True,False)]
                             if n=='J' else [('HR',True,False,None),('RH',False,True,None),('HH',True,True,None)])
                    corners = [base]
                    for mode,dh,ch,rot in modes:
                        data = features(n,*(a[mask] for a in args),c,'cuda',dh,ch,rotation=rot)
                        v = predict(net,data,c)
                        end = 1 if dh else 1+c['clock']['delay']
                        np.testing.assert_allclose(v[:,:end],base[:,:end],atol=2e-4,rtol=2e-4)
                        results[mode] = score.score(m,f,ts,v)
                        np.save(path/(mode+'.npy'),v)
                        corners.append(v.astype(float))
                        results[mode+'_diff'] = score.risk(rows,corners[-1]-base)
                    if n=='J':
                        corners.append(np.load(src/'RH.npy').astype(float))
                    rr,x,y,z = corners
                    results['split_interaction' if n=='J' else 'interaction'] = score.risk(rows,z-x-y+rr)
                np.savez(path/'scores.npz',**results)
                print(path.name,flush=True)


@torch.inference_mode()
def bench(m,lock,cpu_only=False):
    rows = []
    c = lock['0']
    i = m.positions(0,'train',m.keys(0,'train'))[:128]
    for device,b in ([('cpu',1)] if cpu_only else [('cpu',1),('cuda',1),('cuda',128)]):
        sync = torch.cuda.synchronize if device=='cuda' else lambda:None
        args = m.y[i[:b]],m.u[i[:b]],m.phase[i[:b]]
        mu,sd = [torch.tensor(c[k][2:],device=device) for k in ('center','state_scale')]
        for n in names:
            net,_ = load(n,0,17,device)
            def prep():
                return features(n,*args,c,device=device)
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
    frame = pd.DataFrame(rows)
    if cpu_only:
        gpu = pd.read_csv(D/'cost.csv',float_precision='round_trip').query('device=="cuda"')
        frame = pd.concat([frame,gpu])
    frame.to_csv(D/'cost.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    m = t.Mission()
    lock = json.loads((D/'lock.json').read_text())
    if sys.argv[1] in ('bench','cpu'):
        bench(m,lock,sys.argv[1]=='cpu')
    else:
        evaluate(m,lock)
