from design import *
import pandas as pd


def losses():
    e = torch.linspace(-2,4,900,dtype=torch.float64).reshape(3,50,6)
    for n in names:
        a = e.detach().numpy()
        expected = []
        for row in a:
            S = (row**2).sum()
            expected.append({'BR-time':np.mean([(v**2).mean() for v in np.split(row,[10,25])]),
                             'BR-xy':(S+3*(row[:,:2]**2).sum())/600,
                             'BR-mean':(S+75*(row[25:,:2].mean(0)**2).sum())/450}.get("BR-xy" if n.endswith("-xy") else n,S/300))
        val,axis = objective(n,e)
        np.testing.assert_allclose([val.item(),axis.sum().item(),objective(n,e*0+2)[0].item()],[np.mean(expected)]*2+[4])
        assert torch.isfinite(torch.autograd.grad(objective(n,e.requires_grad_())[0],e)[0]).all()


def check(m,f,i,c):
    y,u,p = m.y[i],m.u[i],m.phase[i]
    a = c['extra']
    for held in (False,True):
        ref = t.direct_tokens(m.inputs(f,'train',m.index[i],held))
        x,z,h = features('J',y,u,p,c,direct=held,clock=held)
        np.testing.assert_allclose(h[:,0,:16].reshape(-1,2,8),(ref['L']-a['mean'])/a['sd'],atol=1e-6)
        expected = ref['H'].reshape(-1,50,2,2,8)/np.array(a['rms'])[:,None,:]
        np.testing.assert_allclose(h[:,:,16:].reshape(expected.shape),expected,atol=3e-6)
        assert not np.allclose(h[:,1:,16:],h[:,:-1,16:])
        np.testing.assert_allclose(z[:,26:,3:5],ref['cs'][:,:,:2],atol=1e-6)
        np.testing.assert_allclose(z[:,26:,5]*c['mark_scale'][5]+c['mark_center'][5],ref['hz'],atol=2e-6)
        assert np.allclose(ref['lead'],np.arange(1,51)*.02)
    for n in names:
        net = model(n,17).cuda()
        base = features(n,y,u,p,c,'cuda')
        out = net(*base)
        if n in ("J-xy","Add-xy","G"):
            torch.testing.assert_close(out,br.model('BR',17).cuda()(*base[:2]),atol=2e-6,rtol=1e-6)
        objective(n,out)[0].backward()
        assert all(q.grad is not None and q.grad.isfinite().all() for q in net.parameters())
        with torch.no_grad():
            if net.additive:
                net.nodes.normal_(std=.02)
            elif len(base)==3:
                net.out[0].weight[:,-base[2].size(2):].normal_(std=.02)
            # Each group has one independent cut, including the empty suffix.
            yy,uu,pp = [v.repeat(50,0) for v in (y,u,p)]
            for j in range(50):
                uu[j::50,27+j:] += .3
            tail = np.full((len(yy),50,8),np.nan)
            test = features(n,np.concatenate((yy,tail),1),uu,np.concatenate((pp,tail[:,:,:2]),1),c,'cuda')
            plain = tuple(v.repeat_interleave(50,0) for v in base)
            cut = torch.arange(50,device='cuda').repeat(len(y))
            k = torch.arange(50,device='cuda')[None]
            safe = k<=cut[:,None]
            assert torch.equal(test[0],plain[0])
            assert torch.equal(test[1][:,26:][safe],plain[1][:,26:][safe])
            d = c['clock']['delay']
            clock_safe = k<=cut[:,None]+d
            assert torch.equal(test[1][:,26:,3:][clock_safe],plain[1][:,26:,3:][clock_safe])
            assert (test[1][:,26:,5][k==cut[:,None]+d+1]!=plain[1][:,26:,5][k==cut[:,None]+d+1]).all()
            for train in (True,False):
                net.train(train)
                v,w = net(*plain),net(*test)
                torch.testing.assert_close(v[safe],w[safe],rtol=0,atol=1e-6)
                assert (v[~safe]!=w[~safe]).any() and w.isfinite().all()
    print('passed',f,flush=True)


if __name__=='__main__':
    for n in names:
        print(n,sum(q.numel() for q in model(n,17).parameters()),flush=True)
    losses()
    m = t.Mission()
    lock = json.loads((br.D/'lock.json').read_text())
    rows = pd.read_csv(br.D/'members.csv')
    for f in range(3):
        c = lock[str(f)]
        i = m.positions(f,'train',m.keys(f,'train'))
        assert br.stats(m,i,f)=={k:v for k,v in c.items() if k!='streams'}
        c['extra'] = scales(m.coef[i])
        c['initial'] = {}
        for s in C['seeds']:
            row = rows.query('model=="BR" and fold==@f and seed==@s').iloc[0]
            path = br.O/f'BR-{f}-{s}'
            state = torch.load(path/'state.pt',map_location='cpu',weights_only=False)
            assert state['step']==8000 and state['offset']==716800
            model('BR',s).load_state_dict(state['model'])
            assert digest(stream(f,s))==row.stream==c['streams'][str(s)]['sha256']
            assert all(model(n,s).initial==row.init for n in names)
            c['initial'][str(s)] = row.init
            for n in ('J','Add'):
                assert all(torch.equal(a,b) for a,b in zip(model(n,s).parameters(),model(n+'-xy',s).parameters()))
                info = json.loads((old/f'{n}-{f}-{s}'/'done.json').read_text())
                assert info['init']==digest(torch.cat([a.detach().flatten() for a in model(n,s).parameters()]).numpy())
            keys = m.keys(f,support='dense')
            mask = m.ts[m.index.get_indexer(keys)]
            dense = np.load(path/'dense.npy')
            with np.load(path/'scores.npz') as z:
                for key,v in [('dense',dense),('TS',dense[mask]),('held',np.load(path/'held.npy'))]:
                    np.testing.assert_allclose(score.score(m,f,keys if key=='dense' else keys[mask],v,
                                               'dense' if key=='dense' else 'TS'),z[key],rtol=1e-10)
        check(m,f,i[:3],c)
    path = D/'lock.json'
    if path.exists():
        assert json.loads(path.read_text())==lock
    else:
        json.dump(lock,path.open('x'),indent=2)
