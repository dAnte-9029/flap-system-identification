"""Daily matched risks, paths, paired date bootstrap and budget frontiers."""
import pandas as pd
from design import *

dates = np.array(t.cfg['days']).flatten()
order = dates.argsort()
folds = np.repeat(np.arange(3),4)[order]
cols = score.cols
periods = score.periods+['20-100','120-200']
seeds = C['seeds']
rng,draws = C['bootstrap']
weights = np.random.default_rng(rng).multinomial(12,np.full(12,1/12),draws)/12
pool = list(C['params'])
legacy = ['F','W','WW']
support = ['TS','dense']


def save(rows,name):
    pd.DataFrame(rows).to_csv(D/name,index=False,float_format='%.10g',
        compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)


def extend(x):
    assert x.shape==(12,57,9) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:,52],x[:,55]+x[:,56],atol=1e-12)
    np.testing.assert_allclose(x[:,54],x[:,49],atol=1e-12)
    return np.concatenate([x,x[:,:5].mean(1,keepdims=True),x[:,5:10].mean(1,keepdims=True)],1)[order]


def collect():
    info,data = [],{}
    lock = json.loads((D/'lock.json').read_text())
    for n in pool:
        for s in seeds:
            parts = {}
            for f in range(3):
                key = f'{n}-{f}-{s}'
                row = json.loads(((br.O if n=='BR' else O if n in names else old)/key/'done.json').read_text())
                assert (row['model'],row['fold'],row['seed'])==(n,f,s)
                c = lock[str(f)]
                assert row['stream']==c['streams'][str(s)]['sha256']
                assert row.get('common_init',row['init'])==c['initial'][str(s)]
                if n in names:
                    assert row['updates']==8000 and row['windows']==716800
                    assert row['init']==digest(torch.cat([q.detach().flatten() for q in model(n,s).parameters()]).numpy())
                    info.append(row)
                items = {}
                for root in ([O] if n in names else [old,O] if n in ['J','J-static'] else [old]):
                    with np.load(root/key/'scores.npz') as z:
                        assert z['dates'].tolist()==[f'2026-09-{d:02}' for d in t.cfg['days'][f]]
                        for k in set(z.files)-{'dates'}:
                            if k in items:
                                np.testing.assert_allclose(items[k],z[k])
                            items[k] = z[k]
                for k,v in items.items():
                    parts.setdefault(k,[]).append(v)
            for k,v in parts.items():
                data.setdefault((n,k),[]).append(extend(np.concatenate(v)))
    assert len(info)==len(list(O.glob('*/done.json')))==54 and not list(O.glob('*/fault.pt'))
    save(info,'members.csv')
    with np.load(O/'legacy.npz') as z:
        for key in z.files:
            n,s,k = key.split('/')
            data.setdefault((n,k),[]).append(extend(z[key]))
    daily,curves = [],[]
    for (n,k),a in sorted(data.items()):
        assert len(a)==3
        data[n,k] = np.stack(a)
        if k in support:
            curves.append(pd.DataFrame(np.sqrt(np.mean(a,(0,1))),columns=cols).assign(model=n,support=k,period=periods))
        for s,x in zip(seeds if n!='WW' else ['17+23','17+42','23+42'],a):
            daily.append(pd.DataFrame(x.reshape(-1,9),columns=cols).assign(model=n,condition=k,seed=s,
                date=np.repeat([f'2026-09-{d:02}' for d in dates[order]],59),fold=np.repeat(folds,59),period=periods*12))
    frame = pd.concat(daily)
    for key in support+['paths']:
        if key=='paths':
            sub = frame[~frame.condition.isin(support) & frame.period.isin(
                ['20','180','200','220','500','520']+periods[50:])]
        else:
            # T04 already publishes the original nine arms at full resolution.
            sub = frame[(frame.condition==key) & frame.model.isin(names+legacy)]
        save(sub,'daily_'+key+'.csv.gz')
    save(pd.concat(curves),'curves.csv')
    return data


def paths(data):
    rows = []
    for n in ['BR','J','G','J-static']:
        for split in ([False,True] if n=='J' else [False]):
            modes = ['rot','common','RH'] if split else ['HR','RH','HH']
            inter = 'split_interaction' if split else 'interaction'
            rr,x,y,z = [data[n,k].mean((0,1)) for k in ['TS']+modes]
            for k,v in zip(['RR']+modes+[inter],[rr,x,y,z,z-x-y+rr]):
                diff = np.zeros_like(rr) if k=='RR' else data[n,k if k==inter else k+'_diff'].mean((0,1))
                for j,p in enumerate(periods):
                    for l,col in enumerate(cols):
                        r = v[j,l]
                        rows.append(dict(model=n,split=split,mode=k,period=p,axis=col,output_rms=np.sqrt(diff[j,l]),
                            delta_mse=r if k==inter else r-rr[j,l],base_mse=rr[j,l],risk=None if k==inter else r,
                            pct=None if k==inter else 100*((r/rr[j,l])**(1 if j in [55,56] else .5)-1)))
    save(rows,'paths.csv.gz')


def paired(data,steps=False):
    rows,groups = [],[]
    loc = list(range(50)) if steps else [0,8,9,10,24,25,*range(50,59)]
    expo = np.array([1 if j in [55,56] else .5 for j in loc])[:,None]
    def boot(z):
        return (weights@z.reshape(12,-1)).reshape(draws,len(loc),-1)
    comparisons = [(a,b,'TS') for a,b in C['pairs']+[['int_J','BR'],['int_Add','BR']]]
    comparisons += [(a,b,k) for k in ['HR','RH','HH','TS'] for a,b in
                    [('J','BR'),('J','G'),('J','J-static'),('G','J-static'),('G','BR'),('J-static','BR')]]
    comparisons += [(n,b,'TS') for n in names+['BR','J','Add','BR-xy'] for b in ['F','W','BR','J','Add'] if n!=b]
    if steps:
        comparisons = comparisons[:len(C['pairs'])+2]
    for a,b,mode in dict.fromkeys(comparisons):
        interaction = a.startswith('int_')
        def get(k):
            def values(n):
                return data[n,k][:,:,loc]
            if interaction:
                n = a[4:]
                return values(n+'-xy')-values(n)-values('BR-xy')+values('BR'),values('BR')
            return values(a),values(b)
        x,y = get(mode)
        u,v = x.mean(0),y.mean(0)
        def compare(first,last):
            return first if interaction else ((first/last)**expo-1)*100
        lo,hi = np.quantile(compare(boot(u),boot(v)),[.025,.975],axis=0)
        g = {f'seed{s}':compare(x[j].mean(0),y[j].mean(0)) for j,s in enumerate(seeds)}
        for f in range(3):
            g[f'fold{f}'] = compare(u[folds==f].mean(0),v[folds==f].mean(0))
        drop = compare((u.sum(0)-u)/11,(v.sum(0)-v)/11)
        for j,d in enumerate(dates[order]):
            g[f'drop{d:02}'] = drop[j]
            g[f'day{d:02}'] = compare(u[j],v[j])
        delta = compare(u.mean(0),v.mean(0))
        wins = (u<(0 if interaction else v)).sum(0)
        if mode=='TS':
            dense = compare(*(z.mean((0,1)) for z in get('dense')))
            stable = np.maximum.reduce([hi,dense,drop.max(0),*list(g.values())[:6]])<0
        for j,index in enumerate(loc):
            for l,col in enumerate(cols):
                key = dict(candidate=a,opponent=b if not interaction else 'zero',mode=mode,period=periods[index],axis=col,
                    metric='MSE_delta' if interaction else ('MSE_pct' if index in [55,56] else 'RMSE_pct'))
                rows.append(dict(**key,value=delta[j,l],low=lo[j,l],high=hi[j,l],wins=wins[j,l],
                    drop_min=drop[:,j,l].min(),drop_max=drop[:,j,l].max(),
                    dense=dense[j,l] if mode=='TS' else None,stable=stable[j,l] if mode=='TS' else None,
                    candidate_mse=u[:,j,l].mean(),baseline_mse=0 if interaction else v[:,j,l].mean()))
                groups.append(dict(**key,**{k:z[j,l] for k,z in g.items()}))
    if steps:
        save(rows,'steps.csv.gz')
    else:
        save(rows,'pairs.csv.gz')
        save(groups,'groups.csv.gz')


def selection(data):
    specs = [('near','vel','F'),('far','vel','W'),('centered','xy','W'),
             ('centered','p','J'),('centered','q','J'),('centered','vD','BR'),
             ('centered','vD','Add'),('centered','vy','W')]
    def risk(n,p,a):
        return data[n,'TS'][:,:,periods.index(p),cols.index(a)].mean(0)
    def limits(x):
        return {f'within{b}':bool(x<=b) for b in (0,1,2)}
    def stats(x):
        lo,hi = np.percentile(x[1:],[2.5,97.5])
        return dict(threshold=x[0],low=lo,high=hi,**limits(x[0]))
    w = np.vstack([np.ones(12)/12,weights])
    guard,protect,front = [],[],[]
    for n in pool+legacy:
        gaps = []
        for p,a,b in specs:
            x,y = risk(n,p,a),risk(b,p,a)
            gap = 100*(((w@x)/(w@y))**(1 if p=='centered' else .5)-1)
            gaps.append(gap)
            guard.append(dict(model=n,period=p,axis=a,ref=b,pct=gap[0],wins=(x<y).sum(),
                pct_low=np.percentile(gap[1:],2.5),pct_high=np.percentile(gap[1:],97.5),**stats(gap.clip(0))))
        protect.append(dict(model=n,**stats(np.max(gaps,0).clip(0))))
    save(guard,'guard.csv')
    save(protect,'protection.csv')
    cells = [('near','vel'),('far','vel'),('near','rate'),('far','rate')]
    labels = ['_'.join(z) for z in cells]
    for budget,models in [('small',[n for n in pool if C['params'][n]<=46094]),
                          ('large',pool),('wide_only',['BR-127','J-127']),('legacy',legacy)]:
        risk4 = np.array([[w@risk(n,p,a) for p,a in cells] for n in models])
        gap = 100*(np.sqrt(risk4/risk4.min(0))-1)
        for n,g,r in zip(models,gap,risk4):
            v = risk4[:,:,0]
            pareto = not ((v<=r[:,0]).all(1)&(v<r[:,0]).any(1)).any()
            front.append(dict(budget=budget,model=n,pareto=pareto,**dict(zip(labels,g[:,0])),
                              **stats(g.max(0))))
    save(pd.DataFrame(front).sort_values(['budget','threshold']),'selection.csv')


def costs():
    rows = []
    for n in pool:
        h,r = C['widths'].get(n,[56,64])
        d = model(n,17).out[0].in_features
        add = n in ('Add','Add-xy')
        mac = 364*h+h*h+50*(6*16+5*3*16*16+d*r+r*6)+6*26*50+add*50*6*48
        rows.append(dict(model=n,params=C['params'][n],mac_window=mac,mac_batch_fixed=add*50*10*6*48))
    save(rows,'mac.csv')


def plot():
    import matplotlib.pyplot as plt
    ts = pd.read_csv(D/'curves.csv').query('support=="TS"')
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,col in zip(axes.flat,t.axes):
        for j,n in enumerate(['F','W','BR','J','Add','BR-xy']+names):
            v = ts[ts.model==n][col].iloc[:50]
            ax.plot(np.arange(20,1001,20),v,label=n,lw=1.4,
                    color=plt.cm.tab20((2*j)%20+j//10),ls='--' if j<6 else '-')
        ax.axvspan(510,1000,color='grey',alpha=.08)
        ax.set_title(col+(' (m/s)' if col[0]=='v' else ' (rad/s)'))
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=3)
    fig.supxlabel('Forecast horizon (ms)  /  TS RMSE')
    fig.savefig(D/'curves.png',dpi=135)
    df = pd.read_csv(D/'pairs.csv.gz').query('mode=="TS"')
    fig,axes = plt.subplots(1,3,figsize=(12,5),layout='constrained',sharey=True)
    for ax,(p,a) in zip(axes,[('mean2','xy'),('centered','p'),('centered','q')]):
        sub = df.query('period==@p and axis==@a').iloc[:15].iloc[::-1]
        for j,row in enumerate(sub.itertuples()):
            color = '#007b68' if row.stable else '#555f79'
            ax.plot([row.low,row.high],[j,j],color=color)
            ax.scatter(row.value,j,color=color,s=20)
        ax.set_yticks(range(len(sub)),sub.candidate+' / '+sub.opponent)
        ax.axvline(0,color='k',lw=.7)
        ax.set_title(a+' '+p)
    fig.supxlabel('TS far MSE change (%)   |   date bootstrap 95%   |   green = stable improvement')
    fig.savefig(D/'mechanism.png',dpi=145)


if __name__=='__main__':
    data = collect()
    paths(data)
    paired(data)
    paired(data,True)
    selection(data)
    costs()
    plot()
