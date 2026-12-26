from design import *
import io
import subprocess
import pandas as pd

dates = np.array(t.cfg['days']).flatten()
order = dates.argsort()
folds = np.repeat(np.arange(3),4)[order]
cols = score.cols
periods = score.periods
seeds = C['seeds']
rng,draws = C['bootstrap']
weights = np.random.default_rng(rng).multinomial(12,np.full(12,1/12),draws)/12


def save(rows,name):
    pd.DataFrame(rows).to_csv(D/name,index=False,float_format='%.9g' if name.startswith('daily_') else '%.10g')


def collect():
    info,days,data = [],{'TS':[],'dense':[]},{}
    lock = json.loads((D/'lock.json').read_text())
    for n in names:
        for s in seeds:
            parts = {}
            for f in range(3):
                path = O/f'{n}-{f}-{s}'
                row = json.loads(((br.O/path.name if n=='BR' else path)/'done.json').read_text())
                assert (row['model'],row['fold'],row['seed'])==(n,f,s)
                c = lock[str(f)]
                assert row['stream']==c['streams'][str(s)]['sha256']
                assert row.get('common_init',row['init'])==c['initial'][str(s)]
                info.append(row)
                with np.load(path/'scores.npz') as z:
                    ds = z['dates'].tolist()
                    assert ds==[f'2026-09-{d:02}' for d in t.cfg['days'][f]]
                    for k in z.files:
                        if k=='dates':
                            continue
                        x = z[k]
                        assert np.isfinite(x).all()
                        np.testing.assert_allclose(x[:,52],x[:,-2]+x[:,-1],atol=1e-12)
                        np.testing.assert_allclose(x[:,54],x[:,49],atol=1e-12)
                        parts.setdefault(k,[]).append(x)
                        if k in days:
                            for date,v in zip(ds,x):
                                days[k].append(pd.DataFrame(v,columns=cols).assign(
                                    model=n,seed=s,fold=f,date=date,period=periods))
            for k,v in parts.items():
                data[n,s,k] = np.concatenate(v)[order]
    a = pd.DataFrame(info).query('model!="BR"')
    assert len(a)==72 and a.updates.sum()==576000 and a.windows.sum()==51609600
    assert len(set(O.glob('*/done.json')))==72 and not list(O.glob('*/fault.pt'))
    save(info,'members.csv')
    for k,v in days.items():
        save(pd.concat(v),'daily_'+k+'.csv.gz')
    return {(n,k):np.stack([data[n,s,k] for s in seeds]) for n,s,k in data if s==17}


def summary(data):
    raw = subprocess.check_output(['git','show',C['base']+':experiments/mission_p1_s02_t01/scores.csv.gz'])
    old = pd.read_csv(io.BytesIO(raw),compression='gzip')
    old = old[old.model.isin(['F','W','WW'])]
    curves,diag = [],[]
    for support in ('TS','dense'):
        for n in names+['F','W','WW']:
            if n in names:
                x = data[n,support].mean((0,1))
            else:
                x = old.query('support==@support and model==@n').pivot(
                    index='period',columns='axis',values='mse').loc[periods,cols].to_numpy()
            assert np.isfinite(x).all()
            curves.append(pd.DataFrame(np.sqrt(x),columns=cols).assign(
                model=n,support=support,period=periods))
    save(pd.concat(curves),'curves.csv')
    for n in ['BR','J']:
        rr,hr,rh,hh = [data[n,k].mean((0,1)) for k in ('TS','HR','RH','HH')]
        for mode,v in zip(['RR','HR','RH','HH','interaction'],[rr,hr,rh,hh,hh-hr-rh+rr]):
            inter = mode=='interaction'
            diff = np.zeros_like(rr) if mode=='RR' else data[n,mode if inter else mode+'_diff'].mean((0,1))
            for j,p in enumerate(periods):
                for l,col in enumerate(cols):
                    diag.append(dict(model=n,mode=mode,period=p,axis=col,output_rms=np.sqrt(diff[j,l]),
                        delta_mse=(v if inter else v-rr)[j,l],base_mse=rr[j,l],
                        rmse_pct=None if inter else 100*(np.sqrt(v[j,l]/rr[j,l])-1)))
    save(diag,'paths.csv.gz')
    return pd.concat(curves)


def pairs(data):
    rows,groups = [],[]
    loc = [0,8,9,10,24,25,*range(50,57)]
    for a,b in C['pairs']+[['interaction','BR']]:
        def get(n):
            return data[n,'TS'][:,:,loc]
        interaction = a=='interaction'
        x = get('J')-get('BRH')-get('BRL')+get('BR') if interaction else get(a)
        y = get(b)
        u,v = x.mean(0),y.mean(0)
        def compare(first,last):
            if interaction:
                return first
            ratio = first/last
            return (np.concatenate((np.sqrt(ratio[...,:-2,:]),ratio[...,-2:,:]),-2)-1)*100
        def boot(z):
            return (weights@z.reshape(12,-1)).reshape(draws,len(loc),-1)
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
        for j,index in enumerate(loc):
            for l,col in enumerate(cols):
                key = dict(candidate=a,opponent=b if not interaction else 'zero',period=periods[index],axis=col,
                    metric='MSE_delta' if interaction else ('MSE_pct' if index>=55 else 'RMSE_pct'))
                rows.append(dict(**key,value=delta[j,l],low=lo[j,l],high=hi[j,l],wins=wins[j,l],
                    drop_min=drop[:,j,l].min(),drop_max=drop[:,j,l].max(),
                    candidate_mse=u[:,j,l].mean(),baseline_mse=0 if interaction else v[:,j,l].mean()))
                groups.append(dict(**key,**{k:z[j,l] for k,z in g.items()}))
    save(rows,'pairs.csv')
    save(groups,'groups.csv.gz')


def frontier(curves):
    ts = curves.query('support=="TS" and model in @names')
    four = ts.query('period in ["near","far"]').set_index(['model','period'])[['vel','rate']].unstack()
    four.columns = ['_'.join(k) for k in four.columns]
    cost = pd.read_csv(D/'cost.csv')
    lat = cost.query('device=="cuda" and batch==1').set_index('model').total95
    def efficient(frame):
        return [not ((frame<=r).all(axis=1)&(frame<r).any(axis=1)).any() for _,r in frame.iterrows()]
    gap = (four/four.min()-1)*100
    gap['threshold'] = gap.max(1)
    gap['p95'] = lat
    gap['pareto4'] = efficient(four)
    gap['pareto5'] = efficient(four.assign(cost=lat))
    for q in (0,1,2):
        gap[f'within{q}'] = gap.threshold<=q
    save(gap.sort_values(['threshold','p95']).reset_index(),'selection.csv')
    guard = []
    for period in ['20','180','200','220','500','520','near','mid','far','end','mean2','centered']:
        a = ts[ts.period==period].set_index('model')[cols]
        pct = 100*((a/a.loc['BR'])**(2 if period in ('mean2','centered') else 1)-1)
        guard.append(pct.assign(period=period).reset_index())
    guard = pd.concat(guard)
    save(guard,'guard.csv')
    protected = pd.concat([guard.query('period=="near"').set_index('model')[t.axes].add_prefix('near_'),
                            guard.query('period=="centered"').set_index('model')[['q','vD']]],axis=1)
    protected['threshold'] = protected.max(1).clip(lower=0)
    for q in (0,1,2):
        protected[f'within{q}'] = protected.threshold<=q
    save(protected.reset_index(),'protection.csv')


def plot(curves):
    import matplotlib.pyplot as plt
    ts = curves[curves.support=='TS']
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ax,col in zip(axes.flat,t.axes):
        for j,n in enumerate(['F','W','WW']+names):
            v = ts[ts.model==n][col].iloc[:50]
            ax.plot(np.arange(20,1001,20),v,label=n,lw=1.7 if n in ('BR','J') else 1,
                    color=plt.cm.tab20([6,14,8,0,5,3,2,7,16,10,12,18][j]),
                    ls='--' if j<3 else '-')
        ax.axvspan(510,1000,color='grey',alpha=.08)
        ax.set_title(col+(' (m/s)' if col[0]=='v' else ' (rad/s)'))
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=3)
    fig.supxlabel('Forecast horizon (ms)  /  TS RMSE')
    fig.savefig(D/'curves.png',dpi=145)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(p,channels) in zip(axes,[('mean2',['vx','vy','xy']),('centered',['p','q','vD'])]):
        a = ts[ts.period==p].set_index('model').loc[names,channels]
        (100*((a/a.loc['BR'])**2-1)).iloc[1:].plot.bar(ax=ax,rot=35)
        ax.axhline(0,color='k',lw=.7)
        ax.set_title('Far '+p+' MSE vs BR (%)')
        ax.set_xlabel('')
    fig.savefig(D/'mechanism.png',dpi=145)


if __name__=='__main__':
    data = collect()
    curves = summary(data)
    pairs(data)
    frontier(curves)
    plot(curves)
