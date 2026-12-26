from common import *
import pandas as pd
from collections import defaultdict
import subprocess, io

def save(rows,name):
    pd.DataFrame(rows).to_csv(D/name,index=False,float_format='%.10g')

def table(a,keys,cols):
    return pd.DataFrame(a,columns=cols).assign(**keys)

def root(a):
    return np.sqrt(a)

def change(x,y):
    return 100*(root(x/y)-1)

def collect():
    info,days = [],[]
    data = defaultdict(list)
    for n,f,s in members:
        path = O/f'{n}-{f}-{s}'
        row = json.loads((path/'done.json').read_text())
        assert (row['model'],row['fold'],row['seed'])==(n,f,s)
        with np.load(path/'scores.npz') as z:
            dates = z['dates'].tolist()
            assert dates==[f'2026-09-{d:02}' for d in t.cfg['days'][f]]
            for k in z.files:
                if k=='dates':
                    continue
                assert np.isfinite(z[k]).all()
                if z[k].ndim==0:
                    row[k]=z[k].item()
                    continue
                data[n,s,k].append(z[k])
                if k in ('dense','TS'):
                    for d,r in zip(dates,z[k]):
                        days.append(table(r,dict(model=n,seed=s,fold=f,date=d,support=k,
                                                period=score.periods),score.cols))
        info.append(row)
    a = pd.DataFrame(info)
    assert len(a)==39 and a.updates.sum()==312000 and a.windows.sum()==27955200
    assert a.groupby(['fold','seed']).stream.nunique().eq(1).all()
    assert a[a.model.isin(['SUBNET','CT'])].groupby(['fold','seed']).init.nunique().eq(1).all()
    save(info,'members.csv')
    save(pd.concat(days),'daily.csv.gz')
    return {k:np.concatenate(v)[order] for k,v in data.items()}


dates = np.array(t.cfg['days']).flatten()
order = dates.argsort()
folds = np.repeat(np.arange(3),4)[order]
names = C['main']+['POEM']
periods = list(t.cfg['bands'])
cols = score.cols

def summary(data):
    def avg(n,k):
        return np.mean([data[n,s,k] for s in C.get(n,C['seeds'])],0)
    curves,diag,parts,seed17 = [],[],[],[]
    for n in names:
        main = avg(n,'TS').mean(0)
        for k in ['TS','dense']:
            curves.append(table(root(avg(n,k).mean(0)),dict(model=n,support=k,period=score.periods),cols))
        seed17.append(table(root(data[n,17,'TS'].mean(0)[50:55]),dict(model=n,period=periods),cols))
        err,true,pred,cov = avg(n,'moments').mean(0)
        np.testing.assert_allclose(true+pred-2*cov,main[-1,:6],atol=1e-12)
        for j,col in enumerate(cols[:7]):
            parts.append(dict(model=n,axis=col,mse=main[52,j],mean2=main[-2,j],
                centered=main[-1,j],share=main[-2,j]/main[52,j]))
            if j<6:
                parts[-1].update(bias=err[j],truth=root(true[j]),prediction=root(pred[j]),
                                 covariance=cov[j],corr=cov[j]/root(true[j]*pred[j]))
        for k in ['flat','held']:
            e = avg(n,k).mean(0)
            diff = avg(n,k+'_change').mean(0)
            for j,p in enumerate(periods,50):
                for l,col in enumerate(cols):
                    diag.append(dict(model=n,mode=k,period=p,axis=col,output_rms=root(diff[j,l]),
                        base=root(main[j,l]),rmse=root(e[j,l]),pct=change(e[j,l],main[j,l])))
    save(diag,'perturb.csv')
    save(parts,'far.csv')
    save(pd.concat(seed17),'seed17.csv')
    curves = pd.concat(curves)
    save(curves,'curves.csv')
    raw = subprocess.check_output(['git','show',C['base']+':experiments/mission_p1_s02_t01/scores.csv.gz'])
    old = pd.read_csv(io.BytesIO(raw),compression='gzip')
    old = old[(old.support=='TS') & (old.model.isin(['W','F','WW','B4'])|old.model.str.startswith('ridge_'))]
    save(old[old.period.isin(periods)][['model','period','axis','root']],'legacy.csv')
    return curves[(curves.support=='TS') & (curves.model!='POEM')]


def pair(data):
    rng,draws = C['bootstrap']
    weights = np.random.default_rng(rng).multinomial(12,np.full(12,1/12),draws)/12
    out,details = [],[]
    for a,b in C['pairs']:
        def stack(n):
            return np.stack([data[n,s,'TS'][:,50:] for s in C['seeds']])
        x,y = stack(a),stack(b)
        u,v = x.mean(0),y.mean(0)
        def resample(z):
            return (weights@z.reshape(12,-1)).reshape(draws,*z.shape[1:])
        lo,hi = np.quantile(change(resample(u),resample(v)),[.025,.975],axis=0)
        groups = {f'seed{s}':(x[j].mean(0),y[j].mean(0)) for j,s in enumerate(C['seeds'])}
        for f in range(3):
            groups[f'fold{f}'] = u[folds==f].mean(0),v[folds==f].mean(0)
        for j,d in enumerate(dates[order]):
            groups[f'drop{d:02}'] = (u.sum(0)-u[j])/11,(v.sum(0)-v[j])/11
            groups[f'day{d:02}'] = u[j],v[j]
        for j,p in enumerate(score.periods[50:]):
            for l,col in enumerate(cols):
                key = dict(candidate=a,opponent=b,period=p,axis=col)
                r,h = u[:,j,l],v[:,j,l]
                out.append(dict(**key,rmse=root(r.mean()),baseline=root(h.mean()),
                                pct=change(r.mean(),h.mean()),low=lo[j,l],high=hi[j,l],wins=(r<h).sum()))
                for label,(first,last) in groups.items():
                    details.append(dict(**key,group=label,pct=change(first[j,l],last[j,l]),
                                        rmse=root(first[j,l]),baseline=root(last[j,l])))
    save(out,'pairs.csv')
    save(details,'groups.csv.gz')


def choose(curves):
    cost = pd.read_csv(D/'cost.csv')
    latency = cost.query("device=='cuda' and batch==1").set_index('model').total95
    a = curves[curves.period.isin(['near','far'])].set_index(['model','period'])[['vel','rate']].unstack()
    a.columns = ['_'.join(col) for col in a.columns]
    def efficient(frame):
        return [not ((frame<=r).all(axis=1)&(frame<r).any(axis=1)).any() for _,r in frame.iterrows()]
    gap = (a/a.min()-1)*100
    gap['threshold'] = gap.max(axis=1)
    gap['p95'] = latency
    gap['pareto4'] = efficient(a)
    gap['pareto5'] = efficient(a.assign(cost=latency))
    for q in (0,1,2):
        gap[f'within{q}'] = gap.threshold<=q
    save(gap.sort_values(['threshold','p95']).reset_index(),'selection.csv')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,3,figsize=(11,5),layout='constrained')
    for ax,col in zip(axes.flat,cols):
        for n,g in curves.groupby('model'):
            ax.plot(np.arange(20,1001,20),g[col].iloc[:50],label=n,lw=1.6)
        ax.axvspan(510,1000,color='grey',alpha=.09)
        ax.set_title(col+(' (m/s)' if col[0]=='v' else ' (rad/s)'))
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel('Forecast horizon (ms)  /  TS RMSE')
    fig.savefig(D/'curves.png',dpi=150)


if __name__=='__main__':
    data = collect()
    pair(data)
    choose(summary(data))
