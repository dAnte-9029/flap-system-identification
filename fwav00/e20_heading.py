"""E20 nested direct prediction, with fold-specific phase residuals."""
from collections import defaultdict
import json
import platform
import numpy as np
import pandas as pd
from e10_response import weights,first_stage
from e11_chain import basis
from e17_influence import git
from e20_events import OUT,LOCAL,DAYS,Z,H,P

MODELS = ['D','H','HP']
EPS = 1e-9


def projection(fit,held,key,tables):
    rows = pd.concat([fit,held])
    w = weights(fit)
    features = H+P
    a = rows[features].to_numpy(float)
    means = {}
    for mode in [3,15]:
        use = (fit['mode']==mode).to_numpy()
        means[mode] = np.average(a[:len(fit)][use],weights=w[use],axis=0)
    dx = a-np.stack([means[m] for m in rows['mode']])
    sd = np.sqrt(w@dx[:len(fit)]**2)
    sd[fit[features].groupby(fit['mode']).nunique().eq(1).all().to_numpy()] = 0
    standardized = np.divide(dx,sd,out=np.zeros_like(dx),where=sd>0)
    B = np.column_stack([rows['mode']==3,rows['mode']==15,standardized[:,:-2]])
    target = standardized[:,-2:]
    root = np.sqrt(w[:,None])
    X,Y = B[:len(w)]*root,target[:len(w)]*root
    beta,_,rank,_ = np.linalg.lstsq(X,Y,rcond=None)
    resid = target-B@beta
    error = root*resid[:len(w)]
    orth = np.abs(X.T@error).max()
    assert orth<=EPS
    gain = np.linalg.matrix_rank(np.column_stack([X,Y]))-rank
    raw = resid*sd[-2:]
    rms = np.sqrt(w@raw[:len(w)]**2)
    tables['projection'].append(dict(**key,rank=rank,gain=gain,orth=orth,rms_a=rms[0],rms_b=rms[1],
                                     energy=np.sum(error**2)/np.sum(Y**2)))
    for j,term in enumerate(['mode3','mode15']+features):
        tables['projection_params'].append(dict(**key,term=term,center3=means[3][j-2] if j>=2 else 0.,
            center15=means[15][j-2] if j>=2 else 0.,scale=sd[j-2] if j>=2 else 1.,
            a=beta[j,0] if j<len(beta) else np.nan,b=beta[j,1] if j<len(beta) else np.nan))
    return rows[H].assign(perp_a=raw[:,0],perp_b=raw[:,1])


def stage(fit,held,outer,model,tables):
    d = held.day.iat[0]
    assert set(fit.day)==(set(DAYS)|{14})-{d,outer}
    assert not set(fit.fid)&set(held.fid) and set(fit['mode'])=={3,15}
    key = dict(outer=outer,held=d,model=model)
    design = projection(fit,held,key,tables) if model=='HP' else pd.concat([fit,held])[Z if model=='D' else H]
    pred,_,_,params = first_stage(fit,held,design,fit[['Y','U']])
    tables['ridge'].append(params.assign(**key))
    tables['folds'].append(dict(**key,train_days=','.join(map(str,sorted(fit.day.unique()))),
        train=len(fit),test=len(held),train3=sum(fit['mode']==3),train15=sum(fit['mode']==15),
        test3=sum(held['mode']==3),test15=sum(held['mode']==15),**pred.attrs))
    return pred


def outer(df,d,tables):
    train,test = df[df.day!=d],df[df.day==d]
    assert train.event.is_unique and train.day.nunique()==7 and 26 not in set(df.fid)
    out = test[['day','fid','us','Y']].copy()
    w = weights(train)
    for model in MODELS:
        parts = []
        for day,held in train.groupby('day'):
            pred = stage(train[train.day!=day],held,d,model,tables)
            parts.append(held[['Y','U']]-pred)
        res = pd.concat(parts,verify_integrity=True).sort_index()
        assert res.index.equals(train.index)
        v = res.U.to_numpy()
        A = basis(train)*(v*np.sqrt(w))[:,None]
        y = res.Y.to_numpy()*np.sqrt(w)
        beta,_,rank,_ = np.linalg.lstsq(A,y,rcond=None)
        info = w*v**2
        ok = rank==3 and np.ptp(v)>0 and info.sum()>np.finfo(float).eps
        if not ok:
            beta[:] = np.nan
        tables['slopes'].append(dict(outer=d,model=model,rank=rank,v_rms=np.sqrt(info.sum()),
                                     intercept=beta[0],mode15=beta[1],sign=beta[2],estimable=ok))
        pred = stage(train,test,d,model,tables)
        out[model] = pred.Y+(test.U-pred.U)*(basis(test)@beta)
    return out


def direction(x,eligible):
    x = x.reindex(DAYS)
    high,low = x.idxmax(),x.idxmin()
    hi,lo = x.drop(high).mean(),x.drop(low).mean()
    pos,neg = sum(x>EPS),sum(x< -EPS)
    good = eligible and x.notna().all()
    plus = good and pos>=6 and x.mean()>EPS and hi>EPS
    minus = good and neg>=6 and x.mean() < -EPS and lo < -EPS
    return dict(G=x.mean(),positive=pos,tied=sum(abs(x)<=EPS),negative=neg,best=high,without_max=hi,
                worst=low,without_min=lo,direction=int(plus)-int(minus))


def score(out,tables):
    sq = out[MODELS].sub(out.Y,axis=0).pow(2)
    assert sq.notna().all().all()
    by = sq.groupby([out.day,out.fid])
    tables['flight'] = by.sum().assign(n=by.size()).reset_index()
    day = sq.groupby(out.day).mean()
    daily = day.add_prefix('mse_').join(day.pow(.5).add_prefix('rmse_'))
    passed = (sum((by.size().groupby(level=0).size()>=2)&(out.groupby('day').size()>=10))>=6
              and len(day)==7 and all(t['estimable'] for t in tables['slopes'])
              and all(t['gain']==2 for t in tables['projection']))
    rms = day.mean().pow(.5)
    for a,b in [('H','HP'),('D','H'),('D','HP')]:
        gain = (sq[a]-sq[b]).groupby(out.day).mean()
        daily[a+'_minus_'+b] = gain
        tables['summary'].append(dict(base=a,model=b,before=rms[a],after=rms[b],
            drop=rms[a]-rms[b],relative=1-rms[b]/rms[a],**direction(gain,passed)))
    tables['daily'] = daily.reset_index()
    for (d,f),group in out.groupby(['day','fid']):
        keep = out.fid!=f
        g = (sq.H-sq.HP)[keep].groupby(out.day[keep]).mean()
        tables['deletion'].append(dict(day=d,fid=f,removed=len(group),G=g.mean() if len(g)==7 else np.nan))
    deletion = pd.DataFrame(tables['deletion'])
    worst = deletion.loc[deletion.G.idxmin()]
    denom = min(rms.D,rms.H)
    R = 1-rms.HP/denom if denom else None
    stable = tables['summary'][0]['direction']==1
    route = 1 if not passed else 4 if not stable else 2 if (
        R is not None and R>=.02 and (deletion.G>EPS).all()) else 3
    return dict(eligible=bool(passed),R=R,contribution12=daily.loc[12,'H_minus_HP']/7,
                min_deleted=worst.G,day=int(worst.day),flight=int(worst.fid),route=route)


def main():
    df = pd.read_parquet(LOCAL/'events.parquet')
    tables = defaultdict(list)
    pred = pd.concat([outer(df,d,tables) for d in DAYS],verify_integrity=True)
    assert pred.index.equals(df[df.day!=14].index)
    pred.to_parquet(LOCAL/'predictions.parquet')
    decision = score(pred,tables)
    tables['ridge'] = pd.concat(tables['ridge'])
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    cfg = dict(baseline=git('rev-parse','b40e866'),plan=git('rev-parse','de861c0'),days=DAYS,
        features=dict(D=Z,H=H,phase=P),ridge=.10,tolerance=EPS,min_days=6,min_events=10,
        min_flights=2,min_relative=.02,window_us=[1200000,200000],phase_age_us=30000,min_pairs=50,
        grid_step_us=200000,horizon_steps=10,weights='equal days, equal events within day',
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,local=str(LOCAL),
        commands=['e20_events.py','e20_heading.py','e20_verify.py'],decision=decision)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(decision)


if __name__=='__main__':
    main()
