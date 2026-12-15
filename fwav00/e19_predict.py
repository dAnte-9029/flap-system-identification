"""Fixed nested linear predictors at the E19 detected phase boundaries."""
import json
import platform
from collections import defaultdict
import numpy as np
import pandas as pd
import e19_cycles as c
from e17_influence import direction,git

MODELS = dict(S=c.S,H=c.H,HP=c.HP)
PAIRS = [('H','HP'),('S','H'),('S','HP'),('zero','HP')]


def weights(df):
    return 1/(df.day.nunique()*df.groupby('day').flight.transform('nunique')*
              df.groupby('flight').day.transform('size')).to_numpy(float)


def independent(A):
    if np.linalg.matrix_rank(A)==A.shape[1]:
        return list(range(A.shape[1]))
    keep = []
    for i in range(A.shape[1]):
        if np.linalg.matrix_rank(A[:,keep+[i]])>len(keep):
            keep.append(i)
    return keep


def fit(train,test,day,tables):
    w = weights(train)
    X = train[c.HP].to_numpy(float)
    mu = w@X
    sd = np.sqrt(w@((X-mu)**2))
    const = np.ptp(X,axis=0)==0
    sd[const] = 1
    mu[const] = X[0,const]
    A = np.sqrt(w[:,None])*np.column_stack([np.ones(len(X)),(X-mu)/sd])
    T = np.column_stack([np.ones(len(test)),(test[c.HP].to_numpy()-mu)/sd])
    labels = np.sqrt(w[:,None])*train[['Y','Z']].to_numpy()
    keep = independent(A)
    names = np.array(['intercept']+c.HP)
    info = dict(day=day,train=len(train),test=len(test),train_days=','.join(map(str,sorted(train.day.unique()))),
                train_flights=','.join(map(str,sorted(train.flight.unique()))),
                held_flights=','.join(map(str,sorted(test.flight.unique()))),
                constant=','.join(names[1:][const]),dropped=','.join(names[np.setdiff1d(np.arange(len(names)),keep)]))
    out = test[c.KEY+['day','flight','Y','Z']].copy()
    for model,features in MODELS.items():
        cols = [i for i in keep if i<=len(features)]
        B = A[:,cols]
        beta,_,rank,s = np.linalg.lstsq(B,labels,rcond=None)
        assert rank==len(cols)==sum(s>max(B.shape)*np.finfo(float).eps*s[0])
        info[model] = rank
        if model=='H':
            P = A[:,-2:]
            resid = P-B@np.linalg.lstsq(B,P,rcond=None)[0]
            info['energy'] = np.sum(resid**2)/np.sum(P**2)
        out[[model+'_Y',model+'_Z']] = T[:,cols]@beta
        for i,k in enumerate(cols):
            tables['coefficients'].append(dict(day=day,model=model,term=names[k],mean=mu[k-1] if k else 0.,
                scale=sd[k-1] if k else 1.,Y=beta[i,0],Z=beta[i,1]))
    info.update(gain_H=info['H']-info['S'],gain_P=info['HP']-info['H'])
    tables['folds'].append(info)
    out['zero_Y'] = 0.
    return out


def coverage(df,tables):
    clock = pd.read_csv(c.OUT/'clock.csv')
    df['bin'] = (df.t_us-df.block_start)//1000000
    for (day,fw,mode),s in df.groupby(['day','fw','mode']):
        tables['strata'].append(dict(day=day,fw=fw,mode=mode,n=len(s),flights=s.flight.nunique()))
    for day,s in df.groupby('day'):
        a = clock[clock.day==day].sum(numeric_only=True)
        assert a.final==len(s)
        row = dict(day=day,flights=s.flight.nunique(),boxes=s.groupby(['flight','block','bin']).ngroups,
                   candidates=a.candidate,history=a.history,future_loss=a.history-len(s),n=len(s),
                   empty_bin=a.get('empty_bin',0),mode3=sum(s['mode']==3),mode15=sum(s['mode']==15))
        tables['coverage'].append(row)
        timing = dict(day=day,frequency_median=s.f.median(),median_ratio=(s.f*s.past_s).median(),
                      fallback=s.fallback.sum())
        for key in ['past_s','future_s','nminus','nplus','left_minus','right_minus','left_plus','right_plus','pairs']:
            for q in (5,50,95):
                timing[key+'_'+str(q)] = np.percentile(s[key],q)
        tables['timing'].append(timing)


def evaluate(pred,tables):
    score = pred.drop(columns=c.KEY).copy()
    for col in score:
        if col.endswith('Y'):
            score[col] = np.rad2deg(score[col])
    for col in score.columns[4:]:
        score[col] = (score[col]-score[col[-1]])**2
    loss = score.drop(columns=['Y','Z'])
    flights = loss.groupby(['day','flight'])
    totals = flights.sum().assign(n=flights.size()).reset_index()
    tables['flight'] = totals
    for day,sub in loss.groupby('day'):
        tables['daily'].append(dict(day=day,**dict(zip(sub.columns[2:],weights(sub)@sub.iloc[:,2:].to_numpy()))))
    daily = pd.DataFrame(tables['daily']).set_index('day')
    folds = pd.DataFrame(tables['folds'])
    cov = pd.DataFrame(tables['coverage']).query('day!=14')
    covered = len(cov)==7 and sum((cov.flights>=2)&(cov.boxes>=20))>=6
    for target in ['Y','Z']:
        for a,b in PAIRS:
            if target=='Z' and a=='zero':
                continue
            before,after = a+'_'+target,b+'_'+target
            gain = daily[before]-daily[after]
            ok = (folds.gain_P==2).all() if b=='HP' else (folds.gain_H>0).all()
            base,model = np.sqrt(daily[[before,after]].mean())
            delta = (totals[before]-totals[after])/totals.n
            tables['summary'].append(dict(target=target,base=a,model=b,rmse_before=base,rmse_after=model,
                drop=base-model,relative=1-model/base if base else np.nan,flights=sum(delta>1e-12),
                **direction(gain,covered and ok)))
            daily[target+'_'+a+'_minus_'+b] = gain
    tables['daily'] = daily.reset_index()


def main():
    df = pd.read_parquet(c.CACHE/'cycles.parquet')
    assert df[c.HP+['Y','Z']].notna().all().all() and not df.duplicated(c.KEY).any()
    assert set(df.day)==set(c.DAYS)|{14} and not set(df.flight)&{4,26}
    tables = defaultdict(list)
    coverage(df,tables)
    allpred = []
    for d in c.DAYS:
        train,test = df[df.day!=d],df[df.day==d]
        assert not set(train.flight)&set(test.flight)
        allpred.append(fit(train,test,d,tables))
    pred = pd.concat(allpred)
    pred.to_parquet(c.CACHE/'predictions.parquet',index=False)
    evaluate(pred,tables)
    for name,tab in tables.items():
        pd.DataFrame(tab).to_csv(c.OUT/(name+'.csv'),index=False)
    cfg = dict(baseline=git('rev-parse','55be50c'),plan=git('rev-parse','9801b77'),days=c.DAYS,excluded=26,
               history_us=[1200000,200000],bins=20,bin_width_us=50000,phase_gap_us=30000,
               readout_us=100000,zero=1e-12,min_positive=6,models=MODELS,python=platform.python_version(),
               numpy=np.__version__,pandas=pd.__version__,local=str(c.CACHE),weights='day/flight/row',
               commands=['e19_cycles.py','e19_predict.py','e19_verify.py'])
    (c.OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')


if __name__=='__main__':
    main()
