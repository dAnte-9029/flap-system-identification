"""Prefix replay and independent event-weighted reductions for E20."""
import json
import pickle
from collections import defaultdict
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
import e20_events as ev
from e20_events import OUT,LOCAL,DAYS,Z,H,P

errors = defaultdict(float)


def read(name):
    return pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')


def check(name,a,b):
    np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9,equal_nan=False)
    errors[name] = max(errors[name],float(np.max(abs(np.asarray(a)-np.asarray(b)))))


def normalize(x,params):
    means = params[['center3','center15']].to_numpy().T
    values = x[params.index].to_numpy()-means[(x['mode']==15).astype(int)]
    return values/params.scale.replace(0,np.inf).to_numpy()


def phase(x,params):
    data = params.loc[H+P]
    norm = normalize(x,data)
    B = np.column_stack([x['mode']==3,x['mode']==15,norm[:,:-2]])
    res = norm[:,-2:]-B@params.loc[['mode3','mode15']+H,['a','b']].to_numpy()
    return B,res,res*params.loc[P,'scale'].to_numpy()


def replay(data,pred):
    folds,slopes = read('folds'),read('slopes')
    ridge,params = read('ridge'),read('projection_params')
    assert len(folds)==168 and len(slopes)==21 and slopes.estimable.all() and (slopes['rank']==3).all()
    assert len(data)==436 and len(pred)==396 and 26 not in data.fid.values
    assert data.index[data.day!=14].equals(pred.index) and pred.index.is_unique
    pd.testing.assert_frame_equal(pred[['day','fid','us','Y']],data.loc[pred.index,['day','fid','us','Y']])
    for day in DAYS:
        ix = data.index[data.day==day].min()
        row = data.loc[ix]
        with (LOCAL/f'{day}.pkl').open('rb') as file:
            top,start,x,ts,ids = pickle.load(file)
        assert len(ts)==row.k+1 and ts[-1]==row.us and np.all(np.diff(ts)==200000)
        assert int(np.sign(x[-1,ev.study.BANK]))==row.sign
        z,u = ev.k.k_inputs(x[-6:][None,:,:])
        check('Z_prefix',z.iloc[0].to_numpy(),row[Z].to_numpy(float))
        check('U_prefix',u[0],row.U)
        native = {key:{k:v[d['timestamp']<row.us] for k,v in d.items()} for key,d in top.items()}
        status,_,extra,pair = ev.history(native,row.us,start,row.sign)
        assert status=='kept' and np.array_equal(pair,ids)
        gyro = native[ev.r.RATE]
        t = gyro['timestamp'].astype('i8')
        np.testing.assert_array_equal(ids,np.flatnonzero((t>=row.us-1200000)&(t<row.us-200000)&
            (gyro['timestamp_sample']>0)&(gyro['timestamp_sample']<=t)&np.isfinite(gyro['xyz[0]'])))
        one = z.assign(**extra,mode=row['mode'])
        check('native_prefix',one[H+P].to_numpy()[0],row[H+P].to_numpy(float))
        for held in sorted(data.day.unique()):
            part = folds[(folds.outer==day)&(folds.held==held)]
            assert sorted(part.model)==['D','H','HP']
            train = data[~data.day.isin([day,held])]
            test = data[data.day==held]
            for field in ['fid','event','date']:
                assert not set(train[field])&set(test[field])
            for fold in part.itertuples():
                assert set(map(int,fold.train_days.split(',')))==set(train.day)
                assert fold.train==len(train) and fold.test==len(test)
                assert fold.train3==sum(train['mode']==3) and fold.train15==sum(train['mode']==15)
            tab = params[(params.outer==day)&(params.held==held)].set_index('term')
            B,res,_ = phase(train,tab)
            wt = 1/(train.day.map(train.day.value_counts()).to_numpy()*train.day.nunique())
            check('orthogonality',B.T@(wt[:,None]*res),0.)
            assert np.linalg.matrix_rank(np.c_[B,res]*np.sqrt(wt[:,None]))-np.linalg.matrix_rank(B*np.sqrt(wt[:,None]))==2
            if held!=day:
                continue
            one[['perp_a','perp_b']] = phase(one,tab)[2]
            for fold in part.itertuples():
                coef = ridge[(ridge.outer==day)&(ridge.held==day)&(ridge.model==fold.model)].set_index('feature')
                m,q = (normalize(one,coef)@coef[['beta_Y','beta_U']].to_numpy())[0]
                m += getattr(fold,'Y'+str(row['mode']))
                q += getattr(fold,'U'+str(row['mode']))
                beta = slopes[(slopes.outer==day)&(slopes.model==fold.model)].iloc[0]
                est = m+(u[0]-q)*(beta.intercept+beta.mode15*(row['mode']==15)+beta.sign*row.sign)
                check('prediction',est,pred.loc[ix,fold.model])


def reduce_sse(pred):
    tab = read('flight')
    ok = read('coverage').set_index('day').loc[list(DAYS)]
    assert tab.n.sum()==len(pred) and tab.fid.is_unique
    actual = pred.groupby(['day','fid'])
    assert actual.size().equals(tab.set_index(['day','fid']).n)
    for model in ['D','H','HP']:
        check('flight_sse',((pred[model]-pred.Y)**2).groupby(pred.fid).sum(),tab.set_index('fid')[model].sort_index())
    def losses(frame):
        grouped = frame.groupby('day').sum(numeric_only=True)
        return grouped[['D','H','HP']].div(grouped.n,axis=0)
    loss = losses(tab)
    assert list(loss.index)==list(DAYS)
    daily = read('daily')
    rms = loss.mean().pow(.5)
    check('mse',loss,daily[['mse_D','mse_H','mse_HP']])
    check('daily_rmse',loss.pow(.5),daily[['rmse_D','rmse_H','rmse_HP']])
    summary = read('summary')
    for s in summary.itertuples():
        g = loss[s.base]-loss[s.model]
        check('daily_gain',g,daily[s.base+'_minus_'+s.model])
        check('summary',[g.mean(),rms[s.base],rms[s.model],1-rms[s.model]/rms[s.base]],
              [s.G,s.before,s.after,s.relative])
        for sign in [1,-1]:
            v = sign*g
            trim = (v.sum()-v.max())/6
            check('trim',trim,s.without_max if sign==1 else -s.without_min)
            assert ((v>1e-9).sum()>=6 and v.mean()>1e-9 and trim>1e-9)==(s.direction==sign)
    deletion = read('deletion').set_index('fid')
    removed = {}
    for fid in tab.fid:
        tmp = losses(tab[tab.fid!=fid])
        assert len(tmp)==7
        removed[fid] = (tmp.H-tmp.HP).mean()
        check('deletion',removed[fid],deletion.loc[fid,'G'])
    choice = json.loads((OUT/'config.json').read_text())['decision']
    worst = min(removed,key=removed.get)
    assert choice['flight']==worst and choice['day']==deletion.loc[worst,'day']
    R = 1-rms.HP/min(rms.H,rms.D)
    g = loss.H-loss.HP
    check('decision',[R,removed[worst],g.loc[12]/7],[choice['R'],choice['min_deleted'],choice['contribution12']])
    assert ok.kept.equals(tab.groupby('day').n.sum()) and ok.kept_flights.equals(tab.groupby('day').size())
    eligible = sum((ok.kept>=10)&(ok.kept_flights>=2))>=6 and (read('projection').gain==2).all()
    stable = sum(g>1e-9)>=6 and g.mean()>1e-9 and g.drop(g.idxmax()).mean()>1e-9
    route = 1 if not eligible else 4 if not stable else 2 if R>=.02 and min(removed.values())>1e-9 else 3
    assert choice['route']==route and choice['eligible']==eligible


def plot():
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig = Figure(figsize=(12,4.9))
    fig.subplots_adjust(left=.08,right=.98,bottom=.15,top=.83,wspace=.24)
    a,b = fig.subplots(1,2)
    x = np.arange(7)
    gain = read('daily').H_minus_HP
    cov = read('coverage').set_index('day').loc[list(DAYS)]
    bars = a.bar(x,gain,width=.64,color=np.where(gain>0,'#12776f','#b95232'))
    a.axhline(0,lw=1,color='#182e45')
    a.axhline(gain.mean(),ls='--',color='#182e45',lw=1)
    a.bar_label(bars,fmt='%+.2f',padding=3)
    a.set_ylim(-2.1,1.65)
    a.set_ylabel('H 减 HP 的 MSE 差（度²）',fontproperties=font)
    b.bar(x,cov.candidate,width=.65,color='#d5e0eb',label='候选')
    b.bar(x,cov.kept,width=.65,color='#254967',label='保留')
    for i,(n,m) in enumerate(zip(cov.kept,cov.candidate)):
        b.text(i,m+3,f'{n}/{m}',ha='center',fontsize=9)
    b.set_ylim(0,122)
    b.set_ylabel('事件数',fontproperties=font)
    b.legend(prop=font,frameon=False,loc='upper right')
    for ax,title in [(a,'A   相位增量在七天中有三天为正'),(b,'B   七日保留 396 / 449 个原始事件')]:
        ax.set_title(title,loc='left',pad=14,fontproperties=font,fontsize=14)
        ax.set_xticks(x,DAYS)
        ax.set_xlabel('9 月留出日',fontproperties=font)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2)
        ax.spines[:].set_visible(False)
    fig.savefig(OUT/'heading.png',dpi=155)


if __name__=='__main__':
    data = pd.read_parquet(LOCAL/'events.parquet')
    pred = pd.read_parquet(LOCAL/'predictions.parquet')
    replay(data,pred)
    reduce_sse(pred)
    plot()
    result = dict(prefix_days=DAYS,keys_exact=True,paired_indices_exact=True,splits_checked=56,
                  decision_match=True,atol=1e-9,rtol=1e-9,max_abs=errors)
    print(result)
    (OUT/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
