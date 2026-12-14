"""Fixed E18 comparisons. Run e18_native.py first."""
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import e16_effectiveness as e
import e17_influence as old
from e18_native import OUT,LOCAL,BASE,frozen

PAIRS = ['0','C','P','CP','rev']
PARTS = ['R','Fp','Fd','I','L','A','rounding','minus_qU']
def weights(df):
    return e.equal_weight(df.assign(row=df.index))

def columns(df):
    x = pd.DataFrame(e.modes(df),columns=e.W[:2],index=df.index).join(df[e.W[2:]])
    x['v'] = df.v
    x['v15'] = x.mode15*df.v
    for k in e.K[:-2]:
        x['v_'+k] = df.v*df[k]
    def expand(names,h):
        z = df[names].copy()
        for name in names:
            for f in ['sin'+h,'cos'+h]:
                z[name+'_'+f] = df[name]*df[f]
        return z
    return x,expand(['Fp','Fd','I'],'2'),expand(['a','b'],'1'),df[['sin2','cos2']].multiply(df.v,axis=0).add_prefix('v_')


def fold(g,l,d,tables):
    days,grid,use = old.select(g,l,d,'D26')
    first,_ = old.nested(grid,days,d,'D26',tables)
    rev = np.full(len(grid),np.nan)
    for held in [d,*days]:
        tr = grid[grid.day.isin(set(days)-{held})]
        te = grid[grid.day==held]
        assert 26 not in set(tr.flight) and not {d,held}&set(tr.day)
        coef = e.first(tr,['Yrev'],defaultdict(list))
        rev[te.index] = (np.column_stack([e.modes(te),te[e.Z]])@coef).ravel()
    grid['qU'],grid['mY'],grid['revY'] = *first.T,rev
    grid['v'],grid['w'] = grid.U-grid.qU,grid.Y-grid.mY
    hist = e.history(grid.v.to_numpy(),grid.w.to_numpy(),use)
    return grid.loc[use.index].join(hist).set_index('row')


def fit(frame,d,tables):
    tr = frame.day!=d
    te = ~tr
    wt = np.sqrt(weights(frame[tr]))
    x,c,p,q = columns(frame)
    pred = frame.loc[te,['day','flight','mode','fw','block','start','t','Y','Yrev','S26','joint']].copy()
    pred['joint'] = pred.joint.astype(bool)
    raw = wt[:,None]*q[tr].to_numpy()
    for pair in PAIRS:
        kind = 'CP' if pair=='rev' else pair
        base = pd.concat([x]+([c] if 'C' in kind else [])+([p] if 'P' in kind else []),axis=1)
        zero = base.columns[(base[tr]==0).all()].tolist()
        base = base.drop(columns=zero)
        design = pd.concat([base,q],axis=1)
        weighted = wt[:,None]*design[tr].to_numpy()
        scale = np.linalg.norm(weighted,axis=0)
        scale[scale==0] = 1
        A = weighted/scale
        B = A[:,:-2]
        res = raw-B@np.linalg.lstsq(B,raw,rcond=None)[0]
        s = np.linalg.svd(res,compute_uv=False)
        offset,y = ('revY','Yrev') if pair=='rev' else ('mY','Y')
        target = wt*(frame[y]-frame[offset])[tr].to_numpy()
        ranks = []
        for i,M in enumerate([B,A]):
            beta,_,rank,sv = np.linalg.lstsq(M,target,rcond=None)
            assert rank==sum(sv>sv[0]*max(M.shape)*np.finfo(float).eps)
            ranks.append(rank)
            coef = beta/scale[:len(beta)]
            pred[pair+str(i)] = frame.loc[te,offset]+design[te].to_numpy()[:,:len(beta)]@coef
            tables['coefficients'].extend(dict(day=d,pair=pair,Q=i,term=name,value=v)
                                          for name,v in zip(design.columns,coef))
        assert ranks[0]==B.shape[1]
        tables['rank'].append(dict(day=d,pair=pair,train=sum(tr),test=sum(te),zero=','.join(zero),
            base=ranks[0],full=ranks[1],gain=ranks[1]-ranks[0],energy=np.sum(res**2)/np.sum(raw**2),
            s1=s[0],s2=s[1]))
    assert np.isfinite(pred.select_dtypes('number')).all().all()
    return pred


def losses(pred,tables):
    sq = pd.DataFrame(index=pred.index)
    for pair in PAIRS:
        for i in '01':
            sq[pair+i] = (pred[pair+i]-pred['Yrev' if pair=='rev' else 'Y'])**2
    for name,sub in [('main',pred),('joint',pred[pred.joint]),('outside',pred[~pred.joint])]:
        wt = weights(sub)
        m = dict(zip(sq.columns,wt@sq.loc[sub.index].to_numpy()))
        gains = {'G'+k:m[k+'0']-m[k+'1'] for k in PAIRS}
        a,b,c,d = [gains['G'+k] for k in PAIRS[:4]]
        tables['daily'].append(dict(sample=name,day=sub.day.iloc[0],n=len(sub),**m,**gains,
            Cfirst=a-b,Clast=c-d,Pfirst=a-c,Plast=b-d,DC=(a-b+c-d)/2,DP=(a-c+b-d)/2,total=a-d))
    return sq


def main():
    g,l,blobs = frozen()
    root = old.OUT
    cfg = json.loads((root/'config.json').read_text())
    assert cfg['days']==list(old.DAYS)
    def read(name):
        tab = pd.read_csv(root/(name+'.csv'),float_precision='round_trip')
        return tab
    slopes = read('slopes').query("kind=='D26' and model=='M2'").pivot(index='day',columns='term',values='raw')
    proj = read('projection').query("group=='D26'").set_index(['day','mode'])
    ref = pd.read_parquet(root/'predictions.parquet').set_index('row')
    native = pd.read_parquet(LOCAL/'native.parquet')
    assert native.index.equals(g.loc[l.common & (g.flight!=26)].index)
    assert len(ref)==33072 and ref.flight.nunique()==36 and ref.S26.sum()==26455 and ref.joint.sum()==17467
    assert (ref.joint==(ref.S26&ref.S_left&ref.S_right)).all()
    tables = defaultdict(list)
    allpred,allsrc,allfrozen = [],[],[]
    for day in old.DAYS:
        frame = fold(g,l,day,tables).join(native.rename(columns={'R':'ref_change'}),validate='1:1')
        test = frame[frame.day==day].copy()
        orig = ref[ref.day==day]
        keys = ['day','flight','mode','t','block','segment','Y']
        pd.testing.assert_frame_equal(test[keys],orig[keys])
        beta = slopes.loc[day]
        c = test['mode'].map(proj.loc[day].c)
        b = beta.v+beta['v:mode15']*(test['mode']==15)+test[e.K].to_numpy()@beta[['v:'+k for k in e.K]]
        err = test.v*(b-c)-(orig.D26_M2-orig.D26_M2fix)
        assert max(abs(err))<1e-9 and max(abs(b-orig.D26_slope_M2))<1e-9 and c.equals(orig.D26_c)
        g2 = beta['v:sin2']*test.sin2+beta['v:cos2']*test.cos2
        delta = test.v*g2
        fac = g2*(2*(test.Y-orig.D26_M2)+delta)
        frozen_rows = orig[['day','flight','joint','S26','Y','D26_M2','D26_M2fix']].copy()
        frozen_rows['H'] = (test.Y-orig.D26_M2fix)**2-(test.Y-orig.D26_M2)**2
        frozen_rows['off'] = orig.D26_M2-delta
        frozen_rows['h2'] = test.v*fac
        allfrozen.append(frozen_rows)
        frame = frame.join(orig[['S26','joint']])
        available = frame.chain & np.isfinite(frame[['a','b','Y','Yrev']]).all(axis=1)
        valid = frame[available & ((frame.day!=day)|frame.index.isin(orig.index[orig.S26]))]
        pred = fit(valid,day,tables)
        ix = pred.index
        for name,mask in [('S26',orig.S26),('joint',orig.joint),('main',orig.index.isin(ix))]:
            sub = frozen_rows[mask]
            tables['frozen'].append(dict(day=day,sample=name,n=len(sub),identity_max=max(abs(err)),
                H=weights(sub)@sub.H,h2=weights(sub)@sub.h2))
        sq = losses(pred,tables)
        allpred.append(pred)
        source = -test.rename(columns={'R':'rudder','ref_change':'R'}).loc[ix,PARTS[:-1]+['reference','FF']]/1.1
        source['A'] = test.loc[ix,'A']
        source['minus_qU'] = -test.loc[ix,'qU']
        assert max(abs(source[PARTS].sum(axis=1)-test.loc[ix,'v']))<1e-9
        contrib = source.mul(fac.loc[ix],axis=0)
        allsrc.append(source.add_prefix('u_').join(contrib.add_prefix('h_')))
        for col in source:
            wt = weights(pred)
            tables['sources'].append(dict(day=day,term=col,rms=np.sqrt(wt@source[col]**2),h2=wt@contrib[col]))
        counts = orig[['day','flight','mode','fw','S26','joint','block','bin']].copy()
        counts['chain'] = counts.S26 & test.chain
        counts['periodic'] = counts.chain & test.a.notna() & test.b.notna()
        counts['final'] = counts.index.isin(ix)
        counts['inside'] = counts.final & counts.joint
        for flight,t in counts.groupby('flight'):
            keep = t[t.final]
            row = dict(day=day,flight=flight,fw=t.fw.iloc[0],common=len(t),
                       bins=keep.groupby(['block','bin']).ngroups,mode3=sum(keep['mode']==3),
                       mode15=sum(keep['mode']==15),**t[['S26','chain','periodic','final','inside']].sum())
            tables['coverage'].append(row)
        sums = sq.add_prefix('sse_').join(source.pow(2).add_prefix('ss_')).join(contrib.add_prefix('h_'))
        sums['n'] = 1
        sums = sums.join(pred[['day','flight','joint']]).groupby(['day','flight','joint']).sum()
        tables['flight'].extend(sums.reset_index().to_dict('records'))
        print(day,len(pred),tables['daily'][-3]['GCP'],flush=True)
    for name,frames in [('pred',allpred),('sources',allsrc),('frozen',allfrozen)]:
        pd.concat(frames).to_parquet(LOCAL/(name+'.parquet'))
    daily = pd.DataFrame(tables['daily'])
    cov = pd.DataFrame(tables['coverage']).groupby('day').agg(flights=('final',lambda x:sum(x>0)),bins=('bins','sum'))
    eligible = ((cov.flights>=2)&(cov.bins>=20)).sum()>=6 and (pd.DataFrame(tables['rank']).gain==2).all()
    for sample,t in daily.groupby('sample'):
        for pair in PAIRS:
            before,after = np.sqrt(t[[pair+'0',pair+'1']].mean())
            tables['rmse'].append(dict(sample=sample,pair=pair,before=before,after=after,
                                       difference=before-after,relative=1-after/before))
        if sample=='main':
            for key in t.columns[t.columns.get_loc('G0'):]:
                tables['summary'].append(dict(metric=key,**old.direction(t.set_index('day')[key],eligible)))
    for name,data in tables.items():
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)
    (OUT/'config.json').write_text(json.dumps(dict(base=BASE,plan=old.git('rev-parse','5682baf'),
        blobs=blobs,days=old.DAYS,excluded=26,local=str(LOCAL),ridge=.01,window_us=[1200000,200000],
        min_pairs=50,phase_age_us=30000,gap_us=50000,pairs=PAIRS,zero=1e-12,numpy=np.__version__,
        pandas=pd.__version__,commands=['e18_native.py','e18_sources.py','e18_verify.py']),indent=2)+'\n')


if __name__=='__main__':
    main()
