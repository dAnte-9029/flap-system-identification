"""E16: nested date-held-out evaluation of a single past response interaction."""
import argparse
import json
import subprocess
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

from e16_records import DAYS, K, OUT, QUERY, Z, extract

WINDOWS = {"N":(1400000,400000), "O":(3400000,2400000)}
B = [f"{v}_{h}" for h in WINDOWS for v in ("mv","mw","sdv","sdw")]
G = ["G_N","G_O"]
W = ["mode3","mode15"]+Z+B+G
MODS = K+B+G
TERMS = {"M0":[], "M1":["v","v:mode15"]}
TERMS["M2"] = TERMS["M1"]+["v:"+s for s in K]
TERMS["M3"] = TERMS["M2"]+["v:"+s for s in B]
TERMS["N"] = TERMS["M3"]+["v:G_N"]
TERMS["O"] = TERMS["M3"]+["v:G_O"]
PAIRS = [("M3","N"),("M0","M1"),("M1","M2"),("M2","M3"),("M3","O"),("O","N"),("M3","mix")]
TRIGGERS = PAIRS[:3]
TOL = 1e-12


def equal_weight(df):
    # Dates equally, flights within date equally, rows within flight equally.
    by_day = df.groupby("day").flight.transform("nunique")
    within = df.groupby(["day","flight"]).row.transform("size")
    wt = 1./(df.day.nunique()*by_day*within).to_numpy(float)
    np.testing.assert_allclose(wt.sum(),1.,atol=1e-12,rtol=0)
    return wt


def modes(df):
    return np.column_stack([df["mode"]==i for i in (3,15)]).astype(float)


def first(train, targets, tables):
    w = equal_weight(train)
    X, y, I = train[Z].to_numpy(float),train[targets].to_numpy(float),modes(train)
    mass = I.T@w
    assert (mass>0).all()
    center = ((I.T*w)@X)/mass[:,None]
    means = ((I.T*w)@y)/mass[:,None]
    dx = X-I@center
    scale = np.sqrt(w@(dx**2))
    const = np.array([all(np.ptp(X[I[:,j]>0,i])==0 for j in range(2)) for i in range(len(Z))])
    scale[const] = 1.
    A = dx/scale
    A[:,const] = 0.
    beta = np.linalg.solve((A.T*w)@A+.01*np.eye(len(Z)), (A.T*w)@(y-I@means))
    raw = beta/scale[:,None]
    intercept = means-center@raw
    dates = ",".join(map(str, sorted(train.day.unique())))
    for i, name in enumerate(Z):
        tables["ridge"].append(dict(train=dates,target_set="+".join(targets),term=name,mean3=center[0,i],
                                    mean15=center[1,i],sd=scale[i],constant=const[i],
                                    **{t:raw[i,k] for k,t in enumerate(targets)}))
    for i,name in enumerate(W[:2]):
        tables["ridge"].append(dict(train=dates,target_set="+".join(targets),term=name,
                                    **{t:intercept[i,k] for k,t in enumerate(targets)}))
    return np.vstack([intercept,raw])


def crossfit(df, outer, targets, cache, tables):
    # Cache exact training sets only. No outer row enters any inner transformation.
    fold = np.empty((len(df),len(targets)))
    for held in DAYS:
        train = tuple(d for d in DAYS if d not in (held,outer))
        assert held not in train and outer not in train and len(train)==(7 if held==outer else 6)
        key = (train,tuple(Z),tuple(targets))
        if key not in cache:
            cache[key] = first(df[df.day.isin(train)],targets,tables)
        rows = df.day==held
        test = df.loc[rows]
        fold[rows] = np.column_stack((modes(test), test[Z].to_numpy(float)))@cache[key]
        tables["folds"].append(dict(outer=outer,held=held,training_days=",".join(map(str,train)),
                                    targets="+".join(targets),train_rows=df.day.isin(train).sum(),
                                    predict_rows=rows.sum(),test=outer==held))
    return fold


def membership(df):
    # Positions reference the eligible, time-sorted grid, including rows without long history.
    out = df[["row"]].copy()
    for h,(left,right) in WINDOWS.items():
        bounds = np.zeros((len(df),2),dtype=np.int64)
        for _,block in df.groupby(["flight","block","sub","mode"],sort=False):
            t = block.t.to_numpy()
            ids = block.row.to_numpy()
            assert np.all(np.diff(ids)==1) and np.all(np.diff(t)>=120000)
            bounds[ids] = np.column_stack((t.searchsorted(t-left),t.searchsorted(t-right)))+ids[0]
        lo,hi = bounds.T
        out["lo_"+h],out["hi_"+h] = lo,hi
        out["n_"+h] = hi-lo
        out["valid_"+h] = (df.t-left>=df["sub"]) & (hi-lo>=5)
        use = out["valid_"+h].to_numpy()
        assert np.all(hi[use]<=df.row.to_numpy()[use])
        assert np.all(df.post.to_numpy()[hi[use]-1] < df.earliest_pub.to_numpy()[use])
    out["common"] = out.valid_N & out.valid_O
    return out


def history(v,w,links):
    # Each column gathers an already-completed lag only. No full-flight statistic.
    data = {}
    for h in WINDOWS:
        n = links["n_"+h].to_numpy()
        offsets = np.arange(n.max())[None,:]
        keep = offsets<n[:,None]
        ix = links["lo_"+h].to_numpy()[:,None]+np.minimum(offsets,n[:,None]-1)
        assert (ix < links.row.to_numpy()[:,None]).all()
        V,Y = v[ix],w[ix]
        def mean(a):
            return (a*keep).sum(axis=1)/n
        mv, mw = mean(V),mean(Y)
        vc,yc = V-mv[:,None], Y-mw[:,None]
        energy = mean(vc**2)
        for name, val in zip(("mv","mw","sdv","sdw","energy","G"),
                             (mv,mw,np.sqrt(energy),np.sqrt(mean(yc**2)),energy,mean(vc*yc)/(energy+.01**2))):
            data[f"{name}_{h}"] = val
    return pd.DataFrame(data,index=links.index)


def center_scale(df, columns, weights):
    values = df[columns].to_numpy(float)
    center = weights@values
    scale = np.sqrt(weights@((values-center)**2))
    constant = np.ptp(values,axis=0)==0
    center[constant] = values[0,constant]
    scale[constant] = 1.
    return center,scale


def design(df,center,scale):
    v = df.v.to_numpy(float)
    interaction = (df[MODS].to_numpy(float)-center)/scale
    add = np.column_stack([modes(df),df[Z+B+G].to_numpy(float)])
    slope = np.column_stack([np.ones(len(df)),df["mode"]==15,interaction])
    cols = W+["v","v:mode15"]+["v:"+m for m in MODS]
    assert len(cols)==len(set(cols))
    return pd.DataFrame(np.column_stack((add,v[:,None]*slope)),columns=cols,index=df.index),slope


def independent_energy(A,k):
    # Projection onto the previous model's weighted column space.
    if k==0:
        return np.nan
    base,new = A[:,:-k], A[:,-k:]
    residual = new-base@np.linalg.lstsq(base,new,rcond=None)[0]
    return np.sum(residual**2)/np.sum(new**2)


def second(train,test,outer,models,kind,tables):
    wt = equal_weight(train)
    center,scale = center_scale(train,MODS,wt)
    X,_ = design(train,center,scale)
    T,slopes = design(test,center,scale)
    Y = train.w.to_numpy(float)
    pred = test[["row","day","flight","mode","fw","t","Y","v","w","mY","qU"]].copy()
    ranks = {}
    parents = dict(M0=None,M1="M0",M2="M1",M3="M2",N="M3",O="M3")
    for name in TERMS:
        if name not in models:
            continue
        cols = W+TERMS[name]
        A = X[cols].to_numpy()
        rms = np.sqrt(wt@(A**2))
        rms[rms==0] = 1.
        weighted = (np.sqrt(wt)[:,None]*A)/rms
        beta,_,rank,svals = np.linalg.lstsq(weighted,np.sqrt(wt)*Y,rcond=None)
        coef = beta/rms
        parent = parents[name]
        if parent:
            prefix = len(W)+len(TERMS[parent])
            k = len(cols)-prefix
            old_rank = ranks.get(parent)
            if old_rank is None:
                old_rank = np.linalg.matrix_rank(weighted[:,:prefix])
        else:
            old_rank,k = rank,0
        ranks[name] = rank
        tables["rank"].append(dict(day=outer,kind=kind,model=name,rows=len(train),columns=len(cols),
                                   rank=rank,added=k,gain=rank-old_rank,identified=rank-old_rank==k,
                                   residual_fraction=independent_energy(weighted,k),
                                   min_singular=svals[-1],max_singular=svals[0]))
        raw = coef.copy()
        for i,col in enumerate(cols):
            mod = col[2:] if col.startswith("v:") else ""
            j = MODS.index(mod) if mod in MODS else None
            if j is not None:
                raw[i] /= scale[j]
                raw[len(W)] -= raw[i]*center[j]
        for i,col in enumerate(cols):
            mod = col[2:] if col.startswith("v:") else ""
            j = MODS.index(mod) if mod in MODS else None
            tables["coefficients"].append(dict(day=outer,kind=kind,model=name,term=col,rms=rms[i],
                                               mod_center=center[j] if j is not None else 0.,
                                               mod_sd=scale[j] if j is not None else 1.,
                                               scaled=beta[i],raw=raw[i]))
        zero = test.mY.to_numpy()+T[W].to_numpy()@coef[:len(W)]
        order = [T.columns.get_loc(c)-len(W) for c in TERMS[name]]
        slope = slopes[:,order]@coef[len(W):]
        pred[name] = zero+slope*test.v.to_numpy()
        np.testing.assert_allclose(pred[name],test.mY.to_numpy()+T[cols].to_numpy()@coef,rtol=0,atol=1e-9)
        pred["slope_"+name] = slope
        if name in ("M3","N"):
            pred["zero_"+name] = zero
    if {"N","M3"}.issubset(models):
        pred["mix"] = pred.zero_M3+pred.N-pred.zero_N
    return pred


def support(train,test,outer,tables):
    wt = equal_weight(train)
    center,scale = center_scale(train,QUERY,wt)
    threshold = train.G_N.median()
    for j,col in enumerate(QUERY):
        tables["neighbor_scale"].append(dict(day=outer,term=col,center=center[j],sd=scale[j],median_G=threshold))
    counts = np.zeros((len(test),5),dtype=int)
    nearest = np.full(len(test),np.nan)
    for mode in (3,15):
        pool = train.loc[train["mode"]==mode].sort_values(["flight","t"])
        ids = np.flatnonzero(test["mode"].to_numpy()==mode)
        X = (pool[QUERY].to_numpy(float)-center)/scale
        actions = pool.U.to_numpy()
        flights = pool.flight.to_numpy()
        assert len(pool)>=50 and not set(flights)&set(test.flight)
        for i in range(0,len(ids),128):
            rows = ids[i:i+128]
            query = test.iloc[rows]
            x = (query[QUERY].to_numpy(float)-center)/scale
            distances = cdist(x,X,"sqeuclidean")/len(QUERY)
            top = np.argpartition(distances,50,axis=1)[:,:51]
            for n,row in enumerate(top):
                row.sort()
                row[:] = row[np.argsort(distances[n,row],kind="stable")]
                if distances[n,row[49]]==distances[n,row[50]]:
                    row[:] = np.argsort(distances[n],kind="stable")[:51]
            ix = top[:,:50]
            d = np.sqrt(np.take_along_axis(distances,ix,axis=1))
            nearest[rows] = d[:,0]
            close = (d<=.75)
            good = close & (abs(X[ix]-x[:,None,:]).max(axis=2)<=2.)
            q = query.qU.to_numpy()[:,None]
            counts[rows,0] = close.sum(axis=1)
            counts[rows,1] = good.sum(axis=1)
            for j,mask in enumerate((actions[ix]<=q-.01,actions[ix]>=q+.01)):
                members = np.sort(np.where(good & mask,flights[ix],-1),axis=1)
                counts[rows,j+2] = (np.diff(members,axis=1)>0).sum(axis=1)+(members[:,0]>=0)
            # |C+D|,|C-D| <= 1 at both endpoints; D = D_old+qU +/- .01.
            counts[rows,4] = (abs(query.C_now)+abs(query.D+query.qU)+.01<=1.)
    result = pd.DataFrame(counts,columns=["rms_n","near","low_flights","high_flights","feasible"],index=test.index)
    result["nearest"] = nearest
    result["high_G"] = test.G_N>=threshold
    result["S"] = (result.low_flights>=2)&(result.high_flights>=2)&(result.feasible==1)
    return result


def scores(pred,kind,pairs,tables):
    for day,sub in pred.groupby("day"):
        wt = equal_weight(sub)
        for name in sorted({n for p in pairs for n in p}):
            tables["loss"].append(dict(kind=kind,day=day,model=name,n=len(sub),flights=sub.flight.nunique(),
                                       mse=wt@((sub.Y-sub[name]).to_numpy()**2)))


def decision(values,days):
    largest = np.flatnonzero(values>=values.max()-TOL)[0]
    trim = np.delete(values,largest).mean() if len(values)>1 else np.nan
    positive = int((values>TOL).sum())
    return dict(mean=values.mean(),positive=positive,tied=int((abs(values)<=TOL).sum()),
                negative=int((values < -TOL).sum()),removed=days[largest],without_max=trim,
                stable=bool(len(days)==8 and positive>=6 and values.mean()>TOL and trim>TOL))


def compare(tables,kind,pairs):
    loss = pd.DataFrame(tables["loss"])
    loss = loss[loss.kind==kind].pivot(index="day",columns="model",values="mse").sort_index()
    results = []
    for first_name,second_name in pairs:
        delta = loss[first_name]-loss[second_name]
        plus = decision(delta.to_numpy(),delta.index)
        minus = decision(-delta.to_numpy(),delta.index)
        check_models = (first_name,second_name) if second_name!="mix" else ("M3","N")
        identifiable = all(r["identified"] for r in tables["rank"] if r["kind"]==
                           ("reverse" if kind=="reverse" else "forward") and r["model"] in check_models)
        if not identifiable:
            plus["stable"] = minus["stable"] = False
        for day,v in delta.items():
            tables["daily"].append(dict(kind=kind,day=day,base=first_name,model=second_name,delta=v))
        tables["summary"].append(dict(kind=kind,base=first_name,model=second_name,days=len(delta),
                                      rmse_base=np.sqrt(loss[first_name].mean()),
                                      rmse_model=np.sqrt(loss[second_name].mean()), **plus,
                                      reverse_removed=minus["removed"],negative_trim=minus["without_max"],
                                      stable_worse=minus["stable"],identified=identifiable))
        if plus["stable"]:
            results.append((first_name,second_name))
    return results


def describe(g,links,pred,tables):
    joined = pred.join(g[["start","block","V","chi","U"]])
    joined["speed_band"] = pd.cut(joined.V,[-np.inf,5,7,9,11,np.inf],right=False).astype(str)
    joined["phase_sector"] = np.floor(joined.chi*4/np.pi).astype(int)
    joined["bin"] = (joined.t-joined.start)//1000000
    for field in ["day","mode","fw","speed_band","phase_sector"]:
        for val,sub in joined.groupby(field):
            both = (sub.low_flights>=2)&(sub.high_flights>=2)
            side = (sub.low_flights>=2)|(sub.high_flights>=2)
            valid = sub[sub.S]
            tables["coverage"].append(dict(group=field,value=val,common=len(sub),rms=(sub.rms_n>0).sum(),
                                           neighbors=(sub.near>0).sum(),no_neighbor=(sub.near==0).sum(),
                                           neither=((sub.near>0)&~side).sum(),one_side=(side&~both).sum(),
                                           both=both.sum(),S=len(valid),flights=valid.flight.nunique(),
                                           bins=len(valid.drop_duplicates(["flight","block","bin"]))))
    for (mode,high),sub in joined[joined.S].groupby(["mode","high_G"]):
        p25,med,p75 = np.quantile(.02*sub.slope_N,[.25,.5,.75])
        tables["contrast"].append(dict(mode=mode,high_G=high,n=len(sub),p25=p25,median=med,p75=p75))
    for day,sub in g.groupby("day"):
        d = dict(day=day,eligible=len(sub),flights=sub.flight.nunique(),
                 recent=links.loc[sub.index,"valid_N"].sum(),older=links.loc[sub.index,"valid_O"].sum(),
                 common=links.loc[sub.index,"common"].sum())
        for name in ("U","v"):
            arr = sub[name].to_numpy()
            d.update({name+"_rms":np.sqrt(equal_weight(sub)@(arr**2)),name+"_negative":(arr<0).sum(),
                      name+"_positive":(arr>0).sum(),name+"_zero":(arr==0).sum()})
            for quant in (5,25,50,75,95):
                d[name+f"_p{quant}"] = np.percentile(arr,quant)
        tables["excitation"].append(d)
    for field in ["day","mode","fw"]:
        for val,sub in g.groupby(field):
            d = dict(group=field,value=val,rows=len(sub),zero=(sub.U==0).sum(),
                     same_mean=(sub.U*sub.D_mean_change>0).mean(),opposite_mean=(sub.U*sub.D_mean_change<0).mean(),
                     any_reverse=(sub.opposite_time>0).mean(),mean_change=sub.D_mean_change.mean(),
                     rms_change=np.sqrt(np.mean(sub.D_mean_change**2)),updates=sub.updates.mean(),
                     same_time=sub.same_time.mean(),opposite_time=sub.opposite_time.mean())
            for name,arr in (("span",sub.post-sub.pre),("sample_span",sub.post_sample-sub.pre_sample),
                             ("phase_age",sub.t-sub.phase_t),("pre_lag",sub.pre-sub.pre_sample),
                             ("post_lag",sub.post-sub.post_sample),("interval",sub.t-sub.D_prev_t),
                             ("end_age",sub.t+100000-sub.post),("servo_lag",sub.t-sub.servo_sample)):
                for q in (0,5,50,95,100):
                    d[f"{name}_us_p{q}"] = np.percentile(arr,q)
            tables["timing"].append(d)


def regression(g):
    tables = defaultdict(list)
    cache = {}
    links = membership(g)
    eligible = links[links.common]
    tests, all_first = [],[]
    outer_oof = {}
    assert set(g.loc[eligible.index,"day"])==set(DAYS)
    for outer in DAYS:
        first_pred = crossfit(g,outer,["U","Y"],cache,tables)
        first_rows = pd.DataFrame(dict(outer=outer,row=g.row,qU=first_pred[:,0],mY=first_pred[:,1]))
        first_rows["v"] = g.U-first_rows.qU
        first_rows["w"] = g.Y-first_rows.mY
        all_first.append(first_rows)
        past = history(first_rows.v.to_numpy(),first_rows.w.to_numpy(),eligible)
        common = g.loc[eligible.index].join(first_rows.drop(columns=["row","outer"])).join(past)
        tr,te = common[common.day!=outer],common[common.day==outer]
        assert set(tr.day)==set(DAYS)-{outer} and not set(tr.flight)&set(te.flight)
        pred = second(tr,te,outer,list(TERMS),"forward",tables)
        pred = pred.join(support(tr,te,outer,tables)).join(past.loc[te.index])
        pred["weight"] = equal_weight(te)
        pred["S_weight"] = 0.
        if pred.S.any():
            pred.loc[pred.S,"S_weight"] = equal_weight(pred[pred.S])
        pred["supported_change"] = (.02*pred.slope_N).where(pred.S)
        tests.append(pred)
        outer_oof[outer] = common
        print("forward",outer,len(te),"supported",pred.S.sum(),flush=True)
    test = pd.concat(tests).sort_index()
    assert test.index.equals(eligible.index)
    scores(test,"forward",PAIRS,tables)
    forward = compare(tables,"forward",PAIRS)
    if test.S.any():
        scores(test[test.S],"support",PAIRS[:1],tables)
        compare(tables,"support",PAIRS[:1])
    first_long = pd.concat(all_first,ignore_index=True)
    own = first_long.loc[first_long.outer.to_numpy()==np.tile(g.day,len(DAYS))].set_index("row").sort_index()
    describe(g.join(own[["v"]]),links,test,tables)
    triggered = [p for p in TRIGGERS if p in forward]
    if triggered:
        # All reverse endpoints must have coverage; missing endpoints require matched rescoring.
        if not np.isfinite(g.Yrev).all():
            raise ValueError("Missing reverse endpoints: restrict both directions to matched coverage")
        reverse = []
        for outer in DAYS:
            m = crossfit(g,outer,["Yrev"],cache,tables)[:,0]
            frozen = outer_oof[outer].copy()
            frozen["mY"] = m[frozen.index]
            frozen["Y"] = frozen.Yrev
            frozen["w"] = frozen.Y-frozen.mY
            models = {name for pair in triggered for name in pair}
            pred = second(frozen[frozen.day!=outer],frozen[frozen.day==outer],outer,models,"reverse",tables)
            reverse.append(pred)
        back = pd.concat(reverse).sort_index()
        assert back.index.equals(test.index)
        scores(back,"reverse",triggered,tables)
        compare(tables,"reverse",triggered)
        parquet(back,"reverse")
    for name,df in [("members",links),("first",first_long),("oof",test)]:
        parquet(df,name)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    print(pd.DataFrame(tables["summary"]).to_string(index=False))


def parquet(df,name):
    df.to_parquet(OUT/(name+".parquet"),compression="zstd",index=False)


def config():
    rev = subprocess.check_output(["git","log","-1","--format=%H","--","e16_*.py"],
                                  cwd=OUT.parent,text=True).strip()
    data = dict(baseline="b67069f",plan="a14240e",code=rev,
                command="OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/fwav00-mpl "
                        "/home/zn/anaconda3/envs/flap-train-gpu/bin/python fwav00/e16_effectiveness.py",
                source="trajectory_v3_september_expanded train",days=DAYS,modes=[3,15],grid_us=120000,
                window_us=WINDOWS,limits_us=dict(gyro=20000,attitude=50000,servo=50000,reference=60000,
                                                airspeed=125000,phase=30000,frequency=100000),
                min_count=5,readout_us=100000,history_lags_us=[0,100000,200000],g_shrink=.01,
                ridge=.01,Z=Z,W=W,interactions=TERMS,query=QUERY,neighbors=50,rms=.75,max_z=2.,
                dose=.01,min_flights_each_side=2,zero=TOL,positive_days=6,numpy=np.__version__,
                samples="pre-publication strict for predictors, inclusive for forward outcome",
                scaling="mode centered pooled SD in stage one; pooled weighted SD for modifiers and support",
                weights="equal day, flight within day, row within flight. Daily losses conditional on day.")
    (OUT/"config.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",action="store_true",help="Use this run's verified origins")
    args = parser.parse_args()
    if not args.prepared:
        extract()
    config()
    regression(pd.read_parquet(OUT/"origins.parquet"))
