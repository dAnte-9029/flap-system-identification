"""Flight-fixed-effect regression from equal-weight flight moments and paired cluster bootstrap."""
from features import OUT, FEATURES, POPS
import numpy as np
import pandas as pd
from scipy.stats import rankdata

MODELS = ["gru", "lstm", "mlp", "transformer", "tcn"]
SEEDS = [17, 29, 43]
PRIMARY = [c for c in FEATURES if c != "within_rms"]
METRICS = ["mse_gap", "relative", "log_ratio"]
SPECS = {
    "primary": PRIMARY,
    "all_nine": FEATURES,
    "swap_amplitude": [c for c in FEATURES if c != "harmonic_rms"],
    "drop_total_rms": [c for c in PRIMARY if c != "motion_rms"],
    "difficulty": PRIMARY + ["difficulty"],
    "winsor": PRIMARY,
    "reference_floor": PRIMARY,
}


def weights(flights):
    codes = pd.factorize(flights)[0]
    return 1/(np.bincount(codes)[codes]*len(np.unique(codes)))


def quantiles(values, w, q):
    idx = np.argsort(values)
    return np.interp(q, (w[idx].cumsum()-.5*w[idx])/w.sum(), values[idx])


def standard(values, w):
    mean = w @ values
    return mean, np.sqrt(w @ ((values-mean)**2))


def weighted_corr(x,w):
    center,scale = standard(x,w)
    z=(x-center)/scale
    return (z*w[:,None]).T@z


def seed_errors(frame, model):
    return frame[[f"{model}_C1_{s}_n100" for s in SEEDS]].to_numpy()


def outcomes(ref, tcn, eps, floor=False):
    denom=np.maximum(ref,eps) if floor else ref
    return np.stack([ref-tcn,(ref-tcn)/denom,np.log((ref+eps)/(tcn+eps))],axis=-1)


def flight_moments(x,y,flights):
    grams=[]; rhs=[]; yy=[]
    for f in np.unique(flights):
        idx=flights==f
        a=x[idx]-x[idx].mean(0)
        b=y[idx]-y[idx].mean(0)
        grams.append(a.T@a/len(a))
        rhs.append(a.T@b/len(a))
        yy.append((b*b).mean(0))
    return tuple(np.stack(v) for v in (grams,rhs,yy))


def fit(grams,rhs,yy):
    inv=np.linalg.inv(grams)
    beta=inv@rhs
    resid=yy-(beta*rhs).sum(-2)
    numerator=beta/np.sqrt(inv.diagonal(axis1=-2,axis2=-1)[..., :,None])
    partial=numerator/np.sqrt(numerator*numerator+np.maximum(resid[...,None,:],0))
    return beta,partial


def bootstrap(grams,rhs,yy):
    n=len(grams)
    counts=np.random.default_rng(17).multinomial(n,np.ones(n)/n,size=2000)/n
    avg=lambda v:(counts@v.reshape(n,-1)).reshape((2000,)+v.shape[1:])
    return fit(avg(grams),avg(rhs),avg(yy))


def analysis():
    datasets={pop:pd.read_parquet(OUT/f"{pop}_windows.parquet") for pop in POPS}
    effects=[]; correlations=[]; condition=[]; scales=[]; by_flight=[]; seed_rows=[]; local=[]
    for axis,dev in datasets["development"].groupby("axis"):
        wd=weights(dev.flight)
        for model in MODELS[:-1]:
            refdev=seed_errors(dev,model)
            # Reference error floor is the flight-weighted lower 1% point of development seed-window MSE.
            eps=quantiles(refdev.ravel(),np.repeat(wd/3,3),.01)
            assert eps>0
            other=[m for m in MODELS if m not in (model,"tcn")]
            def matrices(d):
                x=d[FEATURES].copy()
                remaining=np.mean([seed_errors(d,m) for m in other],axis=0).mean(axis=1)
                x["difficulty"]=np.log(remaining+eps)
                return x,outcomes(seed_errors(d,model),seed_errors(d,"tcn"),eps)
            xd,yd=matrices(dev)
            x0,xs=standard(xd.to_numpy(),wd)
            ym,ys=standard(yd.mean(1),wd)
            xcuts=np.stack([quantiles(v,wd,[.01,.99]) for v in xd.to_numpy().T])
            ycuts=np.stack([quantiles(v,wd,[.01,.99]) for v in yd.mean(1).T])
            for name,m,s,(lo,hi) in zip(xd.columns,x0,xs,xcuts):
                scales.append((axis,model,name,m,s,lo,hi,eps))
            for name,m,s,(lo,hi) in zip(METRICS,ym,ys,ycuts):
                scales.append((axis,model,name,m,s,lo,hi,eps))
            for pop,dataset in datasets.items():
                d=dataset[dataset.axis==axis]
                flights=d.flight.to_numpy()
                w=weights(flights)
                x,seed_y=matrices(d)
                y=seed_y.mean(1)
                for f in np.unique(flights):
                    sel=flights==f
                    for j,seed in enumerate(SEEDS):
                        seed_rows.append((pop,axis,model,f,seed,sel.sum(),*seed_y[sel,j].mean(0)))
                if model==MODELS[0]:
                    for method in ["pearson","spearman"]:
                        raw=x[FEATURES].to_numpy()
                        if method=="spearman":
                            # Weighted mid-distribution ranks assign equal total mass to each flight.
                            ranks=[]
                            for col in raw.T:
                                _,ix=np.unique(col,return_inverse=True)
                                masses=np.bincount(ix,weights=w)
                                ranks.append((masses.cumsum()-.5*masses)[ix])
                            raw=np.array(ranks).T
                        cm=weighted_corr(raw,w)
                        for i,a in enumerate(FEATURES):
                            for j,b in enumerate(FEATURES):
                                correlations.append((pop,axis,method,a,b,cm[i,j]))
                specs=SPECS if axis=="q" and model=="transformer" else {"primary":PRIMARY,"difficulty":SPECS["difficulty"]}
                for spec,names in specs.items():
                    xx=x.to_numpy()
                    yy=y
                    if spec=="winsor":
                        xx=np.clip(xx,xcuts[:,0],xcuts[:,1])
                        yy=np.clip(yy,ycuts[:,0],ycuts[:,1])
                    if spec=="reference_floor":
                        yy=outcomes(seed_errors(d,model),seed_errors(d,"tcn"),eps,True).mean(1)
                    idx=x.columns.get_indexer(names)
                    xx=((xx-x0)/xs)[:,idx]
                    grams,rhs,ss=flight_moments(xx,yy,flights)
                    g=grams.mean(0)
                    assert np.linalg.matrix_rank(g)==len(names)
                    corr=g/np.sqrt(np.outer(g.diagonal(),g.diagonal()))
                    for k,name in enumerate(names):
                        condition.append((pop,axis,model,spec,name,np.linalg.cond(corr),np.linalg.inv(corr)[k,k]))
                    b,p=fit(g,rhs.mean(0),ss.mean(0))
                    bs,ps=bootstrap(grams,rhs,ss)
                    for metric,j in zip(METRICS,range(3)):
                        for kind,point,draws in (("per_x_sd",b,bs),("standardized",b/ys,bs/ys),("partial_r",p,ps)):
                            ci=np.quantile(draws[:,:,j],[.025,.975],axis=0)
                            effects.extend((pop,axis,model,spec,metric,kind,name,point[k,j],ci[0,k],ci[1,k])
                                           for k,name in enumerate(names))
                    if spec=="primary":
                        for i,f in enumerate(np.unique(flights)):
                            gf=grams[i]
                            n=int((flights==f).sum())
                            for k,name in enumerate(names):
                                by_flight.append((pop,axis,model,f,n,name,gf[k].tolist(),rhs[i,k].tolist(),ss[i].tolist()))
                            if n<=len(names)+1 or np.linalg.matrix_rank(gf)<len(names):continue
                            _,r=fit(gf,rhs[i],ss[i])
                            for k,name in enumerate(names):
                                local.append((pop,axis,model,f,n,name,*r[k]))
    pd.DataFrame(effects,columns=["population","axis","reference","spec","metric","stat","feature","estimate","lower","upper"]).to_parquet(OUT/"effects.parquet",index=False)
    pd.DataFrame(correlations,columns=["population","axis","method","row","col","r"]).to_csv(OUT/"correlations.csv",index=False)
    pd.DataFrame(condition,columns=["population","axis","reference","spec","feature","condition_number","vif"]).to_csv(OUT/"collinearity.csv",index=False)
    pd.DataFrame(scales,columns=["axis","reference","variable","dev_mean","dev_sd","dev_p01","dev_p99","eps"]).to_csv(OUT/"development_scales.csv",index=False)
    pd.DataFrame(by_flight,columns=["population","axis","reference","flight","windows","feature","gram_row","cross_moments","outcome_variances"]).to_parquet(OUT/"flight_moments.parquet",index=False)
    pd.DataFrame(seed_rows,columns=["population","axis","reference","flight","seed","windows",*METRICS]).to_parquet(OUT/"flight_seed.parquet",index=False)
    pd.DataFrame(local,columns=["population","axis","reference","flight","windows","feature",*METRICS]).to_parquet(OUT/"flight_partial_r.parquet",index=False)
    print("regression complete:",len(effects),"fixed-effect and partial-correlation rows")


if __name__=="__main__":
    analysis()
