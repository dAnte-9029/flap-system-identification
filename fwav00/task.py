"""Distance sweep and support test fixed before simulation. Study thresholds
are hypothetical, never flight limits. Both sides reference initial heading."""
import numpy as np
import pandas as pd

from study import (R,P,V,W,YAW,N,E,ALT,BANK,ELEV,TH,FWD,RIGHT,
                   RAD,H,HISTORY,DT,fit,run,forward,wrap)

DISTANCES = np.arange(12,41,2)
OFFSET, TOL, YAW_TOL, FLOOR, DROP = 5., 1.5, 10., 7., 1.
# Physical state near level, mild climb or descent. Previous reference fixed.
COLS = [R,P,V,W,FWD,RIGHT,BANK,ELEV,TH]
CENTER = np.array([0,14*RAD,8.3,0,7.2,0,0,14*RAD,.71])
RANGE = np.array([8*RAD,5*RAD,1.2,.8,1.8,1.5,10*RAD,4*RAD,.09])
RMSE = np.array([7*RAD,3*RAD,.07])
MIN_DATES = 2


def origin(df,x):
    # Choose the most central measured mission history, independently of outcome.
    two = x[:,HISTORY-1:HISTORY+1,COLS]
    d = ((two-CENTER)/RANGE)**2
    d[:,:,5] *= 9  # favor little cross-track drift
    cost = d.mean((1,2))
    cost[df["mode"]!=3] = np.inf
    i = cost.argmin()
    print("Task origin",df.loc[i,["date","flight","us"]].values,x[i,HISTORY,COLS])
    return x[i,:HISTORY+1]


def library(side):
    t = DT*np.arange(H)
    tapes = {}
    for label,amp,period in [("hold",0,4),("fast",24,4),("early",16,3.2)]:
        phase = np.minimum(t/period,1)
        bank = side*amp*RAD*np.sin(2*np.pi*phase)
        lift = np.sin(np.pi*phase)**2 if label=="early" else np.zeros(H)
        tapes[label] = np.column_stack([bank,(14+2*lift)*RAD,.71+.04*lift])
    return tapes


def support_pool(blocks,hist):
    # A sliding origin is only a neighbor search. Count distinct dates/flights.
    # Admit shorter segments right up to the crossing, never impute missing commands.
    metadata,commands = [],[]
    for b in blocks:
        if b.mode != 3:
            continue
        x = b.x[HISTORY:-1]
        match = forward(x) & np.all(abs(x[:,COLS]-hist[-1,COLS])<=RANGE,axis=1)
        for k in np.flatnonzero(match)+HISTORY:
            metadata.append((b.date,b.flight))
            u = b.x[k:k+H,BANK:TH+1]
            commands.append(np.pad(u,((0,H-len(u)),(0,0)),constant_values=np.nan))
    dense = pd.DataFrame(metadata,columns=["date","flight"])
    obs = np.stack(commands)
    print("Initial support",dense.date.nunique(),dense.flight.nunique())
    all_u = [b.x[:,BANK:TH+1] for b in blocks if b.mode==3]
    u_train = np.concatenate(all_u)
    change_limit = np.abs(np.concatenate([np.diff(u,axis=0) for u in all_u])).max(0)
    for side in [1,-1]:
        for u in library(side).values():
            assert (u>=u_train.min(0)).all() and (u<=u_train.max(0)).all()
            changes = np.diff(np.vstack([hist[-2,BANK:TH+1],u]),axis=0)
            assert (abs(changes).max(0)<=change_limit).all()
    return dense,obs


def support(pool,u):
    meta,obs = pool
    # A neighbor must match all prefixes so good late tracking cannot
    # wash out a missing turn. Require both signs once each lobe peaks.
    mse = np.cumsum(((obs-u)/RMSE)**2,axis=1)/np.arange(1,H+1)[None,:,None]
    ok = np.all(mse<=1,axis=2)
    for sign in (-1,1):
        k = np.argmax(sign*u[:,0])
        if sign*u[k,0]>10*RAD:
            ok[:,k] &= (sign*obs[:,:k+1,0]).max(1)>=.65*sign*u[k,0]
    ok = np.logical_and.accumulate(ok,axis=1)
    return [(meta.date[a].nunique(),meta.flight[a].nunique()) for a in ok.T]


def crossing(x,distance,side):
    """First forward section crossing, interpolate the final partial step."""
    idx = np.flatnonzero(x[:,N] >= distance)
    if not len(idx):
        return H, np.full(4,np.nan)
    k = idx[0]
    f = (distance-x[k-1,N])/(x[k,N]-x[k-1,N])
    end = x[k-1]+f*(x[k]-x[k-1])
    return k, np.array([TOL-abs(side*end[E]-OFFSET), YAW_TOL-abs(wrap(end[YAW]))/RAD,
                        min(x[:k,V].min(),end[V])-FLOOR, DROP+min(x[:k,ALT].min(),end[ALT])])


def sweep(blocks,df,x):
    hist = origin(df,x)
    model = fit(blocks)
    pool = support_pool(blocks,hist)
    rows = []
    for side in [1,-1]:
        for label,u in library(side).items():
            counts = support(pool,u)
            paths = [run(model,hist[None],u[None],j)[0] for j in (0,1)]
            for d in DISTANCES:
                (k0,m0),(k1,m1) = [crossing(path,d,side) for path in paths]
                days,n = counts[max(k0,k1)-1]
                rows.append([side,label,d,days,n,*m0,*m1,(m0>=0).all(),(m1>=0).all()])
    cols = [s+str(i) for i in range(2) for s in ["y","psi","v","h"]]
    ans = pd.DataFrame(rows,columns=["side","choice","D","dates","flights",*cols,"ok0","ok1"])
    print("Raw model margins including unsupported sensitivities")
    print(ans.round(3).to_string(index=False))
    for (side,d),g in ans.groupby(["side","D"]):
        choices = [g.loc[g["ok"+str(j)],"choice"].tolist() for j in (0,1)]
        enough = (g.dates>=MIN_DATES).all()
        print(side,d,"supported" if enough else "sensitivity only",*choices)
    return ans
