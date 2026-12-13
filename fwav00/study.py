"""Deterministic six-second replay. All angles in radians internally."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from records import latest, segments

DT, HISTORY, H = .2, 5, 30
RAD = np.pi/180
# Each row holds the causal trailing mean state, raw heading and position,
# latest logged setpoint, and forward/right ground velocity in heading axes.
R, P, V, W, YAW, N, E, ALT, BANK, ELEV, TH, FWD, RIGHT = range(13)


@dataclass
class Block:
    date: str
    flight: str
    mode: int
    t: np.ndarray
    x: np.ndarray


def prepare(records):
    blocks = []
    for date, name, frame, _, _ in records:
        for s in segments(frame):
            mode = int(s["mode"].iat[0])
            if mode not in (3, 15):
                continue
            ts = s.t.to_numpy()
            # At each grid timestamp use the last 200 ms of native observations.
            t = np.arange(ts[0]+200000, ts[-1]+1, 200000)
            if len(t) < HISTORY+2:
                continue
            idx, age = latest(t, ts)
            start = ts.searchsorted(t-200000, side="right")
            assert age.max() <= 50000 and np.all(idx >= start)
            data = s[["roll","pitch","speed","climb","vn","ve"]].to_numpy()
            cs = np.vstack([np.zeros(6), np.cumsum(data, axis=0)])
            avg = (cs[idx+1]-cs[start]) / (idx+1-start)[:,None]
            current = s.iloc[idx]
            assert np.all(current.sp_time <= t)
            yaw = np.unwrap(current.yaw.to_numpy())
            vel = (avg[:,4]+1j*avg[:,5])*np.exp(-1j*yaw)
            x = np.column_stack([avg[:,:4], yaw, current[["n","e","h","bank","elev","thrust"]],
                                 vel.real, vel.imag])
            assert np.isfinite(x).all()
            blocks.append(Block(date, name, mode, t, x))
    return blocks


def forward(x):
    return (x[...,V] >= 5) & (x[...,FWD] >= 3)


def windows(blocks, stride=H):
    meta, tapes = [], []
    for b in blocks:
        for k in range(HISTORY, len(b.x)-H, stride):
            if forward(b.x[k]):
                meta.append((b.date,b.flight,b.mode,b.t[k]))
                tapes.append(b.x[k-HISTORY:k+H+1])
    df = pd.DataFrame(meta,columns=["date","flight","mode","us"])
    x = np.stack(tapes)
    init = x[:,HISTORY]
    u = x[:,HISTORY:-1,BANK:TH+1].copy()
    u[:,:,:2] /= RAD
    bank = np.lib.stride_tricks.sliding_window_view(u[:,:,0],3,axis=1).mean(-1)
    peak = abs(bank).max(1)
    df["class"] = np.select([peak<=8,peak>=18],["low","high"],default="mid")
    df["entry"] = (abs(bank[:,0])<=8) & (peak>=18)
    df["exit"] = (abs(bank[:,-1])<=8) & (peak>=18)
    df["reverse"] = (bank.min(1)<=-18) & (bank.max(1)>=18)
    df["v"],df["w"],df["r"] = init[:,V],init[:,W],init[:,R]/RAD
    df[["dr","dp","dt"]] = np.ptp(u,axis=1)
    df[["p","th"]] = u[:,:,1:].mean(1)
    df["measured_roll_rms"] = np.sqrt((x[:,HISTORY:,R]**2).mean(1))/RAD
    # At the largest |bank| in an entry, compare to first 0.6 s.
    avg = np.lib.stride_tricks.sliding_window_view(u,3,axis=1).mean(-1)
    delta = avg[np.arange(len(x)),abs(bank).argmax(1)] - avg[:,0]
    df["p_up"],df["t_up"] = delta[:,1]>=1, delta[:,2]>=.03
    return df, x


def coverage(df):
    from scipy.optimize import linear_sum_assignment
    print("Flight coverage per date, medians and counts")
    keys = ["date","mode"]
    g = df.groupby(keys)
    print(pd.concat([g.flight.nunique(),g.size().rename("n"),g["class"].value_counts().unstack(fill_value=0),
                     g[["v","w","dr","dp","dt"]].median(),g[["entry","exit","reverse"]].sum()],axis=1).round(2))
    print(df.groupby("class").measured_roll_rms.median())
    print("Entry, exit, reversal, both ends low, both ends low with reversal",
          df.entry.sum(),df.exit.sum(),df.reverse.sum(),
          (df.entry & df.exit).sum(),(df.entry & df.exit & df.reverse).sum())
    print(df.groupby("mode")[["v","w","dr","dp","dt"]].quantile([.1,.9]))
    print("Entry flights",df[df.entry].flight.nunique())
    print(df[df.entry].groupby(["mode","p_up","t_up"]).size())
    # One-to-one within date and mode, no replacement. Calipers on initial
    # TAS, climb, roll and mean pitch/thrust commands over the entire tape.
    from scipy.spatial.distance import cdist
    pairs = []
    for _, group in g:
        features = group[["v","w","r","p","th"]] / [1,.6,10,3,.07]
        lo = features[group["class"]=="low"]
        hi = features[group["class"]=="high"]
        d = cdist(lo,hi,"chebyshev")
        a,b = linear_sum_assignment(np.where(d<=1,d,1e5))
        pairs.extend((lo.index[i], hi.index[j]) for i,j in zip(a,b) if d[i,j]<=1)
    paired = df.loc[[p[0] for p in pairs]].copy()
    print("Matched low/high",len(pairs),paired.groupby(keys).size())
    print(paired.groupby("mode")[["v","w","p","th"]].quantile([.1,.9]))
    return pairs


def features(prev, x):
    # Transition k -> k+1. Input is held back one step, common to all channels.
    r,p,v,w = x[:,:4].T
    dr, dp, dv, dw, dyaw = (x-prev)[:,:5].T
    bank,elev,thrust = prev[:,BANK:TH+1].T
    one = np.ones(len(x))
    turn = DT * 9.81 * np.tan(r)/np.maximum(v,3)
    long = np.column_stack([one,v,w,dv,dw,p,dp,elev,thrust])
    return [np.column_stack([one,r,dr,bank]),
            np.column_stack([one,p,dp,elev,thrust]),
            np.column_stack([one,dyaw,turn,dr]),
            long, np.column_stack([long,1-np.cos(r)])]


def fit(blocks, leave_out=None):
    train = [b.x for b in blocks if b.date != leave_out]
    last, cur, nxt = [np.concatenate([a[j:len(a)-2+j] for a in train]) for j in range(3)]
    ok = forward(cur)
    design = features(last[ok],cur[ok])
    delta = (nxt-cur)[ok]
    targets = [delta[:,k] for k in [R,P,YAW,slice(V,W+1),slice(V,W+1)]]
    coefs = [np.linalg.lstsq(a,b,rcond=None)[0] for a,b in zip(design,targets)]
    # Training bounds applied identically. Estimate forward TAS scale after
    # demeaning within segments to remove constant horizontal drift.
    limits = [np.min(cur[:,:4],axis=0), np.max(cur[:,:4],axis=0)]
    vel = []
    for a in train:
        a = a[forward(a)]
        if len(a) >= H:
            z = np.exp(1j*a[:,YAW])
            pair = np.column_stack([a[:,V]*z, (a[:,FWD]+1j*a[:,RIGHT])*z])
            vel.append(pair-pair.mean(axis=0))
    va,vg = np.concatenate(vel).T
    scale = np.vdot(va,vg).real/np.vdot(va,va).real
    return coefs, limits, scale


def run(model, hist, commands, coupled):
    """No post-origin observations accepted. Coordinates are forward, right, up."""
    coefs,limits,scale = model
    prev,cur = hist[:,-2].copy(),hist[:,-1].copy()
    cur[:,N:ALT+1] = 0
    psi0 = cur[:,YAW].copy()
    drift = cur[:,FWD] + 1j*cur[:,RIGHT] - scale*cur[:,V]
    vg = drift + scale*cur[:,V]
    out = [cur.copy()]
    for u in commands.transpose(1,0,2):
        cur[:,BANK:TH+1] = u
        a = features(prev,cur)
        nxt = cur.copy()
        for j,k in enumerate([R,P,YAW]):
            nxt[:,k] += a[j] @ coefs[j]
        idx = 3 + int(coupled)
        nxt[:,V:W+1] += a[idx] @ coefs[idx]
        nxt[:,:4] = np.clip(nxt[:,:4], *limits)
        vnew = drift + scale*nxt[:,V]*np.exp(1j*(nxt[:,YAW]-psi0))
        ds = .5*DT*(vg+vnew)
        nxt[:,N] += ds.real
        nxt[:,E] += ds.imag
        nxt[:,ALT] += DT*.5*(cur[:,W]+nxt[:,W])
        prev,cur,vg = cur,nxt,vnew
        out.append(cur.copy())
    traj = np.stack(out,axis=1)
    traj[:,:,YAW] -= psi0[:,None]
    assert np.isfinite(traj).all()
    return traj


def truth(tapes):
    x = tapes[:,HISTORY:].copy()
    x[:,:,N:ALT+1] -= x[:,0:1,N:ALT+1].copy()
    s = (x[:,:,N]+1j*x[:,:,E])*np.exp(-1j*x[:,0:1,YAW])
    x[:,:,N],x[:,:,E] = s.real,s.imag
    x[:,:,YAW] -= x[:,0:1,YAW].copy()
    return x


def wrap(yaw):
    return np.arctan2(np.sin(yaw),np.cos(yaw))


METRICS = ["right_m","abs_yaw_deg","min_TAS","drop_m","climb"]


def outcomes(x):
    return np.column_stack([x[:,-1,E], abs(wrap(x[:,-1,YAW]))/RAD, x[:,:,V].min(1),
                            -x[:,:,ALT].min(1), x[:,-1,W]])


def replay(blocks,df,tapes):
    target = outcomes(truth(tapes))
    pred = np.empty((len(df),2,len(METRICS)))
    for day in df.date.unique():
        model = fit(blocks,day)
        idx = (df.date==day).values
        for j in (0,1):
            pred[idx,j] = outcomes(run(model,tapes[idx,:HISTORY+1],tapes[idx,HISTORY:-1,BANK:TH+1],j))
        print(day, "load coefficients per step",model[0][-1][-1].round(4))
    return pred-target[:,None]


def report(df, errors):
    # Same sample ids in both models. First average windows in a flight,
    # then flights on a given date and finally dates (all equal weight).
    result = []
    for group, part in df.groupby("class"):
        for j in (0,1):
            e = errors[part.index,j]
            obs = pd.DataFrame(np.column_stack([abs(e),e]),
                               columns=METRICS+["bias_"+s for s in METRICS])
            day = obs.groupby([part.date.to_numpy(),part.flight.to_numpy()]).mean().groupby(level=0).mean()
            print(group,j,len(part),part.flight.nunique(),len(day))
            print(day.round(3).to_string())
            print("macro",day.mean().round(4).values)
            result.append(day)
        print("dates better MAE / |bias|", (result[-1].abs()<result[-2].abs()).sum().values)
    return result
