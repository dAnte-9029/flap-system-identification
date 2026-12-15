"""Native phase clock, online inputs and separate offline labels for E19."""
from collections import Counter
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import e16_records as r
from e16_records import RATE, LOCAL, ATT, SP, AIR, SERVO, MOTOR, STATUS, WING, FREQ

OUT = Path(__file__).resolve().parent/'diagnostics_e19'
CACHE = Path('/home/zn/fwav00-e19')
DAYS = (6,11,12,13,15,16,18)
TURN = 2*np.pi
S = [k+suffix for suffix in ('','_100','_200') for k in r.HISTORY]+[
    'mode15','sin_chi','cos_chi','past_s','past_roll','att_age','gyro_age']
H = S+[f'bin{i}' for i in range(20)]+['time_sin','time_cos']
HP = H+['phase_sin','phase_cos']
KEY = ['log_id','block','wing_i','t_us']


def clock(ts,chi,valid):
    dt = np.diff(ts)
    raw = np.diff(chi)
    step = raw+TURN*(raw < -np.pi)
    ok = valid[1:] & valid[:-1]
    causes = dict(invalid=~ok,nonpositive=ok&(dt<=0),gap=ok&(dt>30000),
                  backward=ok&(dt>0)&(dt<=30000)&(step<0),
                  jump=ok&(dt>0)&(dt<=30000)&(step>=np.pi))
    broken = np.logical_or.reduce(list(causes.values()))
    wrap = (raw < -np.pi)&~broken
    return np.r_[False,wrap],np.r_[True,broken],{k:int(v.sum()) for k,v in causes.items()}


def crossing(t,phi,target):
    j = phi.searchsorted(target)
    if j==len(t) or target<phi[0]:
        return None
    if phi[j]==target:
        return float(t[j]),j
    return t[j-1]+(t[j]-t[j-1])*(target-phi[j-1])/(phi[j]-phi[j-1]),j


def average(ts,roll,valid,a,b,anchor):
    lo,hi = ts.searchsorted([a,b])
    u = ts[lo:hi]
    if len(u)<4 or not valid[lo:hi].all() or np.diff(np.r_[a,u,b]).max()>50000:
        return None
    # Anchor the first sample to the preceding branch, unwrap forward only.
    x = np.unwrap(np.r_[anchor,roll[lo:hi]])[1:]
    left,right = u[0]-a,b-u[-1]
    area = left*x[0]+right*x[-1]+np.diff(u)@((x[1:]+x[:-1])/2)
    return area/(b-a),len(u),left,right,x[-1]


def breaks(top):
    cuts = []
    for key in (SERVO,RATE,MOTOR,ATT,WING,SP):
        ts = r.stamp(top[key])
        cuts.extend((ts[i],ts[i+1]) for i in np.flatnonzero(np.diff(ts)>50000))
    for key,field in [(ATT,'quat_reset_counter'),(STATUS,'nav_state')]:
        ts = r.stamp(top[key])
        cuts.extend((u,u) for u in ts[1:][np.diff(top[key][field])!=0])
    return sorted(cuts)


class Flight:
    def __init__(self,top,frame):
        self.top,self.frame = top,frame
        self.ts = {k:r.stamp(d) for k,d in top.items()}
        self.motion = r.matrix(top[RATE],'xyz',3)
        self.att = r.rec.angles(r.matrix(top[ATT],'q',4))
        self.ref = r.rec.angles(r.matrix(top[SP],'q_d',4))
        self.gyro = self.ts[RATE]
        self.gs = top[RATE]['timestamp_sample'].astype('i8')
        self.at = self.ts[ATT]
        sample = top[ATT]['timestamp_sample'].astype('i8')
        self.av = (sample>0)&(sample<=self.at)&np.isfinite(self.att[0])
        self.wt = self.ts[WING]
        self.chi = top[WING]['phase_rad'].astype(float)
        valid = (top[WING]['phase_valid']>.5)&(self.chi>=0)&(self.chi<TURN)
        self.wrap,broken,self.audit = clock(self.wt,self.chi,valid)
        self.starts = np.flatnonzero(broken)
        self.turns = self.wrap.cumsum()
        self.gphase,self.ok,self.pt = r.phase(top,self.gyro,30000)
        self.ok &= (self.gs>0)&(self.gs<=self.gyro)&np.isfinite(self.motion[:,0])
        self.flight_values = frame[['speed','vn','ve']].fillna(0).to_numpy()

    def boundary(self,i,start,stop=None):
        # Integer turns relative to this trigger avoid accumulating roundoff.
        a = self.starts.searchsorted(i,side='right')
        lo = max(self.starts[a-1],self.wt.searchsorted(start))
        hi = i+1 if stop is None else min(self.starts[a] if a<len(self.starts) else len(self.wt),
                                          self.wt.searchsorted(stop,side='right'))
        phi = self.chi[lo:hi]+TURN*(self.turns[lo:hi]-self.turns[i])
        hit = crossing(self.wt[lo:hi],phi,self.chi[i]+(-TURN if stop is None else TURN))
        return None if hit is None else (hit[0],hit[1]+lo)

    def inputs(self,i,start):
        t = self.wt[i]
        left = self.boundary(i,start)
        phase_start = self.wt[self.starts[self.starts.searchsorted(i,side='right')-1]]
        if left is None or t-1200000<max(start,phase_start):
            return 'short',None
        past,j = left
        q = t-np.array([0,100000,200000])
        d = self.top
        ids = {}
        for key,limit in [(RATE,20000),(LOCAL,50000),(ATT,50000),(SERVO,50000),
                          (MOTOR,50000),(SP,60000),(AIR,125000)]:
            ts = self.ts[key]
            ix = ts.searchsorted(q)-1
            if (ix<0).any() or (q-ts[ix]>limit).any() or (ts[ix]<start).any():
                return 'state',None
            if 'timestamp_sample' in d[key] and (d[key]['timestamp_sample'][ix]>ts[ix]).any():
                return 'state',None
            ids[key] = ix
        ai,gi,si,ri,vi = [ids[k] for k in (ATT,RATE,SERVO,SP,AIR)]
        if not self.av[ai].all() or not (self.gs[gi]>0).all():
            return 'state',None
        freq,ok,alt = r.frequency(d,q)
        v = d[AIR]['true_airspeed_m_s'][vi]
        sp = d[SP]
        thrust = sp['thrust_body[0]'][ri]
        if not (ok & (d[AIR]['airspeed_source'][vi]==1)&(v>0)&(v<=30)&(thrust>=0)&(thrust<=1)
                &(sp['thrust_body[1]'][ri]==0)&(sp['thrust_body[2]'][ri]==0)).all():
            return 'state',None
        loc = self.ts[LOCAL]
        vals = self.flight_values[loc.searchsorted(t-200000,'right'):loc.searchsorted(t)]
        yaw = self.att[2,ai[0]]
        if not len(vals) or vals[:,0].mean()<5 or vals[:,1:].mean(axis=0)@[np.cos(yaw),np.sin(yaw)]<3:
            return 'forward',None
        avg = average(self.at,self.att[0],self.av,past,t,self.att[0,ai[0]])
        if avg is None:
            return 'attitude',None
        # Shift the entire past cycle to the local branch of the last visible roll.
        shift = self.att[0,ai[0]]-avg[-1]
        base = avg[0]+shift
        roll = self.att[0,ai[0]]
        def local(angle):
            return roll+(angle-roll+np.pi)%TURN-np.pi
        l,right,rud = [d[SERVO][f'control[{k}]'][si].astype(float) for k in range(3)]
        values = np.column_stack([self.motion[gi],local(self.att[0,ai]),self.att[1,ai],v,
            -d[LOCAL]['vz'][ids[LOCAL]],freq,(l-right)/2,(l+right)/2,rud,d[MOTOR]['control[0]'][ids[MOTOR]],
            local(self.ref[0,ri]),self.ref[1,ri],thrust])
        if not np.isfinite(values).all():
            return 'state',None
        a,b = t-1200000,t-200000
        lo,hi = self.gyro.searchsorted([a,b])
        ix = np.flatnonzero(self.ok[lo:hi]&(self.pt[lo:hi]>=max(start,phase_start)))+lo
        u = self.gyro[ix]
        if len(u)<50 or np.diff(np.r_[a,u,b]).max()>50000:
            return 'pairs',None
        bins = (u-a)//50000
        n = np.bincount(bins,minlength=20)
        if not n.all():
            return 'empty_bin',None
        p = self.motion[ix,0]
        dt = (u-t)*1e-6
        ab = []
        for theta in [TURN*freq[0]*dt,self.gphase[ix]-self.chi[i]]:
            X = np.column_stack([np.ones(len(p)),dt,np.sin(theta),np.cos(theta)])
            coef,_,rank,_ = np.linalg.lstsq(X,p,rcond=None)
            if rank<4 or not np.isfinite(coef).all():
                return 'rank',None
            ab.extend(coef[2:])
        features = np.r_[values.ravel(),self.frame['mode'].iat[ids[LOCAL][0]]==15,
                        np.sin(self.chi[i]),np.cos(self.chi[i]),(t-past)*1e-6,base,
                        (t-self.at[ai[0]])*1e-6,(t-self.gyro[gi[0]])*1e-6,
                        np.bincount(bins,weights=p)/n,ab]
        return 'history',dict(**dict(zip(HP,features,strict=True)),past=past,jminus=j,nminus=avg[1],
                              left_minus=avg[2],right_minus=avg[3],pairs=len(ix),fallback=sum(alt))

    def labels(self,i,stop,x):
        t = self.wt[i]
        hit = self.boundary(i,0,stop)
        if hit is None or t+100000>stop:
            return 'future_short',None
        end,j = hit
        avg = average(self.at,self.att[0],self.av,t,end,x['phi'])
        if avg is None:
            return 'future_att',None
        k = self.gyro.searchsorted(t+100000,side='right')-1
        if not (t<self.gs[k]<=self.gyro[k] and t+100000-self.gyro[k]<=20000 and np.isfinite(self.motion[k,0])):
            return 'future_rate',None
        return 'final',dict(end=end,jplus=j,nplus=avg[1],left_plus=avg[2],right_plus=avg[3],
                            Y=avg[0]-x['past_roll'],Z=self.motion[k,0]-x['p'],future_s=(end-t)*1e-6)


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(mode=0o700,exist_ok=True)
    previous = r.OUT
    try:
        r.OUT = OUT
        rows,m = r.resolve()
    finally:
        r.OUT = previous
    flights = pd.read_csv(previous/'flights.csv').set_index('flight')
    assert flights.log_id.tolist()==sorted(rows.log_id.unique())
    results,audits,seen = [],[],set()
    for f,meta in flights.iterrows():
        name = meta.log_id
        path = next(Path(root)/name for root in m['source']['roots'] if (Path(root)/name).is_file())
        assert meta.sha256==m['source']['ulog_sha256'][name]
        r.rec.verify(path,meta.sha256)
        if f==26:
            continue
        log = r.ULog(str(path),message_name_filter_list=r.CORE)
        assert log.msg_info_dict['ver_sw']==meta.firmware
        top = {item.name:item.data for item in log.data_list if item.multi_id==0}
        frame = r.frame_and_check(rows[rows.log_id==name],top)
        flight = Flight(top,frame)
        cuts = breaks(top)
        count = Counter()
        key = dict(day=meta.day,flight=f,fw=meta.fw)
        for block,seg in enumerate(r.rec.segments(frame)):
            mode = int(seg['mode'].iat[0])
            if mode not in [3,15]:
                continue
            begin,stop = seg.t.iat[0],seg.t.iat[-1]
            for i in np.flatnonzero(flight.wrap & (flight.wt>=begin)&(flight.wt<=stop)):
                t = flight.wt[i]
                start = max([begin]+[b for a,b in cuts if a<t])
                last = min([stop]+[a for a,b in cuts if a>=t])
                if flight.wt[i-1]<start:
                    continue
                count['candidate']+=1
                status,x = flight.inputs(i,start)
                count[status]+=1
                if x is None:
                    continue
                status,y = flight.labels(i,last,x)
                count[status]+=1
                if y is None:
                    continue
                assert x['mode15']==(mode==15)
                results.append(dict(**key,log_id=name,block=block,mode=mode,t_us=t,wing_i=i,
                                    start=start,block_start=begin,**x,**y))
                if meta.day in DAYS and meta.day not in seen:
                    with (CACHE/f'{meta.day}.pkl').open('wb') as file:
                        pickle.dump((top,frame),file)
                    seen.add(meta.day)
        audits.append(dict(**key,**flight.audit,wraps=flight.wrap.sum(),**count))
        print(f,count,flush=True)
    df = pd.DataFrame(results)
    assert not df.duplicated(KEY).any() and 4 not in set(df.flight)
    df.to_parquet(CACHE/'cycles.parquet',index=False)
    pd.DataFrame(audits).fillna(0).to_csv(OUT/'clock.csv',index=False)


if __name__=='__main__':
    main()
