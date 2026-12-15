"""Independent E19 boundary, area, prefix and flight-level scoring checks."""
import json
import pickle
from collections import defaultdict
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
import e19_cycles as c

errors = defaultdict(float)


def check(key,x,y):
    np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-9,equal_nan=False)
    errors[key] = max(errors[key],float(np.max(abs(np.asarray(x)-np.asarray(y)))))


def read(name):
    return pd.read_csv(c.OUT/(name+'.csv'),float_precision='round_trip')


def fixtures():
    # The detected phase is .1 turn beyond zero. The periods are 80 and 120 ms.
    t = np.r_[np.arange(0,81000,20000),np.arange(110000,201000,30000)]
    phi = np.arange(len(t))*.25+.1
    wraps,broken,_ = c.clock(t,(phi%1)*c.TURN,np.ones(len(t),bool))
    assert np.flatnonzero(wraps).tolist()==[4,8] and broken.sum()==1
    check('variable_period', [c.crossing(t,phi,phi[4]+s)[0] for s in (-1,1)],[0,200000])
    assert c.crossing(t,np.array([0,1,1,1,2,3,4,5,6]),1)[1]==1
    valid = np.ones(len(t),bool)
    valid[3] = False
    w,b,_ = c.clock(t,(phi%1)*c.TURN,valid)
    assert not w[4] and b[3] and b[4]
    streams = {k:dict(timestamp=t) for k in [c.ATT,c.SP,c.MOTOR,c.SERVO,c.RATE,c.WING,c.STATUS]}
    streams[c.ATT]['quat_reset_counter'] = (t>=80000).astype(int)
    streams[c.STATUS]['nav_state'] = np.full(len(t),3)
    assert c.breaks(streams)==[(80000,80000)]
    u = np.arange(0,200000,10000)
    def avg(a):
        return c.average(u,a,np.ones(len(u),bool),0,200000,a[0])[0]
    check('constant',avg(np.ones(20)*2),2)
    sine = np.sin(2*np.pi*u/200000)
    # Periodic trapezoid has zero mean. Last interval is held instead.
    check('sine_hold',avg(sine),(sine[-1]-sine[0])/40)
    angles = np.arange(20)*.02+3.
    check('branch',avg((angles+np.pi)%(2*np.pi)-np.pi),avg(angles))
    return avg(sine)


def raw(top,row):
    t,i = row.t_us,row.wing_i
    phase = top[c.WING]
    ts = phase['timestamp'].astype('i8')
    a = phase['phase_rad'].astype(float)
    assert ts[i]==t and a[i]-a[i-1]<-np.pi
    ends = []
    for step,j in [(-1,row.jminus),(1,row.jplus)]:
        k = i
        remaining = 2*np.pi
        while True:
            nxt = k+step
            change = step*(a[nxt]-a[k])
            if change < -np.pi:
                change += 2*np.pi
            assert 0<=change<np.pi and 0<abs(ts[nxt]-ts[k])<=30000
            assert phase['phase_valid'][nxt]>.5
            if remaining<=change:
                assert max(nxt,k)==j
                ends.append(ts[k]+(ts[nxt]-ts[k])*remaining/change)
                break
            remaining -= change
            k = nxt
    check('crossing_us',ends,[row.past,row.end])
    att = top[c.ATT]
    at = att['timestamp'].astype('i8')
    q = np.array([att[f'q[{k}]'] for k in range(4)],dtype=float)
    w,x,y,z = q/np.linalg.norm(q,axis=0)
    phi = np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y))
    anchor = phi[at<t][-1]
    def area(lo,hi):
        mask = (at>=lo)&(at<hi)
        u = at[mask]
        vals = anchor+np.angle(np.exp(1j*(phi[mask]-anchor)))
        # Equivalent quadrature via time cells split at adjacent midpoints.
        edges = np.r_[lo,(u[1:]+u[:-1])/2,hi]
        return (np.diff(edges)@vals)/(hi-lo)
    past,future = area(ends[0],t),area(t,ends[1])
    gyro = top[c.RATE]
    p = gyro['xyz[0]'].astype(float)
    u = gyro['timestamp']
    check('mean_rad',[past,future],[row.past_roll,row.past_roll+row.Y])
    check('Y_deg',np.degrees(future-past),np.degrees(row.Y))
    check('Z',p[u<=t+100000][-1]-p[u<t][-1],row.Z)


def prefixes(df,pred):
    params = read('coefficients')
    for d in c.DAYS:
        row = df[df.day==d].sort_values(['flight','t_us']).iloc[0]
        with (c.CACHE/f'{d}.pkl').open('rb') as file:
            data,frame = pickle.load(file)
        raw(data,row)
        prefix = {}
        for name,stream in data.items():
            mask = stream['timestamp']<row.t_us
            if name==c.WING:
                mask[row.wing_i] = True
            prefix[name] = {k:v[mask] for k,v in stream.items()}
        obj = c.Flight(prefix,frame[frame.t<row.t_us])
        assert obj.wrap[row.wing_i] and obj.wt[-1]==row.t_us
        flag,rebuilt = obj.inputs(row.wing_i,row.start)
        assert flag=='history' and rebuilt['jminus']==row.jminus
        check('features',[rebuilt[k] for k in c.HP],row[c.HP].to_numpy(float))
        match = pred[(pred.flight==row.flight)&(pred.t_us==row.t_us)]
        assert len(match)==1
        for model,par in params[params.day==d].groupby('model'):
            vec = np.array([1 if k=='intercept' else rebuilt[k] for k in par.term])
            est = ((vec-par['mean'])/par.scale).to_numpy()@par[['Y','Z']].to_numpy()
            check('prediction',est,match[[model+'_Y',model+'_Z']].to_numpy()[0])


def scores(df,pred):
    flights,daily,summary = read('flight'),read('daily').set_index('day'),read('summary')
    folds = read('folds')
    actual = df[df.day!=14]
    pd.testing.assert_frame_equal(actual[c.KEY].reset_index(drop=True),pred[c.KEY])
    assert not pred.duplicated(c.KEY).any() and pred.notna().all().all()
    coverage = 0
    for fold in folds.itertuples():
        test = df[df.day==fold.day]
        train = df[df.day!=fold.day]
        for field,values in [(fold.train_days,train.day),(fold.train_flights,train.flight),
                             (fold.held_flights,test.flight)]:
            assert set(map(int,field.split(',')))==set(values)
        assert not set(train.flight)&set(test.flight) and 26 not in set(df.flight)
        assert len(train)==fold.train and len(test)==fold.test
        bins = set(zip(test.flight,test.block,(test.t_us-test.block_start)//1000000))
        coverage += int(test.flight.nunique()>=2 and len(bins)>=20)
    assert set(folds.day)==set(c.DAYS) and coverage>=6 and (folds.gain_P==2).all() and (folds.gain_H>0).all()
    sse = flights.drop(columns=['day','flight','n'])
    for col in sse:
        err = pred[col]-pred[col[-1]]
        if col.endswith('Y'):
            err = np.rad2deg(err)
        check('SSE',err.pow(2).groupby(pred.flight).sum().to_numpy(),flights.sort_values('flight')[col].to_numpy())
    loss = sse.div(flights.n,axis=0).groupby(flights.day).mean()
    check('daily',loss,daily[loss.columns])
    for line in summary.itertuples():
        first,second = [loss[m+'_'+line.target] for m in (line.base,line.model)]
        gain = first-second
        check('gain',gain,daily[f'{line.target}_{line.base}_minus_{line.model}'])
        check('aggregate',[gain.mean(),np.sqrt(first.mean()),np.sqrt(second.mean())],
              [line.mean,line.rmse_before,line.rmse_after])
        for sign in (1,-1):
            v = gain*sign
            trimmed = v.drop(v.idxmax()).mean()
            check('trim',trimmed,line.without_max if sign==1 else -line.without_min)
            passed = (v>1e-12).sum()>=6 and v.mean()>1e-12 and trimmed>1e-12
            assert passed==(line.direction==sign)


def plot():
    d = read('daily')
    fig = Figure(figsize=(11,4.6))
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig.subplots_adjust(left=.085,right=.98,wspace=.26,top=.82,bottom=.16)
    for ax,target,color,title,unit in zip(fig.subplots(1,2),'YZ',['#176d71','#425885'],
            ['A   相邻两拍平均滚转角之差','B   100 ms 滚转角速度变化'],['度²','(rad/s)²']):
        v = d[target+'_H_minus_HP']
        x = np.arange(len(d))
        bars = ax.bar(x,v,width=.63,color=color)
        ax.axhline(0,color='#19334a',lw=1)
        ax.axhline(v.mean(),color='#ba572c',ls='--',lw=1.2)
        ax.bar_label(bars,fmt='%.4f',fontsize=9,padding=4,bbox=dict(facecolor='white',edgecolor='none',pad=.5))
        ax.set_xticks(x,d.day)
        ax.set_ylim(-v.max()*.05,v.max()*1.18)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.18)
        ax.spines[:].set_visible(False)
        ax.set_title(title,loc='left',fontproperties=font,fontsize=14,pad=12)
        ax.set_xlabel('9 月留出日',fontproperties=font)
        ax.set_ylabel('H 减 HP 的 MSE 差  ['+unit+']',fontproperties=font)
    fig.savefig(c.OUT/'gains.png',dpi=160)


if __name__=='__main__':
    sine = fixtures()
    df,pred = [pd.read_parquet(c.CACHE/(k+'.parquet')) for k in ('cycles','predictions')]
    prefixes(df,pred)
    scores(df,pred)
    plot()
    result = dict(days=c.DAYS,discrete_sine=sine,analytic_sine=0,max_abs=dict(errors),
                  keys_exact=True,brackets_exact=True,decisions_match=True)
    print(result)
    (c.OUT/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
