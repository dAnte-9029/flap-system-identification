"""Independent scalar and grouped checks of E18 exports."""
import pickle
from collections import defaultdict
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
import e18_native as n
from e18_sources import OUT,LOCAL,columns
import e16_effectiveness as e

errors = defaultdict(float)


def check(key,a,b):
    diff = float(np.max(abs(np.asarray(a)-np.asarray(b))))
    assert diff<=1e-9,(key,diff)
    errors[key] = max(errors[key],diff)


def read(name):
    return pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')


def messages(native):
    for fw in read('firmware').firmware:
        with (LOCAL/(fw[:8]+'.pkl')).open('rb') as f:
            top,p,rows = pickle.load(f)
        assert len(rows)==3
        for j,row in rows.iterrows():
            parts = []
            for k in [int(row.servo_i)-1,int(row.servo_i)]:
                servo = top['actuator_servos']
                ss = int(servo['timestamp_sample'][k])
                times = [ss]
                records = []
                for topic in ['vehicle_angular_velocity','rate_ctrl_terms','vehicle_torque_setpoint','actuator_servos']:
                    d = top[topic]
                    i, = np.flatnonzero(d['timestamp_sample']==ss)
                    times.append(int(d['timestamp'][i]))
                    records.append({key:float(v[i]) for key,v in d.items()})
                assert times==sorted(times) and ss>0 and i==k
                gyro,m,t,s = records
                fp = -p['FW_RR_P']*gyro['xyz[0]']
                fd = -p['FW_RR_D']*gyro['xyz_derivative[0]']
                check('D',fd,m['d_term[0]'])
                sp = m['p_term[0]']+m['ff_term[0]']-fp
                integ = m['i_term[0]']
                tau = t['xyz[0]']
                diff = .5*(s['control[0]']-s['control[1]'])
                o = m['output[0]']
                assert abs(tau+1.1*diff)<=1e-5 and abs(o-sp-fp-fd-integ)<=1e-5
                parts.append([sp,fp,fd,integ,tau-o,diff+tau/1.1,o-sp-fp-fd-integ])
            check('native_delta',np.subtract(parts[1],parts[0]),native.loc[j,['R','Fp','Fd','I','L','A','rounding']].astype(float))
    errors['firmwares_checked'] = 7


def future(grid,pred):
    with (LOCAL/'c9af5715.pkl').open('rb') as f:
        top,pars,rows = pickle.load(f)
    j = pred.index[pred.flight==rows.flight.iloc[0]][0]
    row = grid.loc[[j]]
    cutoff = row.t.iloc[0]
    train = grid[(grid.day!=6)&(grid.flight!=26)]
    beta = e.first(train,['U','Y','Yrev'],defaultdict(list))
    coefs = read('coefficients').query('day==6')
    def calculate():
        extras = n.endpoints(top,row,pars,{}).rename(columns={'R':'ref_change'})
        extras[['a','b']] = n.periodic(top,row)
        ids = grid[(grid.flight==row.flight.iloc[0])&(grid.block==row.block.iloc[0])&
                   (grid['sub']==row['sub'].iloc[0])&(grid.t<=cutoff)].copy()
        ids['qU'],ids['mY'],ids['revY'] = (np.column_stack([e.modes(ids),ids[e.Z]])@beta).T
        ids['v'] = ids.U-ids.qU
        for h,(a,b) in e.WINDOWS.items():
            part = ids[(ids.t>=cutoff-a)&(ids.t<cutoff-b)]
            assert part.post.max()<row.earliest_pub.iloc[0]
            v,w = part.v,part.Y-part.mY
            ids['mv_'+h],ids['mw_'+h] = v.mean(),w.mean()
            ids['sdv_'+h],ids['sdw_'+h] = v.std(ddof=0),w.std(ddof=0)
            ids['G_'+h] = ((v-v.mean())*(w-w.mean())).mean()/(v.var(ddof=0)+.0001)
        df = ids.loc[[j]].join(extras)
        features = pd.concat(columns(df),axis=1).iloc[0]
        results = []
        for (pair,q),tab in coefs.groupby(['pair','Q']):
            value = features[tab.term]@tab.value.to_numpy()+df['revY' if pair=='rev' else 'mY'].iat[0]
            check('replay',value,pred.loc[j,pair+str(q)])
            results.append(value)
        return np.r_[features,results]
    original = calculate()
    for name,k in [('vehicle_angular_velocity','xyz[0]'),('actuator_servos','control[0]')]:
        d = top[name]
        d[k][d['timestamp']>cutoff] += 5.
    grid.loc[(grid.flight==row.flight.iloc[0])&(grid.t>=cutoff),'Y'] += 10
    check('future',original,calculate())


def verify():
    native,pred,src,fr = [pd.read_parquet(LOCAL/(name+'.parquet')) for name in ('native','pred','sources','frozen')]
    grid = pd.read_parquet(e.OUT/'origins.parquet')
    folds = read('folds')
    assert len(folds)==56 and set(folds.day)==set(e.DAYS)-{14}
    for t in folds.itertuples():
        days = set(e.DAYS)-{t.day,t.held}
        tr = grid[grid.day.isin(days)&(grid.flight!=26)]
        assert days==set(map(int,t.train_days.split(','))) and len(tr)==t.grid
        assert set(tr.flight)==set(map(int,t.train_flights.split(',')))
    assert pred.index.equals(src.index)
    ref = pd.read_parquet(n.old.OUT/'predictions.parquet').set_index('row')
    assert fr.index.equals(ref.index) and fr[['S26','joint']].equals(ref[['S26','joint']])
    expected = ref.index[ref.S26 & native.loc[ref.index].chain & native.loc[ref.index].a.notna()]
    assert pred.index.equals(expected)
    frozen_stats = []
    frozen = read('frozen')
    h = (fr.Y-fr.off)**2-(fr.Y-fr.D26_M2)**2
    check('frozen_loss',h,fr.h2)
    check('sources',src[['h_'+s for s in ['R','Fp','Fd','I','L','A','rounding','minus_qU']]].sum(axis=1),h.loc[src.index])
    for sample,sub in [('S26',fr[fr.S26]),('joint',fr[fr.joint]),('main',fr.loc[pred.index])]:
        avg = sub.groupby(['day','flight'])[['H','h2']].mean().groupby(level=0).mean()
        sums = sub.groupby(["day","flight"]).agg(n=("H","size"),sum_H=("H","sum"),sum_h2=("h2","sum"))
        frozen_stats.append(sums.assign(sample=sample).reset_index())
        check('frozen_day',avg,frozen[frozen['sample']==sample][['H','h2']])
        if sample=='S26':
            assert abs(avg.H.mean()-.00047599)<5e-8 and abs(avg.h2.mean()-.00090224)<5e-8 and (avg.h2>0).all()
        if sample=='joint':
            assert abs(avg.H.mean()+.00002784)<5e-8 and (avg.H>0).sum()==3
    pd.concat(frozen_stats).to_csv(OUT/"frozen_flight.csv",index=False)
    flights = read('flight')
    for r in read('daily').itertuples(index=False,name=None):
        sample,d = r[:2]
        mask = pred.day==d
        sel = flights.day==d
        if sample!='main':
            mask &= pred.joint==(sample=='joint')
            sel &= flights.joint==(sample=='joint')
        daily = read('daily')
        a = daily[(daily.day==d)&(daily['sample']==sample)].iloc[0]
        sub = pred[mask]
        ss = flights[sel].groupby('flight').sum(numeric_only=True)
        assert len(sub)==a.n==ss.n.sum()
        gains = []
        for pair in ['0','C','P','CP','rev']:
            vals = []
            for q in '01':
                col = pair+q
                sq = (sub['Yrev' if pair=='rev' else 'Y']-sub[col])**2
                vals.append(sq.groupby(sub.flight).mean().mean())
                check('sse',vals[-1],(ss['sse_'+col]/ss.n).mean())
            gains.append(vals[0]-vals[1])
            check('G',gains[-1],a['G'+pair])
        x,c,p,b,_ = gains
        check('shrink',[a.DC,a.DP,a.DC+a.DP],[(x+p-c-b)/2,(x+c-p-b)/2,x-b])
        if sample=='main':
            for t in read('sources').query('day==@d').itertuples():
                check('source_summary',[t.rms,t.h2],[np.sqrt((ss['ss_'+t.term]/ss.n).mean()),(ss['h_'+t.term]/ss.n).mean()])
    messages(native)
    future(grid,pred)
    print(dict(errors))
    (OUT/'verified.json').write_text(__import__('json').dumps(dict(errors),indent=2)+'\n')


def plot():
    daily = read('daily').query("sample=='main'")
    t = read('coverage').groupby('day').sum(numeric_only=True)
    x = np.arange(7)
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig = Figure(figsize=(14,5))
    fig.subplots_adjust(left=.05,right=.98,bottom=.16,top=.82,wspace=.27)
    a,b,c = fig.subplots(1,3)
    colors = ['#587898','#ce6935','#4b9881','#163959']
    bars = a.bar(x,100*t.final/t.S26,color=colors[2],width=.63)
    a.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    a.set_ylim(0,105)
    for i,k in enumerate(['G0','GC','GP','GCP']):
        b.bar(x+(i-1.5)*.21,1000*daily[k],width=.2,color=colors[i],label=k)
    for i,k in enumerate(['GCP','Grev']):
        c.bar(x+(i-.5)*.37,1000*daily[k],width=.36,color=colors[3-2*i],label=['正向','反向'][i])
    for ax,title in zip([a,b,c],['A   双端链路留存率  (% S26)','B   加入二次交互的收益','C   同时控制反馈和周期运动']):
        ax.set_title(title,fontproperties=font,fontsize=14,pad=26)
        ax.set_xticks(x,daily.day)
        ax.set_xlabel('9 月留出日',fontproperties=font)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.22)
        if ax!=a:
            ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,.97),frameon=False,prop=font,columnspacing=.8,handlelength=1)
            ax.axhline(0,color='#526177',lw=.8)
            ax.set_ylabel('G  [10⁻³ (rad/s)²]')
    fig.savefig(OUT/'sources.png',dpi=150)


if __name__=='__main__':
    verify()
    plot()
