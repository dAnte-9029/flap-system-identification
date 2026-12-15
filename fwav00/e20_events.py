"""Recover frozen K events and query native history strictly before each trigger."""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import yaml
import records as rec
import study
import e11_chain as k
import e16_records as r
import e19_cycles as cycle

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'diagnostics_e20'
LOCAL = Path('/home/zn/fwav00-e20')
DAYS = cycle.DAYS
Z = k.X+['inv_tas','pitch_ref0','thrust_ref0']
H = Z+['f0','sin0','cos0','age']+[f'bin{i}' for i in range(20)]+['time_sin','time_cos']
P = ['phase_sin','phase_cos']
NATIVE = [r.RATE,r.WING,r.FREQ,r.SERVO,r.MOTOR,r.ATT,r.SP,r.STATUS]
REASONS = ['current_phase','frequency','segment','native_break','phase_break','pairs','empty_bin','fit','kept']


def recover(blocks,mapping):
    ids = ['date','flight','block','us','k','mode','sign']
    retained = pd.read_csv(k.OUT/'K_retained.csv',usecols=ids+['complete','retained'])
    ref = pd.read_csv(ROOT/'diagnostics_e12/predictions.csv',usecols=ids+['origin','b0','Y'],float_precision='round_trip')
    assert len(retained)==523 and retained.retained.all() and retained.complete.sum()==501
    assert len(ref)==ref.origin.nunique()==501 and not retained.duplicated(['flight','us']).any()
    assert retained.groupby('flight').us.diff().dropna().ge(k.GAP).all()
    for row in retained.itertuples():
        block = blocks[row.block]
        i = row.k
        assert (block.flight,block.date,block.mode,block.t[i])==(row.flight,row.date,row.mode,row.us)
        assert i>=5 and (i+10<len(block.x))==row.complete
        x = block.x[i-5:i+1]
        bank = x[:,study.BANK]/study.RAD
        assert study.forward(x[-1]) and abs(x[-1,study.R]/study.RAD)<=8
        assert abs(bank[-4:-1].mean())<=8 and abs(bank[-2])<=8<abs(bank[-1]) and np.sign(bank[-1])==row.sign
    events = retained[retained.complete][ids].merge(ref,on=ids,validate='1:1').sort_values('origin').set_index('origin')
    assert len(events)==501
    tapes = np.stack([blocks[v.block].x[v.k-5:v.k+1] for v in events.itertuples()])
    assert tapes.shape==(501,6,13)
    z,u = k.k_inputs(tapes)
    z.index = events.index
    expected = pd.read_csv(k.OUT/'K_conditions.csv',float_precision='round_trip').set_index('origin').loc[z.index,Z]
    y = np.array([v.sign*(blocks[v.block].x[v.k+10,study.YAW]-blocks[v.block].x[v.k,study.YAW])/study.RAD
                  for v in events.itertuples()])
    errors = {}
    for name,a,b in [('Z',z.to_numpy(),expected.to_numpy()),('U',u,events.b0),('Y',y,events.Y)]:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9)
        errors[name] = float(np.max(abs(a-np.asarray(b))))
    labels = pd.Series(y,index=events.index,name='Y')
    events = events[ids].join(z).assign(U=u,event=events.index,day=pd.to_datetime(events.date).dt.day)
    events['fid'] = events.flight.map(mapping.flight)
    assert events.groupby('day').size().tolist()==[91,23,105,57,52,74,61,38]
    events = events[events.fid!=26]
    assert events.groupby('day').size().tolist()==[91,23,105,57,40,74,61,38]
    assert events.day.ne(14).sum()==449 and (~events.fid.isin([4,27,28]) & events.day.ne(14)).sum()==415
    return events,labels,errors


def prefix(top,t):
    return {key:{field:v[:i] for field,v in data.items()} for key,data in top.items()
            for i in [r.stamp(data).searchsorted(t)]}


def history(top,t,start,sign):
    # No right endpoint of a future gap can affect admission.
    d = prefix(top,t)
    wt = r.stamp(d[r.WING])
    chi = d[r.WING]['phase_rad'].astype(float)
    valid = (d[r.WING]['phase_valid']>.5)&(chi>=0)&(chi<2*np.pi)
    info = dict(fallback=0,pairs=np.nan,age_us=t-wt[-1] if len(wt) else np.nan)
    def fail(reason):
        return reason,info,None,None
    if not len(wt) or not valid[-1] or t-wt[-1]>30000:
        return fail('current_phase')
    f,ok,alt = r.frequency(d,np.array([t]))
    info['fallback'] = int(alt[0])
    if not ok[0]:
        return fail('frequency')
    a,b = t-1200000,t-200000
    if a<start:
        return fail('segment')
    boundary = max([start]+[right for _,right in cycle.breaks(d)])
    if a<boundary:
        return fail('native_break')
    _,broken,_ = cycle.clock(wt,chi,valid)
    boundary = max(boundary,wt[np.flatnonzero(broken)[-1]])
    if a<boundary:
        return fail('phase_break')
    gyro = d[r.RATE]
    ts = r.stamp(gyro)
    ix = np.arange(*ts.searchsorted([a,b]))
    phase,good,pt = r.phase(d,ts[ix],30000)
    sample = gyro['timestamp_sample'][ix]
    p = gyro['xyz[0]'][ix].astype(float)*sign
    keep = good&(pt>=boundary)&(sample>0)&(sample<=ts[ix])&np.isfinite(p)
    ix,p,phase = ix[keep],p[keep],phase[keep]
    u = ts[ix]
    info['pairs'] = len(u)
    if len(u)<50 or np.diff(np.r_[a,u,b]).max()>50000:
        return fail('pairs')
    bins = (u-a)//50000
    count = np.bincount(bins,minlength=20)
    if not count.all():
        return fail('empty_bin')
    dt = (u-t)*1e-6
    ab = []
    for angle in [2*np.pi*f[0]*dt,phase-chi[-1]]:
        X = np.column_stack([np.ones(len(u)),dt,np.sin(angle),np.cos(angle)])
        coef,_,rank,_ = np.linalg.lstsq(X,p,rcond=None)
        if rank!=4 or not np.isfinite(coef).all():
            return fail('fit')
        ab.extend(coef[-2:])
    values = np.r_[f[0],np.sin(chi[-1]),np.cos(chi[-1]),(t-wt[-1])*1e-6,
                   np.bincount(bins,weights=p)/count,ab]
    return 'kept',info,dict(zip(H[len(Z):]+P,values,strict=True)),ix


def main():
    OUT.mkdir(exist_ok=True)
    LOCAL.mkdir(mode=0o700,exist_ok=True)
    reg = yaml.safe_load((rec.ROOT/'configs/data/trajectory_dataset_registry.yaml').read_text())
    assert rec.ID=='trajectory_v3_september_expanded'
    entry = reg['datasets'][rec.ID]
    records = list(rec.flights())  # verifies manifest, train parquet and each whitelisted log
    m = json.loads((rec.DATA/entry['manifest_path']).read_text())
    mapping = pd.read_csv(r.OUT/'flights.csv').set_index('log_id',verify_integrity=True)
    assert len(records)==41 and set(mapping.index)==set(m['split_contract']['assignments']['train'])
    assert {pd.Timestamp(row[0]).day for row in records}==set(r.DAYS)
    blocks = study.prepare(records)
    events,labels,errors = recover(blocks,mapping)
    rows,audit,first = [],[],{}
    for date,name,frame,info,_ in records:
        meta = mapping.loc[name]
        assert meta.sha256==m['source']['ulog_sha256'][name] and meta.fw==info['fw']
        if meta.flight==26:
            continue
        path = next(Path(root)/name for root in m['source']['roots'] if (Path(root)/name).is_file())
        log = r.ULog(str(path),message_name_filter_list=NATIVE)
        top = {x.name:x.data for x in log.data_list if x.multi_id==0}
        starts = {seg.t.iat[0]+200000:seg.t.iat[0] for seg in rec.segments(frame)}
        group = events[events.flight==name]
        for row in group.itertuples():
            block = blocks[row.block]
            start = starts[block.t[0]]
            status,stats,x,ix = history(top,row.us,start,row.sign)
            audit.append(dict(origin=row.Index,status=status,**stats))
            if status=='kept':
                rows.append(dict(origin=row.Index,**x))
                if row.day in DAYS and row.Index<first.get(row.day,np.inf):
                    first[row.day] = row.Index
                    with (LOCAL/f'{row.day}.pkl').open('wb') as file:
                        pickle.dump((top,start,block.x[:row.k+1],block.t[:row.k+1],ix),file)
        print(meta.flight,len(group),flush=True)
    counts = events.join(pd.DataFrame(audit).set_index('origin'),validate='1:1')
    assert counts.status.notna().all()
    counts.to_parquet(LOCAL/'admission.parquet')
    common = events.join(pd.DataFrame(rows).set_index('origin'),how='inner',validate='1:1').sort_index()
    assert common.index.equals(counts.index[counts.status=='kept'])
    common.join(labels).to_parquet(LOCAL/'events.parquet')
    def coverage(sub):
        ok = sub[sub.status=='kept']
        result = dict(candidate=len(sub),flights=sub.fid.nunique(),kept_flights=ok.fid.nunique(),
                      mode3=sum(ok['mode']==3),mode15=sum(ok['mode']==15),positive=sum(ok.sign==1),
                      negative=sum(ok.sign==-1),fallback=sub.fallback.sum())
        for key in REASONS:
            result[key] = (sub.status==key).sum()
        if len(ok):
            for key in ['age_us','pairs']:
                for q in [5,50,95]:
                    result[key+str(q)] = np.percentile(ok[key],q)
        return result
    pd.DataFrame([dict(day=d,**coverage(s)) for d,s in counts.groupby('day')]).to_csv(OUT/'coverage.csv',index=False)
    pd.DataFrame([dict(day=v.day,fid=v.flight,fw=v.fw,**coverage(counts[counts.fid==v.flight]))
                  for v in mapping.itertuples() if v.flight!=26]).to_csv(OUT/'retention.csv',index=False)
    identity = dict(dataset=rec.ID,manifest=entry['manifest_sha256'],train=m['artifact_sha256']['samples_train.parquet'],
                    logs=len(records),retained=523,incomplete=22,complete=501,excluded=26,errors=errors)
    (OUT/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')


if __name__=='__main__':
    main()
