"""Native message joins and pre-origin motion for E18 only."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import e16_records as r
import e17_influence as old

OUT = Path(__file__).resolve().parent/'diagnostics_e18'
LOCAL = Path.home()/'fwav00-e18'
TERMS, TORQUE = 'rate_ctrl_terms','vehicle_torque_setpoint'
AUX = ['vehicle_rates_setpoint','rate_ctrl_status','control_allocator_status','actuator_outputs']
TOPICS = [r.SERVO,r.RATE,r.WING,r.STATUS,TERMS,TORQUE,*AUX]
BASE = 'c9e90f14c81839804dc72821ce13586446e25dcb'


def frozen():
    g,l,_,info = old.inputs()
    for path in ['diagnostics_e16/firmware.csv']+['diagnostics_e17/'+f for f in
            ['config.json','predictions.parquet','slopes.csv','projection.csv']]:
        obj = old.git('rev-parse',BASE+':fwav00/'+path)
        assert old.git('hash-object',str(OUT.parent/path)) == obj
        info['input_blobs'][path] = obj
    return g,l,info['input_blobs']


def firmware(fw):
    def git(*args):
        return subprocess.check_output(['git','-C',str(r.PX4),*args],text=True)
    paths = ['msg/RateCtrlTerms.msg','src/lib/rate_control/rate_control.cpp',
             'src/modules/fw_rate_control/FixedwingRateControl.cpp']
    msg,lib,ctrl = [git('show',fw+':'+p) for p in paths]
    assert all(s in msg for s in ['timestamp_sample','p_term','i_term','d_term','ff_term','output'])
    assert '_gain_p.emult(rate_error)' in lib and '_gain_d.emult(angular_accel)' in lib
    assert ctrl.index('_rate_ctrl_terms_pub.publish') < ctrl.index('_gain_compression.update') < ctrl.index('_vehicle_torque_setpoint_pub.publish')
    assert all(s in ctrl for s in ['_param_fw_rr_p','xyz_derivative','gain_ff / _airspeed_scaling','is_vtol_tailsitter'])
    return dict(firmware=fw, **{Path(p).name:git('rev-parse',fw+':'+p).strip() for p in paths},
                path='transfer' if 'composeRawRoll' in ctrl else 'fixed' if '_fixed_b0' in ctrl else 'base')


def periodic(top,g):
    gyro = top[r.RATE]
    t = r.stamp(gyro)
    chi,ok,pt = r.phase(top,t,30000)
    ok &= (gyro['timestamp_sample']<=t)
    design = np.column_stack((np.ones(len(t)),t*1e-6,np.sin(chi),np.cos(chi)))
    result = np.full((len(g),2),np.nan)
    for j,(end,start) in enumerate(zip(g.t,g['sub'])):
        a,b = end-1200000,end-200000
        lo,hi = t.searchsorted([a,b])
        ix = np.flatnonzero(ok[lo:hi] & (pt[lo:hi]>=start))+lo
        if len(ix)<50 or max(np.diff(np.r_[a,t[ix],b]))>50000:
            continue
        X = design[ix]
        X[:,1] = (t[ix]-end)*1e-6
        y = gyro['xyz[0]'][ix]
        if np.isfinite(y).all():
            coef,_,rank,_ = np.linalg.lstsq(X,y,rcond=None)
            if rank==4:
                result[j] = coef[2:]
    return result


def endpoints(top,g,pars,audit):
    servo = top[r.SERVO]
    ii = g.servo_i.to_numpy()
    i = np.column_stack([ii-1,ii]).ravel()
    t = r.stamp(servo)[i]
    sample = servo['timestamp_sample'][i].astype('i8')
    np.testing.assert_array_equal(t.reshape(-1,2),g[['D_prev_t','t']])
    np.testing.assert_array_equal(sample[1::2],g.servo_sample)
    match = sample>0
    stamps,fields = [],[]
    for key in (r.RATE,TERMS,TORQUE,r.SERVO):
        d = top[key]
        s = pd.Index(d['timestamp_sample'])
        loc = pd.Series(np.arange(len(s)),index=s)
        ix = loc[~s.duplicated(keep=False)].reindex(sample).fillna(-1).to_numpy(int)
        audit[key+"_nonunique_or_absent"] = sum(ix<0)
        match &= ix>=0
        if key==r.SERVO:
            match &= ix==i
        stamps.append(r.stamp(d)[ix])
        fields.append({k:v[ix].astype(float) for k,v in d.items()})
    gyro,terms,tau,_ = fields
    a,b,c,_ = stamps
    order = (sample<=a)&(a<=b)&(b<=c)&(c<=t)
    P,I,D,FF,O = [terms[k+'[0]'] for k in ('p_term','i_term','d_term','ff_term','output')]
    kp,kd = pars['FW_RR_P'],pars['FW_RR_D']
    fp = -kp*gyro['xyz[0]']
    torque = tau['xyz[0]']
    left,right = r.matrix(servo,'control',2)[i].T
    diff = (left-right)/2
    np.testing.assert_array_equal(diff.reshape(-1,2),g[['D','D_now']])
    total = P+I+D+FF
    deriv = -kd*gyro['xyz_derivative[0]']
    vals = dict(R=P-fp+FF,Fp=fp,Fd=D,I=I,L=torque-O,A=diff+torque/1.1,
                rounding=O-total,reference=P-fp,FF=FF)
    finite = np.isfinite(np.column_stack([*vals.values(),deriv])).all(axis=1)
    edge = np.maximum.reduce([abs(left),abs(right),abs(torque)])>=.999999
    def close(x,y):
        return abs(x-y)<=1e-5*np.maximum(1,np.maximum(abs(x),abs(y)))
    passed = close(total,O)&close(D,deriv)&(abs(1.1*diff+torque)<=1e-5)
    ready = match&order&finite
    good = ready&~edge&passed
    audit.update(ends=len(i),unmatched=sum(~match),order_fail=sum(match&~order),
                 missing=sum(match&order&~finite),edge=sum(ready&edge),failed=sum(ready&~edge&~passed),
                 max_sum=max(abs(total[ready]-O[ready])),max_D=max(abs(deriv[ready]-D[ready])),
                 max_alloc=max(abs((1.1*diff+torque)[ready&~edge])))
    def age(key,x,valid):
        audit[key+'_missing'] = sum(good&~valid)
        if (good&valid).any():
            audit[key+'_median_us'],audit[key+'_max_us'] = np.percentile(x[good&valid],[50,100])
    for name,ts in zip(['sample','gyro','terms','torque'],[sample,a,b,c]):
        age(name,t-ts,good)
    for key in AUX:
        d = top[key]
        ts = r.stamp(d)
        bound = b if key==AUX[0] else c if key==AUX[1] else t
        ix = ts.searchsorted(bound,side='right')-1
        valid = ix>=0
        age(key,t-ts[ix],valid)
        audit[key+'_ties'] = sum(good&(bound==ts[ix]))
        if key==AUX[0]:
            audit['sp_disagree'] = sum(good&valid&~close(P,kp*(d['roll'][ix]-gyro['xyz[0]'])))
            audit["sp_implied_max"] = max(abs((P/kp+gyro["xyz[0]"])[good]))
        if key==AUX[1]:
            same = good&valid&(ts[ix]>=b)&(ts.searchsorted(b)==ix)
            audit['status_unique'] = sum(same)
            if "rollspeed_error" in d:
                audit["status_P_max"] = max(abs((P-kp*d["rollspeed_error"][ix])[same]))
            if 'flap_slow_applied_torque' in d and same.any():
                slow = d['flap_slow_applied_torque'][ix]
                base = d['flap_slow_roll_baseline'][ix]
                if 'flap_b2b_g_current' in d:
                    gain = d['flap_b2b_g_current'][ix]
                    base = gain*O
                    audit['transfer_max'] = max(abs((gain*d['flap_b2b_transferred_raw'][ix]-slow)[same]))
                audit['post_max'] = max(abs((np.clip(base+slow,-1,1)-torque)[same]))
        if key==AUX[2]:
            audit['allocator_unachieved'] = sum(good&valid&(d['torque_setpoint_achieved'][ix]==0))
        if key==AUX[3]:
            audit['output_invalid'] = sum(good&valid&~np.isfinite(d['output[0]'][ix]+d['output[1]'][ix]))
    out = pd.DataFrame({k:x[1::2]-x[::2] for k,x in vals.items()},index=g.index)
    out['chain'] = good[::2]&good[1::2]&(sample[1::2]>sample[::2])
    return out


def main():
    LOCAL.mkdir(exist_ok=True,mode=0o700)
    OUT.mkdir(exist_ok=True)
    g,l,_ = frozen()
    flights = pd.read_csv(r.OUT/'flights.csv').set_index('flight')
    fw = pd.read_csv(r.OUT/'firmware.csv')
    versions = pd.DataFrame([firmware(h) for h in fw.firmware.unique()])
    assert len(versions)==7 and versions['RateCtrlTerms.msg'].nunique()==1
    versions.to_csv(OUT/'firmware.csv',index=False)
    previous = r.OUT
    r.OUT = OUT
    try:
        rows,m = r.resolve()
    finally:
        r.OUT = previous
    audits,frames,seen = [],[],set()
    for f,name in enumerate(sorted(rows.log_id.unique())):
        rec = flights.loc[f]
        assert rec.log_id==name and rec.sha256==m['source']['ulog_sha256'][name]
        path = next(Path(root)/name for root in m['source']['roots'] if (Path(root)/name).is_file())
        r.rec.verify(path,rec.sha256)
        u = r.ULog(str(path),message_name_filter_list=TOPICS)
        assert u.msg_info_dict['ver_sw']==rec.firmware and not u.changed_parameters
        top = {d.name:d.data for d in u.data_list if d.multi_id==0}
        assert not top[r.STATUS]['is_vtol_tailsitter'].any()
        sel = g[l.common & (g.flight==f) & (g.flight!=26)]
        if sel.empty:
            continue
        pars = u.initial_parameters
        audit = dict(flight=f,fw=rec.fw,day=rec.day,**{k:pars.get(k) for k in
            'FW_RR_P FW_RR_I FW_RR_D FW_RR_FF FW_GC_EN FW_ARSP_SCALE_EN TRIM_ROLL FW_DTRIM_R_VMIN FW_DTRIM_R_VMAX FLAP_SLOW_EN'.split()})
        x = endpoints(top,sel,pars,audit)
        x[['a','b']] = periodic(top,sel)
        audits.append(audit)
        frames.append(x)
        if rec.fw not in seen:
            import pickle
            with (LOCAL/(rec.fw+'.pkl')).open('wb') as file:
                pickle.dump((top,pars,sel[x.chain & x.a.notna()].iloc[:3]),file)
            seen.add(rec.fw)
        print(f,len(sel),x.chain.sum(),audit['failed'],audit.get('post_max'),flush=True)
    pd.concat(frames).rename_axis('row').to_parquet(LOCAL/'native.parquet')
    pd.DataFrame(audits).to_csv(OUT/'timing.csv',index=False)


if __name__=='__main__':
    main()
