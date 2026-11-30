"""Build paired windows from the registered native clocks and archived control-window IDs."""
import collections
import sys
import json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from common import ROOT, CACHE, OUT, TAPES, HISTORY, TASKS, registry, mean_cycle, ranges, dump
sys.path.insert(0,str(ROOT/"experiments/controlled_slow_fast_v1"))
from controls import native_controls

CONTROLS = ["control_flap_motor_normalized","control_left_elevon_normalized","control_right_elevon_normalized","control_rudder_normalized"]
ATT = ["attitude_q_"+k for k in "wxyz"]
VEL = ["target_velocity_ned_m_s_"+k for k in "xyz"]
SAMPLE = ["flight_id","state_measurement_us","state_publication_us","valid_core","segment_id","review","excluded","firmware_verified","provenance_review",*VEL,*ATT,*CONTROLS]
MIN_OBS = 4

def clocks(encoder, ratio):
    enc = encoder[encoder.in_reviewed_flight]
    t = enc.timestamp_us.to_numpy()*1e-6
    av = enc.availability_us.to_numpy()*1e-6
    rev = enc.total_count.to_numpy(dtype=float)/(4096*ratio)
    cuts = np.flatnonzero((np.diff(t)>.05)|(np.diff(t)<=0)|(np.diff(rev)<=0)|(np.diff(rev)>.5))+1
    period = np.full(len(t),np.nan)
    for ix in np.split(np.arange(len(t)),cuts):
        if len(ix)<4: continue
        old = np.interp(rev[ix]-1,rev[ix],t[ix],left=np.nan)
        period[ix] = t[ix]-old
    return t,av,rev,period

def native(t,pub,x,clock,segment_left):
    et,av,rev,period = clock
    i = np.maximum(0,av.searchsorted(t,"right")-1)
    dur = period[i]
    left = t-dur
    safe_left = np.where(np.isfinite(left),left,t)
    count = np.arange(len(t))-t.searchsorted(safe_left,"left")+1
    good = (av[i]<=t)&(t-et[i]<=.05)&(et[i]-dur>=segment_left)&(count>=MIN_OBS)&(dur>=.06)&(dur<=.6)&(left>=t[0])
    avg = mean_cycle(t,x,safe_left)
    avg[~good] = np.nan
    # Offline phase for decomposition and injections only. Never exported to model tensors.
    phi = 2*np.pi*np.interp(t,et,rev)
    return dict(t=t,pub=pub,raw=x,avg=avg,left=left,phi=phi,good=good)

def split_data(split,root,meta,*,history_dir=HISTORY,tape_dir=TAPES,cache_dir=None,output_dir=None,track_exclusions=False):
    samples=pd.read_parquet(root/f"samples_{split}.parquet",columns=SAMPLE)
    gyro=pd.read_parquet(root/f"native_vehicle_angular_velocity_{split}.parquet")
    encoder=pd.read_parquet(root/f"native_encoder_count_{split}.parquet")
    historic=pd.read_parquet(history_dir/f"{split}_windows.parquet").set_index("window_id")
    ids=pd.read_parquet(tape_dir/f"{split}_ids.parquet")
    windows=ids.join(historic,on="window_id",validate="one_to_one")
    assert windows.flight_id.notna().all() and windows.window_id.is_unique
    win_contract=pd.read_parquet(root/f"windows_{split}.parquet",columns=["window_id","flight_id","decision_us","segment_id","support_end_us","review"],filters=[("history_us","==",500000),("horizon_us","==",2000000)])
    windows=windows.merge(win_contract,on=["window_id","flight_id","decision_us"],how="left",validate="one_to_one")
    assert windows.segment_id.notna().all()
    motors,servos=[pd.read_parquet(root/f"native_actuator_{k}_{split}.parquet").groupby("flight_id") for k in ("motors","servos")]
    target=(cache_dir or CACHE)/split
    target.mkdir(parents=True,exist_ok=True)
    data=collections.defaultdict(list)
    coverage=[]; identities=[]; traces=[]; qis=[]; decisions={}
    gy=gyro.groupby("flight_id"); enc=encoder.groupby("flight_id")
    for flight,s in samples.groupby("flight_id",sort=False):
        m=meta[flight]; group=m["sampling_group"]
        wf=windows[windows.flight_id==flight]
        eligible=wf.loc[~wf.review].iloc[::5]
        if track_exclusions:
            decisions.update({i:"review_or_fixed_stride" for i in wf.index})
            reason="firmware" if not m["firmware_verified"] else ("sampling_group" if group!="main_50hz" else "continuous_native_support")
            decisions.update({i:reason for i in eligible.index})
        info=dict(flight=flight,split=split,group=group,cache_windows=len(wf),candidates=len(eligible),admitted=0,segments=0,valid_v=0,valid_w=0,native_v=0,native_w=0)
        coverage.append(info)
        if not m["firmware_verified"] or wf.empty: continue
        clock=clocks(enc.get_group(flight),m["transmission_ratio"])
        g=gy.get_group(flight)
        g=g[g.in_reviewed_flight]
        gt=g.timestamp_sample_us.to_numpy()*1e-6; gp=g.timestamp_us.to_numpy()*1e-6
        gx=g[[f"xyz[{i}]" for i in range(3)]].to_numpy()
        st=s.state_measurement_us.to_numpy()*1e-6
        sp=s.state_publication_us.to_numpy()*1e-6
        sx=s[VEL].to_numpy()
        ss=s.segment_id.to_numpy()
        ok=(s.valid_core&~s.review&~s.excluded&s.firmware_verified&~s.provenance_review).to_numpy()
        ctrl=s[CONTROLS].to_numpy()
        orientation=s[ATT].to_numpy()
        ct,cu,streams=native_controls(motors.get_group(flight),servos.get_group(flight))
        for a,b in ranges(ok):
            for si in np.split(np.arange(a,b),np.flatnonzero(np.diff(ss[a:b])!=0)+1):
                if len(si)<5 or st[si[-1]]-st[si[0]]<.6: continue
                gi=np.flatnonzero((gt>=st[si[0]])&(gt<=st[si[-1]]))
                if len(gi)<5:continue
                # Split at any gyro packet gap, invalid row or publication-clock reversal.
                gyro_ok=np.isfinite(gx[gi]).all(1)&(gp[gi]>=gt[gi])
                for ga,gb in ranges(gyro_ok):
                    for gj in np.split(gi[ga:gb],np.flatnonzero((np.diff(gt[gi[ga:gb]])>.04)|(np.diff(gt[gi[ga:gb]])<=0)|(np.diff(gp[gi[ga:gb]])<0))+1):
                        if len(gj)<5:continue
                        guard=st[si[0]] if gj[0]==gi[0] else gt[gj[0]]
                        # Source rate class is recorded even when velocity cannot resolve one cycle.
                        V=native(st[si],sp[si],sx[si],clock,st[si[0]])
                        W=native(gt[gj],gp[gj],gx[gj],clock,guard)
                        info["native_w"]+=len(gj);info["valid_w"]+=int(W["good"].sum())
                        if gj[0]==gi[0]:
                            info["native_v"]+=len(si);info["valid_v"]+=int(V["good"].sum())
                        if not V["good"].any() or not W["good"].any():continue
                        # Sparse velocity clocks cannot support a claim about within-beat motion.
                        if group!="main_50hz":continue
                        window_group=eligible[(eligible.segment_id==ss[si[0]]) & (eligible.decision_us*1e-6>=max(V["t"][0],W["t"][0])+.4) & (eligible.decision_us*1e-6+2<=min(V["t"][-1],W["t"][-1]))]
                        if window_group.empty:continue
                        key=f"s{len(traces):05d}"
                        accepted=0
                        for row in window_group.itertuples():
                            dec=row.decision_us*1e-6
                            if row.support_end_us<row.decision_us+2000000-12000:
                                if track_exclusions:decisions[row.Index]="future_support"
                                continue
                            hist_t=dec+np.arange(-20,1)*.02
                            hi=[]; train=[]; valid=True
                            for ch in (V,W):
                                t=ch["t"];pub=ch["pub"]
                                ix=pub.searchsorted(hist_t+1e-12,"right")-1
                                hi.append(ix)
                                j=t.searchsorted(dec+2,"right")
                                last=t.searchsorted(dec,"right")-1
                                if ix[0]<0 or j>=len(t) or last!=ix[-1] or np.max(hist_t-t[ix])>.05 or not ch["good"][ix[0]:j].all():
                                    valid=False;break
                                # Check both registered endpoint tolerances on each channel.
                                for horizon in (.2,.5,1,2):
                                    tt=t[last+1:j]-dec
                                    if not len(tt) or min(abs(tt-horizon))>.012:valid=False;break
                                if not valid:break
                                iy=np.arange(last+1,t.searchsorted(dec+.5,"right"))
                                train.append((t[iy]-dec,ch["raw"][iy],ch["avg"][iy]))
                            if not valid:
                                if track_exclusions:decisions[row.Index]="native_history_average_or_endpoint"
                                continue
                            ci=sp.searchsorted(hist_t+1e-12,"right")-1
                            if ci[0]<si[0] or ci[-1]>si[-1]:
                                if track_exclusions:decisions[row.Index]="attitude_control_history"
                                continue
                            att=Rotation.from_quat(orientation[ci][:,[1,2,3,0]]).as_matrix()[:,:,[0,2]].reshape(21,6)
                            for task in TASKS:
                                h=np.column_stack([ch[task.lower()][ix] for ch,ix in zip((V,W),hi)]+[ctrl[ci],att])
                                data["h"+task].append(h.astype("f"))
                            edges=row.decision_us+20000*np.arange(101)
                            idx=ct.searchsorted(edges,"right")-1
                            commands=cu[idx[:-1]]
                            assert np.isfinite(commands).all() and np.max(abs(commands))<1.00001
                            data["u"].append(commands.astype("f"))
                            qis.append(train)
                            identities.append(dict(flight=flight,window=row.window_id,trace=key,decision_us=row.decision_us,source_row=row.Index))
                            if track_exclusions:decisions[row.Index]="admitted"
                            accepted+=1
                        if accepted:
                            arrays={k+suffix:v for ch,suffix in ((V,"v"),(W,"w")) for k,v in ch.items()}
                            np.savez_compressed(target/(key+".npz"),**arrays)
                            traces.append(key);info["segments"]+=1;info["admitted"]+=accepted
        if len(coverage)%15==0:print(split,len(coverage),len(identities),flush=True)
    n=len(identities)
    destination=output_dir or OUT
    pd.DataFrame(coverage).to_csv(destination/f"coverage_{split}.csv",index=False)
    if track_exclusions:
        status=windows[["flight_id","window_id"]].assign(disposition=pd.Series(decisions,dtype="object"))
        assert status.disposition.notna().all()
        status.to_parquet(destination/f"window_disposition_{split}.parquet",index=False)
    if not n:
        pd.DataFrame(columns=["flight","window","trace","decision_us","source_row"]).to_parquet(target/"windows.parquet",index=False)
        return
    for i,suffix in enumerate("vw"):
        size=max(len(q[i][0]) for q in qis)
        time=np.zeros((n,size),"f"); mask=np.zeros_like(time,dtype=bool)
        raw=np.zeros((n,size,3),"f");avg=np.zeros_like(raw)
        for j,q in enumerate(qis):
            t,x,y=q[i];k=len(t);time[j,:k]=t;mask[j,:k]=True;raw[j,:k]=x;avg[j,:k]=y
        data.update({"t"+suffix:time,"m"+suffix:mask,"RAW"+suffix:raw,"AVG"+suffix:avg})
    for k,x in data.items():np.save(target/(k+".npy"),np.asarray(x))
    pd.DataFrame(identities).to_parquet(target/"windows.parquet",index=False)
    print(split,n,len(traces),flush=True)

def main():
    key,d=registry("velocity_rate"); ckey,cd=registry("canonical")
    m={x["flight_id"]:x for x in json.loads((d/"flight_provenance.json").read_text()) if x["split"] in ("train","validation")}
    logs=set().union(*(set(pd.read_csv(cd/f"{s}_logs.csv").log_id) for s in ("train","val")))
    native_logs={__import__("pathlib").Path(x["log_path"]).stem for x in m.values()}
    CACHE.mkdir(parents=True,exist_ok=True)
    dump(OUT/"datasets.json",dict(native=key,canonical=ckey,native_dev_logs=len(native_logs),canonical_dev_logs=len(logs),matching_log_names=sorted(native_logs&logs),source=str(d),counts_per_motor_revolution=4096,ratio="per-flight FLAP_RATIO"))
    for split in ("validation","train"):split_data(split,d,m)

if __name__=="__main__": main()
