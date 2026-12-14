"""E16 train-only native joins. Run before e16_effectiveness.py or via its main."""
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyulog import ULog

import records as rec

OUT = Path(__file__).resolve().parent / "diagnostics_e16"
DAYS = (6, 11, 12, 13, 14, 15, 16, 18)
SERVO, MOTOR, RATE, ATT = "actuator_servos", "actuator_motors", "vehicle_angular_velocity", "vehicle_attitude"
WING, FREQ, STATUS = "wing_phase", "flap_frequency", "vehicle_status"
SP, AIR, LOCAL = rec.SP, rec.AIR, rec.LOCAL
CORE = [LOCAL, ATT, RATE, SERVO, MOTOR, SP, AIR, WING, FREQ, STATUS]
OTHER = ["vehicle_control_mode", "manual_control_setpoint", "vehicle_rates_setpoint",
         "vehicle_torque_setpoint", "vehicle_thrust_setpoint", "actuator_outputs", "rate_ctrl_terms",
         "rate_ctrl_status", "control_allocator_status", "fixed_wing_lateral_setpoint",
         "fixed_wing_longitudinal_setpoint", "position_setpoint_triplet", "navigator_mission_item",
         "mission_result", "autotune_attitude_control_status", "flap_b2b_adaptive",
         "flap_aug_shadow", "flap_aug_v4_shadow", "offboard_control_mode"]
MARKER = re.compile("chirp|sysid|excit|multisin|dither|inject|sweep|doublet|prbs|test_input", re.I)
HISTORY = "p q r phi theta V climb f D C R M bank elev thrust".split()
Z = [s+lag for lag in ("", "_100", "_200") for s in HISTORY]+[
    "C_now", "R_now", "dt", "V2", "sin1", "cos1", "sin2", "cos2"]
K = "V2 phi theta f sin1 cos1 sin2 cos2".split()
QUERY = "V phi theta p q r f sin1 cos1 bank D C_now R_now M G_N".split()
PX4 = Path("/home/zn/PX4-Autopilot")


def resolve():
    registry = yaml.safe_load((rec.ROOT/"configs/data/trajectory_dataset_registry.yaml").read_text())
    assert rec.ID == "trajectory_v3_september_expanded"
    entry = registry["datasets"][rec.ID]
    path = rec.DATA/entry["manifest_path"]
    rec.verify(path, entry["manifest_sha256"])
    m = json.loads(path.read_text())
    parts = m["split_contract"]["assignments"]
    names = parts["train"]
    assert m["dataset_id"] == rec.ID and len(names) == len(set(names)) == 41
    assert len(set().union(*parts.values())) == sum(map(len, parts.values()))
    assert all(int(re.search(r"2026-9-(\d+)-", n)[1]) in DAYS for n in names)
    item = "samples_train.parquet"
    rec.verify(path.parent/item, m["artifact_sha256"][item])
    rows = pd.read_parquet(path.parent/item)
    assert set(rows.split) == {"train"} and set(rows.log_id) == set(names)
    assert set(pd.to_datetime(rows.flight_date).dt.day) == set(DAYS)
    assert rows.valid_core.sum() == m["partitions"]["train"]["valid_rows"]
    identity = dict(dataset=rec.ID, manifest_sha256=entry["manifest_sha256"],
                    train_sha256=m["artifact_sha256"][item], days=DAYS, flights=len(names),
                    phase=m["phase_contract"], frequency=m["frequency_contract"],
                    core=int(rows.valid_core.sum()), split_disjoint=True)
    (OUT/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
    return rows, m


def stamp(d):
    return d["timestamp"].astype("i8")


def matrix(d, key, n):
    return np.column_stack([d[f"{key}[{j}]"] for j in range(n)]).astype(float)


def idx(d, query, limit, *, inclusive=False):
    ts = stamp(d)
    ix = ts.searchsorted(query, side="right" if inclusive else "left")-1
    ok = (ix >= 0) & (query-ts[ix] <= limit)
    ix = ix.clip(0)
    if "timestamp_sample" in d:
        sample = d["timestamp_sample"][ix].astype("i8")
        ok &= (sample == 0) | ((sample <= ts[ix]) & (sample > 0))
    return ix, ok


def frequency(top, t, inclusive=False):
    v, ok = idx(top[WING], t, 100000, inclusive=inclusive)
    f = top[WING]["flap_frequency_hz"][v].astype(float)
    ok &= np.isfinite(f)
    alt, good = idx(top[FREQ], t, 100000, inclusive=inclusive)
    fallback = ~ok & good
    f[fallback] = top[FREQ]["frequency_hz"][alt[fallback]]
    return f, (ok | fallback) & (f > .5) & (f < 20), fallback


def phase(top, t, limit, inclusive=False):
    d = top[WING]
    i, good = idx(d, t, limit, inclusive=inclusive)
    chi = d["phase_rad"][i].astype(float)
    return chi, good & (d["phase_valid"][i] > .5) & (chi >= 0) & (chi < 2*np.pi), stamp(d)[i]


def frame_and_check(f, top):
    t = f.timestamp_us.to_numpy("i8")
    assert np.all(np.diff(t)>0) and np.array_equal(t, stamp(top[LOCAL]))
    core = f.valid_core.to_numpy() & (f.segment_id.to_numpy() >= 0)
    assert not np.any(f.reset_boundary.to_numpy() & core)
    def verify(actual, expected, mask=core):
        np.testing.assert_allclose(actual[mask], expected[mask], rtol=0, atol=1e-9, equal_nan=False)
    for topic, fields, cols in (
        (SERVO, matrix(top[SERVO], "control", 3), ["control_"+n+"_normalized"
                                                   for n in ("left_elevon","right_elevon","rudder")]),
        (MOTOR, matrix(top[MOTOR], "control", 1), ["control_flap_motor_normalized"]),
        (RATE, matrix(top[RATE], "xyz", 3), ["angular_velocity_body_rad_s_"+c for c in "xyz"]),
        (STATUS, top[STATUS]["nav_state"][:, None], ["nav_state"])):
        i, _ = rec.latest(t, stamp(top[topic]))
        verify(fields[i], f[cols].to_numpy())
    chi, valid, source = phase(top, t, 100000, True)
    np.testing.assert_array_equal(valid, f.valid_logged_phase.to_numpy())
    np.testing.assert_array_equal(np.where(source>t,-1,source), f.phase_source_timestamp_us.to_numpy())
    verify(chi, f.logged_flap_phase_rad.to_numpy(), valid)
    freq, good, _ = frequency(top, t, True)
    verify(freq, f.flap_frequency_hz.to_numpy())
    assert good[core].all()
    a, sp = top[AIR], top[SP]
    ai, aa = rec.latest(t, stamp(a))
    ri, ra = rec.latest(t, stamp(sp))
    v = f.true_airspeed_m_s.to_numpy()
    np.testing.assert_allclose(v[core], a["true_airspeed_m_s"][ai][core], equal_nan=True)
    roll, pitch, _ = rec.angles(matrix(sp, "q_d", 4)[ri])
    thrust = sp["thrust_body[0]"][ri]
    valid = (core & (ra <= 60000) & (aa <= 125000) & (a["airspeed_source"][ai] == 1)
             & np.isfinite(roll+pitch+thrust+v) & (v>0) & (v<=30) & (thrust>=0) & (thrust<=1)
             & (sp["thrust_body[1]"][ri]==0) & (sp["thrust_body[2]"][ri]==0))
    return pd.DataFrame(dict(t=t, segment=f.segment_id.to_numpy(), mode=f.nav_state.to_numpy(),
                             valid=valid, speed=v, vn=f.velocity_ned_m_s_x.to_numpy(),
                             ve=f.velocity_ned_m_s_y.to_numpy()))


def firmware(fw, tables):
    paths = ["src/modules/control_allocator/ControlAllocator.cpp",
             "src/modules/control_allocator/VehicleActuatorEffectiveness/ActuatorEffectivenessControlSurfaces.cpp",
             "src/modules/control_allocator/VehicleActuatorEffectiveness/ActuatorEffectivenessControlSurfaces.hpp",
             "src/modules/control_allocator/VehicleActuatorEffectiveness/ActuatorEffectivenessFixedWing.cpp",
             "src/lib/control_allocation/control_allocation/ControlAllocationPseudoInverse.cpp",
             "src/lib/mixer_module/output_functions.yaml", "src/modules/fw_att_control/FixedwingAttitudeControl.cpp",
             "src/modules/fw_rate_control/FixedwingRateControl.cpp",
             "src/modules/fw_lateral_longitudinal_control/FwLateralLongitudinalControl.cpp",
             "src/modules/fw_mode_manager/FixedWingModeManager.cpp"]
    tree = subprocess.check_output(["git","-C",str(PX4),"ls-tree","-r",fw,"--",*paths],text=True)
    blobs = {line.split()[3]:line.split()[2] for line in tree.splitlines()}
    assert set(paths)==set(blobs)
    tables["firmware"].extend(dict(firmware=fw, path=path, blob=blobs[path]) for path in paths)


def audit(log, top, f, key, sha, tables, ratio):
    pars = log.initial_parameters
    expected = dict(CA_AIRFRAME=1, CA_SV_CS_COUNT=3, CA_ROTOR_COUNT=1, PWM_MAIN_REV=17, FLAP_RATIO=ratio,
                    PWM_MAIN_FUNC1=201, PWM_MAIN_FUNC2=202, PWM_MAIN_FUNC3=101, PWM_MAIN_FUNC5=203)
    for j, (kind, roll, pitch, yaw) in enumerate(((5,-.55,1,0),(6,.55,1,0),(4,0,0,1))):
        for field, value in zip(("TYPE","TRQ_R","TRQ_P","TRQ_Y","TRIM","FLAP","SPOIL"),
                                (kind,roll,pitch,yaw,0,0,0)):
            expected[f"CA_SV_CS{j}_{field}"] = value
    for name, val in expected.items():
        assert abs(pars[name]-val)<1e-6, (key,name,pars[name],val)
    assert not log.changed_parameters, (key, log.changed_parameters)
    extras = ["CA_METHOD","FLAP_SLOW_EN","FLAP_B2B_ADAPT","FLAP_V4_ENABLE","FW_MAN_R_MAX"]
    extras += [f"PWM_MAIN_{word}{i}" for word in ("MIN","MAX") for i in (1,2,3,5)]
    tables["flights"].append(dict(**key, sha256=sha, firmware=log.msg_info_dict["ver_sw"],
                                  core=int(f.valid_core.sum()), valid_phase=int((f.valid_core & f.valid_logged_phase).sum()),
                                  changed=len(log.changed_parameters), corrupted=log.file_corruption,
                                  dropouts=len(log.dropouts),
                                  marker_formats="|".join(sorted(filter(MARKER.search, log.message_formats))) or "none",
                                  **{k:pars.get(k) for k in [*expected,*extras]}))
    for item in log.data_list:
        d = item.data
        ts = stamp(d)
        if not len(ts):
            continue
        sample = d.get("timestamp_sample")
        stats = {}
        if sample is not None:
            valid = (sample > 0) & (sample <= ts)
            stats.update(invalid_sample=int((~valid).sum()), zero_sample=int((sample==0).sum()))
            if valid.any():
                stats.update(zip(["lag50_us","lag99_us"],np.quantile(ts[valid]-sample[valid].astype("i8"),[.5,.99])))
        tables["topics"].append(dict(**key, topic=item.name, instance=item.multi_id, count=len(ts),
                                     first=ts[0], last=ts[-1], has_sample=sample is not None,
                                     gap50_us=np.median(np.diff(ts)) if len(ts)>1 else None, **stats))
    for name in CORE:
        assert np.all(np.diff(stamp(top[name])) > 0), (key, name)
    st = stamp(top[STATUS])
    times = f.timestamp_us.to_numpy()
    for name, d in top.items():
        ts = stamp(d)
        loc = times.searchsorted(ts, side="right")-1
        si = st.searchsorted(ts, side="left")-1
        for mode in (3,15):
            use = ((loc >= 0) & f.valid_core.to_numpy()[loc] & (si >= 0)
                   & (top[STATUS]["nav_state"][si]==mode) & (f.nav_state.to_numpy()[loc]==mode))
            if not use.any():
                continue
            values = {}
            if name == SERVO:
                controls = matrix(d, "control", 3)[use]
                values["clipped"] = (abs(controls)>=1-1e-6).any(axis=1).sum()
                values["elevon_clipped"] = (abs(controls[:, :2])>=1-1e-6).any(axis=1).sum()
                # Match allocator input by shared sample ID for mapping audit only.
                torque = top["vehicle_torque_setpoint"]
                common, i, j = np.intersect1d(d["timestamp_sample"][use], torque["timestamp_sample"], return_indices=True)
                ok = (common>0) & (stamp(torque)[j]<=ts[use][i]) & (abs(controls[i, :2])<.999999).all(axis=1)
                diff = (controls[i[ok],0]-controls[i[ok],1])/2
                tx = torque["xyz[0]"][j[ok]]
                values.update(torque_matches=int(ok.sum()), opposite_sign=int((diff*tx<0).sum()),
                              nonzero=int((diff*tx!=0).sum()), sign_error_max=float(np.max(abs(1.1*diff+tx),initial=0)))
            if name == "control_allocator_status":
                values["unachieved"] = int((d["torque_setpoint_achieved"][use]==0).sum())
                values["elevon_saturation"] = int(((d["actuator_saturation[1]"][use]!=0) |
                                                    (d["actuator_saturation[2]"][use]!=0)).sum())
            if name == "manual_control_setpoint":
                values["valid_manual"] = int(d["valid"][use].sum())
            if name == "vehicle_control_mode":
                for k in ("manual","auto","rates","attitude","allocation","offboard"):
                    values[k] = int(d[f"flag_control_{k}_enabled"][use].sum())
            if name == "actuator_outputs":
                values["outputs"] = int(d["noutputs"][use].min())
                for ch in (1,2,3,5):
                    out = d[f"output[{ch-1}]"][use]
                    values[f"min{ch}"], values[f"max{ch}"] = out.min(), out.max()
            tables["sources"].append(dict(**key, mode=mode, topic=name, count=int(use.sum()),
                                           first=ts[use][0], last=ts[use][-1], **values))


def grid(frame, top):
    servo = stamp(top[SERVO])
    cuts = []
    for name in (SERVO, RATE, MOTOR, ATT, WING, SP):
        stamps = stamp(top[name])
        i = np.flatnonzero(np.diff(stamps)>50000)
        cuts.extend(zip(stamps[i],stamps[i+1]))
    for name, field in ((ATT,"quat_reset_counter"), (STATUS,"nav_state")):
        ts = stamp(top[name])
        cuts.extend((t,t) for t in ts[1:][np.diff(top[name][field])!=0])
    # Keep records.segments as the grid clock. Native breaks subdivide eligibility,
    # never moving grid origins or letting a history span a gap.
    rows = []
    for block, seg in enumerate(rec.segments(frame)):
        mode = int(seg["mode"].iat[0])
        if mode not in (3,15):
            continue
        start, stop = seg.t.iat[0], seg.t.iat[-1]
        i = servo.searchsorted(start+200000)
        start_sub, stop_sub = start, stop
        breaks = sorted((a,b) for a,b in cuts if a<stop and b>start)
        j = 0
        while i<len(servo) and servo[i]<=stop:
            t = servo[i]
            while j < len(breaks) and breaks[j][0] < t:
                start_sub = max(start_sub, breaks[j][1])
                j += 1
            stop_sub = min(stop,breaks[j][0]) if j<len(breaks) else stop
            rows.append((block,int(seg.segment.iat[0]),mode,start,stop,start_sub,stop_sub,i,t))
            i = servo.searchsorted(t+120000)
    return pd.DataFrame(rows,columns="block segment mode start stop sub end servo_i t".split())


def samples(frame, top, key, tables):
    g = grid(frame,top)
    if g.empty:
        return g
    t, sub, end, ii = [g[k].to_numpy() for k in ("t","sub","end","servo_i")]
    servo = stamp(top[SERVO])
    left, right, rudder = matrix(top[SERVO],"control",3).T
    D, common = (left-right)/2, (left+right)/2
    att = np.array(rec.angles(matrix(top[ATT],"q",4)))
    sp = np.array(rec.angles(matrix(top[SP],"q_d",4)))
    motion = matrix(top[RATE],"xyz",3)
    gyro = stamp(top[RATE])
    rate_sample = top[RATE].get("timestamp_sample",np.zeros(len(gyro))).astype("i8")
    speed = top[AIR]["true_airspeed_m_s"]
    local = frame.t.to_numpy()
    vars_ = dict(D_now=D[ii], C_now=common[ii], R_now=rudder[ii], dt=(t-servo[ii-1])*1e-6,
                 D_prev_t=servo[ii-1], U=D[ii]-D[ii-1])
    ok = dict(segment_end=t+100000<=g.stop.to_numpy(),
              no_native_gap=(sub<=t-200000) & (end>=t+100000),
              servo=(ii>0) & (servo[ii-1]>=sub) & (t-servo[ii-1]<=50000) & (t>servo[ii-1])
              & np.isfinite(left[ii]+right[ii]+rudder[ii]))
    if "timestamp_sample" in top[SERVO]:
        ss = top[SERVO]["timestamp_sample"][ii].astype("i8")
        vars_["servo_sample"] = ss
        ok["servo"] &= (ss>=0) & (ss<=t)
    early = t.copy()
    for lag, suffix in ((0,""),(100000,"_100"),(200000,"_200")):
        q = t-lag
        ids = {}
        for name, limit in ((RATE,20000),(LOCAL,50000),(ATT,50000),(SERVO,50000),
                            (MOTOR,50000),(SP,60000),(AIR,125000)):
            ix, valid = idx(top[name], q, limit)
            ids[name] = ix
            pub = stamp(top[name])[ix]
            early = np.minimum(early, pub)
            ok[name] = ok.get(name,True) & valid
            if name in (LOCAL, RATE, SERVO, ATT, MOTOR):
                ok[name] &= pub>=sub
            if lag==0:
                vars_[name+"_age"] = t-pub
        a, r, si = ids[AIR],ids[SP],ids[SERVO]
        v = speed[a]
        ok["air_source"] = ok.get("air_source",True) & (top[AIR]["airspeed_source"][a]==1) & (v>0) & (v<=30)
        thrust = top[SP]["thrust_body[0]"][r]
        ok["reference"] = (ok.get("reference",True) & (thrust>=0) & (thrust<=1)
                           & (top[SP]["thrust_body[1]"][r]==0) & (top[SP]["thrust_body[2]"][r]==0))
        freq, valid, fallback = frequency(top,q)
        ok["frequency"] = ok.get("frequency",True) & valid
        vars_["fallback"+suffix] = fallback
        angular = motion[ids[RATE]].T
        values = [*angular, *att[:2,ids[ATT]], v, -top[LOCAL]["vz"][ids[LOCAL]], freq,
                  D[si], common[si], rudder[si], top[MOTOR]["control[0]"][ids[MOTOR]],
                  *sp[:2,r], thrust]
        vars_.update({k+suffix:val for k,val in zip(HISTORY,values,strict=True)})
        if lag==0:
            np.testing.assert_array_equal(si,ii-1)
            yaw = att[2,ids[ATT]]
            pre = ids[RATE]
    vars_["earliest_pub"] = early
    # study.forward: average v3 observations in (t-200 ms,t), project using latest known yaw.
    lo, hi = local.searchsorted(t-200000,side="right"), local.searchsorted(t)
    vals = frame[["speed","vn","ve"]].fillna(0).to_numpy()
    sums = np.vstack([np.zeros(3),np.cumsum(vals,axis=0)])
    vbar,vn,ve = ((sums[hi]-sums[lo])/np.maximum(1,hi-lo)[:,None]).T
    front = vn*np.cos(yaw)+ve*np.sin(yaw)
    vars_.update(mean_V=vbar, mean_front=front)
    ok["forward"] = (hi>lo) & (vbar>=5) & (front>=3)
    last, valid = idx(top[RATE], t+100000, 20000, inclusive=True)
    ok["endpoint"] = (valid & (gyro[last]>t) & np.isfinite(motion[last,0])
                      & ((rate_sample[last]==0) | (rate_sample[last]>t)))
    vars_.update(pre=gyro[pre], post=gyro[last], pre_sample=rate_sample[pre], post_sample=rate_sample[last],
                 Y=motion[last,0]-motion[pre,0], p_end=motion[last,0])
    reverse = []
    for lag in (50000,150000):
        j, good = idx(top[RATE], t-lag,20000)
        vars_["rev_t"+str(lag)] = gyro[j]
        reverse.append(np.where(good & (gyro[j]>=sub),motion[j,0],np.nan))
    vars_["Yrev"] = reverse[0]-reverse[1]
    ok["finite"] = np.isfinite(np.column_stack([vars_[s] for s in Z[:-5]])).all(axis=1)
    chi, valid, pt = phase(top,t,30000)
    ok["phase"] = valid
    vars_.update(chi=chi, phase_t=pt, V2=vars_["V"].astype(float)**2,
                 sin1=np.sin(chi),cos1=np.cos(chi),sin2=np.sin(2*chi),cos2=np.cos(2*chi))
    mask = np.ones(len(g),dtype=bool)
    for stage, test in [("grid",mask.copy()), *ok.items()]:
        before = mask.sum()
        mask &= test
        tables["retention"].append(dict(**key,stage=stage,remaining=mask.sum(),removed=before-mask.sum()))
    g = pd.concat([g,pd.DataFrame(vars_)],axis=1).loc[mask].copy()
    for k,v in key.items():
        g[k] = v
    # Post-update tape for description only, after fixing eligibility.
    diag = []
    for j in ii[mask]:
        after = servo.searchsorted(servo[j]+100000, side="right")
        delta = D[j:after]-D[j-1]
        lengths = np.diff(np.r_[servo[j:after],servo[j]+100000])/100000.
        diag.append([after-j-1,delta@lengths,lengths@(delta*delta[0]>0),lengths@(delta*delta[0]<0)])
    g[["updates","D_mean_change","same_time","opposite_time"]] = np.array(diag).reshape(-1,4)
    return g


def extract():
    OUT.mkdir(exist_ok=True)
    rows, m = resolve()
    tables = defaultdict(list)
    logs, seen = [],set()
    for flight,(name,f) in enumerate(rows.groupby("log_id",sort=True)):
        day = int(pd.Timestamp(f.flight_date.iat[0]).day)
        assert f.flight_date.nunique()==1 and f"2026-9-{day}-" in name
        path = next(Path(r)/name for r in m["source"]["roots"] if (Path(r)/name).is_file())
        sha = m["source"]["ulog_sha256"][name]
        rec.verify(path,sha)
        log = ULog(str(path),message_name_filter_list=CORE+OTHER)
        fw = str(log.msg_info_dict["ver_sw"])
        if fw not in seen:
            firmware(fw,tables)
            seen.add(fw)
        key = dict(day=day, flight=flight, fw=fw[:8])
        top = {d.name:d.data for d in log.data_list if d.multi_id==0 and len(d.data["timestamp"])}
        audit(log,top,f,key,sha,tables,m["frequency_contract"]["ratio"])
        tables["flights"][-1]["log_id"] = name
        frame = frame_and_check(f,top)
        tables["flights"][-1]["valid_records"] = int(frame.valid.sum())
        g = samples(frame,top,key,tables)
        logs.append(g)
        print(day,flight,fw[:8],len(g),flush=True)
    records = pd.concat(logs,ignore_index=True)
    assert not records.duplicated(["flight","t"]).any()
    assert np.isfinite(records[Z+["U","Y"]].values).all()
    records.index.name = "row"
    records.reset_index().to_parquet(OUT/"origins.parquet",index=False,compression="zstd")
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(OUT/(name+".csv"),index=False)
    print(len(records),"eligible grid rows")


if __name__=="__main__":
    extract()
