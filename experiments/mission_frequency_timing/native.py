"""Native encoder, filtered body-pitch-rate and TECS clocks on used Mission intervals."""
from pathlib import Path

import numpy as np
from pyulog import ULog

FIRMWARE = 'c9af571575af33d5403fbb479256848797c801e2'
G = 9.80665


def last(stamps, times):
    stamps = np.asarray(stamps, dtype=np.int64)
    assert np.all(np.diff(stamps) >= 0)
    idx = np.searchsorted(stamps, times, side='right') - 1
    assert np.min(idx) >= 0
    return idx


def at_encoder(wing, times, ratio):
    t = wing['timestamp'].astype(np.int64)
    i = last(t, times)
    assert np.max(i+1) < len(t)
    span = t[i+1]-t[i]
    assert np.all((span > 0) & (span <= 30000))
    assert np.all(wing['phase_valid'][i] & wing['phase_valid'][i+1])
    alpha = (times-t[i])/span
    # Interpolate counts, keep the most recent published Hall zero until the next stamp.
    delta = (wing['encoder_total_count'][i+1]-wing['encoder_total_count'][i]) * (2*np.pi/(4096*ratio))
    phase = wing['phase_rad'][i] + alpha*delta
    freq = wing['flap_frequency_hz']
    return phase, freq[i] + alpha*(freq[i+1]-freq[i]), span


def intervals(window_rows, grid):
    ranges = []
    for _, segment in window_rows.groupby('segment_id'):
        ix = np.unique(segment.origin_index.to_numpy()[:, None] + np.arange(-25, 51))
        for block in np.split(ix, np.flatnonzero(np.diff(ix) != 1)+1):
            ranges.append((grid[block[0]], grid[block[-1]]))
    return ranges


def stats_ms(row, key, us):
    for name, value in zip(('min','p50','p95','max'), np.quantile(us, [0, .5, .95, 1])):
        row[f'{key}_{name}_ms'] = value/1000


def tecs_analysis(ulog, wing, used_ranges, ratio, meta, lag_s):
    def topic(name):
        return ulog.get_dataset(name).data
    tecs = topic('tecs_status')
    time = tecs['timestamp'].astype(np.int64)
    selected = np.zeros(len(time), dtype=bool)
    for lo, hi in used_ranges:
        selected |= (time >= lo) & (time <= hi)
    t = time[selected]
    s = {key: values[selected].astype(float) for key, values in tecs.items()}
    prm = ulog.initial_parameters
    attitude = topic('vehicle_attitude_setpoint')
    att_stamp, it, ia = np.intersect1d(t, attitude['timestamp'], return_indices=True)
    assert len(att_stamp) > 0
    quat = np.stack([attitude[f'q_d[{j}]'][ia] for j in range(4)]).astype(float)
    w, x, y, z = quat / np.linalg.norm(quat, axis=0)
    measured_sp = np.arcsin(np.clip(2*(w*y-x*z), -1, 1))
    local = topic('vehicle_local_position')
    _, il, iv = np.intersect1d(t, local['timestamp_sample'], return_indices=True)
    assert len(il) > 0
    lon = topic('fixed_wing_longitudinal_setpoint')
    cfg = topic('longitudinal_control_configuration')
    # Include the last active command at interval entry and all publications in support.
    def active_indices(data):
        indices = [np.arange(last(data['timestamp'], lo), last(data['timestamp'], hi)+1)
                   for lo, hi in used_ranges]
        return np.unique(np.concatenate(indices))
    j = active_indices(lon)
    asp = topic('airspeed_validated')
    source = asp['airspeed_source'][active_indices(asp)]
    assert np.all(source == 1) and np.all(np.isfinite(asp['true_airspeed_m_s'][active_indices(asp)]))
    assert prm['FW_USE_AIRSPD'] and not ulog.changed_parameters
    speed_weight = cfg['speed_weight'][last(cfg['timestamp'], t)]
    speed_weight = np.where(np.isfinite(speed_weight), speed_weight, prm['FW_T_SPDWEIGHT'])
    assert np.all(s['underspeed_ratio']==0) and np.all(s['fast_descend_ratio']==0)
    assert not np.isfinite(lon['pitch_direct'][j]).any()
    tas = s['true_airspeed_filtered']
    weights_h, weights_v = 2-speed_weight, speed_weight
    height_est = weights_h*G*s['height_rate']
    speed_est = -weights_v*tas*s['true_airspeed_derivative']
    height_sp = weights_h*G*s['height_rate_setpoint']
    speed_sp = -weights_v*s['true_airspeed_sp']*s['true_airspeed_derivative_sp']
    seb_error = abs(height_est+speed_est-s['total_energy_balance_rate']).max()
    seb_sp_error = abs(height_sp+speed_sp-s['total_energy_balance_rate_sp']).max()
    assert max(seb_error, seb_sp_error) < .001
    denom = tas*G
    damp, ff = prm['FW_T_PTCH_DAMP'], prm['FW_T_SEB_R_FF']
    offset = np.deg2rad(prm['FW_PSP_OFF'])
    pitch = s['pitch_sp_rad']
    terms = dict(height_feedback=-damp*height_est/denom,
                 speed_feedback=-damp*speed_est/denom,
                 height_demand=(damp+ff)*height_sp/denom,
                 speed_demand=(damp+ff)*speed_sp/denom,
                 integrator=s['pitch_integ'])
    raw = offset + sum(terms.values())
    terms['limit_residual'] = pitch-raw
    terms['published_pitch'] = pitch
    native_phase, _, _ = at_encoder(wing, t, ratio)
    diagnostics = dict(meta, tecs_samples=len(t), exact_attitude_samples=len(att_stamp),
                       exact_local_samples=len(il), direct_pitch_finite=int(np.isfinite(lon['pitch_direct'][j]).sum()),
                       pitch_att_error_rad=max(abs(pitch[it]-measured_sp)), vz_error=max(abs(s['height_rate'][il]+local['vz'][iv])),
                       speed_weight_min=speed_weight.min(), speed_weight_max=speed_weight.max(),
                       airspeed_source=int(source[0]), seb_max_error=seb_error, seb_sp_max_error=seb_sp_error,
                       raw_acc_input_max=max(abs(s['true_airspeed_derivative_raw'])), pitch_unlimited_rmse_deg=np.rad2deg(np.mean((raw-pitch)**2)**.5))
    assert diagnostics['pitch_att_error_rad'] < 1e-6 and diagnostics['vz_error'] < 1e-6
    # Common projection for all terms preserves signed addition even when terms cancel.
    detrended_energy = residual_energy = 0.0
    rows = []
    for seg, (lo, hi) in enumerate(used_ranges):
        ix = (t >= lo) & (t <= hi)
        if not ix.any():
            continue
        clock = (t[ix]-t[ix].mean())*1e-6
        phase = native_phase[ix]
        design = np.column_stack((np.ones(len(clock)), clock, np.cos(phase), np.sin(phase),
                                  np.cos(2*phase), np.sin(2*phase)))
        assert np.linalg.matrix_rank(design)==6
        names = list(terms)
        values = np.rad2deg(np.column_stack([terms[key][ix] for key in names]))
        coef = np.linalg.lstsq(design, values, rcond=None)[0]
        trend = design[:,:2] @ np.linalg.lstsq(design[:,:2], values[:,-1], rcond=None)[0]
        detrended_energy += np.sum((values[:,-1]-trend)**2)
        residual_energy += np.sum((values[:,-1]-design@coef[:,-1])**2)
        for n in (1, 2):
            a, b = coef[2*n:2*n+2]
            for k, name in enumerate(names):
                rows.append(dict(meta, interval=seg, samples=len(clock), harmonic=n, term=name,
                                 cos_deg=a[k], sin_deg=b[k], peak_deg=np.hypot(a[k], b[k])))
            np.testing.assert_allclose([a[:-1].sum(), b[:-1].sum()], [a[-1], b[-1]], atol=1e-10)
    diagnostics['pitch_sync_partial_r2'] = 1-residual_energy/detrended_energy
    # Use the archived lag for each flight. TECS logging is slower than the grid.
    # Interpolate for this offline covariance decomposition and trim to common interior.
    lag_steps = round(lag_s/.02)
    cov = np.zeros(len(terms))
    sums = np.zeros(2)
    support = 0
    for lo, hi in used_ranges:
        grid = np.arange(lo, hi+1, 20_000)
        if len(grid) <= 112:
            continue
        k = np.arange(50, len(grid)-9-50)
        if not len(k):
            continue
        left = last(t, grid[k[0]])
        right = np.searchsorted(t, grid[k[-1]+9], side='left')
        assert t[left]>=lo and t[right]<=hi
        if np.max(np.diff(t[left:right+1])) > 100_000:
            raise ValueError('TECS gap inside lag decomposition support')
        values = np.column_stack([np.interp(grid,t,val) for val in terms.values()])
        freq = wing['flap_frequency_hz'][last(wing['timestamp'],grid)].astype(float)
        def changes(a):
            return (sum(a[j+5:j+5+len(a)-9] - a[j:j+len(a)-9] for j in range(5)) / 5)
        x = changes(values)[k]
        y = changes(freq)[k+lag_steps]
        x -= x.mean(0)
        y -= y.mean()
        cov += x.T@y
        sums += [np.sum(x[:,-1]**2), y@y]
        support += len(k)
    assert support>0
    np.testing.assert_allclose(cov[:-1].sum(),cov[-1],atol=1e-9)
    lag_terms = [dict(meta, term=term, lag_s=lag_s, samples=support,
                      signed_cov_share=c/cov[-1], pitch_frequency_r=cov[-1]/np.sqrt(sums.prod()))
                 for term,c in zip(terms,cov)]
    return diagnostics, rows, lag_terms


def inspect_bundle(root, bundle, split, lags):
    paths = {k: [] for k in ('grid_count','q_count','q_integral')}
    clocks, controller, harmonics, lag_terms = [], [], [], []
    for cache, rows in bundle['rows'].groupby('cache', sort=False):
        flight = rows.log_id.iloc[0]
        meta = dict(split=split, flight=flight)
        names = ['wing_phase','flap_frequency','encoder_count','vehicle_angular_velocity','tecs_status',
                 'vehicle_attitude_setpoint','vehicle_local_position','fixed_wing_longitudinal_setpoint',
                 'airspeed_validated','longitudinal_control_configuration','sensor_selection','sensor_gyro']
        log = ULog(str(Path('/home/zn/QgcLogs')/flight), message_name_filter_list=names)
        assert log.msg_info_dict['ver_sw'] == FIRMWARE
        wing, gyro, freq, enc = [log.get_dataset(k).data for k in
                                 ('wing_phase','vehicle_angular_velocity','flap_frequency','encoder_count')]
        ratio = log.initial_parameters['FLAP_RATIO']
        wt = wing['timestamp'].astype(np.int64)
        pub = gyro['timestamp'].astype(np.int64)
        sample = gyro['timestamp_sample'].astype(np.int64)
        with np.load(root/cache) as f:
            grid = f['timestamp_us']
            index = rows.origin_index.to_numpy()[:, None]+np.arange(-25, 51)
            used, inv = np.unique(index, return_inverse=True)
            windows = inv.reshape(index.shape)[:,25:]
            time = grid[used]
            j = last(np.maximum(pub, sample), time)
            h = last(wt, time)
            np.testing.assert_array_equal(gyro['xyz[1]'][j], f['rates_b'][used, 1])
            np.testing.assert_array_equal(wing['phase_rad'][h], f['phase_rad'][used])
            np.testing.assert_array_equal(wing['flap_frequency_hz'][h], f['state_features'][used, 11])
            ie, jf = last(enc['timestamp'], wt[h]), last(freq['timestamp'], wt[h])
            gp, _, grid_span = at_encoder(wing, time, ratio)
            qp, qf, q_span = at_encoder(wing, sample[j], ratio)
            qt = sample[j][windows]
            dq = np.diff(qt, axis=1)*1e-6
            assert (dq>0).all()
            qfreq = qf[windows]
            paths['grid_count'].append(gp[windows][:,1:])
            paths['q_count'].append(qp[windows][:,1:])
            paths['q_integral'].append(qp[windows][:,:1]+np.cumsum(np.pi*(qfreq[:,:-1]+qfreq[:,1:])*dq, axis=1))
            data = dict(meta, unique_grid_rows=len(used), ratio=ratio,
                        gyro_cutoff_hz=log.initial_parameters['IMU_GYRO_CUTOFF'],
                        max_notch_hz=max(log.initial_parameters[k] for k in ('IMU_GYRO_NF0_FRQ','IMU_GYRO_NF1_FRQ')),
                        dynamic_notch=log.initial_parameters['IMU_GYRO_DNF_EN'],
                        encoder_stamp_exact=(enc['timestamp'][ie]==wt[h]).mean(),
                        encoder_count_exact=(enc['total_count'][ie]==wing['encoder_total_count'][h]).mean(),
                        freq_stamp_exact=(freq['timestamp'][jf]==wt[h]).mean(),
                        freq_value_exact=(freq['frequency_hz'][jf]==wing['flap_frequency_hz'][h]).mean(),
                        bracket_max_ms=max(grid_span.max(),q_span.max())/1000,
                        mean_abs_harmonic_change_deg=np.rad2deg(abs(np.angle(np.exp(2j*(qp-wing['phase_rad'][h]))))).mean())
            selections = [d.data for d in log.data_list if d.name=='sensor_selection']
            data['unique_q_sample_stamps'] = len(np.unique(sample[j]))
            if selections:
                select = selections[0]
                device = select['gyro_device_id'][last(select['timestamp'],pub[j])]
                data['selected_gyro_ids'] = '|'.join(map(str,np.unique(device)))
                hits = 0
                for sensor_id in np.unique(device):
                    raw, = [d.data for d in log.data_list if d.name=='sensor_gyro' and
                            np.all(d.data['device_id']==sensor_id)]
                    stamps = np.unique(sample[j[device==sensor_id]])
                    hits += np.isin(stamps,raw['timestamp_sample']).sum()
                data['exact_raw_gyro_stamps'] = hits
            for key, us in [('q_pub_minus_sample',pub[j]-sample[j]), ('grid_minus_q_sample',time-sample[j]),
                            ('grid_minus_phase_stamp',time-wt[h]), ('q_sample_minus_phase_stamp',sample[j]-wt[h])]:
                stats_ms(data,key,us)
            clocks.append(data)
            diag, coeff, lag = tecs_analysis(log, wing, intervals(rows, grid), ratio, meta, lags[flight])
            controller.append(diag)
            harmonics.extend(coeff)
            lag_terms.extend(lag)
    return {k: np.concatenate(v) for k, v in paths.items()}, clocks, controller, harmonics, lag_terms
