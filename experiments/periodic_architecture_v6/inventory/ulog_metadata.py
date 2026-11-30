"""Read only a ULog's structural metadata, topic subscriptions and timing fields."""
import numpy as np
from numba import njit
from pyulog import ULog


@njit
def word(data, index, width):
    value = 0
    for offset in range(width):
        value |= int(data[index + offset]) << (8 * offset)
    return value


@njit
def headers(data):
    # A/P offsets locate topic registrations and parameter keys. No motion values are decoded.
    subscriptions = []
    changes = []
    counts = np.zeros(65536, dtype=np.int64)
    last = np.zeros(65536, dtype=np.int64)
    index = 16
    in_data = False
    while index + 3 <= len(data):
        length = word(data, index, 2)
        kind = data[index + 2]
        payload = index + 3
        if payload + length > len(data):
            break
        if kind == 65 and length >= 4:  # ADD_LOGGED_MSG
            subscriptions.append((payload, length))
            in_data = True
        elif kind == 68 and length >= 10:  # DATA: message ID, publication clock
            topic_id = word(data, payload, 2)
            counts[topic_id] += 1
            last[topic_id] = word(data, payload + 2, 8)
        elif kind == 80 and in_data and length:  # PARAMETER
            changes.append((payload, length))
        index = payload + length
    return subscriptions, changes, counts, last, index


@njit
def measurement_times(data, topic_id, offset, count):
    times = np.empty(count, dtype=np.int64)
    filled = 0
    index = 16
    while index + 3 <= len(data):
        length = word(data, index, 2)
        payload = index + 3
        if payload + length > len(data):
            break
        if data[index + 2] == 68 and length >= 2 + offset + 8 and word(data, payload, 2) == topic_id:
            times[filled] = word(data, payload + 2 + offset, 8)
            filled += 1
        index = payload + length
    return times[:filled]


def structure(path, mapping, fields):
    log = ULog(str(path), parse_header_only=True)
    info = log.msg_info_dict
    params = log.initial_parameters
    data = np.memmap(path, dtype='uint8', mode='r')
    subs, changes, counts, last, pos = headers(data)
    topics = {}
    for offset, length in subs:
        if data[offset] == 0:
            key = bytes(data[offset + 3:offset + length]).decode('ascii')
            topics[key] = int(data[offset + 1]) + 256 * int(data[offset + 2])
    present = {key for key, idx in topics.items() if counts[idx] > 0}
    missing_fields = []
    missing_topics = sorted(set(fields) - {'hall_event'} - present)
    for key in (set(fields) - {'hall_event'}) & present:
        declared = log.message_formats[key].fields
        names = {f'{name}[{i}]' for _, size, name in declared for i in range(size)}
        names.update(name for _, _, name in declared)
        required = set(fields[key]) | {'timestamp'}
        if key in ('vehicle_local_position', 'vehicle_attitude', 'vehicle_angular_velocity'):
            required.add('timestamp_sample')
        missing_fields.extend(f'{key}.{name}' for name in sorted(required - names))
    times = []
    if 'vehicle_local_position' in present:
        fmt = log.message_formats['vehicle_local_position'].fields
        # PX4's registered timestamp_sample follows its uint64 publication clock.
        if fmt[:2] == [('uint64_t', 0, 'timestamp'), ('uint64_t', 0, 'timestamp_sample')]:
            idx = topics['vehicle_local_position']
            times = measurement_times(data, idx, 8, counts[idx])
    keys = []
    for offset, length in changes:
        end = offset + 1 + int(data[offset])
        if end <= offset + length:
            key = bytes(data[offset + 1:end]).decode('ascii', errors='replace').split(' ')[-1]
            if key.startswith(('CA_', 'PWM_', 'FLAP_RATIO')):
                keys.append(key)
    valid = np.diff(times)
    valid = valid[valid > 0]
    max_timestamp = max([int(last[topics[k]]) for k in present & set(fields)] or [log.start_timestamp])
    return dict(firmware=info.get('ver_sw',''), hardware=info.get('ver_hw',''),
                sys_uuid=info.get('sys_uuid',''), boot_time_utc_us=info.get('boot_time_utc_us',''),
                transmission_ratio=params.get('FLAP_RATIO',''), autostart=params.get('SYS_AUTOSTART',''),
                airframe=params.get('CA_AIRFRAME',''), mapping_ok=all(params.get(k)==v for k,v in mapping.items()),
                mapping_values='|'.join(f'{k}={params.get(k)}' for k in mapping),
                changed_structural_parameters='|'.join(sorted(set(keys))), recorded_duration_s=(max_timestamp-log.start_timestamp)/1e6,
                native_rate_hz=1e6/np.median(valid) if len(valid) else '',
                missing_fields='|'.join(sorted(missing_fields)), missing_topics='|'.join(missing_topics),
                observed_topics='|'.join(sorted(present & set(fields))),
                timing_source='whole ULog local-position measurement clock', structural_status='whole_file' if pos==len(data) else 'incomplete_frame',
                appended_data=log.has_data_appended)
