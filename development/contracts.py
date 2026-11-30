"""Evidence identity for the development worker and scorer."""
import hashlib
import json
import math
from pathlib import Path

from development.launch import ROOT, read_json


class InputRejected(ValueError):
    """The case failed its input contract before numerical execution."""


def registered_input(cache, entries=None):
    sidecar = Path(cache).with_suffix('.json').read_bytes()
    info = json.loads(sidecar)
    if entries is None:
        decision = read_json(ROOT / 'G9_VIO_E8/decision.json')
        if info['sequence'] not in decision['development']:
            raise InputRejected('Input is not a declared E8 development flight')
        entries = read_json(ROOT / 'development/inventory.json')['datasets']
    for entry in entries:
        if entry['role'] == 'development' and entry['sequence'] == info['sequence']:
            if (hashlib.sha256(sidecar).hexdigest() == entry['metadata_sha256']
                    and info['track_sha256'] == entry['recorded_cache_sha256']):
                return info
            raise InputRejected('Development cache or sidecar identity mismatch')
    raise InputRejected('Input is not a declared E8 development flight')


def validate_log(log, info, case, frames):
    # Archived whole-flight E6 schedules use 'flight' and omit slicing fields.
    if (log.get('sequence', log.get('flight')) != info['sequence']
            or log['input_sha256'] != info['track_sha256']
            or log['arm_name'] != case['arm']
            or log.get('offset_s', 0) != case.get('start', 0)
            or log.get('duration_s') != case.get('duration')
            or log['frames'] != frames or log['failure'] is not None):
        raise InputRejected('Run identity, requested horizon or completion mismatch')


def validate_schedule(log, info, case, frames):
    validate_log(log, info, dict(case, arm=case.get('schedule_arm', 'measured_auto')), frames)
    schedule = log['zupt_frames']
    if (not isinstance(schedule, list)
            or any(type(i) is not int or not 0 <= i < frames for i in schedule)
            or schedule != sorted(set(schedule))):
        raise InputRejected('Invalid fixed schedule frames')
    return schedule


def check_variance(variance):
    if not math.isclose(variance, .035 ** 2, rel_tol=1e-14, abs_tol=0):
        raise InputRejected('Visual observation variance must match frozen whitening and gate')
