"""Fresh-process adapter to the frozen numerical implementation; no scoring."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from development.launch import ROOT, read_json, write_once
from development.preflight import check
from development.upstream import load_upstream
from development.contracts import InputRejected, check_variance, registered_input, validate_schedule


@contextmanager
def filter_runtime(runner, source, variant):
    from development.filtering import replay_hooks
    original = runner.replay.load_upstream
    def checked(path):
        return load_upstream(path, runner.replay.PIN)
    module = checked(source)
    try:
        runner.replay.load_upstream = checked
        with replay_hooks(runner, module, variant) as audit:
            yield audit
    finally:
        runner.replay.load_upstream = original


def execute(case, stage):
    if not check()['ready']:
        raise RuntimeError('E8 requires Python 3.11+, NumPy, SciPy, PyYAML, psutil and OpenCV')
    sys.path.insert(0, str(ROOT / 'G9_VIO_E8'))
    import freeze
    freeze.verify()
    import runner
    import experiment
    import numpy as np
    cache = Path(case['cache'])
    expected = registered_input(cache)
    try:
        stream, info = runner.e7.load_sensors(cache)
    except ValueError as exc:
        raise InputRejected(str(exc)) from exc
    if info != expected:
        raise InputRejected('Sidecar changed during input verification')
    check_variance(info['config']['observation_noise'])
    arm = runner.arms()[case['arm']]
    start, duration = case.get('start', 0), case.get('duration')
    sensors = runner.cut(stream, start, duration)
    source = Path(case['upstream'])
    variant = case.get('filter_variant', 'frozen')
    fixed, schedule_identity = [], None
    if arm['schedule'] == 'fixed':
        path = Path(case['schedule_from'])
        raw = path.read_bytes()
        schedule = json.loads(raw)
        fixed = validate_schedule(schedule, info, case, len(sensors['stamps']))
        with np.load(path.parent / 'trajectory.npz', allow_pickle=False) as data:
            if not np.array_equal(data['ns'], sensors['stamps']):
                raise InputRejected('Fixed schedule camera grid mismatch')
        schedule_identity = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                                 arm=schedule['arm_name'])
    write_once(stage / 'input.json', dict(cache=str(cache.resolve()),
        sidecar=str(cache.with_suffix('.json').resolve()), sequence=info['sequence'],
        input_sha256=info['track_sha256'], cache_checksum_verified=True,
        seed=info.get('seed'), arm=arm, offset_s=start, duration_s=duration,
        upstream=str(source.resolve()), filter_variant=variant, schedule=schedule_identity))
    observer = experiment.BatchObserver(read_json(ROOT / 'G9_VIO_E8/scales.json')) if case.get('probe') and case['arm'] == 'candidate' else None
    packet = ZipFile(stage / 'packets.zip', 'x', ZIP_DEFLATED, compresslevel=1) if case.get('packets') else None
    try:
        with filter_runtime(runner, source, variant) as audit:
            if arm['init'] != 'A':
                experiment.inspect_seed(sensors, info, arm['init'])
            arrays, log = runner.replay_one(sensors, info, source, arm, fixed,
                                            capture=packet if packet is not None else observer)
            audit.finish(arrays, log)
    finally:
        if packet is not None:
            packet.close()
    log.update(arm_name=case['arm'], offset_s=start, duration_s=duration, filter_variant=variant)
    # Preserve full-horizon arrays and the frozen run.json schema, even on failure.
    with (stage / 'trajectory.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    with (stage / 'run.json').open('x', encoding='utf-8') as stream:
        json.dump(log, stream, indent=2, allow_nan=False, default=runner.e7.json_val)
    if observer is not None:
        with (stage / 'frozen_updates.json').open('x', encoding='utf-8') as stream:
            json.dump(observer.rows, stream, indent=2, allow_nan=False, default=runner.e7.json_val)
    return int(log['failure'] is not None)


if __name__ == '__main__':
    stage = Path(sys.argv[2])
    try:
        sys.exit(execute(read_json(sys.argv[1]), stage))
    except InputRejected as exc:
        write_once(stage / 'rejection.json', dict(reason=str(exc)))
        sys.exit(2)
