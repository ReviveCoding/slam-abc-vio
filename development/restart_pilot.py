"""Run the five-condition pilot on three previously used development windows."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from development.contracts import check_variance, registered_input
from development.launch import ROOT, collect_provenance, read_json, run_batch, summarize, write_once

E8 = ROOT / 'G9_VIO_E8'
WINDOWS = (('V2_03_difficult', 20), ('V1_03_difficult', 20), ('V2_01_easy', 0))
CONDITIONS = ('E7', 'candidate', 'depth', 'depth_consensus', 'depth_consensus_gyro')


def request():
    return {'cases': [
        dict(id=f'{sequence}-{condition}', sequence=sequence, condition=condition,
             role='development', arm='candidate' if condition == 'candidate' else 'E7',
             cache=str(E8 / 'development_data' / (sequence + '.npz')),
             upstream=str(ROOT / 'stereo_msckf'), filter_variant='frozen',
             restart=start != 0, start=start, duration=40, timeout_s=300)
        for sequence, start in WINDOWS for condition in CONDITIONS]}


def initializer(cfg, case):
    from motion import MotionStart
    from startup import Startup
    from development.restart_policy import PriorityStart
    condition = case['condition']
    if condition == 'E7':
        return Startup(cfg, 'stereo_imu')
    if condition == 'candidate':
        return MotionStart(cfg, 'candidate')
    return PriorityStart(cfg, condition, case['restart'])


def inspect_start(sensors, alg):
    import numpy as np
    prev = 0
    seed = None
    for frame, ns in enumerate(sensors['stamps']):
        a, b = sensors['ptr'][frame:frame+2]
        end = np.searchsorted(sensors['imu_ns'], ns, side='right')
        value = alg.observe(int(ns), sensors['ids'][a:b], sensors['z'][a:b],
                            sensors['imu_ns'][prev:end], sensors['imu'][prev:end])
        if value is not None:
            seed = dict(value, frame=frame, stamp=int(ns))
            break
        prev = end
    recovery = getattr(alg, 'recovery', None)
    return dict(initialization=seed, winner=getattr(alg, 'winner', None),
                preinit_events=alg.events, links=getattr(alg, 'links', []),
                recovery_events=recovery.events if recovery is not None else [])


def seed_key(seed):
    """Exactly the inputs used by frozen set_seed, including the release instant."""
    import numpy as np
    if seed is None:
        return None
    keys = ('rotation', 'velocity', 'acc_bias') if seed['kind'] == 'dynamic' else ('accel',)
    return (seed['frame'], seed['stamp'], seed['kind'],
            *(np.asarray(seed[k], dtype=np.float64).tobytes()
              for k in ('gravity_m_s2', 'gyro_bias', *keys)))


def completed_match(case, batch, seed, expected_ns, info, arm):
    import numpy as np
    if seed is None:
        return None
    for row in summarize(batch)['cases']:
        prior = row['request']
        if row['status'] != 'complete' or prior['sequence'] != case['sequence']:
            continue
        if any(prior[k] != case[k] for k in
               ('cache', 'upstream', 'filter_variant', 'start', 'duration', 'restart')):
            continue
        folder = batch / 'cases' / row['id']
        log = read_json(folder / 'run.json')
        if (log['failure'] is not None or log['input_sha256'] != info['track_sha256']
                or any(log['arm'][k] != arm[k] for k in arm if k != 'init')
                or seed_key(log['initialization']) != seed_key(seed)):
            continue
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            if not np.array_equal(data['ns'], expected_ns):
                continue
        return folder
    return None


def run_case(stage):
    sys.path.insert(0, str(E8))
    import freeze
    freeze.verify()
    import runner
    import cv2
    import numpy as np
    from development.worker import filter_runtime
    cv2.setNumThreads(1)
    case = read_json(stage / 'request.json')
    cache = Path(case['cache'])
    expected = registered_input(cache)
    stream, info = runner.e7.load_sensors(cache)
    if expected != info or case['sequence'] != info['sequence']:
        raise ValueError('Input identity mismatch')
    check_variance(info['config']['observation_noise'])
    sensors = runner.cut(stream, case['start'], case['duration'])
    source = Path(case['upstream'])
    arm = runner.arms()[case['arm']]
    write_once(stage / 'input.json', dict(sequence=info['sequence'], cache=str(cache.resolve()),
               input_sha256=info['track_sha256'], arm=arm, condition=case['condition'],
               filter_variant='frozen', offset_s=case['start'], duration_s=case['duration'],
               seed=info['seed'], opencv=cv2.__version__, geometry_seed=731))
    with filter_runtime(runner, source, 'frozen') as audit:
        cfg = runner.replay.config_from_trace(info['config'])
        details = inspect_start(sensors, initializer(cfg, case))
        match = completed_match(case, stage.parent.parent, details['initialization'],
                                sensors['stamps'], info, arm)
        if match is None:
            original = runner.Startup
            try:
                if case['condition'] not in ('E7', 'candidate'):
                    runner.Startup = lambda cfg, mode: initializer(cfg, case)
                arrays, log = runner.replay_one(sensors, info, source, arm)
            finally:
                runner.Startup = original
            audit.finish(arrays, log)
            if log['failure'] is None and seed_key(log['initialization']) != seed_key(details['initialization']):
                raise ValueError('Independent replay and startup probe disagree')
            # Execution times cannot be shared across policies that release the same seed.
            arrays.pop('seconds')
            with (stage / 'trajectory.npz').open('xb') as f:
                np.savez_compressed(f, **arrays)
            owner = case['id']
        else:
            log = read_json(match / 'run.json')
            owner = log['trajectory_owner']
            os.link(match / 'trajectory.npz', stage / 'trajectory.npz')
        if log['failure'] is None:
            log.update(details)
        for field in ('wall_s', 'p50_ms', 'p95_ms'):
            log.pop(field, None)
        log.update(arm=arm, arm_name=case['arm'], condition=case['condition'],
                   trajectory_owner=owner, offset_s=case['start'], duration_s=case['duration'],
                   filter_variant='frozen')
        with (stage / 'run.json').open('x') as f:
            json.dump(log, f, default=runner.e7.json_val, allow_nan=False, indent=2)
        return int(log['failure'] is not None)


def process_case(case, stage):
    env = dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    with (stage / 'worker.stdout').open('x') as out, (stage / 'worker.stderr').open('x') as err:
        result = subprocess.run([sys.executable, '-B', '-m', 'development.restart_pilot',
                                 '--case', str(stage)], cwd=ROOT, env=env, stdout=out,
                                stderr=err, timeout=case['timeout_s'])
    print(case['id'], result.returncode, flush=True)
    return result.returncode


def score(output):
    from development.scoring import score_batch
    result = score_batch(output)
    sys.path.insert(0, str(E8))
    import numpy as np
    from scoring import refs, stats
    for sequence, _ in WINDOWS:
        group = [row for row in result['cases'] if row['request']['sequence'] == sequence]
        base = next(row for row in group if row['request']['condition'] == 'E7')
        if base['score_status'] != 'scored':
            continue
        with np.load(output / 'cases' / base['id'] / 'trajectory.npz') as data:
            t, x0 = data['ns'], data['state']
        p, r, ok = refs(Path(base['request']['cache']), t)
        for row in group:
            if row['score_status'] != 'scored':
                continue
            folder = output / 'cases' / row['id']
            log = read_json(folder / 'run.json')
            if log['condition'] != row['request']['condition']:
                raise ValueError('Policy identity mismatch')
            with np.load(folder / 'trajectory.npz') as data:
                if not np.array_equal(t, data['ns']):
                    raise ValueError('Paired camera clocks differ')
                x = data['state']
            common = np.isfinite(x).all(1) & np.isfinite(x0).all(1)
            row['paired'] = {name: stats(t, a, p, r, ok, common)
                             for name, a in [('E7', x0), ('condition', x)]}
            row['winner'] = log['winner']
            row['trajectory_owner'] = log['trajectory_owner']
            row['pnp_links'] = sum(v.get('method') == 'pnp' for v in log['links'])
            row['gyro_rejects'] = sum(bool(v.get('pnp_gyro_reject')) for v in log['recovery_events'])
            row['reset_count'] = len(log['reset_frames'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.case:
        return run_case(output)
    provenance = collect_provenance()
    cpuinfo = Path('/proc/cpuinfo')
    models = (cpuinfo.read_text().splitlines() if cpuinfo.is_file() else [])
    cpu = next((line.partition(':')[2].strip() for line in models if line.startswith('model name')),
               provenance['environment']['processor'])
    provenance.update(cpu=cpu, threads=1, gpu=False,
                      motion_rule='Covered IMU interval, >=8 shared finite left bearings, median flow >2 px',
                      gyro_rule='zero-bias integrated body rotation, reject >4 degrees in gyro arm',
                      primary='first sustained quality, unavailable+bad seconds and paired 1s position RPE',
                      guardrails='G9_VIO_E8/decision.json; development only; missing comparisons retained')
    code = run_batch(request(), output, worker=process_case, provenance=provenance)
    result = score(output)
    write_once(output / 'scores.json', result)
    return int(bool(code) or result['score_counts'].get('invalid', 0) > 0)


if __name__ == '__main__':
    sys.exit(main())
