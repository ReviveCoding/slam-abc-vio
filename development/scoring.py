"""Read-only, ledger-based per-case scoring for development publications."""
import sys
from collections import Counter
from pathlib import Path

from development.contracts import registered_input, validate_log
from development.launch import ROOT, read_json, summarize


def verify_trajectory(case, source_request, log, info, expected, stamps, state):
    import numpy as np
    if source_request != case:
        raise ValueError('Publication belongs to a different case')
    validate_log(log, info, case, len(expected))
    if log.get('filter_variant', 'frozen') != case.get('filter_variant', 'frozen'):
        raise ValueError('Filter variant mismatch')
    if (stamps.dtype.kind not in 'iu' or not np.array_equal(stamps, expected)
            or state.shape != (len(expected), 10)
            or int(np.isfinite(state).all(axis=1).sum()) != log['published']):
        raise ValueError('Trajectory differs from requested camera grid or publication count')


def measure_case(folder, case):
    # Imports are deferred so an interrupted batch can be accounted without NumPy.
    stage = folder.resolve(strict=True)
    if stage.parent != (folder.parent.parent / '.staging').resolve():
        raise ValueError('Publication is outside this batch staging directory')
    request = read_json(stage / 'request.json')
    if request != case:
        raise ValueError('Publication belongs to a different case')
    import numpy as np
    e8_path = str(ROOT / 'G9_VIO_E8')
    if e8_path not in sys.path:
        sys.path.insert(0, e8_path)
    from freeze import verify
    verify()
    from runner import arms, cut, e7
    from scoring import reference, VICON_SHIFT_MS, stats
    cache = Path(case['cache'])
    info = registered_input(cache)
    sensors, loaded = e7.load_sensors(cache)  # verifies actual NPZ bytes
    if loaded != info:
        raise ValueError('Sidecar changed during scoring')
    record = read_json(stage / 'input.json')
    log = read_json(stage / 'run.json')
    if (record['sequence'] != info['sequence'] or record['input_sha256'] != info['track_sha256']
            or Path(record['cache']) != cache.resolve()
            or record['arm'] != arms()[case['arm']] or log['arm'] != record['arm']
            or record.get('filter_variant', 'frozen') != case.get('filter_variant', 'frozen')
            or record['offset_s'] != case.get('start', 0) or record['duration_s'] != case.get('duration')):
        raise ValueError('Published input identity mismatch')
    expected = cut(sensors, case.get('start', 0), case.get('duration'))['stamps']
    with np.load(stage / 'trajectory.npz', allow_pickle=False) as data:
        t, x = data['ns'], data['state']
    verify_trajectory(case, request, log, info, expected, t, x)
    # Select the reference by verified sequence even when a cache was relocated.
    sequence = info['sequence']
    if sequence.startswith('MH'):
        p, r, ok = reference(cache, t, 'fused')
    else:
        p, r, ok = reference(cache, t + VICON_SHIFT_MS[sequence]*1_000_000)
        ok &= reference(cache, t)[2] & reference(cache, t, 'fused')[2]
    metrics = stats(t, x, p, r, ok)
    gaps = np.diff(t) * 1e-9
    metrics['camera_gap_s'] = float(gaps[gaps > .09].sum())
    return metrics


def score_batch(output, measure=measure_case):
    output = Path(output)
    rows = []
    for case in summarize(output)['cases']:
        row = dict(case, score_status='unscored', metrics=None)
        if case['status'] == 'complete':
            try:
                row['metrics'] = measure(output / 'cases' / case['id'], case['request'])
                row['score_status'] = 'scored'
            except Exception as exc:
                # Preserve every request even when its files are corrupt or unreadable.
                row.update(score_status='invalid', error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    return dict(denominator=len(rows), counts=dict(Counter(r['status'] for r in rows)),
                score_counts=dict(Counter(r['score_status'] for r in rows)), cases=rows)
