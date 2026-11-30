"""Audit archived, scored C development windows without replay or rescoring."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
from development.integrated_statistics import contrast, flight_summary
from development.launch import write_once


root = Path(__file__).resolve().parents[1] / 'runs/integrated-remaining-v1'
analysis = root.parent / 'integrated-v1-c-dev/analysis'
ledger_path = root / 'ledger/historical-requests.json'
candidate = 'expand1-depth_cov'
controls = ('E7', 'depth_consensus')


def sha(path):
    with path.open('rb') as inp:
        return hashlib.file_digest(inp, 'sha256').hexdigest()


def rows(name):
    with (analysis / name).open(newline='') as inp:
        return list(csv.DictReader(inp))


def checked_sources():
    sources = {}
    batches = json.loads(ledger_path.read_text())['batches']
    archived_runs = Path(batches[0]['batch']).parent
    for batch in batches:
        path = root.parent / Path(batch['batch']).relative_to(archived_runs)
        assert sha(path / 'scores.json') == batch['scores_sha256']
        assert sha(path / 'requested.json') == batch['requests_sha256']
        cases = json.loads((path / 'scores.json').read_text())['cases']
        for case, recorded in zip(cases, batch['cases'], strict=True):
            cid = case['id']
            assert cid == recorded['id'] and cid not in sources
            assert case['score_status'] == recorded['score_status'] == 'scored'
            rel = 'cases/' + cid + '/trajectory.npz'
            assert sha(path / rel) == recorded['hashes'][rel]
            sources[cid] = case, path / rel
    assert len(sources) == 72
    return sources


def audit():
    sources = checked_sources()
    windows = defaultdict(dict)
    for row in rows('window-outcomes.csv'):
        case, traj = sources[row['case_id']]
        m, cost, req = case['metrics'], case['cost'], case['request']
        key = req['sequence'], req['start']
        assert key == (row['flight'], int(row['offset_s']))
        arm = row['arm']
        assert arm == req['condition'] and arm not in windows[key]
        assert case['status'] == row['status']
        for col, value in [('B', m['B']), ('U', m['U']), ('BU', m['B_plus_U']),
                           ('gaps_s', m['camera_gap_s']), ('first_quality_s', m['first_sustained_quality_s']),
                           ('cpu_s', cost['cpu_s']), ('wall_s', cost['wall_s'])]:
            assert (float(row[col]) if row[col] else None) == value
        windows[key][arm] = case, traj
    assert len(windows) == 12 and sum(map(len, windows.values())) == 72

    paired = defaultdict(dict)
    for r in rows('paired-trajectory.csv'):
        if r['arm'] == candidate and r['control'] in controls:
            group = paired[(r['flight'], int(r['offset_s']), r['control'])]
            assert r['horizon_s'] not in group
            group[r['horizon_s']] = r
    assert len(paired) == 24
    comparisons = {control: [] for control in controls}
    costs = defaultdict(lambda: defaultdict(list))
    detail = []
    for (flight, start), arms in sorted(windows.items()):
        tested, target_path = arms[candidate]
        values = {}
        for arm in (*controls, candidate):
            case = arms[arm][0]
            m = case['metrics']
            values[arm] = {k: m[k] for k in ('B', 'U', 'B_plus_U', 'camera_gap_s',
                'first_publish_s', 'first_sustained_quality_s', 'hard_failure', 'fixed_anchors', 'leica10')}
            values[arm].update(case_id=case['id'], status=case['status'], winner=case['winner'],
                               cpu_s=case['cost']['cpu_s'], wall_s=case['cost']['wall_s'])
            costs[flight][arm].append(case['cost']['cpu_s'])
        checks = {}
        for control in controls:
            baseline, base_path = arms[control]
            archived = tested['comparisons'].get(control + ' -> ' + candidate)
            if archived:
                common = archived['common']
            else:
                # Seven B14 pairs were reused in separate batches. Identical stamped
                # states imply every individual scored pair is also a common pair.
                with np.load(base_path, allow_pickle=False) as a, np.load(target_path, allow_pickle=False) as b:
                    assert np.array_equal(a['ns'], b['ns'])
                    assert np.array_equal(a['state'], b['state'], equal_nan=True)
                common = dict(baseline=baseline['metrics'], candidate=tested['metrics'], lost_baseline_frames=0)
            d = contrast(baseline['metrics'], tested['metrics'], common)
            if archived:
                assert d == archived['contrast']
            pair_metrics = {}
            csv_rows = paired[flight, start, control]
            assert set(csv_rows) == {'1', '5', '10', '20'}
            for horizon, r in csv_rows.items():
                a, b = common['baseline'][horizon], common['candidate'][horizon]
                assert a['n'] == b['n'] == int(r['n'])
                for field in ('failed_accuracy', 'missing_accuracy'):
                    assert r[field].split() == d[field]
                for short, field in [('m', 'position_m'), ('deg', 'rotation_deg')]:
                    for prefix, stats in [('baseline', a), ('candidate', b)]:
                        v = r[prefix + '_' + short]
                        assert (float(v) if v else None) == stats[field]
                pair_metrics[horizon] = {k: (float(r[k]) if r[k] else None) for k in
                    ('baseline_m', 'candidate_m', 'baseline_deg', 'candidate_deg')}
                pair_metrics[horizon]['n'] = a['n']
            checks[control] = dict(contrast=d, common_rpe=pair_metrics)
            comparisons[control].append(dict(flight=flight, scene=flight.split('_')[0], start_s=start, **d))
        detail.append(dict(flight=flight, start_s=start, arms=values, comparisons=checks))

    summaries = {}
    selection = {'V2_01_easy', 'V2_02_medium', 'MH_04_difficult'}
    for control, events in comparisons.items():
        report = flight_summary(events, 12)
        selected = [e for e in events if e['flight'] in selection and e['start_s'] == 20]
        assert len(selected) == 3
        summaries[control] = dict(mean_delta_B=report['mean'],
            mean_delta_BU=fmean(e['delta_BU'] for e in report['flight_evidence']),
            counts_delta_B=report['counts'], reasons=report['reasons'],
            by_flight=report['flight_evidence'], reach=report['reach_transitions'],
            selection_20s=flight_summary(selected, 3)['flight_evidence'])
    return dict(scope='exploratory, nine development flights, twelve scored windows',
        aggregation='average windows within flight, equal weight per flight',
        candidate=candidate, sources={str(p.relative_to(root.parent)): sha(p) for p in
            (ledger_path, analysis / 'paired-trajectory.csv', analysis / 'window-outcomes.csv')},
        archived_cases=72, audited_control_candidate_pairs=24, common_horizon_rows=96,
        summaries=summaries, mean_cpu_s_by_flight={f: {a: fmean(v) for a, v in d.items()}
            for f, d in costs.items()}, windows=detail)


if __name__ == '__main__':
    result = audit()
    output = root / 'ledger/C-flight-effects.json'
    if output.is_file():
        assert result == json.loads(output.read_text())
    else:
        write_once(output, result)
    for control, d in result['summaries'].items():
        print(control, d['mean_delta_B'], d['mean_delta_BU'], d['counts_delta_B'], d['reasons'])
