"""Opt-in E8 development orchestration. Never resume or overwrite a destination."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from development.preflight import check

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_once(path, value):
    """Publish a complete JSON file using atomic, exclusive hard-link creation."""
    path = Path(path)
    raw = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    fd, name = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, path)
    finally:
        os.unlink(name)


def publish(stage, destination):
    """Expose all staged artifacts at once; symlink creation never replaces a name.

    The staging directory is retained as the immutable publication backing store.
    Filesystems without symlink support fail closed; no rename/overwrite fallback.
    """
    os.symlink(os.path.relpath(stage, destination.parent), destination,
               target_is_directory=True)


def validate_request(request, *, allowed_roles=('development',)):
    cases = request['cases']
    if not cases:
        raise ValueError('At least one case is required')
    ids = set()
    for case in cases:
        name = case['id']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) or name in ids:
            raise ValueError('Case IDs must be unique safe path components')
        ids.add(name)
        if case['role'] not in allowed_roles:
            raise ValueError('This launcher is for development only')
        if case.get('filter_variant', 'frozen') not in ('frozen', 'audit'):
            raise ValueError('Unknown development filter variant')
        for key in ('cache', 'upstream', 'arm'):
            if not isinstance(case[key], str) or not case[key]:
                raise ValueError(f'Missing {key}')
        for key in ('cache', 'upstream', 'schedule_from'):
            if key in case and not Path(case[key]).is_absolute():
                raise ValueError(f'{key} must be an absolute path')
        for key, default in (('start', 0), ('duration', None)):
            value = case.get(key, default)
            if value is None and key == 'duration':
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (key == 'duration' and value == 0):
                raise ValueError(f'Invalid {key}')
        if case.get('packets') and case.get('probe'):
            raise ValueError('Choose packets or probe capture, not both')
        timeout = case.get('timeout_s')
        if timeout is not None and (not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError('Invalid timeout_s')


def collect_provenance():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True, timeout=5).strip()
    files = list((ROOT / 'development').glob('*.py')) + [ROOT / 'development/inventory.json']
    files += [ROOT / 'G9_VIO_E8' / name for name in ('freeze.json', 'models.json', 'scales.json', 'decision.json')]
    return dict(head=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                environment=check(), hardware_extra='GPU not used; RAM/CPU model not measured',
                seed_policy='Frozen source seeds unchanged; cache seed recorded in case input.json')


def process_worker(case, stage):
    with (stage / 'worker.stdout').open('x') as stdout, (stage / 'worker.stderr').open('x') as stderr:
        result = subprocess.run([sys.executable, '-B', '-m', 'development.worker',
                                 str(stage / 'request.json'), str(stage)],
                                cwd=ROOT, stdout=stdout, stderr=stderr,
                                timeout=case.get('timeout_s'))
    return result.returncode


def run_batch(request, output, worker=process_worker, provenance=None, *, allowed_roles=('development',), before_dispatch=None):
    validate_request(request, allowed_roles=allowed_roles)
    # Do not resolve the leaf: even an existing dangling symlink must be refused.
    output = Path(os.path.abspath(output))
    output.mkdir()  # Exclusive reservation; parent must already exist.
    write_once(output / 'requested.json', dict(
        schema_version=1, cases=request['cases'], output=str(output),
        created_utc=datetime.now(timezone.utc).isoformat(),
        provenance=provenance if provenance is not None else collect_provenance()))
    for name in ('cases', 'status', '.staging'):
        (output / name).mkdir()
    if before_dispatch is not None:
        before_dispatch()
    failed = False
    for case in request['cases']:
        stage = Path(tempfile.mkdtemp(prefix=case['id'] + '-', dir=output / '.staging'))
        status = {'id': case['id'], 'status': 'failed'}
        try:
            write_once(stage / 'request.json', case)
            code = worker(case, stage)
            if code < 0:
                status.update(status='aborted', exit_code=code, published=False)
            elif code == 2 and (stage / 'rejection.json').is_file():
                rejection=read_json(stage / 'rejection.json')
                status.update(status='rejected', exit_code=code, published=False,
                              error=rejection['reason'])
                if 'evaluation_window' in rejection:
                    status['evaluation_window']=rejection['evaluation_window']
            elif code != 0 and (stage / 'failure.json').is_file():
                status.update(status='failed', exit_code=code, published=False, failure=read_json(stage / 'failure.json'))
            else:
                log = read_json(stage / 'run.json')
                if not (stage / 'trajectory.npz').is_file():
                    raise ValueError('Missing trajectory')
                hard_failure = log['failure'] is not None or code != 0
                state = 'failed' if hard_failure else (
                    'deferred' if log['initialization'] is None and log['published'] == 0 else 'complete')
                write_once(stage / 'complete.json', dict(status=state, exit_code=code,
                           artifacts=sorted(p.name for p in stage.iterdir() if p.is_file())))
                publish(stage, output / 'cases' / case['id'])
                status.update(status=state, exit_code=code, published=True)
        except subprocess.TimeoutExpired:
            status.update(status='timed_out', error='worker timeout', published=False)
        except Exception as exc:
            status.update(error=type(exc).__name__ + ': ' + str(exc), published=False)
        # BaseException (interrupt/termination) leaves a declared incomplete case.
        write_once(output / 'status' / (case['id'] + '.json'), status)
        failed |= status['status'] not in ('complete', 'deferred')
    return 1 if failed else 0


def summarize(output):
    """Read the requested denominator, including absent cases. Writes nothing.

    This is case accounting, not a numerical score or a new scientific metric.
    Only a terminal status plus a complete publication can establish completion.
    """
    output = Path(output)
    request = read_json(output / 'requested.json')
    rows = []
    for case in request['cases']:
        row = dict(id=case['id'], request=case, status='incomplete')
        try:
            status = read_json(output / 'status' / (case['id'] + '.json'))
            if status['id'] != case['id']:
                raise ValueError('Status identity mismatch')
            if status.get('published'):
                folder = output / 'cases' / case['id']
                marker = read_json(folder / 'complete.json')
                if marker['status'] != status['status'] or not {'run.json', 'trajectory.npz'}.issubset(marker['artifacts']):
                    raise ValueError('Invalid completion marker')
                for name in marker['artifacts']:
                    if Path(name).name != name or not (folder / name).is_file():
                        raise ValueError('Incomplete artifacts')
            elif status['status'] not in ('failed', 'timed_out', 'rejected', 'aborted'):
                raise ValueError('Unpublished completion')
            row.update(status)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        rows.append(row)
    return dict(denominator=len(rows), counts=dict(Counter(r['status'] for r in rows)), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('request', type=Path); run.add_argument('output', type=Path)
    summary = commands.add_parser('summary'); summary.add_argument('output', type=Path)
    score = commands.add_parser('score'); score.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'score':
        from development.scoring import score_batch
        result = score_batch(args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(any(r['status'] not in ('complete','deferred') or r['score_status'] == 'invalid'
                       for r in result['cases']))
    if args.command == 'summary':
        result = summarize(args.output)
        print(json.dumps(result, indent=2))
        return int(any(r['status'] not in ('complete', 'deferred') for r in result['cases']))
    return run_batch(read_json(args.request), args.output)


if __name__ == '__main__':
    sys.exit(main())
