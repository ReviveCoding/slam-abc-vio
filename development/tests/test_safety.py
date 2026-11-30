"""Dependency-free regression tests; all generated artifacts stay in /tmp."""
import hashlib
from contextlib import nullcontext
import importlib.machinery
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from development import launch, upstream, preflight


def request():
    return {'cases': [dict(id=name, cache='/synthetic/cache.npz',
                           upstream='/synthetic/upstream', arm='E7',
                           role='development', start=0, duration=1)
                      for name in ('first', 'second')]}


def worker(case, stage):
    (stage / 'trajectory.npz').write_bytes(b'full horizon including missing rows')
    (stage / 'run.json').write_text(json.dumps(dict(
        failure=None, initialization={'kind': 'static'}, frames=20, published=10)))
    return 0


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / 'batch'

    def run_batch(self, work=worker, req=None):
        return launch.run_batch(req or request(), self.out, worker=work, provenance={})

    def test_existing_destination_rejects_every_request_change(self):
        self.out.mkdir()
        existing = self.out / 'E7.alias.json'
        existing.write_bytes(b'old evidence')
        for field, value in [('cache', '/changed.npz'), ('arm', 'candidate'),
                             ('start', 20), ('duration', 40), ('upstream', '/other')]:
            req = request(); req['cases'][0][field] = value
            with self.assertRaises(FileExistsError):
                self.run_batch(req=req)
            self.assertEqual(existing.read_bytes(), b'old evidence')
        self.assertEqual(list(self.out.iterdir()), [existing])

    def test_competing_reservations_have_one_winner(self):
        def attempt():
            try:
                return self.run_batch()
            except FileExistsError:
                return 'collision'
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: attempt(), range(2)))
        self.assertCountEqual(results, [0, 'collision'])

    def test_publication_rejects_alias_and_directory_collisions(self):
        stage = Path(self.tmp.name) / 'stage'; stage.mkdir()
        dest = Path(self.tmp.name) / 'alias.json'; dest.write_bytes(b'original')
        with self.assertRaises(FileExistsError):
            launch.publish(stage, dest)
        self.assertEqual(dest.read_bytes(), b'original')
        directory = Path(self.tmp.name) / 'existing'; directory.mkdir()
        with self.assertRaises(FileExistsError):
            launch.publish(stage, directory)

    def test_hard_failure_keeps_trajectory_and_log(self):
        def failed(case, stage):
            worker(case, stage)
            (stage / 'run.json').write_text(json.dumps(dict(
                failure={'frame': 2, 'type': 'SyntheticError'},
                initialization=None, frames=20, published=0)))
            return 1
        self.assertEqual(self.run_batch(failed), 1)
        report = launch.summarize(self.out)
        self.assertEqual(report['denominator'], 2)
        self.assertEqual([c['status'] for c in report['cases']], ['failed'] * 2)
        self.assertEqual((self.out / 'cases/first/trajectory.npz').read_bytes(),
                         b'full horizon including missing rows')
        self.assertEqual(json.loads((self.out / 'cases/first/run.json').read_text())['failure']['frame'], 2)

    def test_zero_exit_cannot_hide_replay_failure(self):
        def failed(case, stage):
            worker(case, stage)
            log = json.loads((stage / 'run.json').read_text())
            log['failure'] = {'type': 'ReplayError'}
            (stage / 'run.json').write_text(json.dumps(log))
            return 0
        self.assertEqual(self.run_batch(failed), 1)
        self.assertEqual(launch.summarize(self.out)['cases'][0]['status'], 'failed')

    def test_deferred_is_distinct_and_not_hard_failure(self):
        def deferred(case, stage):
            worker(case, stage)
            (stage / 'run.json').write_text(json.dumps(dict(
                failure=None, initialization=None, frames=20, published=0)))
            return 0
        self.assertEqual(self.run_batch(deferred), 0)
        self.assertEqual([c['status'] for c in launch.summarize(self.out)['cases']], ['deferred'] * 2)

    def test_seed_probe_and_partial_publication_failures_keep_denominator(self):
        for partial in (False, True):
            with self.subTest(partial=partial):
                self.out = Path(self.tmp.name) / str(partial)
                def failed(case, stage):
                    if partial:
                        (stage / 'trajectory.npz').write_bytes(b'partial')
                    raise RuntimeError('publication' if partial else 'seed probe')
                self.assertEqual(self.run_batch(failed), 1)
                self.assertEqual([c['status'] for c in launch.summarize(self.out)['cases']], ['failed'] * 2)
                self.assertFalse((self.out / 'cases/first').exists())

    def test_publication_failure_is_recorded(self):
        with patch.object(launch, 'publish', side_effect=OSError('injected')):
            self.assertEqual(self.run_batch(), 1)
        self.assertEqual(launch.summarize(self.out)['denominator'], 2)
        self.assertEqual(launch.summarize(self.out)['cases'][0]['status'], 'failed')

    def test_interrupt_leaves_current_and_unstarted_cases_incomplete(self):
        def interrupted(case, stage):
            self.assertEqual(launch.summarize(self.out)['denominator'], 2)
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_batch(interrupted)
        self.assertEqual([c['status'] for c in launch.summarize(self.out)['cases']], ['incomplete'] * 2)

    def test_missing_completion_or_artifact_is_incomplete(self):
        self.run_batch()
        (self.out / 'cases/first/complete.json').unlink()
        (self.out / 'cases/second/run.json').unlink()
        self.assertEqual([c['status'] for c in launch.summarize(self.out)['cases']], ['incomplete'] * 2)

    def test_timeout_is_counted_and_nonzero(self):
        def timeout(case, stage):
            raise subprocess.TimeoutExpired('synthetic', 1)
        self.assertEqual(self.run_batch(timeout), 1)
        self.assertEqual([c['status'] for c in launch.summarize(self.out)['cases']], ['timed_out'] * 2)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name)
        self.pins = {}
        for name in ('msckf', 'feature', 'utils', 'config', 'image'):
            raw = b'# stub\n'; (self.source / (name + '.py')).write_bytes(raw)
            self.pins[name + '.py'] = hashlib.sha1(b'blob 7\0' + raw).hexdigest()
        self.modules = {}
        for filename in self.pins:
            name = filename[:-3]; m = types.ModuleType(name)
            m.__file__ = str(self.source / filename)
            m.__spec__ = importlib.machinery.ModuleSpec(name, None, origin=m.__file__)
            self.modules[name] = m
        self.addCleanup(setattr, sys, 'path', sys.path[:])

    def load(self):
        return upstream.load_upstream(self.source, self.pins)

    def test_foreign_or_missing_cached_origin_rejected_for_every_pin(self):
        for name in self.modules:
            for origin in (None, '/foreign/module.py'):
                bad = types.ModuleType(name)
                if origin: bad.__file__ = origin
                with patch.dict(sys.modules, {**self.modules, name: bad}):
                    with self.assertRaises(ImportError): self.load()

    def test_repeat_load_and_path_restore(self):
        sys.path.extend([str(self.source), str(self.source)])
        original = sys.path[:]
        with patch.dict(sys.modules, self.modules):
            self.assertIs(self.load(), self.modules['msckf'])
            self.assertIs(self.load(), self.modules['msckf'])
        self.assertEqual(sys.path, original)

    def test_every_blob_is_checked_even_for_cached_modules(self):
        with patch.dict(sys.modules, self.modules):
            for filename in self.pins:
                path = self.source / filename; raw = path.read_bytes()
                path.write_bytes(b'tampered')
                with self.assertRaises(ValueError): self.load()
                path.write_bytes(raw)

    def test_foreign_resolved_origin_rejected_before_import(self):
        with patch.dict(sys.modules, {name: None for name in self.modules}):
            # Explicit None entries are blocked imports, not safe cached modules.
            with self.assertRaises(ImportError): self.load()
        with patch.dict(sys.modules, self.modules):
            del sys.modules['msckf']
            with patch('importlib.util.find_spec', return_value=importlib.machinery.ModuleSpec('msckf', None, origin='/foreign/msckf.py')):
                with self.assertRaises(ImportError): self.load()


class PreflightTests(unittest.TestCase):
    def test_unsupported_python_and_missing_dependencies(self):
        report = preflight.check(version=(3, 10, 12), find_spec=lambda name: None)
        self.assertFalse(report['ready'])
        self.assertFalse(report['python_supported'])
        self.assertEqual(set(report['missing']), {'numpy', 'scipy', 'yaml', 'psutil', 'cv2'})

    def test_supported_metadata_is_not_numerical_validation(self):
        report = preflight.check(version=(3, 11, 9), find_spec=lambda name: object())
        self.assertTrue(report['ready'])
        self.assertFalse(report['numerically_validated'])


class WorkerTests(unittest.TestCase):
    """Exercise the adapter itself with fake numerical modules, never replay data."""
    def setUp(self):
        from development import worker as adapter
        self.adapter = adapter
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.stage = Path(self.tmp.name)
        self.cache = self.stage / 'MH_01_easy.npz'
        metadata = dict(sequence='MH_01_easy', track_sha256='synthetic', seed=41,
                        config={'observation_noise': .035**2})
        sidecar = self.cache.with_suffix('.json')
        sidecar.write_text(json.dumps(metadata))
        entry = dict(sequence=metadata['sequence'], recorded_cache_sha256='synthetic',
                     role='development', metadata_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest())
        from development.contracts import registered_input
        self.enter_patch = patch.object(adapter, 'registered_input', lambda p: registered_input(p,[entry]))
        self.enter_patch.start()
        self.addCleanup(self.enter_patch.stop)
        self.case = request()['cases'][0] | {'cache': str(self.cache)}
        self.arrays = {'ns': [0, 1, 2], 'state': ['missing', 'missing', 'missing']}
        self.log = dict(failure={'frame': 1, 'type': 'Synthetic'},
                        initialization=None, frames=3, published=0)
        self.saved = []
        e7 = types.SimpleNamespace(
            load_sensors=lambda cache: ({}, metadata),
            json_val=lambda value: value)
        self.runner = types.SimpleNamespace(
            e7=e7, replay=types.SimpleNamespace(PIN={}),
            arms=lambda: {'E7': dict(init='E7', schedule='auto')},
            cut=lambda *args: {}, replay_one=lambda *args, **kw: (self.arrays, self.log))
        self.experiment = types.SimpleNamespace(inspect_seed=lambda *args: ((), {}))
        def save(stream, **arrays):
            self.saved.append(arrays)
            stream.write(b'synthetic trajectory')
        self.modules = {'runner': self.runner, 'experiment': self.experiment,
                        'freeze': types.SimpleNamespace(verify=lambda: None),
                        'numpy': types.SimpleNamespace(savez_compressed=save)}
        self.addCleanup(setattr, sys, 'path', sys.path[:])

    def execute(self):
        audit = types.SimpleNamespace(finish=lambda arrays, log: None)
        with patch.dict(sys.modules, self.modules), patch.object(self.adapter, 'check', return_value={'ready': True}), patch.object(
                self.adapter, 'filter_runtime', return_value=nullcontext(audit)):
            return self.adapter.execute(self.case, self.stage)

    def test_worker_preserves_failed_arrays_and_returns_nonzero(self):
        self.assertEqual(self.execute(), 1)
        self.assertIs(self.saved[0]['state'], self.arrays['state'])
        self.assertEqual(len(self.saved[0]['ns']), 3)
        self.assertEqual(json.loads((self.stage / 'run.json').read_text())['failure'], self.log['failure'])

    def test_seed_probe_exception_prevents_completion(self):
        def fail(*args): raise RuntimeError('seed probe failed')
        self.experiment.inspect_seed = fail
        with self.assertRaisesRegex(RuntimeError, 'seed probe'):
            self.execute()
        self.assertFalse((self.stage / 'run.json').exists())

    def test_between_trajectory_and_log_failure_never_completes(self):
        with patch.object(self.adapter.json, 'dump', side_effect=OSError('log publication failed')):
            with self.assertRaises(OSError): self.execute()
        self.assertTrue((self.stage / 'trajectory.npz').exists())
        self.assertFalse((self.stage / 'complete.json').exists())

    def test_confirmation_input_rejected_before_loading_sensors(self):
        self.cache.with_suffix('.json').write_text('{"sequence":"MH_02_easy"}')
        with patch.object(self.runner.e7, 'load_sensors', side_effect=AssertionError('must not read cache')):
            with self.assertRaisesRegex(ValueError, 'development flight'): self.execute()

    def test_synthetic_batch_process_exit_is_nonzero(self):
        code = '''
import json, sys
from pathlib import Path
from development.launch import run_batch
request = json.loads(sys.argv[1])
def worker(case, stage):
    (stage / 'trajectory.npz').write_bytes(b'full horizon')
    (stage / 'run.json').write_text(json.dumps(dict(failure={'frame': 0}, initialization=None, published=0)))
    return 0
sys.exit(run_batch(request, Path(sys.argv[2]), worker=worker, provenance={}))
'''
        result = subprocess.run([sys.executable, '-B', '-c', code, json.dumps(request()), str(self.stage / 'batch')],
                                cwd=launch.ROOT, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(launch.summarize(self.stage / 'batch')['counts'], {'failed': 2})


class InventoryTests(unittest.TestCase):
    def test_references_hashes_and_scientific_roles(self):
        root = launch.ROOT
        inv = json.loads((root / 'development/inventory.json').read_text())
        decision = json.loads((root / 'G9_VIO_E8/decision.json').read_text())
        for ref in inv['references']:
            self.assertTrue((root / ref).is_file(), ref)
        groups = {'development': [], 'historical_confirmation': []}
        for item in inv['datasets']:
            path = root / item['metadata']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item['metadata_sha256'])
            data = json.loads(path.read_text())
            self.assertEqual(data['track_sha256'], item['recorded_cache_sha256'])
            self.assertFalse(item['asset_bytes_verified'])
            groups[item['role']].append(item['sequence'])
        self.assertCountEqual(groups['development'], decision['development'])
        self.assertCountEqual(groups['historical_confirmation'], decision['blind'])
        model = json.loads((root / 'G9_VIO_E8/models.json').read_text())
        self.assertEqual(model['training'], 'V1_01_easy only')


if __name__ == '__main__':
    unittest.main()
