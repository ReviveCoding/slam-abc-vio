"""Bounded synthetic suite and plan isolation. Never discover or run real-data replays."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from development.launch import ROOT,read_json


def prevent_flight_reads(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
        return
    p=Path(os.fsdecode(args[0])).absolute()
    if p.suffix.lower() in {'.npz','.zip','.bag','.png','.csv','.db3'} and not p.is_relative_to(Path(tempfile.gettempdir())):
        raise AssertionError('Synthetic verification refused a dataset or result read: '+str(p))


def verify_plan():
    from development import integrated
    forbidden=('numpy','scipy','cv2','runner','scoring','development.integrated_runtime',
               'development.integrated_studies','development.integrated_engine','development.worker')
    if any(k in sys.modules for k in forbidden):
        raise RuntimeError('Run this preflight in a fresh interpreter')
    blocked=[]
    class Sentinel:
        def find_spec(self,fullname,path=None,target=None):
            if fullname in forbidden:
                blocked.append(fullname)
                raise AssertionError('Workload import in plan: '+fullname)
    guard=Sentinel()
    sys.meta_path.insert(0,guard)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'plan.json'
            integrated.main(['--output',str(output)])
            plan=read_json(output)
            expected={(seq,cond,20,40) for seq in integrated.PRIMARY for cond in ('E7','depth_consensus')}
            actual={(r['sequence'],r['condition'],r['start'],r['duration']) for r in plan['cases']}
            if len({r['id'] for r in plan['cases']})!=14 or actual!=expected or blocked:
                raise AssertionError('Invalid primary plan')
            if plan['denominator']!=14 or len(plan['cases'])!=14 or plan['backend']!='frozen':
                raise AssertionError('Wrong B denominator or backend')
            for first,second in zip(plan['cases'][::2],plan['cases'][1::2]):
                for key in ('sequence','cache','input_sha256','archive_sha256','sidecar_sha256','frontend_seed',
                            'geometry_seed','start','duration','filter_variant','upstream'):
                    if first[key]!=second[key]:
                        raise AssertionError('Unpaired B input: '+key)
                if (first['filter_variant']!='frozen' or first['settings']['init']!='E7' or
                    second['settings']!=dict(first['settings'],init='depth_consensus')):
                    raise AssertionError('B policies differ outside initialization')
            previous=read_json(ROOT/'development/first14-plan.json')
            # The reference uses paths relative to the repository so the same
            # scientific plan can be compared across independent checkouts.
            portable_cases = []
            for current, reference in zip(plan['cases'], previous['cases'], strict=True):
                case = dict(current)
                for field in ('cache', 'upstream'):
                    relative = Path(reference[field])
                    if relative.is_absolute() or '..' in relative.parts:
                        raise AssertionError('Reference path must be repository-relative: ' + field)
                    if Path(case[field]).resolve() != (ROOT / relative).resolve():
                        raise AssertionError('Registered path differs: ' + case['id'] + ' ' + field)
                    case[field] = relative.as_posix()
                portable_cases.append(case)
            portable = dict(plan, cases=portable_cases)
            changes={}
            for i,(old,new) in enumerate(zip(previous['cases'],portable['cases'],strict=True)):
                for key in old.keys() | new.keys():
                    if old.get(key)!=new.get(key):
                        changes[f'cases[{i}].{key}']=[old.get(key),new.get(key)]
            changes.update({k:[previous.get(k),portable.get(k)] for k in (previous.keys() | portable.keys())-{'cases'}
                            if previous.get(k)!=portable.get(k)})
            if changes:
                raise AssertionError('Registered plan differs: '+json.dumps(changes, sort_keys=True))
            future=['--mode','run','--study','B','--backend','frozen','--output','runs/integrated-v1-b-first14']
            args=integrated.parser().parse_args(future)
            if ((args.mode,args.study,args.backend)!=('run','B','frozen') or
                args.output!=Path('runs/integrated-v1-b-first14')):
                raise AssertionError('Invalid future command')
            print(json.dumps(dict(requests=14,unique=14,workload_imports=blocked,run_dispatched=False,
                                  future_argv=future,output_exists=os.path.lexists(ROOT/args.output),
                                  previous_sha256=integrated.fingerprint(previous),changed_fields=changes,
                                  plan_sha256=integrated.fingerprint(portable))))
    finally:
        sys.meta_path.remove(guard)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('check',choices=('plan','synthetic','static'))
    check=parser.parse_args(argv).check
    sys.addaudithook(prevent_flight_reads)
    if check=='plan':
        verify_plan()
        return 0
    if check=='static':
        files=sorted((ROOT/'development').rglob('*.py'))
        for p in files:
            compile(p.read_bytes(),str(p),'exec')
        print(f'{len(files)} Python files compiled in memory')
        return 0
    loader=unittest.defaultTestLoader
    tests=unittest.TestSuite()
    names=['test_verify_inputs','test_integrated','test_integrated_studies','test_integrated_fixes','test_tumvi_adapter','test_pass2','test_safety',
           'test_restart_pilot.PilotContracts']
    for module in names:
        tests.addTests(loader.loadTestsFromName('development.tests.'+module))
    from development.tests.test_restart_pilot import PilotNumerics
    for name in ('test_priority_at_same_frame_and_no_restart','test_failure_reason_motion_and_imu_coverage',
                 'test_gyro_rejects_bad_local_rotation_keeps_left_only_for_pnp',
                 'test_no_imu_or_nonfinite_imu_cannot_trigger_recovery',
                 'test_missing_right_at_recovery_entry_preserves_metric_and_requires_confirmation'):
        tests.addTest(PilotNumerics(name))
    return int(not unittest.TextTestRunner(verbosity=1).run(tests).wasSuccessful())


if __name__=='__main__':
    sys.exit(main())
