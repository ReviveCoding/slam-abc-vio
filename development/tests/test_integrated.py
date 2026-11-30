"""Deterministic sensor fixtures only. No flight cache or recorded trajectories are opened."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from development import integrated as cli
from development import integrated_runtime as rt
from development.launch import ROOT,read_json,write_once


def fixture(n=64):
    runner=rt.bootstrap()
    info=read_json(ROOT/'G9_VIO_E8/development_data/MH_01_easy.json')
    info=dict(info,sequence='synthetic',track_sha256='synthetic')
    cfg=runner.replay.config_from_trace(info['config'])
    random=np.random.default_rng(42)
    X=random.uniform([-1,-1,2],[1,1,4],(24,3))
    right=X@cfg.T_cn_cnm1[:3,:3].T+cfg.T_cn_cnm1[:3,3]
    z=np.c_[X[:,:2]/X[:,2:],right[:,:2]/right[:,2:]]
    times=1_000_000_000+np.arange(n,dtype=np.int64)*50_000_000
    it=np.arange(times[0],times[-1]+1,5_000_000,dtype=np.int64)
    s=dict(stamps=times,imu_ns=it,imu=np.tile([0.,0.,0.,0.,0.,9.81],(len(it),1)),
           ids=np.tile(np.arange(len(X)),n),ptr=np.arange(n+1)*len(X),z=np.tile(z,(n,1)),
           quality=np.ones((n*len(z),3)))
    case=dict(cli.plan()['cases'][0],sequence='synthetic',input_sha256='synthetic',start=0,duration=3.15)
    return case,s,info


def truth(t):
    return np.zeros((len(t),3)),Rotation.identity(len(t)),np.ones(len(t),bool)


class Contracts(unittest.TestCase):
    def test_partial_development_plan_is_hash_bound_and_unsealed(self):
        import hashlib
        manifest=cli.plan('E',resources={'development_conditions':['automatic-targeted','E7-normal']})
        self.assertEqual(manifest['denominator'],18)
        self.assertEqual({r['condition'] for r in manifest['cases']},{'automatic-targeted','E7-normal'})
        for study,subset in [('B',['E7']),('G',['E7']),('E',['missing'])]:
            with self.assertRaises(ValueError):
                cli.plan(study,resources={'development_conditions':subset})
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'resource.json'
            write_once(f,{'development_conditions':['automatic-targeted','E7-normal']})
            args=['--mode','plan','--study','E','--resources',str(f),'--output',str(Path(temp)/'plan.json'),
                  '--registration-sha256',hashlib.sha256(f.read_bytes()).hexdigest(),'--plan-sha256',cli.fingerprint(manifest)]
            self.assertEqual(cli.main(args),0)
            f.write_text('{}')
            with patch('sys.stderr'),self.assertRaises(SystemExit):
                cli.main(args)

    def test_managed_development_resumes_after_one_completed_worker(self):
        from development.managed_study import run_locked
        case,s,info=fixture(12)
        cases=[dict(case,id='resume-one'),dict(case,id='resume-two',condition='depth_consensus',
                  settings=dict(case['settings'],init='depth_consensus'))]
        req=dict(study='B',backend='frozen',cases=cases)
        calls=[]
        def run_case(c,stage):
            calls.append(c['id'])
            if calls==['resume-one','resume-two']:
                raise KeyboardInterrupt()
            return rt.run_case(stage,loader=lambda unused:(s,info))
        def execute(req,out,res,case_worker):
            return rt.execute(req,out,res,case_worker=case_worker,reference=lambda c,t:(truth(t),None,{}))
        with tempfile.TemporaryDirectory() as tmp, patch('development.managed_study.time.sleep'):
            folder=Path(tmp)
            with self.assertRaises(KeyboardInterrupt):
                run_locked(req,folder,{},execute,run_case)
            self.assertEqual(run_locked(req,folder,{},execute,run_case),0)
            card=read_json(folder/'complete.json')
            self.assertEqual((card['requested'],card['scores_by_status']),(2,{'scored':2}))
            self.assertEqual(calls,['resume-one','resume-two','resume-two'])
            self.assertEqual(run_locked(req,folder,{},execute,run_case),0)
            self.assertEqual(len(calls),3)
            receipt=read_json(folder/'requests/resume-one/worker.json')
            (Path(receipt['stage'])/'input.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'changed'):
                run_locked(req,folder,{},execute,run_case)

    def test_managed_attempt_receipt_rejects_changed_evidence(self):
        from development.managed_followup import ensure,request_receipt
        case=dict(id='C-synthetic',input_sha256='abc',settings={'expand':True},start=60,duration=40,
                  followup={'checkpoint_sha256':'xyz','source_run_sha256':'prior'})
        binding=dict(head='revision',source_sha256={'module':'hash'},resource_sha256='resource')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            q=folder/'cases'/case['id']
            q.mkdir(parents=True)
            (folder/'status').mkdir()
            write_once(folder/'requested.json',dict(cases=[case],provenance=binding))
            write_once(folder/'scores.json',dict(denominator=1,provenance=binding,
                cases=[dict(id=case['id'],request=case,status='deferred',score_status='scored')]))
            write_once(folder/'status'/(case['id']+'.json'),dict(id=case['id'],status='deferred',published=True))
            write_once(q/'run.json',dict(initialization=None))
            receipt=folder/'receipt.json'
            ensure(receipt,request_receipt(folder,case,binding))
            ensure(receipt,request_receipt(folder,case,binding))
            with self.assertRaises(ValueError):
                request_receipt(folder,case,dict(binding,head='other'))
            (q/'run.json').write_text('{}')
            with self.assertRaises(ValueError):
                ensure(receipt,request_receipt(folder,case,binding))

    def test_registered_counterfactual_windows(self):
        starts={f:[0,20,40] for f in cli.FIT+cli.CAL+cli.SELECT}
        resources={'label_window_starts':starts}
        cases=cli.plan('labels',resources=resources)['cases']
        self.assertEqual(len({c['id'] for c in cases}),27)
        self.assertEqual([(c['start'],c['duration']) for c in cases[:3]],[(0,40),(20,40),(40,40)])
        with self.assertRaises(ValueError):
            cli.plan('G',resources=resources)
        for invalid in ([20,20],[20,-1],[True],[]):
            with self.assertRaises(ValueError):
                cli.plan('labels',resources={'label_window_starts':dict(starts,V1_01_easy=invalid)})

    def test_plan_is_metadata_only_and_cli_args(self):
        import builtins
        import sys
        opened=[]
        original=builtins.open
        def observe(path,*args,**kw):
            if isinstance(path,(str,Path)) and Path(path).suffix in ('.npz','.zip','.bag'):
                opened.append(str(path))
                self.fail('Sensor data access')
            return original(path,*args,**kw)
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            p=Path(tmp)/'plan.json'
            for path in ('development.integrated.worker','development.integrated_runtime.read_sensors',
                         'development.integrated_runtime.execute','development.integrated_runtime.score'):
                stack.enter_context(patch(path,side_effect=AssertionError('unexpected plan dispatch')))
            stack.enter_context(patch('builtins.open',observe))
            self.assertEqual(cli.main(['--output',str(p)]),0)
            r=read_json(p)
            self.assertEqual(len(set(c['id'] for c in r['cases'])),14)
            self.assertEqual({(c['sequence'],c['start'],c['duration'],c['condition']) for c in r['cases']},
                {(f,20,40,v) for f in cli.PRIMARY for v in ('E7','depth_consensus')})
            self.assertEqual(opened,[])
            args=cli.parser().parse_args(['--mode','run','--study','B','--backend','frozen','--output',str(p.parent/'future')])
            self.assertEqual(args.mode,'run')
            self.assertFalse((p.parent/'future').exists())
            self.assertEqual(cli.plan('G')['cases'],[])
            self.assertTrue(cli.plan('G')['unavailable'])

    def test_pilot_metadata_only(self):
        metrics = dict(no_output_s=1, bad_published_s=0, good_published_s=2,
                       published_unscored_s=1, camera_gap_s=0, span_s=4)
        counts = {str(h): {'n': 3} for h in (1, 5, 10, 20)}
        requests, scores, verified = [], [], []
        with tempfile.TemporaryDirectory() as tmp, patch.object(rt, 'HISTORY', tmp):
            folder = Path(tmp)
            for flight, groups in enumerate(((0, 1, 0, 1, 0), (0, 0, 0, 0, 0), (0, 1, 1, 0, 1))):
                sequence = f'synthetic-{flight}'
                for arm, group in enumerate(groups):
                    case_id = f'{sequence}-{arm}'
                    owner = f'{sequence}-{groups.index(group)}'
                    case = dict(id=case_id, sequence=sequence, cache=sequence, upstream='filter',
                                filter_variant='frozen', restart=True, start=20, duration=40)
                    seed = dict(frame=group + 1, stamp=100 + group, kind='static',
                                gravity_m_s2=9.81, gyro_bias=[0, 0, 0], accel=[0, 0, 9.81])
                    target = folder / 'cases' / case_id
                    target.mkdir(parents=True)
                    write_once(target / 'run.json', dict(failure=None, arm={'init': arm},
                               input_sha256=sequence, initialization=seed))
                    requests.append(case)
                    scores.append(dict(id=case_id, request=case, trajectory_owner=owner,
                                       score_status='scored', metrics=metrics,
                                       paired={'E7': counts, 'condition': counts}))
                    verified.append(dict(id=case_id, seed_exact=True, decisions_exact=True))
            write_once(folder / 'requested.json', {'cases': requests})
            write_once(folder / 'scores.json', {'cases': scores})
            write_once(folder / 'verification.json', dict(cases=verified,
                       all_final_seeds_and_decisions_exact=True,
                       independent_full_replay={'exact': {'state': True}}))
            audit = rt.pilot_audit()
            self.assertEqual((audit['requested'], len(audit['flights']), audit['unique_trajectories']), (15, 3, 5))
            # An alias must agree with the initialization stored by its trajectory owner.
            alias = folder / 'cases' / 'synthetic-0-4' / 'run.json'
            altered = read_json(alias)
            altered['initialization']['frame'] += 1
            alias.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, 'Historical reuse provenance mismatch'):
                rt.pilot_audit()

    def test_integrated_terminal_failure_denominator(self):
        import subprocess
        cases=[dict(c,id=k) for c,k in zip(cli.plan()['cases'],('refused','timeout','aborted','numerical'))]
        def fail(c,stage):
            if c['id']=='refused':
                write_once(stage/'rejection.json',dict(reason='synthetic resource missing'))
                return 2
            if c['id']=='timeout':
                raise subprocess.TimeoutExpired('synthetic',1)
            if c['id']=='numerical':
                write_once(stage/'failure.json',dict(phase='estimation',type='ValueError',detail='synthetic failure'))
                return 1
            return -15
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'ledger'
            result=rt.execute(dict(study='B',backend='frozen',cases=cases),out,{},case_worker=fail,
                              reference=lambda *_:self.fail('unexpected reference read'))
            self.assertEqual(result,1)
            ledger=read_json(out/'scores.json')
            self.assertEqual(ledger['denominator'],4)
            self.assertEqual(ledger['counts'],dict(rejected=1,timed_out=1,aborted=1,failed=1))
            self.assertEqual(ledger['score_counts'],dict(unscored=4))
            self.assertEqual(ledger['cases'][-1]['failure']['phase'],'estimation')

    def test_numerical_filter_and_offline_score_through_batch(self):
        case,s,info=fixture()
        case=dict(case,filter_variant='audit')
        req=dict(study='B',backend='audit',cases=[case])
        def worker(c,stage):
            return rt.run_case(stage,loader=lambda c:(s,info))
        ref=lambda c,t:(truth(t),None,{})
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'batch'
            self.assertEqual(rt.execute(req,folder,{},case_worker=worker,reference=ref),0,
                             list((folder/'status').glob('*.json')))
            scores=read_json(folder/'scores.json')
            row=scores['cases'][0]
            self.assertEqual(row['score_status'],'scored',row)
            self.assertEqual(row['status'],'complete',row)
            self.assertGreater(row['metrics']['good_published_s'],0)
            self.assertEqual(row['metrics']['20']['n'],0)
            self.assertGreater(row['metrics']['U'],0)
            self.assertIsNotNone(row['metrics']['first_sustained_quality_s'])
            with self.assertRaises(FileExistsError):
                rt.execute(req,folder,{},case_worker=worker,reference=ref)
            self.assertEqual(len(list((folder/'status').glob('*.json'))),1)

    def test_causal_cut_and_frozen_equivalence(self):
        from development.integrated_engine import numerical,segment
        from development.worker import filter_runtime
        case,s,info=fixture(33)
        runner=rt.bootstrap()
        for name in ('E7','depth_consensus'):
            local=dict(case,settings=dict(case['settings'],init=name))
            arr,log=numerical(local,s,info)
            short,log0=numerical(local,segment(s,0,26),info)
            self.assertIsNone(log['failure'],log['failure'])
            np.testing.assert_equal(short['state'],arr['state'][:26])
            self.assertEqual(log['initialization']['stamp'],log0['initialization']['stamp'])
        source=Path(case['upstream'])
        with filter_runtime(runner,source,'frozen'):
            expected,_=runner.replay_one(s,info,source,runner.arms()['E7'])
        np.testing.assert_equal(expected['state'],arr['state'])
        with self.assertRaises(ValueError):
            numerical(case,dict(s,truth='forbidden'),info)

    def test_geometry_and_partial_stereo(self):
        case,s,info=fixture(2)
        from development.integrated_recovery import ResearchRecovery
        from development.integrated_geometry import solve
        from startup import stereo_frame
        cfg=rt.bootstrap().replay.config_from_trace(info['config'])
        ids=s['ids'][:24]
        z=s['z'][:24]
        old=stereo_frame(0,ids,z,cfg.T_cn_cnm1)
        q=old.xyz+[.08,0,0]
        new=np.c_[q[:,:2]/q[:,2:],np.full((len(q),2),np.nan)]
        hashes=set()
        for mode in ('native','depth_cov','bearing_cov','refit','hysteresis'):
            T,m=solve(old,ids,new,cfg,dict(case['settings'],refinement=mode,samples=12))
            self.assertEqual(m['inliers'],24)
            self.assertGreater(m['weak_translation'],0)
            hashes.add(m['sample_sha256'])
            p=np.eye(4)
            p[:3,3]=[.08,0,0]
            np.testing.assert_allclose(T,np.linalg.solve(cfg.T_imu_cam0,np.linalg.solve(p,cfg.T_imu_cam0)),atol=1e-7)
        self.assertEqual(len(hashes),1)
        t=np.arange(0,250_000_001,5_000_000,dtype=np.int64)
        imu=np.tile([0,0,0,0,0,9.81],(len(t),1))
        rec=ResearchRecovery(cfg,dict(case['settings'],expand=True))
        rec.observe(0,ids,z,t[:1],imu[:1])
        rec.observe(t[-1],ids,new,t[1:],imu[1:])
        self.assertEqual(rec.links[-1]['method'],'pnp')
        self.assertEqual(rec.budget.calls,0)
        self.assertEqual(rec.links[-1]['expires']-t[-1],260_000_000)

    def test_no_reference_and_lost_anchor(self):
        rt.bootstrap()
        from development.integrated_statistics import measure,paired,contrast
        t=np.arange(101,dtype=np.int64)*50_000_000
        p,r,ok=truth(t)
        x=np.c_[p,r.as_quat(),p]
        m=measure(t,x,(p,r,~ok),{})
        self.assertAlmostEqual(m['U'],5)
        self.assertEqual(m['B'],0)
        y=x.copy()
        y[:70]=np.nan
        a,b=(measure(t,u,(p,r,ok),{}) for u in (x,y))
        d=contrast(a,b,paired(t,x,y,(p,r,ok)))
        self.assertIn('anchor3',d['missing_accuracy'])
        self.assertTrue(d['lost_reach'])
        self.assertEqual(a['20']['n'],0)

    def test_new_and_historical_decisions(self):
        from development.integrated_statistics import flight_summary
        row=dict(delta_B=-.6,delta_BU=0,delay=0,lost_reach=False,hard=False,failed_accuracy=[],
                 missing_accuracy=[],historical_gain=False)
        rows=[dict(row,flight=str(i)) for i in range(8)]
        self.assertEqual(flight_summary(rows,8,new=True,registration_n=8)['decision'],'eligible')
        self.assertEqual(flight_summary(rows,9,new=True,registration_n=8)['decision'],'hold')
        self.assertEqual(flight_summary([dict(row,flight=f) for f in cli.HISTORICAL],2,historical=True)['decision'],'hold')


class ReviewRegressions(unittest.TestCase):
    def test_registered_sensor_loader_through_sealed_scoring_and_retry(self):
        case,s,info=fixture(48)
        shift=1_400_000_000_000_000_037
        s=dict(s,stamps=s['stamps']+shift,imu_ns=s['imu_ns']+shift)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cache=root/'generated.npz'
            np.savez(cache,**s)
            info=dict(info,track_sha256=rt.digest(cache))
            write_once(cache.with_suffix('.json'),info)
            p,r,valid=truth(s['stamps'])
            ref=root/'generated-reference.npz'
            np.savez(ref,camera_ns=s['stamps'],body_position_m=p,body_q_xyzw=r.as_quat(),valid=valid)
            entry=dict(local_cache_candidate=str(cache),recorded_cache_sha256=rt.digest(cache),
                metadata_sha256=rt.digest(cache.with_suffix('.json')),recorded_archive_sha256='8'*64,
                reference=dict(path=str(ref),sha256=rt.digest(ref)),scene='generated',planned_flights=1,
                windows=[dict(mode='normal',start=0,duration=None)])
            marker=root/'seal'
            resources=dict(new_flights={'synthetic':entry},selected_initialization=dict(init='depth_consensus'),
                           confirmation=dict(once_marker=str(marker)))
            manifest=cli.plan('G',backend='audit',resources=resources)
            resources['confirmation'].update(plan_sha256=cli.fingerprint(manifest),
                source_sha256=rt.collect_provenance()['source_sha256'])
            out=root/'batch'
            # In-process worker preserves the verification audit hook on every data open.
            def worker(c,stage):
                return rt.run_case(stage)
            from copy import deepcopy
            bad=deepcopy(manifest)
            bad['cases'][0]['id']='invalid/id'
            bad_resources=dict(resources,confirmation=dict(resources['confirmation'],plan_sha256=cli.fingerprint(bad)))
            with self.assertRaisesRegex(ValueError,'safe path'):
                rt.execute(bad,root/'invalid',bad_resources,case_worker=lambda *_:self.fail('invalid dispatch'))
            self.assertFalse(marker.exists())
            code=rt.execute(manifest,out,resources,case_worker=worker)
            result=read_json(out/'scores.json')
            self.assertEqual(code,0,[(r['status'],r.get('error'),r.get('score_error')) for r in result['cases']])
            self.assertEqual(result['score_counts'],{'scored':3})
            self.assertEqual(result['flight_comparisons']['normal E7 -> selected']['decision'],'exact parity')
            first=out/'cases'/manifest['cases'][0]['id']
            log=read_json(first/'run.json')
            self.assertEqual(log['initial_filter']['ns'],log['initialization']['stamp'])
            self.assertIn(log['last_published_inertial']['ns'],s['stamps'])
            self.assertTrue(all(e['sensor_ns'] in s['stamps'] for e in log['callback_clock']))
            with self.assertRaisesRegex(ValueError,'marker'):
                rt.execute(manifest,root/'retry',resources,case_worker=lambda *_:self.fail('duplicate dispatch'))
            self.assertFalse((root/'retry').exists())
            # An analysis error after numerical metrics were computed must leave no usable contrast.
            with patch('development.integrated_diagnostics.link_table',side_effect=ValueError('invalid link log')):
                broken=rt.score(out)
            self.assertEqual(broken['denominator'],3)
            self.assertTrue(all(r['score_status']=='invalid' and 'metrics' not in r and 'comparisons' not in r
                                for r in broken['cases']))
            ref.write_bytes(b'changed generated asset')
            broken=rt.score(out)
            self.assertEqual(broken['score_counts'],{'invalid':3})
            ext=cli.plan('OpenVINS',resources=resources)
            self.assertEqual([c['role'] for c in ext['cases']],['confirmation','confirmation'])
            self.assertIn('confirmation_marker',ext)
            entry['windows']*=2
            with self.assertRaisesRegex(ValueError,'prospective event'):
                cli.plan('G',resources=resources)
            entry['windows']=[dict(mode='automatic',start=0,duration=40)]
            with self.assertRaisesRegex(ValueError,'prospective event'):
                cli.plan('G',resources=resources)

    def test_selection_uses_registered_control_and_every_requested_flight(self):
        from development.integrated_diagnostics import select_candidate
        trials=[c for c in cli.plan('F-vision')['cases'] if c['condition']=='direction-native' and c['split']=='selection']
        def scored(c):
            d=dict(delta_B=-.6,delta_BU=0.,hard=False,failed_accuracy=[],missing_accuracy=[],delay=0.,lost_reach=False)
            return dict(request=c,status='complete',score_status='scored',comparisons={
                'full-native -> direction-native':dict(contrast=d,initial_filter_equal=True),
                'full-fixed -> direction-native':dict(contrast=dict(d,delta_B=99),initial_filter_equal=False)})
        rows=list(map(scored,trials))
        card=dict(cases=rows,provenance=dict(source_sha256={'x':'sha'}))
        self.assertEqual(select_candidate([card])['selected_backend']['visual'],'direction')
        rows[-1]['status']='timed_out'
        self.assertIsNone(select_candidate([card])['selected_backend'])
        rows[-1].update(status='complete')
        rows[-1]['comparisons']['full-native -> direction-native']['initial_filter_equal']=False
        self.assertIsNone(select_candidate([card])['selected_backend'])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            select_candidate([card,card])

    def test_weights_unknown_first_release_and_missing_timing(self):
        from development.integrated_studies import weights,release_curves
        from development.integrated_recovery import FEATURES
        from development.integrated_filter import queue_cost
        w=weights([dict(flight='a',inclusion=.1),dict(flight='a',inclusion=.5),dict(flight='b',inclusion=.7)])
        np.testing.assert_allclose([w[:2].sum(),w[2],w[0]/w[1]],[.5,.5,5])
        with self.assertRaises(ValueError):
            weights([dict(flight='a',inclusion=float('nan'))])
        f=dict.fromkeys(FEATURES,3.)
        def row(ns,kind,answer):
            return dict(flight='a',ns=ns,kind=kind,features=dict(f,elapsed=ns),translation=answer)
        head=dict(mean=np.zeros(len(f)),scale=np.ones(len(f)),coef=np.zeros(len(f)),intercept=0.,threshold=.5)
        rows=[row(1,'fit',True),row(2,'validated',None),row(3,'validated',True),dict(kind='empty_window',flight='b')]
        points=release_curves(rows,dict(rotation=head,translation=head))
        elapsed=next(p for p in points if p['policy']=='elapsed' and p['threshold']==1.)
        self.assertEqual((elapsed['windows'],elapsed['assessable'],elapsed['delay_s']),(2,0,21.))
        self.assertIsNone(elapsed['false_publication_rate'])
        q=queue_cost(np.arange(4)*50_000_000,[.2,.1,np.nan,np.nan])
        self.assertEqual(q['processing_end_s'][2:],[None,None])
        self.assertEqual(q['measured_frames'],2)
        from development.integrated_diagnostics import matched_work
        base=dict(cost=dict(expansion_calls=2,expansion_cpu_ms=4.0),request={})
        candidate=dict(cost=dict(expansion_calls=2,expansion_cpu_ms=4.5),request={})
        self.assertFalse(matched_work(base,candidate)['matched'])
        candidate['request']['budget_tolerance_ms']=.5
        self.assertTrue(matched_work(base,candidate)['matched'])
        candidate['cost']['expansion_calls']=3
        self.assertFalse(matched_work(base,candidate)['matched'])
