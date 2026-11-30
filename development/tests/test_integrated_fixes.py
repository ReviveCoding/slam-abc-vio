"""Regressions for the four review counterexamples. All numerical inputs are generated."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from development import integrated as cli, integrated_runtime as rt
from development.launch import ROOT, read_json, run_batch, write_once
from development.tests.test_integrated import fixture, truth


def asset(path):
    return dict(path=str(path),sha256=rt.digest(path))


def register(root,case,s,info,name):
    cache=root/(name+'.npz')
    np.savez_compressed(cache,**s)
    meta=cache.with_suffix('.json')
    write_once(meta,dict(info,sequence=name,track_sha256=rt.digest(cache)))
    p,r,ok=truth(s['stamps'])
    ref=root/(name+'-ref.npz')
    np.savez_compressed(ref,camera_ns=s['stamps'],body_position_m=p,body_q_xyzw=r.as_quat(),valid=ok)
    return dict(case,id=name,sequence=name,role='confirmation',cache=str(cache),input_sha256=rt.digest(cache),
                sidecar_sha256=rt.digest(meta),registration=dict(reference=asset(ref),scene=name))


class RequestClock(unittest.TestCase):
    def test_loader_worker_score_edges_and_short_recording(self):
        case,s,info=fixture(1241)
        epoch=1_400_000_000_000_000_037
        ticks=np.arange(len(s['stamps']))
        s['imu_ns']+=epoch-s['stamps'][0]
        s['stamps']=epoch+ticks*50_000_000
        cases=[]
        variants=[('boundary',0,0,0),('leading',6,0,0),('trailing',0,11,0),
                  ('both',6,11,0),('short',0,0,11)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,lead,trail,short in variants:
                keep=((ticks<400)|(ticks>=400+lead)) & ((ticks<=1200-trail)|(ticks>1200))
                if short:
                    keep &= ticks<=1200-short
                # The stationary stereo prefix initializes E7. Subsequent frames use inertial propagation.
                tracked=keep & (ticks<445)
                imu=s['imu_ns']<=s['stamps'][keep][-1]
                stream=dict(stamps=s['stamps'][keep],ptr=np.r_[0,np.cumsum(tracked[keep])*24],
                            imu_ns=s['imu_ns'][imu],imu=s['imu'][imu])
                stream.update({k:s[k][np.repeat(tracked,24)] for k in ('ids','z','quality')})
                c=register(root,dict(case,start=20,duration=40,filter_variant='audit'),stream,info,name)
                sensors,metadata=rt.read_sensors(c)
                self.assertLessEqual(sensors['imu_ns'][-1],epoch+60_000_000_000)
                self.assertEqual(metadata['request_clock_ns'],[epoch+20_000_000_000,epoch+60_000_000_000])
                cases.append(c)
            out=root/'windows'
            code=run_batch(dict(cases=cases),out,worker=cli.worker,allowed_roles=('confirmation',))
            scores=rt.score(out)
            self.assertEqual(code,0,[(r['id'],r.get('failure'),r.get('error')) for r in scores['cases']])
            for row,(_,lead,trail,short) in zip(scores['cases'],variants):
                with self.subTest(window=row['id']):
                    self.assertEqual(row['score_status'],'scored',row.get('score_error'))
                    m=row['metrics']
                    folder=out/'cases'/row['id']
                    inp=read_json(folder/'input.json')
                    clock=[epoch+20_000_000_000,epoch+60_000_000_000]
                    observed=[clock[0]+lead*50_000_000,clock[1]-(trail+short)*50_000_000]
                    self.assertEqual(inp['request_clock_ns'],clock)
                    self.assertEqual(inp['observed_clock_ns'],observed)
                    self.assertEqual(m['observed_clock_ns'],observed)
                    self.assertEqual(inp['horizon_complete'],not short)
                    self.assertEqual(m['unsupported_clock_ns'],[observed[1],clock[1]] if short else None)
                    self.assertAlmostEqual(m['leading_camera_gap_s'],lead*.05)
                    self.assertAlmostEqual(m['trailing_camera_gap_s'],trail*.05)
                    self.assertAlmostEqual(m['camera_gap_s'],(lead+trail)*.05)
                    self.assertAlmostEqual(m['recording_shortfall_s'],short*.05)
                    self.assertAlmostEqual(m['span_s'],40-short*.05)
                    self.assertAlmostEqual(sum(m[k] for k in ('no_output_s','bad_published_s','good_published_s',
                        'U','camera_gap_s','recording_shortfall_s')),40.)
                    self.assertAlmostEqual(m['B'],m['no_output_s']+m['bad_published_s'])
                    with np.load(folder/'trajectory.npz') as data:
                        t,x=data['ns'],data['state']
                    np.testing.assert_array_equal(t, np.arange(observed[0],observed[1]+1,50_000_000,dtype=np.int64))
                    self.assertEqual(m['frames'],len(t))
                    pub=np.flatnonzero(np.isfinite(x).all(1))
                    self.assertAlmostEqual(m['first_publish_s'],(t[pub[0]]-clock[0])*1e-9)
                    self.assertAlmostEqual(m['first_sustained_quality_s'],m['first_publish_s']+2)
                    for h,a in m['fixed_anchors'].items():
                        self.assertEqual(a['n'],sum(t>=clock[0]+int(h)*1_000_000_000))
                    from development.integrated_statistics import paired
                    common=paired(t,x,x,truth(t))
                    for h in (1,5,10,20):
                        count=max(0,len(pub)-20*h)
                        for arm in ('baseline','candidate'):
                            self.assertEqual(common[arm][str(h)]['n'],count)

    def test_short_edge_is_all_gap_even_below_camera_tolerance(self):
        from development.integrated_statistics import measure
        rt.bootstrap()
        t=np.arange(1,81)*50_000_000
        p,r,ok=truth(t)
        m=measure(t,np.c_[p,r.as_quat(),p],(p,r,ok),{},request_clock=[0,4_050_000_000])
        self.assertEqual(m['no_output_s'],0)
        self.assertEqual(m['frames'],80)
        self.assertAlmostEqual(m['camera_gap_s'],.10)

    def test_empty_window_remains_in_denominator_with_extent(self):
        c,s,info=fixture(2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cases=[]
            for last in (5,61):
                stream=dict(s,stamps=np.array([0,last*1_000_000_000],dtype=np.int64))
                cases.append(register(root,dict(c,start=20,duration=40),stream,info,f'empty-{last}'))
            out=root/'empty'
            self.assertEqual(run_batch(dict(cases=cases),out,worker=lambda c,stage:rt.run_case(stage),
                                       allowed_roles=('confirmation',)),1)
            scored=rt.score(out)
            self.assertEqual(scored['counts'],dict(rejected=2))
            for row,gap,short in zip(scored['cases'],(0.,40.),(40.,0.)):
                window=row['evaluation_window']
                self.assertEqual(row['score_status'],'unscored')
                self.assertIsNone(window['observed_clock_ns'])
                self.assertEqual(window['camera_gap_s'],gap)
                self.assertEqual(window['recording_shortfall_s'],short)
                self.assertEqual(window['horizon_complete'],not short)

    def test_static_failure_and_audit_diagnostic_in_cli_ledger(self):
        c,s,info=fixture(48)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            c=register(root,dict(c,duration=None),s,info,'stationary')
            cases=[dict(c,id=backend,filter_variant=backend) for backend in ('frozen','audit')]
            out=root/'diagnostic'
            self.assertEqual(run_batch(dict(cases=cases),out,worker=cli.worker,allowed_roles=('confirmation',)),1)
            scores=rt.score(out)
            self.assertEqual(scores['denominator'],2)
            self.assertEqual(scores['score_counts'],dict(scored=2))
            frozen,audit=scores['cases']
            self.assertEqual((frozen['status'],frozen['published_count'],frozen['failure']['type'],
                              frozen['failure']['frame']),('failed',19,'LinAlgError',39))
            self.assertTrue(frozen['metrics']['hard_failure'])
            self.assertEqual((audit['status'],audit['published_count'],audit['failure']),('complete',28,None))


class CalibratedPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        rt.bootstrap()
        from development.integrated_recovery import FEATURES
        cls.rows=[]
        for flight in cli.FIT+cli.CAL+cli.SELECT:
            for i in range(8):
                positive=i>=4
                f=dict.fromkeys(FEATURES,float(i))
                f.update(elapsed=[.1,.2,.3,.4,1.2,2.,3.,4.][i],chain=[1,2,3,4,6,7,8,9][i],
                         fit_rms=.03 if positive else .2,flow=2 if positive else 0,
                         parallax=.01 if positive else 0,cells=4 if positive else 0)
                cls.rows.append(dict(flight=flight,kind='validated',window_start=20,ns=i*250_000_000,
                                     features=f,rotation=i>=3,translation=positive))
        labels=cls.root/'labels.json'
        write_once(labels,cls.rows)
        residuals=cls.root/'residuals.json'
        write_once(residuals,[dict(flight=f,start=i,end=i+1,residual=[.001*(i+1),.002,.003])
                              for f in cli.FIT+cli.CAL for i in range(3)])
        res=cls.root/'resources.json'
        write_once(res,dict(label_files=[asset(labels)],residual_files=[asset(residuals)]))
        subprocess.run([sys.executable,'-B','-m','development.integrated','--mode','run','--study','fit',
                        '--resources',str(res),'--output',str(cls.root/'fit')],cwd=ROOT,check=True)
        cls.model=asset(cls.root/'fit/fit.json')

    def test_fit_cli_and_fresh_process_consumption(self):
        from development.integrated_policy import HEADS
        from development.integrated_studies import fit_calibrate
        code="""
import json,sys
from development import integrated_runtime as rt,integrated as cli
from development.launch import read_json
rt.bootstrap()
from development.integrated_recovery import probability
model_file=json.loads(sys.argv[1])
c=next(c for c in cli.plan('D',resources={'model_file':model_file})['cases'] if c['condition']=='readiness-probability')
rt.resources_for(c)
f=json.loads(sys.argv[2])
print(json.dumps(dict(predictions={h:probability(f,c['model'],h) for h in ('rotation','translation')},
    thresholds={h:c['model'][h]['threshold'] for h in ('rotation','translation')},
    splits=read_json(model_file['path'])['splits']),allow_nan=False))
"""
        consumed=json.loads(subprocess.check_output([sys.executable,'-B','-c',code,json.dumps(self.model),
            json.dumps(self.rows[4]['features'])],text=True,cwd=ROOT))
        probs=consumed['predictions']
        fit=read_json(self.model['path'])
        self.assertEqual(fit['status'],'development_only')
        self.assertEqual(set(fit['heads']),set(HEADS))
        self.assertEqual(set(probs),set(HEADS))
        self.assertTrue(all(0<p<1 for p in probs.values()))
        self.assertTrue(all(0<consumed['thresholds'][h]<=1 for h in HEADS))
        self.assertEqual(fit['model']['readiness_thresholds'],dict(elapsed=1,chain=5,geometry=1,fit_rms=-.12))
        self.assertEqual(consumed['splits'],dict(fit=list(cli.FIT),calibration=list(cli.CAL),selection=list(cli.SELECT)))
        self.assertEqual(len(fit['label_population']),9)
        self.assertTrue(all(v['assessed']==8 for v in fit['label_population'].values()))
        for rows in ([],self.rows[:8],[dict(r,rotation=True) for r in self.rows]):
            self.assertEqual(fit_calibrate(rows)['status'],'insufficient')

    def selection_rows(self,policy):
        from development.integrated_policy import model_for
        rows=[]
        for c in cli.plan('D',resources=dict(model_file=self.model))['cases']:
            if c['condition']!='readiness-'+policy or c['split']!='selection':
                continue
            _,binding=model_for(c)
            d=dict(hard=False,failed_accuracy=[],missing_accuracy=[],lost_reach=False,delta_BU=0,
                   delta_B=-.8,delay=-.2,capped_wait_delta=-.2,precisions=[.8,.9])
            rows.append(dict(request=c,status='complete',score_status='scored',calibrated_policy=binding,
                comparisons={anchor+' -> '+c['condition']:dict(contrast=d) for anchor in ('shadow','depth_consensus','E7')}))
        return rows

    def card(self,rows):
        from development.integrated_diagnostics import select_candidate
        return select_candidate([dict(cases=rows,provenance=dict(source_sha256={'synthetic':'test'}))])

    def registration(self):
        return dict(synth=dict(local_cache_candidate='/unused-generated.npz',recorded_cache_sha256='1'*64,
            recorded_archive_sha256='2'*64,metadata_sha256='3'*64,reference=dict(path='/unused-generated-ref.npz',
            sha256='4'*64),scene='generated',planned_flights=1,windows=[dict(mode='restart',start=20,duration=40)]))

    def test_calibrated_decision_through_selection_and_confirmation(self):
        from development.integrated_policy import SIMPLE_READINESS
        from development.integrated_recovery import readiness_pass
        with tempfile.TemporaryDirectory() as tmp:
            for policy in SIMPLE_READINESS:
                with self.subTest(policy=policy):
                    rows=self.selection_rows(policy)
                    selection=self.card(rows)
                    path=Path(tmp)/(policy+'.json')
                    write_once(path,selection)
                    resources=dict(selection_file=asset(path),selected_backend=dict(reset='preserve_map'))
                    cross=next(c for c in cli.plan('F-cross',resources=resources)['cases'] if c['condition']=='selected-selected')
                    sealed=cli.plan('G',resources=dict(resources,new_flights=self.registration()))['cases'][-1]
                    for c in (dict(rows[0]['request']),cross,sealed):
                        rt.resources_for(c)
                        self.assertEqual(c['calibrated_policy'],selection['selected_calibration'])
                        for i,expected in [(0,False),(4,True)]:
                            event={}
                            self.assertEqual(readiness_pass(policy,self.rows[i]['features'],c['model'],event),expected)
                            self.assertEqual(event['readiness_threshold'],selection['selected_calibration']['threshold'])
                    bad=dict(sealed,settings=dict(sealed['settings'],validation='random'))
                    with self.assertRaisesRegex(ValueError,'differs'):
                        rt.resources_for(bad)

    def test_missing_changed_and_unsupported_calibration_hold_before_seal(self):
        from copy import deepcopy
        from development.integrated_recovery import readiness_pass
        rows=self.selection_rows('chain')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sel=root/'selection.json'
            write_once(sel,self.card(rows))
            fit=read_json(self.model['path'])
            changed=root/'changed.json'
            write_once(changed,dict(fit,comment='different bytes'))
            weak=root/'weak.json'
            write_once(weak,dict(fit,calibration_operating_points=[]))
            no_cut=root/'no-cut.json'
            write_once(no_cut,dict(fit,model=dict(fit['model'],readiness_thresholds={'chain':None})))
            wrong=root/'split.json'
            write_once(wrong,dict(fit,splits=dict(fit=[],calibration=[],selection=[])))
            for i,model in enumerate((None,dict(self.model,path=str(root/'absent')),dict(self.model,path=str(changed)),
                                     asset(changed),asset(weak),asset(no_cut),asset(wrong))):
                marker=root/f'seal-{i}'
                res=dict(selection_file=asset(sel),new_flights=self.registration(),confirmation=dict(once_marker=str(marker)))
                plan=cli.plan('G',resources=res)
                c=plan['cases'][-1]
                if model is None:
                    del c['model_file']
                else:
                    c['model_file']=model
                res['confirmation'].update(plan_sha256=cli.fingerprint(plan),source_sha256=rt.collect_provenance()['source_sha256'])
                out=root/f'hold-{i}'
                with self.assertRaises(ValueError):
                    rt.execute(plan,out,res,case_worker=lambda *_:self.fail('invalid confirmation dispatched'))
                self.assertFalse(marker.exists())
                self.assertEqual(read_json(out/'hold.json')['decision'],'hold')
                self.assertEqual(rt.summarize(out)['counts'],dict(incomplete=3))
                edited=deepcopy(rows)
                for r in edited:
                    if model is None:
                        del r['request']['model_file']
                    else:
                        r['request']['model_file']=model
                failed=self.card(edited)
                self.assertIsNone(failed['selected_initialization'])
                self.assertTrue(failed['comparisons'][0]['reasons'])
            for study in ('D','F-cross','G'):
                c=dict(rows[0]['request'],study=study,condition='selected')
                del c['model_file']
                with self.assertRaises(ValueError):
                    rt.resources_for(c)
                self.assertFalse(readiness_pass('chain',dict(chain=99),{},{}))
            bare=dict(rows[0]['request'],study='G',condition='selected')
            with self.assertRaisesRegex(ValueError,'selection file'):
                rt.resources_for(bare)
            for c in cli.plan('B')['cases'][:2]:
                self.assertIsNone(rt.resources_for(c))
            for settings in (dict(readiness='probability'),dict(residual='ridge'),dict(residual='bias')):
                c=dict(rows[0]['request'])
                c['settings']=dict(c['settings'],readiness='shadow') | settings
                rt.resources_for(c)
                broken=root/(next(iter(settings.values()))+'.json')
                # Preserve the keys that older validation used as its entire model check.
                write_once(broken,dict(fit,model=dict(rotation={},translation={},residual_coef=[])))
                with self.assertRaises(ValueError):
                    rt.resources_for(dict(c,model_file=asset(broken)))


class JointPower(unittest.TestCase):
    def setUp(self):
        from development.integrated_statistics import measure,paired,contrast
        rt.bootstrap()
        t=np.arange(801,dtype=np.int64)*50_000_000
        p,r,ok=truth(t)
        b=np.c_[p,r.as_quat(),p]
        a=b.copy()
        a[:20]=np.nan
        self.base=measure(t,a,(p,r,ok),{})
        self.candidate=measure(t,b,(p,r,ok),{})
        self.common=paired(t,a,b,(p,r,ok))
        self.event=contrast(self.base,self.candidate,self.common)
        self.assertAlmostEqual(self.event['delta_B'],-1)
        self.assertEqual(self.event['missing_accuracy'],[])

    def simulate(self,event,*,n=8,missing=0,trials=16):
        from development.integrated_statistics import flight_summary,sample_power
        scenes=[[dict(event,flight=f'{j}-{i}',scene=j) for i in range(4)] for j in range(2)]
        rows=scenes[0]+scenes[1]
        actual=flight_summary(rows,len(rows),new=True,registration_n=n)
        sim=sample_power(scenes,n,missing,seed=731,trials=trials)
        return actual,sim

    def test_opposite_BU_counterexample_and_passing_control(self):
        for change,decision,wins in [(dict(delta_BU=.5),'hold',0),(dict(delta_BU=0.),'eligible',1000),
                                     (dict(missing_accuracy=['rpe20']),'hold',0)]:
            actual,sim=self.simulate(dict(self.event,**change),trials=1000)
            self.assertEqual(actual['decision'],decision)
            self.assertEqual(sim['delta_B_power'],1.)
            self.assertEqual(sim['joint_passes'],wins)
            self.assertEqual(sim['joint_probability'],float(decision=='eligible'))

    def test_guardrails_and_reference_missingness(self):
        from copy import deepcopy
        from development.integrated_statistics import contrast
        changes=[dict(hard=True),dict(delay=.51),dict(lost_reach=True,delay=None)]
        for h in ('1','5','10','20'):
            for field,too_large in [('position_m',.01001),('rotation_deg',.25001)]:
                common=deepcopy(self.common)
                common['candidate'][h][field]=too_large  # Baseline errors are zero.
                changes.append(contrast(self.base,self.candidate,common))
        for h in ('3','5','10'):
            for field,too_large in [('position_m',.01001),('attitude_deg',.25001)]:
                candidate=deepcopy(self.candidate)
                candidate['fixed_anchors'][h][field]=too_large
                changes.append(contrast(self.base,candidate,self.common))
        missing=deepcopy(self.common)
        missing['candidate']['20']=dict(n=0,position_m=None,rotation_deg=None)
        changes.append(contrast(self.base,self.candidate,missing))
        for edit in changes:
            actual,sim=self.simulate(dict(self.event,**edit),trials=4)
            self.assertEqual(actual['decision'],'hold',edit)
            self.assertEqual(sim['joint_passes'],0,edit)
        for n,missing in [(7,0),(8,1)]:
            _,sim=self.simulate(self.event,n=n,missing=missing)
            self.assertEqual(sim['joint_passes'],0)
        incomplete=dict(self.event)
        del incomplete['missing_accuracy']
        actual,sim=self.simulate(incomplete)
        self.assertEqual(actual['decision'],'hold')
        self.assertEqual(sim['joint_passes'],0)

    def test_sampling_unit_and_delta_only_compatibility(self):
        from development.integrated_statistics import flight_summary,sample_power
        events=[dict(self.event,flight=str(f),scene=f//4,delta_B=d,delta_BU=bu) for f in range(8)
                for d,bu in [(-2.2,-.2),(.2,.3)]]
        summary=flight_summary(events,len(events),new=True,registration_n=8)
        self.assertEqual((summary['decision'],summary['independent_flights']),('eligible',8))
        self.assertEqual(summary['mean'],-1.)
        scenes=[events[:8],events[8:]]
        projected=sample_power(scenes,8,0,seed=731,trials=24)
        self.assertEqual(projected['joint_passes'],24)
        self.assertEqual(projected,sample_power(scenes,8,0,seed=731,trials=24))
        for legacy in ([[-1.]*4]*2,[[dict(delta_B=-1.,flight=f) for f in range(8)]]):
            power=sample_power(legacy,8,0,seed=731,trials=24)
            self.assertEqual(power['delta_B_power'],1.)
            self.assertIsNone(power['joint_passes'])
            self.assertIsNone(power['joint_probability'])
            self.assertIn('unavailable',power['joint_status'])

    def test_flight_veto_bootstrap_upper_and_planning_caller(self):
        from development.integrated_statistics import flight_summary
        from unittest.mock import patch
        events=[dict(self.event,scene=f//4,flight=str(f)) for f in range(8)]
        for deltas,reason in [([.11]+[-1.]*7,'flight service guardrail'),
                              ([-5.]+[.1]*7,'new mean or one-sided bound')]:
            rows=[dict(r,delta_B=d) for r,d in zip(events,deltas)]
            actual=flight_summary(rows,8,new=True,registration_n=8)
            self.assertLessEqual(actual['mean'],-.5)
            self.assertIn(reason,actual['reasons'])
            self.assertEqual(actual['decision'],'hold')
        fail=flight_summary([dict(r,delta_BU=.5) for r in events],8)
        fail['unassessed']=0
        legacy={k:v for k,v in fail.items() if k!='flight_evidence'}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'planning'
            scores=dict(cases=[],flight_comparisons=dict(current=fail,legacy=legacy),score_counts={})
            def reserve(manifest,path,**kwargs):
                path.mkdir()
                return 0
            with patch.object(rt,'score',return_value=scores),patch.object(rt,'run_batch',side_effect=reserve):
                rt.execute(dict(study='B',backend='frozen',cases=[]),out,dict(planning_missing_probability=0))
            comparisons=read_json(out/'scores.json')['flight_comparisons']
            self.assertEqual(comparisons['current']['prospective_joint_probability'],0.)
            self.assertEqual(comparisons['current']['prospective_power']['joint_passes'],0)
            self.assertIsNone(comparisons['legacy']['prospective_joint_probability'])
            self.assertEqual(comparisons['legacy']['prospective_power']['delta_B_power'],1.)
