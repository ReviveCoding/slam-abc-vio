"""Conditional study contracts on generated pixels, landmarks, and sensor frames."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock,patch
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from development.tests.test_integrated import fixture,truth
from development import integrated_runtime as rt
from development.integrated import plan,conditions


class Candidates(TestCase):
    def test_checkpoint_restoration_and_matched_call_transfer(self):
        import hashlib
        from development.followup_contract import CallTransfer,checkpoint
        from development.integrated_recovery import ResearchRecovery
        from development.restart_policy import Recovery,CONSENSUS
        from startup import NotReady,stereo_frame
        cfg=self.cfg
        ids,z=self.s['ids'][:24],self.s['z'][:24]
        old,end=1_000_000_000,1_250_000_000
        rng=np.random.default_rng(731)
        indices=np.array([rng.choice(24,6,replace=False) for _ in range(96)],dtype='<i8')
        settings=dict(self.case['settings'],init='research',expand=True,refinement='depth_cov')
        proposal=dict(ns=old,kind='fit',seed={'rotation':np.eye(3)})
        spec=dict(start_s=60,broken_pair_ns=[old,end],candidate_cap=24,samples=96,seed=731,
            additional_call_allowance=1,cpu_cap_ms=1000,cpu_match_tolerance_ms=10,
            checkpoint_sha256=checkpoint([],proposal),source_run_sha256='f'*64,
            draws_sha256=hashlib.sha256(indices.tobytes()).hexdigest())
        def failure(r,*args):
            r.events[-1].update(stereo_failure=CONSENSUS,pnp_attempt=True)
            raise NotReady('native failure')
        recovery=ResearchRecovery(cfg,settings)
        recovery.transfer=CallTransfer(dict(spec,allocation='target_failed_interval'))
        times=np.arange(old,end+1,5_000_000)
        imu=np.tile([0.,0.,0.,0.,0.,9.81],(len(times),1))
        recovery.observe(old,ids,z,times[:1],imu[:1])
        recovery.proposals=[proposal]
        recovery.pending=(old,proposal['seed'])
        recovery.imu.extend(zip(times[1:],imu[1:]))
        recovery.events.append({})
        recovery.left=(ids,z)
        def solver(*args,**kwargs):
            if 'sample_indices' not in kwargs:
                raise NotReady('ordinary failure')
            np.testing.assert_array_equal(kwargs['sample_indices'],indices)
            return np.eye(4),{'inliers':24,'weak_rotation':1.,'weak_translation':1.}
        from unittest.mock import patch
        with patch.object(Recovery,'metric',failure),patch('development.integrated_recovery.solve',side_effect=solver):
            result=recovery.metric(stereo_frame(end,ids,z,cfg.T_cn_cnm1),ids,z)
        self.assertEqual(result[1:],(24,'pnp'))
        self.assertTrue(recovery.events[-1]['followup_call']['applied'])
        self.assertTrue(recovery.transfer.restored)
        for mode in ('as_registered','reassigned_eligible'):
            policy=CallTransfer(dict(spec,allocation=mode))
            self.assertFalse(policy.spend((old,end),CONSENSUS,79,True))
            policy.restored=True
            self.assertFalse(policy.spend((old,end),CONSENSUS,79,True))
            self.assertFalse(policy.ordinary_call((end,end+1),True))
            first=policy.spend((end,end+1),CONSENSUS,16,True)
            self.assertEqual(first,mode=='as_registered')
            self.assertEqual(policy.spend((end+1,end+2),CONSENSUS,78,True),not first)
            self.assertFalse(policy.spend((end+2,end+3),CONSENSUS,78,True))

    def setUp(self):
        self.case,self.s,self.info=fixture(26)
        self.cfg=rt.bootstrap().replay.config_from_trace(self.info['config'])

    def test_pure_rotation_left_only_and_expiry(self):
        from development.integrated_recovery import ResearchRecovery
        from startup import stereo_frame
        from types import SimpleNamespace
        cfg=self.cfg
        cfg.T_imu_cam0=np.eye(4)
        r=ResearchRecovery(cfg,dict(self.case['settings'],init='research'))
        ids,z=self.s['ids'][:24],self.s['z'][:24]
        old=stereo_frame(0,ids,z,cfg.T_cn_cnm1)
        theta=.10
        T=Rotation.from_rotvec([0,0,-theta])
        q=T.apply(old.xyz)
        new=np.c_[q[:,:2]/q[:,2:],np.full((len(q),2),np.nan)]
        t=np.arange(0,250_000_001,5_000_000,dtype=np.int64)
        imu=np.tile([0,0,theta/.25,0,0,9.81],(len(t),1))
        r.observe(0,ids,z,t[:1],imu[:1])
        r.observe(t[-1],ids,new,t[1:],imu[1:])
        l=r.links[-1]
        self.assertEqual(l['kind'],'relative_rotation',l)
        self.assertNotIn('p',l)
        self.assertEqual(l['expires'],510_000_000)
        self.assertIsNone(r.pending)
        self.assertEqual(len(r.chain),1)
        self.assertIsNone(r.observe(750_000_000,ids,new,[],[]))
        self.assertEqual(r.links[-1]['kind'],'unavailable')

    def test_fresh_time_and_one_additional_interval(self):
        from development.integrated_recovery import ResearchRecovery
        from startup import stereo_frame
        ids,z=self.s['ids'][:24],self.s['z'][:24]
        cfg=self.cfg
        def make(stamp,settings=None):
            r=ResearchRecovery(cfg,dict(self.case['settings'],**(settings or {})))
            t=np.arange(0,750_000_001,5_000_000)
            imu=np.tile([0.,0,0,0,0,9.81],(len(t),1))
            r.observe(0,ids,z,t[:1],imu[:1])
            r.fit_start=0
            initial=dict(rotation=np.eye(3),velocity=np.zeros(3),acc_bias=np.zeros(3),gyro_bias=np.zeros(3),gravity_m_s2=9.81)
            r.pending=(stamp,initial)
            r.links.append(dict(start=0,end=0,kind='relative_pose',method='pnp'))
            return r,t,imu
        r,t,imu=make(250_000_000)
        for k in (250,500):
            hi=k*1_000_000
            m=(t>hi-250_000_000)&(t<=hi)
            self.assertIsNone(r.observe(hi,ids,z,t[m],imu[m]))
        m=t>500_000_000
        seed=r.observe(750_000_000,ids,z,t[m],imu[m])
        self.assertIsNotNone(seed)
        e=r.events[-1]
        self.assertGreater(e['validation_from'],e['fit_end'])
        self.assertAlmostEqual(e['validation_displacement_m'],0.,places=7)
        r,t,imu=make(-250_000_000)
        r.pending=(0,r.pending[1])
        r.observe(500_000_000,ids,z,t[1:101],imu[1:101])
        self.assertIsNone(r.pending)
        self.assertNotEqual(r.events[-1].get('choice'),'confirmed')
        r,t,imu=make(250_000_000,dict(validation='extra'))
        r.fit_ids=set(ids.tolist())
        for k in (250,500,750):
            hi=k*1_000_000
            m=(t>hi-250_000_000)&(t<=hi)
            self.assertIsNone(r.observe(hi,ids,z,t[m],imu[m]))
        self.assertIsNotNone(r.extra)
        more=np.arange(755_000_000,1_000_000_001,5_000_000)
        self.assertIsNotNone(r.observe(1_000_000_000,ids,z,more,imu[:len(more)]))
        self.assertTrue(r.events[-1]['extra_pass'])

    def test_raw_roundtrip_and_no_future_decode(self):
        import cv2
        from development.integrated_geometry import RawLeft,rematch
        from startup import stereo_frame
        cfg=self.cfg
        cfg.cam0_distortion_coeffs=np.zeros(4)
        z,ids=self.s['z'][:24],self.s['ids'][:24]
        old=stereo_frame(0,ids,z,cfg.T_cn_cnm1)
        a=np.zeros((480,752),np.uint8)
        for x,y in np.rint(z[:,:2]*cfg.cam0_intrinsics[:2]+cfg.cam0_intrinsics[2:]).astype(int):
            cv2.circle(a,(x,y),4,220,-1)
        b=cv2.warpAffine(a,np.float32([[1,0,3],[0,1,2]]),(752,480))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.zip'
            with zipfile.ZipFile(path,'x') as arc:
                arc.writestr('cam0/data.csv','0,0.png\n250000000,1.png\n')
                for j,img in enumerate((a,b)):
                    arc.writestr(f'cam0/data/{j}.png',cv2.imencode('.png',img)[1].tobytes())
            images=RawLeft(path)
            with self.assertRaises(ValueError):
                images.frame(250_000_000,0)
            left=z[:8].copy()
            left[:,:2]+=[3/cfg.cam0_intrinsics[0],2/cfg.cam0_intrinsics[1]]
            out,points,added=rematch(old,250000000,ids[:8],left,images,cfg)
            self.assertGreater(added,6)
            self.assertEqual(len(set(out)),len(out))
            np.testing.assert_equal(points[:8],left)
            images.close()

    def test_external_exchange_uses_only_synthetic_stereo(self):
        from development.integrated_external import external,convert
        from development.launch import read_json,write_once
        s=self.s
        with tempfile.TemporaryDirectory() as tmp:
            stage=Path(tmp)
            raw=stage/'generated.zip'
            with zipfile.ZipFile(raw,'x') as z:
                for eye in ['cam0','cam1']:
                    z.writestr(eye+'/data.csv',''.join(f'{ns},{ns}.png\n' for ns in s['stamps']))
                    for ns in s['stamps']:
                        z.writestr(f'{eye}/data/{ns}.png',b'fixture bytes')
                z.writestr('truth.csv',b'not allowed in worker input')
            file=stage/'mock-resource'
            file.write_bytes(b'synthetic bridge resource')
            file.chmod(0o700)
            def asset(p):
                return dict(path=str(p),sha256=rt.digest(p))
            T=np.eye(4)
            T[0,3]=1
            spec=dict(executable=asset(file),calibration=asset(file),T_sensor_body=T.tolist(),
                      calibration_sidecar_sha256=self.case['sidecar_sha256'])
            case=dict(self.case,openvins=spec,archive_sha256=rt.digest(raw),resources=dict(raw=asset(raw)))
            row=dict(ns=int(s['stamps'][0]),q_xyzw=[0,0,0,1],p_m=[0,0,0],v_world_m_s=[0,0,0],
                omega_sensor_rad_s=[0,0,1],cov_world_p_theta_v_omega=np.eye(12).tolist())
            def bridge(argv,cwd,check,timeout):
                req=read_json(argv[1])
                with zipfile.ZipFile(cwd/req['images']) as sensor:
                    self.assertTrue(all(n.startswith(('cam0/','cam1/')) for n in sensor.namelist()))
                    self.assertEqual(max(int(Path(n).stem) for n in sensor.namelist()),req['ends_ns'])
                with np.load(req['imu'],allow_pickle=False) as packets:
                    self.assertEqual(packets['stamps'][-1],req['ends_ns'])
                    self.assertTrue((packets['imu_ns']<=req['ends_ns']).all())
                write_once(cwd/req['output'],dict(protocol=1,mode='trajectory',frame='world_from_sensor',rows=[row]))
            arr,log=external(case,stage,s,self.info,invoke=bridge)
            np.testing.assert_equal(arr['state'][0,[0,7,8]],[1,0,1])
            self.assertEqual(log['published'],1)
            with self.assertRaises(ValueError):
                convert([dict(row,ns=row['ns']+1)],s['stamps'],spec)
            def future(argv,cwd,check,timeout):
                req=read_json(argv[1])
                write_once(cwd/req['output'],dict(protocol=1,mode='trajectory',frame='world_from_sensor',
                    rows=[dict(row,ns=int(s['stamps'][1]))]))
            with self.assertRaisesRegex(ValueError,'future'):
                external(case,stage,s,self.info,invoke=future)
            def seed_bridge(argv,cwd,check,timeout):
                req=read_json(argv[1])
                emitted=[] if req['ends_ns']<s['stamps'][2] else [dict(row,ns=req['ends_ns'])]
                with np.load(req['imu']) as stream:
                    self.assertEqual(stream['stamps'][-1],req['ends_ns'])
                write_once(cwd/req['output'],dict(protocol=1,mode='seed',frame='world_from_sensor',rows=emitted,
                    error_covariance_21=np.eye(21).tolist(),error_covariance_21_frame='native_body',
                    gyro_bias=[0,0,0],acc_bias=[0,0,0],gravity_m_s2=9.81))
            seeded,seed_log=external(dict(case,openvins=dict(spec,mode='seed')),stage,s,self.info,invoke=seed_bridge)
            self.assertEqual(seed_log['external_resources']['prefix_calls'],3)
            self.assertEqual(seed_log['initialization']['stamp'],s['stamps'][2])
            self.assertTrue(np.isnan(seeded['state'][:2]).all())
            self.assertTrue(np.isfinite(seeded['state'][2]).all())
            def late(argv,cwd,check,timeout):
                req=read_json(argv[1])
                returned=[row] if req['ends_ns']>row['ns'] else []
                write_once(cwd/req['output'],dict(protocol=1,mode='trajectory',frame='world_from_sensor',rows=returned))
            late_arr,late_log=external(case,stage,s,self.info,invoke=late)
            self.assertEqual(late_log['published'],0)
            self.assertTrue(np.isnan(late_arr['state']).all())
            import csv
            import json
            native=stage/'native'
            native.mkdir()
            def native_bridge(argv,cwd,check,timeout):
                dataset=Path(argv[1])/'mav0'
                self.assertEqual({p.name for p in dataset.iterdir()},{'cam0','cam1','imu0'})
                last=int((dataset/'cam0/data.csv').read_text().splitlines()[-1].split(',')[0])
                self.assertEqual(len((dataset/'imu0/data.csv').read_text().splitlines()),
                                 np.searchsorted(s['imu_ns'],last,'right')+1)
                with Path(argv[2]).open('x') as f:
                    writer=csv.writer(f)
                    writer.writerow('ns px py pz qx qy qz qw vx vy vz wx wy wz covariance'.split())
                    writer.writerow([row['ns'],0,0,0,0,0,0,1,0,0,0,0,0,1,json.dumps(np.eye(12).tolist())])
            cfg=dict(case,openvins=dict(spec,interface='native',argv=['{dataset}','{output}']))
            actual,_=external(cfg,native,s,self.info,invoke=native_bridge)
            np.testing.assert_equal(arr['state'],actual['state'])

    def test_backend_factorial_uses_numerical_paths(self):
        from development.integrated_engine import numerical
        case,s,info=self.case,self.s,self.info
        info['config']['position_std_threshold']=1e-6
        for study in ('F-reset','F-vision','F-noise','F-gravity'):
            for name,change in conditions(study,{}):
                cfg=dict(case['settings'],**change)
                c=dict(case,settings=cfg,study=study,filter_variant='audit')
                arr,log=numerical(c,s,info,fixed=[21] if cfg['zupt']=='fixed' else [])
                self.assertIsNone(log['failure'],(study,name,log['failure']))
                self.assertGreater(log['published'],0,(study,name))
                if cfg['reset']=='preserve_map':
                    self.assertEqual(len(log['reset_frames']),1)
                    self.assertGreater(log['resets'][0]['retained_clones'],0)
                if cfg['reset']=='preserve_clear':
                    self.assertEqual(log['resets'][0]['mean_delta'],0)
                if cfg['zupt']=='fixed':
                    self.assertEqual(log['zupt_frames'],[21])
                if study=='F-noise':
                    self.assertIn('paired_updates',log)

    def test_detection_rearm_budget_reassignment_and_bounds(self):
        from development.integrated_filter import LossDetector
        from development.integrated_studies import reassignment,best_path
        from development.integrated_engine import perturb
        from development.integrated_recovery import Allocation
        d=LossDetector()
        for i in range(15):
            trigger,_=d.observe(i*50_000_000,[],np.empty((0,2)),False,True,True)
        self.assertTrue(trigger)
        selected=reassignment([dict(pair_ns=[i,i+1],reason='depth',action=i<2,depth_count=12,flight='fake') for i in range(6)])
        two_flights=[dict(pair_ns=[i,i+1],reason='depth',action=flight=='donor',depth_count=12,flight=flight)
                     for flight in ('donor','inactive') for i in range(6)]
        assigned=reassignment(two_flights)
        self.assertEqual(len(assigned['donor']),6)
        self.assertFalse(assigned.get('inactive'))
        self.assertEqual(len(selected['fake']),2)
        a=Allocation(dict(self.case['settings'],allocation='reassigned',max_calls=1),selected['fake'])
        self.assertEqual(sum(a.allow(i,i+1,3,12) for i in range(6)),1)
        g=perturb(self.s,dict(kind='camera_gap',start_s=.2,length_s=.4))
        self.assertLess(len(g['stamps']),len(self.s['stamps']))
        c=dict(self.case,settings=dict(self.case['settings'],init='research'))
        v=best_path(c,self.s,self.info,None,truth,2,.6)
        self.assertLessEqual(v['visited'],2)
        self.assertFalse(v['complete'])

    def test_coincident_e7_during_extra_wait(self):
        from development.integrated_recovery import initializer
        a=initializer(self.cfg,dict(self.case,settings=dict(self.case['settings'],init='research')))
        a.primary=Mock()
        a.primary.observe.return_value=dict(kind='static')
        a.recovery.extra=(0,{'kind':'dynamic'})
        with patch.object(a.recovery,'observe',side_effect=AssertionError):
            a.observe(1,self.s['ids'][:24],self.s['z'][:24],[],[])
        self.assertEqual(a.winner,'E7')

    def test_closed_loop_loss_and_reacquisition(self):
        from development.integrated_engine import numerical
        case,s,info=fixture(86)
        case.update(filter_variant='audit',settings=dict(case['settings'],init='research',mode='automatic',
            allocation='none'),injection=dict(kind='track_loss',start_s=1.15,length_s=1.2))
        arr,log=numerical(case,s,info)
        self.assertIsNone(log['failure'])
        self.assertEqual([v['event'] for v in log['transitions']],['loss','recovered'])
        i,j=np.searchsorted(arr['ns'],[v['ns'] for v in log['transitions']])
        self.assertTrue(np.isnan(arr['state'][i:j]).all())
        self.assertTrue(np.isfinite(arr['state'][j]).all())
        loss=arr['ns'][i]
        keep=(s['imu_ns']<=loss+50_000_000)|(s['imu_ns']>=loss+300_000_000)
        stopped,failed=numerical(case,dict(s,imu=s['imu'][keep],imu_ns=s['imu_ns'][keep]),info)
        self.assertEqual(failed['failure']['type'],'UnalignedRecovery')
        self.assertEqual([v['event'] for v in failed['transitions']],['loss','recovery_failed'])
        self.assertTrue(np.isnan(stopped['state'][i:]).all())
        k=failed['failure']['frame']
        self.assertEqual(stopped['ns'][k],failed['transitions'][-1]['ns'])
        self.assertTrue(np.isnan(stopped['seconds'][k+1:]).all())

    def test_prior_noise_packet_keeps_accepted_and_rejected(self):
        from development.integrated_filter import noise_observer
        runner=rt.bootstrap()
        capture=noise_observer(runner.e7.read_json(runner.ROOT/'scales.json'))
        rng=np.random.default_rng(1)
        frozen=(np.eye(39)*.001,np.zeros(22),np.arange(3),np.zeros((3,14)))
        packets=[]
        for i in range(2):
            packets.append(dict(fid=i,dof=3,accept=(i==0),indices=np.arange(3),
                hx=rng.normal(size=(3,4,6)),hf=rng.normal(size=(3,4,3)),r=np.ones((3,4))*i,
                q=np.ones((3,3))))
        runner.replay.write_packet(capture,'lost',1,frozen,packets)
        rows=capture.rows[0]['all_prior_candidates']
        self.assertEqual([r['projected'] for r in rows],[9,9])
        self.assertEqual([r['profiles']['native']['accepted'] for r in rows],[True,False])
        self.assertEqual(set(rows[0]['profiles']),{'native','global','quality'})

    def test_exact_gap_and_reference_only_leica_clock(self):
        from development.integrated_statistics import measure,prism_clock
        t=np.r_[np.arange(0,1_000_000_001,50_000_000),np.arange(1_090_000_000,2_100_000_000,50_000_000)]
        p,r,valid=truth(t)
        x=np.c_[p,r.as_quat(),p]
        m=measure(t,x,(p,r,valid),{})
        self.assertEqual(m['camera_gap_s'],0)
        self.assertAlmostEqual(m['continuous_s'],(t[-1]-t[0])*1e-9)
        ns=np.arange(0,5_000_000_000,20_000_000)
        sec=ns*1e-9
        pos=np.c_[sec**2,np.sin(sec),0*sec]
        ln=ns[30:-30:4]-25_000_000
        lever=np.array([.1,0,0])
        prism,clock=prism_clock(ns,pos,Rotation.identity(len(ns)),np.ones(len(ns),bool),
            ln,pos[30:-30:4]+lever,lever)
        self.assertEqual(clock['shift_ms'],25)
        self.assertTrue(clock['valid'])
        np.testing.assert_equal(prism[0],ns[30:-30:4])

    def test_registered_cross_new_and_model_roles(self):
        from development.integrated import FIT,CAL,SELECT
        from development.integrated_studies import fit_calibrate
        self.assertFalse(set(FIT)&set(CAL) or set(FIT)&set(SELECT) or set(CAL)&set(SELECT))
        resources=dict(selected_initialization=dict(init='depth_consensus'),selected_backend=dict(reset='preserve_map'))
        self.assertEqual(len(conditions('F-cross',resources)),4)
        entry=dict(recorded_cache_sha256='1'*64,recorded_archive_sha256='2'*64,metadata_sha256='3'*64,
            local_cache_candidate='/fixture/missing.npz',reference={'path':'/fixture/reference','sha256':'4'*64},
            scene='synthetic',planned_flights=8,windows=[dict(mode='restart',start=20,duration=40)])
        resources['new_flights']={'demo':entry}
        rows=plan('G',resources=resources)['cases']
        self.assertEqual(len(rows),3)
        self.assertEqual({r['role'] for r in rows},{'confirmation'})
        resources['new_flights']={'MH_02_easy':entry}
        with self.assertRaises(ValueError):
            plan('G',resources=resources)
        self.assertEqual(fit_calibrate([])['status'],'insufficient')
        with self.assertRaises(ValueError):
            fit_calibrate([dict(flight='MH_05_difficult')])

    def test_counterfactual_seed_preserves_external_prior(self):
        from development.integrated_engine import numerical,segment
        case,s,info=self.case,self.s,self.info
        P=np.eye(21)*.003
        native=dict(kind='dynamic',rotation=np.eye(3),velocity=np.zeros(3),gyro_bias=np.zeros(3),acc_bias=np.zeros(3),
                    gravity_m_s2=9.81,world_position=np.array([1.,2.,3.]),native_covariance=P)
        a,l=numerical(case,segment(s,0,8),info,forced_seed=dict(ns=s['stamps'][2],seed=native))
        self.assertIsNone(l['failure'])
        np.testing.assert_equal(l['initial_filter']['P21'],P)
        np.testing.assert_equal(l['initial_filter']['position'],native['world_position'])
        self.assertTrue(np.isnan(a['state'][:2]).all())

    def test_shadow_grid_continues_after_e7_release(self):
        from development.integrated_engine import numerical
        from development.integrated_studies import shadow_grid
        c=dict(self.case,study='C',settings=dict(self.case['settings'],init='research'))
        a,l=numerical(c,self.s,self.info)
        shadow=shadow_grid(c,self.s,self.info)
        self.assertGreater(shadow.links[-1]['end'],l['initialization']['stamp'])
        self.assertEqual(l['winner'],'E7')

    def test_fixed_hypothesis_has_a_distinct_cached_oracle_branch(self):
        from development.integrated_studies import best_path
        case,s,info=self.case,self.s,self.info
        # Use a forced pose to isolate the retrospective tree from startup readiness.
        state=np.c_[np.zeros((len(s['stamps']),3)),Rotation.identity(len(s['stamps'])).as_quat(),
                    np.zeros((len(s['stamps']),3))]
        first,last=map(int,s['stamps'][:2])
        seen=[]
        def replay(c,stream,meta,*,images,overrides):
            seen.append(overrides.get((first,last)))
            return dict(ns=stream['stamps'],state=state),dict(failure=None,recovery_events=[
                dict(pair_ns=[first,last],cached_success=True,distinct_cached=True,geometry=dict(samples=0))])
        with patch('development.integrated_engine.numerical',side_effect=replay):
            tree=best_path(case,s,info,None,truth,5,.3)
        self.assertTrue(tree['complete'])
        self.assertCountEqual(seen,[None,'selected','hold','cached',None])
        self.assertIn('stable_gain_s',tree)

    def test_metric_link_clock_and_static_frozen_failure_cost(self):
        from development.integrated_engine import numerical
        from development.integrated_filter import LossDetector
        case,s,info=fixture(48)
        case['settings']=dict(case['settings'],mode='automatic')
        audit=dict(case,filter_variant='audit')
        _,log=numerical(audit,s,info)
        self.assertTrue(any(x['metric_link'] and x['last_metric_ns']==x['ns'] for x in log['detection']))
        detector=LossDetector()
        detector.observe(10,[],np.empty((0,2)),False,True,True)
        self.assertIsNone(detector.last_metric)
        with np.errstate(divide='ignore',invalid='ignore'):
            _,log=numerical(dict(case,filter_variant='frozen'),s,info)
        self.assertEqual(log['failure']['type'],'LinAlgError')
        q=log['cost']['queue']
        self.assertEqual(q['measured_frames'],log['failure']['frame']+1)
        self.assertTrue(all(v is None for v in q['processing_end_s'][q['measured_frames']:]))

    def test_unreached_short_recording_resets_and_backend_contrasts(self):
        from development.integrated_statistics import measure
        from development.integrated_diagnostics import backend_contrast
        t=np.arange(0,3_000_000_001,50_000_000)
        p,r,ok=truth(t)
        x=np.c_[p,r.as_quat(),p]
        self.assertEqual(measure(t,x,(p,r,ok),dict(reset_frames=[20]))['publication_precision']['correct'],0)
        x[:]=np.nan
        self.assertFalse(measure(t,x,(p,r,ok),{},horizon=40,horizon_complete=False)['hard_failure'])
        t=np.arange(0,40_000_000_001,50_000_000)
        self.assertTrue(measure(t,np.full((len(t),10),np.nan),truth(t),{},horizon=40)['hard_failure'])
        a=self.case['settings']
        self.assertTrue(backend_contrast('F-vision',dict(a,visual='matched'),dict(a,visual='direction')))
        self.assertFalse(backend_contrast('F-vision',dict(a,visual='matched',zupt='fixed'),dict(a,visual='direction')))

    def test_windowed_clock_injection_and_unchanged_camera_anchor(self):
        from development.integrated_engine import camera_grid,perturb
        from development.integrated_statistics import measure
        from development.integrated_runtime import resources_for
        c,s,info=fixture(86)
        cfg=dict(kind='imu_clock',start_s=.2,length_s=.25,offset_ns=100_000)
        delta=perturb(s,cfg)['imu_ns']-s['imu_ns']
        relative=s['imu_ns']-s['stamps'][0]
        np.testing.assert_equal(delta,((relative>=200_000_000)&(relative<450_000_000))*100_000)
        with self.assertRaisesRegex(ValueError,'nonmonotonic'):
            perturb(s,dict(cfg,offset_ns=20_000_000))
        gap=dict(kind='camera_gap',start_s=0.,length_s=3.3)
        t=camera_grid(s['stamps'],gap)
        np.testing.assert_equal(t,perturb(s,gap)['stamps'])
        p,r,ok=truth(t)
        stats=measure(t,np.c_[p,r.as_quat(),p],(p,r,ok),{},request_clock=s['stamps'][[0,-1]])
        self.assertAlmostEqual(stats['camera_gap_s'],3.3)
        self.assertAlmostEqual(stats['first_publish_s'],3.3)
        self.assertFalse(stats['fixed_anchors']['3']['available'])
        self.assertIsNone(resources_for(dict(c,settings=dict(c['settings'],init='research',mode='normal',
            expand=True,readiness='probability'),model_file=dict(path='/absent',sha256='unused'))))

    def test_contiguous_body_links_need_identical_supported_endpoints(self):
        from development.integrated_diagnostics import chain_errors
        t=np.arange(201,dtype=np.int64)*50_000_000
        p,r,valid=truth(t)
        p[:,0]=t*1e-9
        knots=t[::5]
        links=[dict(start=int(a),end=int(b),kind='relative_pose',p=[.25,0,0],q=[0,0,0,1]) for a,b in zip(knots,knots[1:])]
        rows=chain_errors(links,t,(p,r,valid))
        ten=[v for v in rows if v['horizon_s']==10]
        self.assertEqual(ten,[dict(pair_ns=[0,10_000_000_000],horizon_s=10,position_m=0.,rotation_deg=0.)])
        valid[56]=False
        self.assertIsNone(chain_errors(links,t,(p,r,valid))[-1]['position_m'])
        links[20]['kind']='relative_rotation'
        self.assertFalse(any(v['horizon_s']==10 for v in chain_errors(links,t,(p,r,valid))))
