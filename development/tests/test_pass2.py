"""PASS 2 contracts. The numerical checks use only synthetic sensor observations."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from development import launch
from development.contracts import registered_input, validate_log, validate_schedule, check_variance


class EvidenceTests(unittest.TestCase):
    def test_sidecar_role_and_digest_are_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'sample.npz'
            meta = {'sequence': 'dev', 'track_sha256': 'aa'}
            side = cache.with_suffix('.json')
            side.write_text(json.dumps(meta))
            item = dict(sequence='dev', role='development', recorded_cache_sha256='aa',
                        metadata_sha256=hashlib.sha256(side.read_bytes()).hexdigest())
            self.assertEqual(registered_input(cache, [item]), meta)
            for change in [dict(role='historical_confirmation'), dict(recorded_cache_sha256='bb')]:
                with self.assertRaises(ValueError):
                    registered_input(cache, [item | change])
            side.write_text(json.dumps(meta | {'seed': 99}))
            with self.assertRaises(ValueError):
                registered_input(cache, [item])

    def test_run_and_schedule_identity(self):
        meta = {'sequence': 'dev', 'track_sha256': 'aa'}
        case = {'arm':'E7', 'start':1, 'duration':2}
        log = dict(sequence='dev', input_sha256='aa', arm_name='E7', offset_s=1,
                   duration_s=2, frames=3, failure=None)
        validate_log(log, meta, case, 3)
        for change in [dict(input_sha256='bb'), dict(sequence='other'), dict(offset_s=0),
                       dict(frames=4), dict(arm_name='candidate'), dict(failure={})]:
            with self.assertRaises(ValueError):
                validate_log(log | change, meta, case, 3)
        control = log | dict(arm_name='measured_auto', zupt_frames=[0, 2])
        self.assertEqual(validate_schedule(control, meta, case, 3), [0, 2])
        for change in [dict(zupt_frames=[3]), dict(zupt_frames=[2,2]), dict(zupt_frames=[True]),
                       dict(offset_s=0), dict(input_sha256='bb')]:
            with self.assertRaises(ValueError):
                validate_schedule(control | change, meta, case, 3)

    def test_variance_is_checked_before_replay(self):
        check_variance(0.035**2)
        for v in [float('nan'), 0., .035, .04**2]:
            with self.assertRaises(ValueError):
                check_variance(v)

    def test_all_requested_cases_survive_scoring(self):
        from development.scoring import score_batch
        with tempfile.TemporaryDirectory() as tmp:
            statuses = ['complete','timed_out','failed','deferred','incomplete','complete',
                        'rejected','aborted']
            rows = [dict(id=str(i), status=s, request={'id':str(i)}) for i,s in enumerate(statuses)]
            def measure(folder, case):
                if case['id']=='5':
                    raise ValueError('wrong origin')
                return {'1':{'position_m':.5}}
            with patch('development.scoring.summarize', return_value={'cases':rows}):
                report = score_batch(Path(tmp), measure=measure)
            self.assertEqual(report['denominator'], len(statuses))
            self.assertEqual([r['status'] for r in report['cases']], statuses)
            self.assertEqual([r['score_status'] for r in report['cases']],
                             ['scored','unscored','unscored','unscored','unscored','invalid',
                              'unscored','unscored'])
            self.assertTrue(all(r['metrics'] is None for r in report['cases'][1:]))

    def test_worker_rejection_and_abort_survive_publication(self):
        def worker(case, stage):
            if case['id'] == 'bad_input':
                launch.write_once(stage/'rejection.json', {'reason':'wrong cache'})
                return 2
            return -15
        base = dict(cache='/synthetic.npz', upstream='/up', arm='E7', role='development')
        req = {'cases':[dict(base,id=name) for name in ('bad_input','stopped')]}
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)/'batch'
            self.assertEqual(launch.run_batch(req,batch,worker,provenance={}),1)
            report=launch.summarize(batch)
            self.assertEqual(report['denominator'],2)
            self.assertEqual(report['counts'],{'rejected':1,'aborted':1})

    def test_scorer_rejects_alias_to_another_batch(self):
        from development.scoring import measure_case
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('batch/.staging', 'batch/cases', 'other/.staging/old'):
                (root/name).mkdir(parents=True)
            folder = root/'batch/cases/current'
            folder.symlink_to(root/'other/.staging/old', target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'outside this batch'):
                measure_case(folder, {'id':'current'})


NUMERIC = all(importlib.util.find_spec(m) for m in ('numpy','scipy','cv2','psutil','yaml'))


@unittest.skipUnless(NUMERIC, 'requires the local numerical environment')
class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.np = np
        sys.path.insert(0, str(launch.ROOT/'G9_VIO_E8'))
        import runner, motion, startup
        from development.upstream import load_upstream
        cls.runner, cls.motion, cls.startup = runner, motion, startup
        cls.mod = load_upstream(launch.ROOT/'stereo_msckf',runner.replay.PIN)
        cls.cfg = runner.replay.config_from_trace(json.loads(
            (launch.ROOT/'G9_VIO_E8/development_data/MH_01_easy.json').read_text())['config'])

    def test_whitening_matches_explicit_projected_covariance(self):
        from covariance import null_basis, for_update, posterior, NATIVE
        np = self.np
        rng = np.random.default_rng(731)
        h, f, r = rng.normal(size=(12,5)), rng.normal(size=(12,3)), rng.normal(size=12)
        sigma = np.linspace(.0175,.070,12)
        A = null_basis(f)
        H, y = A.T@h, A.T@r
        R = (A.T * sigma**2)@A
        K = np.linalg.solve(H@H.T+R,H).T
        hw,rw = for_update(h,f,r,sigma)
        d = NATIVE/sigma
        B = null_basis(d[:,None]*f)
        np.testing.assert_allclose(B.T@(d[:,None]*f),0,atol=1e-12)
        dx,P = posterior(np.eye(5),hw,rw)
        np.testing.assert_allclose(dx,K@y,atol=1e-10)
        np.testing.assert_allclose(P,np.eye(5)-K@H,atol=1e-10)
        before = y @ np.linalg.solve(H@H.T + R, y)
        after = rw @ np.linalg.solve(hw@hw.T + NATIVE**2 * np.eye(len(rw)), rw)
        np.testing.assert_allclose(before, after, rtol=1e-10)
        hw,rw=for_update(h,f,r,np.full(12,NATIVE))
        np.testing.assert_array_equal(hw,H)
        np.testing.assert_array_equal(rw,y)

    def test_clock_and_fej(self):
        from development.filtering import DevelopmentFilter
        np = self.np
        class Core(DevelopmentFilter,self.mod.MSCKF):
            pass
        core=Core(self.cfg)
        core.state_server.imu_state.timestamp=0.
        core.state_server.imu_state.velocity=np.array([1.,0.,0.])
        core.state_server.state_cov=np.eye(21)
        acc=np.array([0.,0.,9.81])
        for ns in [0,5_000_000,10_000_000]:
            core.imu_callback(self.runner.replay.Imu(ns*1e-9,np.zeros(3),acc))
        core.batch_imu_processing(.012)
        imu=core.state_server.imu_state
        self.assertEqual(imu.timestamp,.012)
        self.assertAlmostEqual(imu.position[0],.012)
        core.state_augmentation(.012)
        clone=core.state_server.cam_states[imu.id]
        before=[v.copy() for v in (imu.position_null,imu.velocity_null,clone.position_null)]
        H=np.zeros((6,27)); H[:3,6:9]=np.eye(3); H[3:,24:27]=np.eye(3)
        core.measurement_update(H,np.array([.1,0.,0.,0.,.1,0.]))
        self.assertGreater(np.linalg.norm(clone.position-before[2]),.05)
        self.assertFalse(np.shares_memory(imu.position_null,imu.position))
        self.assertFalse(np.shares_memory(clone.position_null,clone.position))
        for a,b in zip(before,(imu.position_null,imu.velocity_null,clone.position_null)):
            np.testing.assert_array_equal(a,b)
        f=self.mod.Feature(7,self.cfg.optimization_config)
        f.position=clone.position + self.mod.to_rotation(clone.orientation).T@np.array([.1,.2,3.])
        f.observations[imu.id]=np.zeros(4)
        core.map_server[7]=f
        hx,hf,_=core.measurement_jacobian(imu.id,7)
        gravity=self.mod.IMUState.gravity
        yaw=np.r_[self.mod.to_rotation(clone.orientation_null)@gravity,
                  self.mod.skew(f.position-before[2])@gravity]
        np.testing.assert_allclose(hx@yaw,0,atol=1e-12)
        np.testing.assert_allclose(hx[:,3:]+hf,0,atol=1e-12)
        core.imu_callback(self.runner.replay.Imu(.015,np.zeros(3),acc))
        core.batch_imu_processing(.017)
        self.assertEqual(imu.timestamp,.017)
        with self.assertRaises(ValueError):
            core.batch_imu_processing(.060)

    def test_initialization_interval_and_missing_right_at_entry(self):
        from development.filtering import replay_hooks
        np=self.np; cfg=self.cfg
        rng=np.random.default_rng(731)
        points=rng.uniform([-1,-1,2],[1,1,4],(40,3))
        right=points@cfg.T_cn_cnm1[:3,:3].T+cfg.T_cn_cnm1[:3,3]
        z=np.c_[points[:,:2]/points[:,2:],right[:,:2]/right[:,2:]]
        ids=np.arange(len(z)); times=np.arange(0,251_000_000,5_000_000,dtype='int64')
        imu=np.tile([0,0,0,0,0,9.81],(len(times),1))
        with replay_hooks(self.runner,self.mod,'audit'):
            dt,_=self.startup.interval(times,imu,2_000_000,252_000_000)
            self.assertAlmostEqual(sum(dt),.25)
            _, prefix=self.startup.interval(times,imu,2_000_000,252_000_000)
            _, longer=self.startup.interval(np.r_[times,255_000_000],np.vstack((imu,imu[0]+20)),
                                            2_000_000,252_000_000)
            np.testing.assert_array_equal(prefix,longer)
            for phase in (0,2_000_000):
                alg=self.startup.Startup(cfg,'wait_rest')
                samples=np.arange(0,1_051_000_000,5_000_000)
                previous=0
                for stamp in range(phase,1_050_000_000,50_000_000):
                    end=np.searchsorted(samples,stamp,'right')
                    seed=alg.observe(stamp,ids,z,samples[previous:end],
                                     np.tile(imu[0],(end-previous,1)))
                    previous=end
                    if seed is not None: break
                self.assertEqual(seed['kind'],'static')
                self.assertEqual(stamp,1_000_000_000+phase)
            with self.assertRaises(self.startup.NotReady):
                self.startup.interval(times,imu,2_000_000,272_000_000)
            for missing in (0,12,40):
                alg=self.motion.MotionStart(cfg,'candidate'); now=z.copy();now[:missing,2:]=np.nan
                alg.observe(2_000_000,ids,z,times[:1],imu[:1])
                alg.observe(252_000_000,ids,now,times[1:],imu[1:])
                self.assertEqual(alg.links[-1]['method'],'pnp' if missing==40 else '3d')
        with self.assertRaises(self.startup.NotReady):
            self.startup.interval(times,imu,2_000_000,252_000_000)

    def test_bad_feature_rejected_without_poisoning_filter(self):
        from development.filtering import replay_hooks
        np=self.np
        core=self.mod.MSCKF(self.cfg)
        with replay_hooks(self.runner,self.mod,'audit') as audit:
            f=self.mod.Feature(42,self.cfg.optimization_config)
            for i in range(3):
                core.state_server.imu_state.id=i
                core.state_augmentation(i*.05)
                f.observations[i]=np.array([.1,.1,.05,.1])
            self.assertFalse(f.initialize_position(core.state_server.cam_states))
            self.assertFalse(f.is_initialized)
            self.assertTrue(np.isfinite(f.position).all())
            self.assertEqual(sum(audit.rejections.values()),1)
            # A subsequent finite, observable point uses the same filter normally.
            point=np.array([.25,.1,4.0])
            for i, cam in core.state_server.cam_states.items():
                cam.position=np.array([i*.1,0.,0.])
                cam.orientation=np.array([0.,0.,0.,1.])
                left=point-cam.position
                right=self.cfg.T_cn_cnm1[:3,:3]@left+self.cfg.T_cn_cnm1[:3,3]
                f.observations[i]=np.r_[left[:2]/left[2],right[:2]/right[2]]
            self.assertTrue(f.initialize_position(core.state_server.cam_states))
            np.testing.assert_allclose(f.position,point,atol=1e-9)

    def test_gate_dimensions_and_reset_epoch(self):
        from development.filtering import ReplayAudit, observed_filter
        np=self.np
        class Parent:
            def gating_test(self,h,r,dof): return True
            def online_reset(self):
                self.reset_log.append({'marginal_before':np.eye(21)*7})
        audit=ReplayAudit()
        core=observed_filter(Parent,audit)()
        core.chi_squared_test_table={2:.1025866}
        core.frame=2; core.reset_log=[]
        for phase,n in [('lost',9),('prune',5)]:
            core.phase=phase;core.last=(None,None,None,np.ones(n),None,None)
            self.assertTrue(core.gating_test(None,None,2))
        core.online_reset()
        core.frame=1
        core.online_reset()
        arrays={'cov_pv':np.zeros((3,2,3,3)), 'state':np.zeros((3,10))}
        arrays['state'][1]=np.nan
        arrays['cov_pv'][1]=np.nan
        log={}; audit.finish(arrays,log)
        self.assertEqual([(g['phase'],g['dof'],g['projected_dim']) for g in log['gate_policy']['groups']],
                         [('lost',2,9),('prune',2,5)])
        self.assertEqual(arrays['cov_pv'][2,0,0,0],0)
        self.assertEqual(arrays['cov_pv_at_publish'][2,0,0,0],7)
        self.assertTrue(np.isnan(arrays['cov_pv_at_publish'][1]).all())

    def test_frozen_gate_boundary_in_both_phases(self):
        from collections import Counter
        from scipy.stats import chi2
        from development.filtering import observed_filter, ReplayAudit
        np = self.np
        parent = self.runner.replay.instrument(self.mod,None,None,None,None,1,Counter())
        audit = ReplayAudit()
        core = observed_filter(parent,audit)(self.cfg)
        core.frame = 0
        threshold = chi2.ppf(.05,2)
        for phase, views in [('lost',3),('prune',2)]:
            core._start(phase)
            dim = 4*views-3
            H = np.zeros((dim,21))
            for factor, keep in [(.99,True),(1.01,False)]:
                r = np.zeros(dim)
                r[0] = .035*np.sqrt(factor*threshold)
                core.last = (1,np.arange(views),H,r,None,np.ones((views,3)))
                self.assertEqual(core.gating_test(H,r,2),keep)
            key = (phase,2,dim)
            self.assertAlmostEqual(audit.thresholds[key],threshold)
            self.assertEqual((audit.gates[key,True],audit.gates[key,False]),(1,1))

    def test_scoring_checks_camera_range_and_publication_origin(self):
        from development.scoring import verify_trajectory
        np=self.np; case={'id':'requested','arm':'E7'}
        meta={'sequence':'dev','track_sha256':'aa'}
        log=dict(sequence='dev',input_sha256='aa',frames=2,published=2,arm_name='E7',
                 offset_s=0,duration_s=None,failure=None)
        t=np.array([1,2],dtype='int64'); x=np.zeros((2,10))
        verify_trajectory(case,case,log,meta,t,t,x)
        for source,clock in [(case | {'id':'alias'},t),(case,t+1)]:
            with self.assertRaises(ValueError):
                verify_trajectory(case,source,log,meta,t,clock,x)

    def test_covariance_saved_for_actual_reset(self):
        from development.worker import filter_runtime
        np=self.np
        meta=json.loads((launch.ROOT/'G9_VIO_E8/development_data/MH_01_easy.json').read_text())
        meta['config']['position_std_threshold']=1e-6
        times=np.arange(0,1_100_000_001,5_000_000,dtype=np.int64)
        t=np.array([1_000_000_000,1_050_000_000,1_100_000_000])
        sensors=dict(stamps=t,imu_ns=times,imu=np.tile([0,0,0,0,0,9.81],(len(times),1)),
                     ptr=np.zeros(4,dtype=int),ids=np.zeros(0,dtype=int),
                     z=np.empty((0,4)),quality=np.empty((0,3)))
        up=launch.ROOT/'stereo_msckf'
        with filter_runtime(self.runner,up,'audit') as audit:
            arr,log=self.runner.replay_one(sensors,meta,up,self.runner.arms()['measured_auto'])
            audit.finish(arr,log)
        self.assertIsNone(log['failure'])
        self.assertEqual(log['reset_frames'],[1,2])
        for i in log['reset_frames']:
            self.assertTrue(np.isfinite(arr['state'][i]).all())
            self.assertGreater(arr['cov_pv_at_publish'][i,0,0,0],0)
            self.assertEqual(arr['cov_pv'][i,0,0,0],0)
