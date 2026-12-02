"""Interventions on frozen MSCKF lifecycle methods, with a single camera-clock consumer."""
from copy import deepcopy
from contextlib import contextmanager
import time

import numpy as np


class LossDetector:
    def __init__(self):
        self.ids=set()
        self.last_metric=None
        self.started=None
        self.low=0
        self.rearm=0
        self.armed=True

    def observe(self,ns,ids,xy,metric,rejected,imu_ok):
        current=set(ids)
        survival=len(current&self.ids)/max(1,len(self.ids))
        self.ids=current
        spatial=len(set(map(tuple,np.floor(xy*3).astype(int)))) if len(xy) else 0
        if self.started is None:
            self.started=ns
        if metric:
            self.last_metric=ns
        age=(ns-(self.last_metric if self.last_metric is not None else self.started))*1e-9
        poor=(survival<.25 or spatial<3 or rejected) and age>=.5 and imu_ok
        self.low=self.low+1 if poor else 0
        self.rearm=self.rearm+1 if survival>=.60 and spatial>=3 and imu_ok else 0
        self.armed=self.armed or self.rearm>=5
        return self.armed and self.low>=3,dict(survival=survival,cells=spatial,last_metric_ns=self.last_metric,metric_age_s=age,rejected=rejected,
                                imu_supported=imu_ok,streak=self.low)


def queue_cost(ns,seconds):
    arrival=(ns-ns[0])*1e-9
    from collections import deque
    finish=0.
    starts=[]
    ends=[]
    latency=[]
    pending=deque()
    backlog=0
    for at,cost in zip(arrival,seconds):
        if not np.isfinite(cost):
            starts.append(None)
            ends.append(None)
            continue
        while pending and pending[0]<=at:
            pending.popleft()
        backlog=max(backlog,len(pending))
        start=max(float(at),finish)
        finish=start+float(cost)
        pending.append(finish)
        starts.append(start)
        ends.append(finish)
        latency.append(finish-at)
    return dict(single_worker_arrival_s=arrival.tolist(),processing_start_s=starts,
                processing_end_s=ends,max_queued=backlog,measured_frames=len(latency),
                p95_sensor_latency_s=float(np.quantile(latency,.95)) if latency else None)


def fork_evidence(core,msg,world):
    from utils import to_rotation
    imu=core.state_server.imu_state
    R=to_rotation(imu.orientation)
    C=imu.R_imu_cam0@R
    p=imu.position+R.T@imu.t_cam0_imu
    errors={}
    for f in msg.features:
        if f.id in world:
            q=C@(world[f.id]-p)
            if q[2]>.25:
                errors[f.id]=float(np.linalg.norm(q[:2]/q[2]-[f.u0,f.v0])**2)
    return errors


def fork_landmarks(core, msg, epoch):
    from startup import stereo_frame
    from utils import to_rotation
    ids=np.array([f.id for f in msg.features],int)
    z=np.array([[f.u0,f.v0,f.u1,f.v1] for f in msg.features]).reshape(-1,4)
    ok=np.isfinite(z).all(1)
    old=stereo_frame(epoch,ids[ok],z[ok],core.config.T_cn_cnm1)
    imu=core.state_server.imu_state
    R=to_rotation(imu.orientation)
    C=imu.R_imu_cam0@R
    p=imu.position+R.T@imu.t_cam0_imu
    return {int(k):p+C.T@v for k,v in zip(old.ids[:16],old.xyz[:16])}


@contextmanager
def interventions(runner,settings,events,sensors):
    original=runner.estimator_type
    def builder(parent,mod,proto):
        base=original(parent,mod,proto)
        class Filter(base):
            def start(self,arm,fixed):
                super().start(arm,fixed)
                self.visual=settings['visual']
                self.reset_mode=settings['reset']
                self.schedule={'combined':'cov','persistence':'persistence','fork':'branch'}.get(
                    settings['zupt'],settings['zupt'])
                self.allow_fork=settings['zupt']=='fork'
                self.shadow=None
                self.shadow_epoch=None
                self.forks=0
                self.hold_world={}
                self.loss=LossDetector()
                self.metric_frame=None
                self.last_visual_epoch=None
                self.loss.armed=not events.get('recovering_epoch',False)
                self.last_imu=None
                self.rejected=0
                self.accepted=0

            def imu_callback(self,msg):
                self.last_imu=msg.timestamp
                if self.shadow is not None:
                    self.shadow.imu_callback(msg)
                return super().imu_callback(msg)

            def gating_test(self,h,r,dof):
                accepted=super().gating_test(h,r,dof)
                self.rejected+=int(not accepted)
                self.accepted+=int(accepted)
                return accepted

            def online_reset(self):
                if self.reset_mode!='preserve_map' or self.degraded:
                    return super().online_reset()
                P=self.state_server.state_cov
                d=np.diag(P)[12:15]
                if np.min(d)<-1e-8:
                    raise ArithmeticError('Negative position variance')
                if self.config.position_std_threshold>0 and np.sqrt(np.maximum(d,0)).max()>=self.config.position_std_threshold:
                    self.reset_log.append(dict(frame=self.frame,marginal_before=P[:21,:21].tolist(),
                        marginal_after=P[:21,:21].tolist(),retained_clones=len(self.state_server.cam_states),
                        retained_features=len(self.map_server),mean_delta=0))
                    self.degraded=True
                    self.valid_visual_frames=0
                    self.last_visual_frame=-1

            def prune_cam_state_buffer(self):
                super().prune_cam_state_buffer()
                if settings['zupt']=='variance' and self.decision and self.decision['accepted']:
                    d=self.decision
                    limit=proto['detector']['velocity_sd_m_s']
                    if d['reducible_rms']>=limit*proto['detector']['reducible_velocity_rms_multiple'] and not d['applied']:
                        from stationary_replay import zero_velocity_observation
                        zero_velocity_observation(self,mod.MSCKF,limit)
                        d['applied']=True

            def _evaluate_shadow(self, msg, epoch):
                sibling = None
                other=self.shadow
                if other is not None:
                    other.qualities=deepcopy(self.qualities)
                    other.frame,other.decision=self.frame,deepcopy(self.decision)
                    counter=mod.IMUState.next_id
                    try:
                        sibling=other.feature_callback(msg)
                    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                        events['forks'].append(dict(ns=epoch,used=False,from_ns=self.shadow_epoch,error=str(exc)))
                        self.shadow=other=None
                        self.hold_ids=set()
                    finally:
                        mod.IMUState.next_id=counter
                return other, sibling

            def _select_shadow(self, other, sibling, result, msg, epoch):
                if other is not None and epoch-self.shadow_epoch>=250_000_000:
                    a,b=fork_evidence(self,msg,self.hold_world),fork_evidence(other,msg,self.hold_world)
                    common=sorted(a.keys()&b.keys())
                    use=(epoch-self.shadow_epoch<=310_000_000 and len(common)>=6 and
                         np.mean([a[i]-b[i] for i in common])>.05*self.config.observation_noise)
                    events['forks'].append(dict(ns=epoch,used=bool(use),held=len(common),from_ns=self.shadow_epoch))
                    if use:
                        self.__dict__.update(other.__dict__)
                        self.allow_fork=True
                        result=sibling
                    self.hold_ids=set()
                    self.shadow=None
                return result

            def feature_callback(self,msg):
                started=time.perf_counter_ns()
                epoch=int(sensors['stamps'][self.frame])
                if self.is_gravity_set and 'initial_filter' not in events:
                    imu=self.state_server.imu_state
                    events['initial_filter']=dict(ns=epoch,position=imu.position.tolist(),
                        orientation=imu.orientation.tolist(),velocity=imu.velocity.tolist(),
                        gyro_bias=imu.gyro_bias.tolist(),acc_bias=imu.acc_bias.tolist(),
                        P21=self.state_server.state_cov[:21,:21].tolist())
                self.rejected=self.accepted=0
                if settings['zupt']=='variance':
                    self.schedule='fixed'
                    self.fixed=set()
                other, sibling = self._evaluate_shadow(msg, epoch)
                result = super().feature_callback(msg)
                result = self._select_shadow(other, sibling, result, msg, epoch)
                if self.want_fork and self.allow_fork and self.shadow is None and self.forks<3:
                    self.want_fork=False
                    world=fork_landmarks(self,msg,epoch)
                    if len(world)>=6:
                        from stationary_replay import zero_velocity_observation
                        self.forks+=1
                        other=deepcopy(self)
                        other.allow_fork=False
                        self.shadow=other
                        self.shadow_epoch=epoch
                        self.hold_world=world
                        self.hold_ids=other.hold_ids=set(world)
                        zero_velocity_observation(other,mod.MSCKF,proto['detector']['velocity_sd_m_s'])
                if settings['zupt']=='fork' and not self.allow_fork:
                    return result
                if self.allow_fork==(settings['zupt']=='fork'):
                    if self.decision is not None:
                        events['zupt_decisions'].append(dict(self.decision,ns=epoch))
                    elif self.frame in getattr(self,'forced',()):
                        events['zupt_decisions'].append(dict(ns=epoch,accepted=False,applied=True,forced=True))
                if settings['mode']=='automatic' and result is not None:
                    from startup import NotReady,stereo_frame,stereo_step
                    a,b=sensors['ptr'][self.frame:self.frame+2]
                    ids=sensors['ids'][a:b]
                    bearings=sensors['z'][a:b]
                    left=np.isfinite(bearings[:,:2]).all(1)
                    metric=False
                    old=self.metric_frame
                    if old is None or epoch-old.stamp>=245_000_000:
                        stereo=np.isfinite(bearings).all(1)
                        current=stereo_frame(epoch,ids[stereo],bearings[stereo],self.config.T_cn_cnm1)
                        if old is not None and epoch-old.stamp<=300_000_000:
                            try:
                                stereo_step(old,current,self.config)
                                metric=True
                            except NotReady:
                                pass
                        self.metric_frame=current
                    trigger,why=self.loss.observe(epoch,ids[left],bearings[left,:2],metric,
                        self.rejected>0 and self.accepted==0,self.last_imu is not None and
                        0<=msg.timestamp-self.last_imu<.03)
                    if self.last_real_visual==self.frame:
                        self.last_visual_epoch=epoch
                    why['visual_update_age_s']=None if self.last_visual_epoch is None else (epoch-self.last_visual_epoch)*1e-9
                    events.setdefault('detection',[]).append(dict(ns=epoch,metric_link=metric,**why))
                    if trigger:
                        events['loss']=dict(ns=epoch,event='loss',**why)
                        raise TrackingLoss('automatic tracking loss')
                events['vision']=self.vision_log
                if settings['zupt']=='fork':
                    live=events.setdefault('resets',[])
                    if self.reset_log and self.reset_log[-1]['frame']==self.frame:
                        live.append(self.reset_log[-1])
                else:
                    events['resets']=self.reset_log
                events['map_status']=self.status_log
                if result is not None:
                    imu=self.state_server.imu_state
                    events['last_published_inertial']=dict(ns=epoch,gyro_bias=imu.gyro_bias.copy(),
                        acc_bias=imu.acc_bias.copy(),gravity_m_s2=float(np.linalg.norm(mod.IMUState.gravity)))
                events.setdefault('callback_clock',[]).append(dict(sensor_ns=epoch,start_ns=started,
                    finish_ns=time.perf_counter_ns(),published=result is not None))
                return result
        return Filter
    runner.estimator_type=builder
    try:
        yield
    finally:
        runner.estimator_type=original


class TrackingLoss(RuntimeError):
    pass


def noise_observer(scales):
    from io import BytesIO
    from scipy.stats import chi2
    from paired_update import BatchObserver
    from covariance import effective,null_basis,score,unpack_tracks
    from weights import profile_rows
    class Observer(BatchObserver):
        def writestr(self,name,raw):
            super().writestr(name,raw)
            records=[]
            with np.load(BytesIO(raw),allow_pickle=False) as p:
                for fid,h,hf,r,q,dof,_ in unpack_tracks(p):
                    B=null_basis(hf)
                    H=B.T@h
                    state=H@p['P']@H.T
                    residual=B.T@r
                    threshold=float(chi2.ppf(.05,dof))
                    row=dict(feature=int(fid),dof=int(dof),projected=len(residual),threshold=threshold,profiles={})
                    for label in ('native','global','quality'):
                        sigma=profile_rows(q,None if label=='native' else (label,scales))
                        try:
                            nis,nll=score(effective(B,state,sigma),residual)
                            row['profiles'][label]=dict(nis=float(nis),nll=float(nll),accepted=bool(nis<threshold))
                        except np.linalg.LinAlgError:
                            row['profiles'][label]=None
                    records.append(row)
            self.rows[-1]['all_prior_candidates']=records
    return Observer(scales)
