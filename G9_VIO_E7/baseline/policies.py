"""Startup observations, spatial track consistency, and map reset policy."""
import numpy as np
from method import rotation_observation
from stationary_replay import StartupDetector,zero_velocity_observation


class MotionEvidence(StartupDetector):
    def __init__(self,*args):
        super().__init__(*args)
        self.streak=0
        self.within=[]
        self.rates=[]
    def observe(self,frame,stamp,ids,z,imu,rule):
        if self.released:
            return None
        if self.anchor is not None:
            _,_,old_ids,old_z=self.anchor
            _,a,b=np.intersect1d(old_ids,ids,return_indices=True)
            if len(a)>=self.params["min_tracks"]:
                delta=((z[b]-old_z[a])*self.focal).reshape(-1,2,2)
                self.within.append(float(np.median(np.linalg.norm(delta,axis=2).max(axis=1))))
            else:
                self.within.append(float("inf"))
            self.rates.extend(np.sum((imu[:,:3]-self.gyro_bias)**2,axis=1))
        event=super().observe(frame,stamp,ids,z,imu)
        if event is None:
            return None
        peak=max(self.within,default=float("inf"))
        rms=float(np.sqrt(np.mean(self.rates))) if self.rates else float("inf")
        strict=event["accepted"] and peak<=rule["maximum_within_block_median_flow_px"] and rms<=rule["maximum_gyro_rms_rad_s"]
        self.streak=self.streak+1 if strict else 0
        event.update(path_flow_px=peak if np.isfinite(peak) else None,gyro_rms=rms if np.isfinite(rms) else None,strict=bool(strict),streak=self.streak)
        self.within.clear();self.rates.clear()
        return event


def mixed_basis(h,tol):
    columns=np.arange(21,h.shape[1]).reshape(-1,6)[:,3:].ravel()
    u,s,_=np.linalg.svd(h[:,columns],full_matrices=False)
    ok=s>tol*s.max(initial=0)
    return u[:,ok],s[ok]


def attenuate(h,r,u,weight):
    factor=np.sqrt(weight)-1
    return h+factor*(u@(u.T@h)),r+factor*(u@(u.T@r))


def direction_weights(h,r,groups,sigma,rule,frame,phase,matched):
    u,s=mixed_basis(h,rule['rank_tolerance'])
    log={"mixed_rank":len(s),"attenuated":0,"index":[],"weak_conflict_index":[]}
    if not len(s) or not np.any(groups) or np.all(groups):
        return h,r,log
    a=np.square(u[groups]).sum(axis=0)
    b=np.square(u[~groups]).sum(axis=0)
    usable=np.minimum(a,b)>=rule["min_group_energy"]
    z=np.zeros(len(s))
    # Compare disjoint sums for the same left singular vector. This is a diagnostic score.
    z[usable]=np.abs(u[groups][:,usable].T@r[groups]/a[usable]-u[~groups][:,usable].T@r[~groups]/b[usable])/(sigma*np.sqrt(1/a[usable]+1/b[usable]))
    weak=s<=np.quantile(s,rule["weak_singular_value_quantile"])
    selected=np.flatnonzero(usable&weak&(z>=rule["minimum_standardized_disagreement"]))
    log.update(weak_conflict_index=selected.tolist(),eligible=int((weak&usable).sum()),max_disagreement=float(z.max(initial=0)))
    if len(selected) and matched:
        random=np.random.default_rng(np.random.SeedSequence([rule["matched_seed"],int(frame),int(phase=="prune")]))
        selected=np.sort(random.choice(len(s),size=len(selected),replace=False))
    log.update(attenuated=len(selected),index=selected.tolist())
    if not len(selected):return h,r,log
    h,r=attenuate(h,r,u[:,selected],rule["weak_conflict_information_weight"])
    return h,r,log


def estimator_type(parent,module,proto):
    class Estimator(parent):
        def start(self,arm,fixed):
            self.visual,self.schedule,self.reset_mode=proto['arms'][arm]
            self.fixed=fixed
            self.qualities={};self.frame_by_clone={}
            self.in_rest=False;self.frame=-1;self.decision=None
            self.vision_log=[];self.reset_log=[];self.status_log=[]
            self.degraded=False;self.valid_visual_frames=0;self.last_visual_frame=-1
            self.hold_ids=set();self.want_fork=False;self.allow_fork=False
            self.suppressed=0;self.last_real_visual=-1
        def _start(self,phase):
            super()._start(phase)
            self.groups=[]
        def gating_test(self,h,r,dof):
            accepted=super().gating_test(h,r,dof)
            fid=self.last[0]
            if accepted and fid in self.hold_ids:
                self.suppressed+=1
                return False
            if accepted and self.in_rest and self.visual in ("direction","matched"):
                # A feature's projected rows remain together in its image-region group.
                x,y=np.mean(list(self.map_server[fid].observations.values()),axis=0)[:2]
                self.groups.extend([bool((x>=0)==(y>=0))]*len(r))
            return accepted
        def measurement_update(self,h,r):
            if not len(h):return
            if self.in_rest:
                rule=proto["vision"]
                row={"frame":self.frame,"phase":self.phase,"rows":len(h)}
                if self.visual=="partial":
                    h,r,info=rotation_observation(h,r,rule['rank_tolerance'])
                    row.update(info)
                elif self.visual=="half":
                    u,s=mixed_basis(h,rule['rank_tolerance'])
                    h,r=attenuate(h,r,u,0.5)
                    row["mixed_rank"]=len(s)
                elif self.visual in ("direction","matched"):
                    groups=np.asarray(self.groups,bool)
                    if len(groups)!=len(r):raise ValueError("Feature row grouping mismatch")
                    h,r,info=direction_weights(h,r,groups,np.sqrt(self.config.observation_noise),rule,self.frame,self.phase,self.visual=="matched")
                    row.update(info)
                self.vision_log.append(row)
            if len(h):
                result=super().measurement_update(h,r)
                self.last_real_visual=self.frame
                if self.degraded and self.last_visual_frame!=self.frame:
                    self.valid_visual_frames+=1;self.last_visual_frame=self.frame
                return result
        def prune_cam_state_buffer(self):
            super().prune_cam_state_buffer()
            d=self.decision
            if d is None or not d["accepted"]:return
            rule=proto["detector"]
            vel=self.state_server.imu_state.velocity
            speed=float(np.linalg.norm(vel))
            sd=rule["velocity_sd_m_s"]
            val=np.linalg.eigvalsh(self.state_server.state_cov[6:9,6:9])
            if val[0]<-1e-8:raise ArithmeticError("Non-PSD velocity covariance")
            ev=np.maximum(val,0)
            gain=float(np.sqrt(np.mean(ev**2/(ev+sd**2))))
            native=speed>sd*rule["speed_multiple"]
            credible=d["streak"]>=rule["minimum_consecutive_blocks"]
            informative=gain>=sd*rule["reducible_velocity_rms_multiple"]
            d.update(speed_before_m_s=speed,reducible_rms=gain,velocity_max_sd=float(np.sqrt(ev.max())),native_speed_test=bool(native))
            if self.schedule=="native":apply=native
            elif self.schedule=="fixed":apply=self.frame in self.fixed
            elif self.schedule=="cov":apply=credible and (native or informative)
            else:
                apply=credible and native
                self.want_fork=self.allow_fork and credible and informative and not native and not self.degraded
            d["applied"]=bool(apply)
            if apply:
                zero_velocity_observation(self,module.MSCKF,sd)
                d["speed_after_m_s"]=float(np.linalg.norm(self.state_server.imu_state.velocity))
        def online_reset(self):
            server=self.state_server
            threshold=self.config.position_std_threshold
            if threshold<=0:return
            diag=np.diag(server.state_cov)[12:15]
            if np.min(diag)<-1e-8:raise ArithmeticError("Negative position variance")
            s=np.sqrt(np.maximum(diag,0))
            if self.degraded:
                if s.max()<proto["reset"]["recovery_threshold_fraction"]*threshold and self.valid_visual_frames>=proto["reset"]["required_real_visual_update_frames"]:
                    self.degraded=False
                    self.status_log.append(dict(frame=self.frame,event="recovered",visual_frames=self.valid_visual_frames))
                return
            if s.max()<threshold:return
            marginal=server.state_cov[:21,:21].copy()
            imu=server.imu_state
            mean=np.r_[imu.position,imu.orientation,imu.velocity,imu.gyro_bias,imu.acc_bias,imu.R_imu_cam0.ravel(),imu.t_cam0_imu]
            evidence=dict(frame=self.frame,clones=len(server.cam_states),features=len(self.map_server),before=s.tolist(),marginal_before=marginal.tolist())
            if self.reset_mode=="original":
                super().online_reset()
            else:
                server.cam_states.clear();self.map_server.clear();self.frame_by_clone.clear()
                server.state_cov=marginal.copy()
                self.valid_visual_frames=0;self.last_visual_frame=-1;self.degraded=True
            now=np.r_[imu.position,imu.orientation,imu.velocity,imu.gyro_bias,imu.acc_bias,imu.R_imu_cam0.ravel(),imu.t_cam0_imu]
            if not np.array_equal(now,mean):raise ValueError("Unexpected change in state mean across reset")
            evidence.update(after=np.sqrt(np.maximum(np.diag(server.state_cov)[12:15],0)).tolist(),marginal_after=server.state_cov.tolist(),mean_delta=float(np.max(np.abs(now-mean))))
            self.reset_log.append(evidence)
    return Estimator
