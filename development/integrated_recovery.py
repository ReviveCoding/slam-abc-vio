"""Causal recovery candidates. Offline labels never enter this module."""
import time
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from motion import disagreement, propagate, relative
from startup import NotReady, gyro_rotation, interval
from development.integrated_geometry import rematch, solve
from development.integrated_policy import FEATURES,HEADS,SIMPLE_READINESS
from development.restart_policy import CONSENSUS, DEPTH, PriorityStart, Recovery


def cells(z):
    return [tuple(v) for v in np.floor(np.asarray(z)[:,:2]*4).astype(int)]


def readiness_value(policy,features):
    if policy=='geometry':
        return sum((features['flow']>1,features['parallax']>.005,features['cells']>=3))
    if policy=='fit_rms':
        return -features['fit_rms']
    return features[policy]


def probability(features, model, head):
    fit=model[head]
    x=np.array([features[k] for k in FEATURES])
    v=((x-fit['mean'])/fit['scale']) @ np.asarray(fit['coef'])+fit['intercept']
    v=fit.get('calibration_slope',1.)*v+fit.get('calibration_offset',0.)
    return float(1/(1+np.exp(-np.clip(v,-40,40))))


def readiness_pass(policy,features,model,event):
    if policy=='shadow':
        return True
    if policy in SIMPLE_READINESS:
        cutoff=model.get('readiness_thresholds',{}).get(policy)
        event.update(readiness_threshold=cutoff,threshold_source='calibration flights')
        return cutoff is not None and readiness_value(policy,features)>=cutoff
    if policy=='probability':
        probs={h:probability(features,model,h) for h in HEADS}
        event['probabilities']=probs
        return readiness_value('geometry',features)==3 and all(v>=model[h]['threshold'] for h,v in probs.items())
    raise ValueError('Unknown readiness policy '+policy)


class Allocation:
    def __init__(self, cfg, assigned=()):
        self.cfg=cfg
        self.assigned=set(map(tuple,assigned))
        self.calls=self.opportunities=0
        self.spent_ms=0.

    def allow(self, start, end, chain, count):
        self.opportunities+=1
        cfg=self.cfg
        limit=cfg.get('allocation_calls',cfg['max_calls'])
        if self.calls>=limit or (cfg['cpu_budget_ms'] is not None and self.spent_ms>=cfg['cpu_budget_ms']):
            return False
        mode=cfg['allocation']
        accept=(mode=='every' or mode=='uniform' and self.opportunities%3==1
                or mode=='targeted' and count>=8 and (chain>=2 or self.opportunities%4==1)
                or mode=='reassigned' and (start,end) in self.assigned)
        self.calls+=int(accept)
        return accept


class ResearchRecovery(Recovery):
    def __init__(self,cfg,settings,images=None,model=None,assigned=()):
        super().__init__(cfg,'depth_consensus')
        self.settings=settings
        self.images=images
        self.model=model or {}
        self.budget=Allocation(settings,assigned)
        self.started=None
        self.history=deque(maxlen=9)
        self.fit_ids,self.fit_cells=set(),set()
        self.retained=[]
        self.last_residual=np.zeros(3)
        self.extra=None
        self.proposals=[]
        self.recovery_cpu=0.
        self.overrides={}
        self.last_step=None
        self.last_camera=None
        self.max_gap_ns=0
        self.failed_pair=None
        self.transfer=None

    def metric(self,frame,ids,z):
        cfg=self.settings
        event=self.events[-1]
        old=self.last_frame
        start,end=int(old.stamp),int(frame.stamp)
        key=(start,end)
        transfer=self.transfer
        if transfer and key==transfer.target:
            from development.followup_contract import checkpoint
            if not self.proposals or self.pending is None or self.pending[0]!=start:
                raise ValueError('Original pending proposal missing at follow-up checkpoint')
            observed=checkpoint(self.links,self.proposals[-1])
            if observed!=transfer.spec['checkpoint_sha256']:
                raise ValueError('Follow-up proposal or causal link prefix changed')
            transfer.restored=True
            event['restored_checkpoint_sha256']=observed
        previous_failure=self.failed_pair
        self.failed_pair=None
        if (previous_failure is not None and cfg['allocation']=='targeted' and cfg['expand']
                and previous_failure['end']==start and end-start<=300_000_000):
            item=previous_failure
            if self.budget.allow(item['old'].stamp,start,len(item['chain']),len(item['old'].ids)):
                tick=time.process_time()
                try:
                    more,bearings,count=rematch(item['old'],start,item['ids'],item['z'],self.images,self.cfg)
                    repair,details=solve(item['old'],more,bearings,self.cfg,cfg)
                    self.chain.clear()
                    self.chain.extend(item['chain'])
                    self.chain.append((start,self.chain[-1][1]@repair))
                    event['late_repair']=dict(start=int(item['old'].stamp),end=start,available_at=end,
                        added=count,inliers=details['inliers'],q=Rotation.from_matrix(repair[:3,:3]).as_quat().tolist(),
                        p=repair[:3,3].tolist())
                except NotReady as why:
                    event['late_repair_rejected']=str(why)
                finally:
                    self.budget.spent_ms+=(time.process_time()-tick)*1000
        self.last_step=None
        native=None
        try:
            T,n,method=super().metric(frame,ids,z)
            native=(T,n,method)
        except NotReady as exc:
            failure=str(exc)
            if event.get('stereo_failure') not in (DEPTH,CONSENSUS) or not (
                    event.get('pnp_attempt') or cfg['expand'] and failure=='insufficient left bearings for motion evidence'):
                raise
        now_ids,now_z=self.left
        addition=0
        prev_ids,prev_z=self.previous_left
        if len(self.imu)<2:
            raise NotReady('missing IMU coverage')
        times,vals=map(np.asarray,zip(*self.imu))
        seg=interval(times,vals,start,end)
        gyro=gyro_rotation(seg,np.zeros(3))
        C=self.cfg.T_imu_cam0[:3,:3]
        focal=self.cfg.cam0_intrinsics[:2]
        cached_count=len(np.intersect1d(old.ids,now_ids))
        acted=False
        eligible=native is None or native[2]=='pnp' and cfg.get('refine_expanded',False)
        ordinary=eligible and cfg['expand'] and self.budget.allow(start,end,len(self.chain),len(old.ids))
        if transfer:
            ordinary=transfer.ordinary_call(key,ordinary)
            if transfer.donor==key:
                event['reserved_ordinary_call']=True
        if ordinary:
            acted=True
            tick=time.process_time()
            try:
                now_ids,now_z,addition=rematch(old,end,now_ids,now_z,self.images,self.cfg)
            except (NotReady,cv2.error) as why:
                event['raw_match_rejected']=str(why)
            finally:
                self.budget.spent_ms+=(time.process_time()-tick)*1000
        details={}
        chosen=native
        controlled=cfg['refinement']!='native' or cfg.get('matched_count',False)
        if (native is None and (addition or controlled)) or (native is not None and native[2]=='pnp' and controlled):
            tick=time.process_time()
            try:
                solve_cfg=cfg
                if cfg.get('matched_count'):
                    solve_cfg=dict(cfg,candidate_cap=min(cfg['candidate_cap'],cached_count))
                if not controlled:
                    from motion import pnp_step
                    T,count=pnp_step(old,now_ids,now_z,self.cfg)
                    chosen=(T,count,'pnp')
                else:
                    T,details=solve(old,now_ids,now_z,self.cfg,solve_cfg,retained=self.retained,
                                    initial_body=native[0] if native is not None else None)
                    chosen=(T,details['inliers'],'pnp')
            except NotReady as why:
                event['refinement_rejected']=str(why)
            finally:
                if acted:
                    self.budget.spent_ms+=(time.process_time()-tick)*1000
        if transfer and eligible and transfer.spend(key,event.get('stereo_failure'),len(old.ids),chosen is None):
            spec=transfer.spec
            tick=time.process_time()
            work=dict(pair_ns=list(key),draws_sha256=spec['draws_sha256'],previous_depths=len(old.ids),
                      candidates=0,samples=0,inliers=None,applied=False)
            event['followup_call']=work
            try:
                extra_ids,extra_z,count=rematch(old,end,*self.left,self.images,self.cfg)
                available=len(np.intersect1d(extra_ids,old.ids))
                work.update(available=available,added=count,candidates=min(available,spec['candidate_cap']))
                if available<spec['candidate_cap']:
                    raise NotReady('fewer than registered matched candidates')
                work['samples']=len(transfer.draws)
                local=dict(cfg,candidate_cap=spec['candidate_cap'],samples=spec['samples'])
                pose,extra=solve(old,extra_ids,extra_z,self.cfg,local,sample_indices=transfer.draws)
                work['inliers']=extra['inliers']
                elapsed=(time.process_time()-tick)*1000
                if chosen is None and elapsed<=spec['cpu_cap_ms']:
                    chosen=(pose,extra['inliers'],'pnp')
                    details=extra
                    now_ids,now_z=extra_ids,extra_z
                    work['applied']=True
            except (NotReady,cv2.error) as why:
                work['rejection']=str(why)
            finally:
                work['cpu_ms']=(time.process_time()-tick)*1000
                self.budget.spent_ms+=work['cpu_ms']
        # Both ends identify a replayable decision, including explicit hold.
        event['distinct_cached']=bool(chosen is not None and native is not None and
                                      not np.array_equal(chosen[0],native[0]))
        forced=self.overrides.get(key,'selected')
        if forced=='hold':
            chosen=None
        elif forced=='cached':
            chosen=native
            now_ids,now_z=self.left
            details={}
        _,a,b=np.intersect1d(prev_ids,now_ids,return_indices=True)
        predict=np.c_[prev_z[a,:2],np.ones(len(a))] @ (C@gyro.T@C.T).T
        derot=np.linalg.norm((now_z[b,:2]-predict[:,:2]/np.maximum(predict[:,2:],1e-6))*focal,axis=1)
        flow=np.linalg.norm((now_z[b,:2]-prev_z[a,:2])*focal,axis=1)
        common,i,j=np.intersect1d(old.ids,now_ids,return_indices=True)
        xy=now_z[j,:2]
        depth=old.xyz[i,2]
        meta=dict(ids=common.tolist(),xy=xy.tolist(),median_depth=float(np.median(depth)) if len(depth) else 0.,
            median_parallax=float(np.median(np.linalg.norm(self.cfg.T_cn_cnm1[:3,3])/depth)) if len(depth) else 0.,
            weak_rotation=0.,weak_translation=0.)
        meta.update(details)
        event.update(pair_ns=list(key),added=addition,cached_success=native is not None,action=acted,
                     cached_count=cached_count,depth_count=len(old.ids),reason=event.get('stereo_failure','normal'),
                     allocation_calls=self.budget.calls,allocation_ms=self.budget.spent_ms)
        if chosen is None:
            if cfg['allocation']=='targeted' and event.get('pnp_attempt'):
                self.failed_pair=dict(old=old,end=end,ids=now_ids.copy(),z=now_z.copy(),chain=list(self.chain))
            raise NotReady(event.get('refinement_rejected',locals().get('failure','registered hold')))
        T,n,method=chosen
        if not meta['weak_rotation'] and len(i)>=4:
            from development.integrated_geometry import projection,skew
            C=self.cfg.T_imu_cam0
            cam=np.linalg.inv(C@T@np.linalg.inv(C))
            params=np.r_[Rotation.from_matrix(cam[:3,:3]).as_rotvec(),cam[:3,3]]
            q,px,J,_=projection(params,old.xyz[i],focal)
            inlier=(q[:,2]>.25)&(np.linalg.norm(px-now_z[j,:2]*focal,axis=1)<=3.)
            if method=='3d':
                rp=q@self.cfg.T_cn_cnm1[:3,:3].T+self.cfg.T_cn_cnm1[:3,3]
                err=(rp[:,:2]/np.maximum(.05,rp[:,2:])-now_z[j,2:])*self.cfg.cam1_intrinsics[:2]
                inlier &= (rp[:,2]>.25)&(np.linalg.norm(err,axis=1)<=3.)
            if inlier.sum()>=4:
                meta.update(ids=common[inlier].tolist(),xy=now_z[j[inlier],:2].tolist())
                q,J=q[inlier],J[inlier]
            rot=J@(-skew(q))
            for label,B,D in [('rotation',rot,J),('translation',J,rot)]:
                B,D=B.reshape(-1,3),D.reshape(-1,3)
                residual_B=B-D@np.linalg.lstsq(D,B,rcond=None)[0]
                meta['weak_'+label]=float(np.linalg.svd(residual_B,compute_uv=False)[-1]/np.sqrt(len(q)))
        common_flow=float(np.median(derot)) if len(derot) else 0.
        if method=='pnp' and not event.get('pnp_attempt'):
            if len(flow)<8 or np.median(flow)<=2:
                raise NotReady('expanded tracks lack motion evidence')
        if common_flow<.35 and Rotation.from_matrix(gyro).magnitude()>.008 and np.linalg.norm(T[:3,3])<.015:
            raise NotReady('rotation-only evidence')
        if not meta['ids']:
            raise NotReady('no supporting bearings')
        hist={}
        for a,b in cells(np.asarray(meta['xy'])):
            cell=f'{a},{b}'
            hist[cell]=hist.get(cell,0)+1
        sup=np.isin(old.ids,meta['ids'])
        meta['depth_quantiles_m']=np.quantile(old.xyz[sup,2],[.1,.5,.9]).tolist()
        meta['grid_occupancy']=hist
        meta['raw_flow_px']=float(np.median(flow)) if len(flow) else None
        meta['derotated_flow_px']=common_flow if len(derot) else None
        checked=set(meta['ids'])
        occupied=set(cells(np.asarray(meta['xy']).reshape(-1,2)))
        overlap=len(checked&self.fit_ids)/max(1,len(checked))
        new_area=len(occupied-self.fit_cells)/max(1,len(occupied))
        residual=Rotation.from_matrix(gyro.T@T[:3,:3]).as_rotvec()
        predictor=cfg['residual']
        pred=self.last_residual if predictor=='hold' else np.zeros(3)
        if predictor in ('ridge','bias'):
            mean=np.asarray(self.model['residual_mean'])
            scale=np.asarray(self.model['residual_scale'])
            pred=mean+scale*(np.r_[1.,(self.last_residual-mean)/scale]@np.asarray(self.model['residual_coef']))
        risk=float(np.linalg.norm(residual-pred))
        if predictor=='bias' and self.model.get('sign_validated') and meta['weak_rotation']>1.:
            correction=np.clip(pred,-.006,.006)*np.asarray(self.model['validated_axes'])
            T=T.copy()
            T[:3,:3]=T[:3,:3]@Rotation.from_rotvec(-correction).as_matrix()
        event.update(residual_rotvec=residual.tolist(),prediction=pred.tolist(),risk=risk,
                     overlap=overlap,new_area=new_area,geometry=meta,body_frame=True)
        self.last_residual=residual
        feat=dict(elapsed=(end-self.started)*1e-9,chain=len(self.chain),flow=float(np.median(
            flow if cfg.get('flow')=='raw' else derot)) if len(flow) else 0.,
            parallax=meta['median_parallax'],depth=meta['median_depth'],cells=len(occupied),
            weak_rotation=meta['weak_rotation'],weak_translation=meta['weak_translation'],
            excitation=float(np.linalg.norm(np.std(seg[1],axis=0))),gap=self.max_gap_ns*1e-9,
            residual=risk,fit_rms=0.,overlap=overlap,new_area=new_area)
        self.history.append((end,checked,occupied))
        self.retained=meta['ids']
        event['features']=feat
        if self.pending and start>self.pending[0] and end-self.pending[0]>=490_000_000:
            region=(now_z[:,0]>=0).astype(int)+2*(now_z[:,1]>=0).astype(int)
            dominant=np.bincount(region,minlength=4).argmax()
            mask=region!=dominant
            try:
                estimate,_=solve(old,now_ids[mask],now_z[mask],self.cfg,cfg)
                event['leave_region_out']=dict(region=int(dominant),n=int(mask.sum()),
                    shift=disagreement(T[:3,:3],T[:3,3],estimate[:3,:3],estimate[:3,3]))
            except NotReady as why:
                event['leave_region_out']=dict(region=int(dominant),n=int(mask.sum()),unavailable=str(why))
        if cfg['gyro']!='off' and method=='pnp':
            threshold=4. if cfg['gyro']=='fixed' else np.clip(2.+4./max(1.,meta['weak_rotation']),2.,6.)
            if np.rad2deg(np.linalg.norm(residual))>threshold:
                raise NotReady('gyro consistency')
        if self.pending and self.fit_ids and cfg['validation'] in ('random','separated'):
            used=np.isin(now_ids,list(self.fit_ids))
            spatial=np.array([c in self.fit_cells for c in cells(now_z)])
            exclude=used|spatial
            if cfg['validation']=='random':
                idx=np.random.default_rng(cfg['seed']+end).permutation(len(now_ids))[:exclude.sum()]
                exclude=np.isin(np.arange(len(now_ids)),idx)
            if start>self.pending[0] and end-self.pending[0]>=490_000_000:
                blinded,evidence=solve(old,now_ids[~exclude],now_z[~exclude],self.cfg,cfg)
                event.update(validation_inliers=evidence['inliers'],removed=int(exclude.sum()),
                             partition_shift=disagreement(T[:3,:3],T[:3,3],blinded[:3,:3],blinded[:3,3]))
                T=blinded
        self.last_step=T
        return T,n,method

    def observe(self,ns,ids,z,t,imu):
        tick=time.process_time()
        if self.started is None:
            self.started=ns
        if self.last_camera is not None:
            self.max_gap_ns=max(self.max_gap_ns,ns-self.last_camera)
        self.last_camera=ns
        before=len(self.links)
        prior=self.pending
        previous_left=self.previous_left
        seed=super().observe(ns,ids,z,t,imu)
        self.recovery_cpu+=time.process_time()-tick
        if len(self.links)==before:
            return None
        event=self.events[-1]
        link=self.links[-1]
        self.max_gap_ns=0
        link['frame']='body'
        if link['kind']!='relative_pose':
            if link['kind']=='unavailable' and previous_left is not None:
                from motion import rotation_step
                times,vals=map(np.asarray,zip(*self.imu)) if self.imu else (np.array([]),np.empty((0,6)))
                try:
                    if ns-link['start']>300_000_000:
                        raise NotReady('keyframe gap')
                    R,n=rotation_step(*previous_left,*self.left,interval(times,vals,link['start'],ns),self.cfg)
                    link.update(kind='relative_rotation',method='bearing_gyro',q=Rotation.from_matrix(R).as_quat().tolist(),inliers=n)
                except NotReady:
                    pass
            self.extra=None
            self.history.clear()
            self.fit_ids.clear()
            self.fit_cells.clear()
            self.retained=[]
            self.last_residual=np.zeros(3)
            link['local_readiness']=dict(rotation=link['kind']=='relative_rotation',translation=False)
            return None
        f=event['features']
        if self.pending is not None and self.pending is not prior:
            event.update(fit_start=int(self.chain[0][0]),fit_end=int(ns))
            self.fit_ids=set.union(set(),*(h[1] for h in self.history))
            self.fit_cells=set.union(set(),*(h[2] for h in self.history))
            f['fit_rms']=self.pending[1]['position_fit_rms_m']
            self.proposals.append(dict(ns=ns,seed=dict(self.pending[1]),features=dict(f),kind='fit',
                spread=event.get('prediction_spread_m_deg'),held_imu=np.mean([v for _,v in list(self.imu)[-10:]],axis=0)))
        if self.extra is not None:
            old_stamp,old_seed=self.extra
            self.extra=None
            if link['start']==old_stamp and ns-old_stamp<=300_000_000:
                times,vals=map(np.asarray,zip(*self.imu))
                R,p,v=propagate(old_seed,interval(times,vals,old_stamp,ns))
                dr,dp=relative((old_seed['rotation'],np.zeros(3)),(R,p))
                m,a=disagreement(dr,dp,self.last_step[:3,:3],self.last_step[:3,3])
                if m<=.075 and a<=2:
                    event['extra_pass']=True
                    return dict(old_seed,rotation=R,velocity=v)
            event['extra_expired']=True
        if seed is None:
            return None
        f['fit_rms']=seed.get('position_fit_rms_m',0.)
        policy=self.settings['readiness']
        event['readiness_pass']=bool(readiness_pass(policy,f,self.model,event))
        self.proposals.append(dict(ns=ns,seed=dict(seed),features=dict(f),kind='validated'))
        if not event['readiness_pass']:
            return None
        if self.settings['validation']=='extra' and (f['overlap']>.6 or f['residual']>.025):
            self.extra=(ns,seed)
            event['extra_wait_until']=ns+300_000_000
            return None
        return seed


def initializer(cfg,case,images=None,overrides=None):
    from development.restart_pilot import initializer as frozen
    settings=case['settings']
    mode=settings['mode']
    if mode=='normal' or settings['init']!='research':
        name='E7' if mode=='normal' else settings['init']
        return frozen(cfg,dict(condition=name,restart=mode!='normal'))
    alg=PriorityStart(cfg,'depth_consensus',False)
    alg.recovery=ResearchRecovery(cfg,settings,images,case.get('model'),case.get('reassignment',()))
    if case.get('followup'):
        from development.followup_contract import CallTransfer
        alg.recovery.transfer=CallTransfer(case['followup'])
    alg.recovery.overrides=overrides or {}
    return alg
