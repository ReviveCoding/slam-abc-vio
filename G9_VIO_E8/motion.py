"""Causal initialization and explicitly typed preinitialization observations."""
from collections import deque
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from paths import e7
from startup import (Startup, NotReady, stereo_frame, stereo_step, estimate_motion, interval, gyro_rotation)

def body_step(R,t,cfg):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=t
    X=cfg.T_imu_cam0
    return np.linalg.solve(X,np.linalg.solve(T,X))

def pnp_step(old,ids,z,cfg):
    _,a,b=np.intersect1d(old.ids,ids,return_indices=True)
    if len(a)<8:raise NotReady("pnp fewer than eight previous depths")
    X=np.ascontiguousarray(old.xyz[a],dtype=np.float64)
    f=cfg.cam0_intrinsics[:2]; y=np.ascontiguousarray(z[b,:2]*f,dtype=np.float64)
    K=np.diag(np.r_[f,1.]);cv2.setRNGSeed(731)
    ok,rv,tv,ind=cv2.solvePnPRansac(X,y,K,None,iterationsCount=96,reprojectionError=3.,
                                    confidence=.995,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ind is None or len(ind)<max(8,int(np.ceil(.5*len(X)))):
        raise NotReady("pnp reprojection consensus")
    idx=ind.ravel()
    rv,tv=cv2.solvePnPRefineLM(X[idx],y[idx],K,None,rv,tv)
    R=Rotation.from_rotvec(rv.ravel()).as_matrix();t=tv.ravel()
    q=X @ R.T+t
    err=np.linalg.norm(q[:,:2]/np.maximum(q[:,2:],.05)*f-y,axis=1)
    good=(err<=3.)&(q[:,2]>.25)
    if good.sum()<max(8,int(np.ceil(.5*len(X)))):
        raise NotReady("pnp cheirality or refinement")
    if np.linalg.svd(y[good]-y[good].mean(axis=0),compute_uv=False)[-1]/np.sqrt(good.sum())<8.:
        raise NotReady("pnp features lack image spread")
    return body_step(R,t,cfg),int(good.sum())

def rotation_step(ids0,z0,ids1,z1,seg,cfg):
    _,a,b=np.intersect1d(ids0,ids1,return_indices=True)
    if len(a)<6:raise NotReady("rotation low overlap")
    gyro=gyro_rotation(seg,np.zeros(3))
    C=cfg.T_imu_cam0[:3,:3]
    # The old image bearings map to the new image under C R_old_from_new.T C.T.
    pred=C @ gyro.T @ C.T
    p=np.c_[z0[a,:2],np.ones(len(a))];q=np.c_[z1[b,:2],np.ones(len(b))]
    p/=np.linalg.norm(p,axis=1)[:,None];q/=np.linalg.norm(q,axis=1)[:,None]
    angle=np.rad2deg(np.arccos(np.clip(np.sum((p @ pred.T)*q,axis=1),-1.,1.)))
    good=angle<=.65
    if good.sum()<max(6,int(np.ceil(.35*len(a)))):raise NotReady("rotation lacks visual support")
    xy=z1[b[good],:2]*cfg.cam0_intrinsics[:2]
    if np.linalg.svd(xy-xy.mean(0),compute_uv=False)[-1]/np.sqrt(good.sum())<8.:
        raise NotReady("rotation lacks image spread")
    r,_=Rotation.align_vectors(q[good],p[good])
    cam=r.as_matrix()
    if np.rad2deg(Rotation.from_matrix(pred.T @ cam).magnitude())>1.:
        raise NotReady("visual rotation disagrees with gyro")
    # Local gyro/visual midpoint. Translation is never supplied on this path.
    dr=Rotation.from_matrix(pred.T @ cam).as_rotvec()
    return C.T @ (pred @ Rotation.from_rotvec(.5*dr).as_matrix()).T @ C,int(good.sum())

def propagate(seed,seg):
    dt,imu=seg
    R=seed["rotation"].copy();v=seed["velocity"].copy();p=np.zeros(3)
    grav=np.array([0.,0.,-seed["gravity_m_s2"]])
    half=Rotation.from_rotvec((imu[:,:3]-seed["gyro_bias"])*(.5*dt[:,None])).as_matrix()
    for d,row,dr in zip(dt,imu,half):
        mid=R @ dr
        ac=mid @ (row[3:]-seed["acc_bias"])+grav
        p+=v*d+.5*ac*d*d;v+=ac*d;R=mid @ dr
    return R,p,v

def relative(a,b):
    R,p=a[:2];T,q=b[:2]
    return R.T @ T,R.T @ (q-p)

def disagreement(R,p,T,q):
    return float(np.linalg.norm(p-q)),float(np.rad2deg(Rotation.from_matrix(R.T @ T).magnitude()))

def spread(seed,imu):
    members=seed.pop("members"); spreads=[]
    sample=imu[-min(10,len(imu)):].mean(axis=0)
    for horizon in (.5,1.):
        n=10;seg=(np.full(n,horizon/n),np.tile(sample,(n,1)))
        def pred(v):
            A,p,_=propagate(v,seg)
            return v["rotation"].T @ A,v["rotation"].T @ p
        A,p=pred(seed)
        pairs=np.array([disagreement(A,p,*pred(m)) for m in members])
        spreads.append(pairs.max(axis=0).tolist())
    return spreads

class MotionStart(Startup):
    def __init__(self,cfg,mode):
        super().__init__(cfg,"wait_rest")
        self.variant=mode;self.last_frame=None;self.previous_raw=None
        self.chain=deque(maxlen=9);self.links=[];self.pending=None
        self.conditional=mode in ("candidate","conditional_3d")
    def metric(self,frame,ids,z):
        if self.variant=="pnp_direct":
            T,n=pnp_step(self.last_frame,ids,z,self.cfg);return T,n,"pnp"
        try:
            T,n=stereo_step(self.last_frame,frame,self.cfg);return T,n,"3d"
        except NotReady as e:
            if self.variant not in ("candidate","hybrid_joint"):raise
            try:T,n=pnp_step(self.last_frame,ids,z,self.cfg)
            except NotReady as b:raise NotReady(f"{e} | {b}") from b
            return T,n,"pnp"
    def observe(self,ns,ids,z,imu_ns,imu):
        first=self.anchor is None;prev=self.anchor[0] if not first else None
        count=len(self.events)
        static=super().observe(ns,ids,z,imu_ns,imu)
        if first:
            self.last_frame=stereo_frame(ns,ids,z,self.cfg.T_cn_cnm1)
            self.previous_raw=(ids.copy(),z.copy());self.chain.append((ns,np.eye(4)))
            return None
        if len(self.events)==count:return None
        event=self.events[-1]; frame=stereo_frame(ns,ids,z,self.cfg.T_cn_cnm1)
        rates=np.array([t for t,_ in self.imu],dtype=np.int64); vals=np.array([v for _,v in self.imu]).reshape(-1,6)
        record=dict(start=int(prev),end=int(ns),expires=int(ns+260000000),kind="unavailable")
        step=None
        try:
            if ns-prev>300000000:raise NotReady("keyframe gap")
            step,n,how=self.metric(frame,ids,z)
            record.update(kind="relative_pose",method=how,inliers=n,p=step[:3,3].tolist(),q=Rotation.from_matrix(step[:3,:3]).as_quat().tolist())
            self.chain.append((ns,self.chain[-1][1] @ step))
        except NotReady as error:
            record["metric_reason"]=str(error)
            self.chain.clear();self.chain.append((ns,np.eye(4)))
            if self.variant in ("candidate","hybrid_joint","pnp_direct"):
                try:
                    R,n=rotation_step(*self.previous_raw,ids,z,interval(rates,vals,prev,ns),self.cfg)
                    record.update(kind="relative_rotation",method="bearing_gyro",inliers=n,q=Rotation.from_matrix(R).as_quat().tolist())
                except NotReady as why:record["rotation_reason"]=str(why)
        self.links.append(record);self.last_frame=frame;self.previous_raw=(ids.copy(),z.copy())
        if static is not None:
            self.pending=None
            return static
        if self.pending is not None:
            t0,seed=self.pending
            if ns-t0<490_000_000:return None
            self.pending=None
            if step is not None and 490_000_000<=ns-t0<=530_000_000 and prev>t0:
                try:
                    a=propagate(seed,interval(rates,vals,t0,prev))
                    b=propagate(seed,interval(rates,vals,t0,ns))
                    r,p=relative(a,b)
                    dp,da=disagreement(r,p,step[:3,:3],step[:3,3])
                    event.update(validation_from=int(prev),fit_end=int(t0),validation_displacement_m=dp,validation_rotation_deg=da)
                    if dp<=.075 and da<=2.:
                        seed.update(rotation=b[0],velocity=b[2],kind="dynamic",
                                    confirmation_lag_s=(ns-t0)*1e-9)
                        event["choice"]="confirmed";return seed
                except NotReady as why:event["validation_rejected"]=str(why)
            else:event["validation_rejected"]="no fresh metric link"
        if self.rest_since is not None or len(self.chain)<7:return None
        ts,poses=zip(*self.chain)
        model="zero_bias" if self.variant=="reduced_ba_zero" else "regularized"
        try:
            seed=estimate_motion(ts,poses,rates,vals,self.gmag,model=model,ensemble=self.conditional)
            if self.conditional:
                bounds=spread(seed,vals);event["prediction_spread_m_deg"]=bounds
                if any(p>b or a>4. for (p,a),b in zip(bounds,(.18,.45))):
                    raise NotReady("future displacement or rotation spread")
                self.pending=(ns,seed)
                event["choice"]="await_fresh_metric_interval";return None
            seed["kind"]="dynamic";event["choice"]="dynamic";return seed
        except NotReady as why:
            event["dynamic_rejected"]=str(why);return None
