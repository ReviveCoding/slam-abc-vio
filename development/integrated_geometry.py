"""Causal raw-left matching and uncertainty-aware 3D-to-bearing estimation."""
from collections import OrderedDict
import time
import hashlib
import zipfile
from pathlib import PurePosixPath

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from motion import body_step
from startup import NotReady


class RawLeft:
    def __init__(self, path):
        self.archive = zipfile.ZipFile(path)
        index = next(n for n in self.archive.namelist() if n.endswith('cam0/data.csv'))
        root = PurePosixPath(index).parent/'data'
        self.files = {int(a):str(root/b.strip()) for a,b in
                      (s.split(',',1) for s in self.archive.read(index).decode().splitlines()
                       if s.strip() and not s.lstrip().startswith('#'))}
        self.cache=OrderedDict()
        self.bytes=0
        self.decode_s=0.

    def frame(self, stamp, now):
        if stamp>now:
            raise ValueError('Future image requested')
        if stamp not in self.cache:
            if stamp not in self.files:
                raise NotReady('raw left frame unavailable')
            tick=time.perf_counter()
            data=self.archive.read(self.files[stamp])
            self.bytes+=len(data)
            img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
            self.decode_s+=time.perf_counter()-tick
            if img is None:
                raise NotReady('invalid raw image')
            self.cache[stamp]=img
            if len(self.cache)>3:
                self.cache.popitem(last=False)
        return self.cache[stamp]

    def close(self):
        self.archive.close()


def optics(cfg):
    fx,fy,cx,cy=cfg.cam0_intrinsics
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]), np.asarray(cfg.cam0_distortion_coeffs)


def rematch(old, now, ids, bearings, images, cfg):
    """Add old landmark IDs missing in the current cache, using forward/backward LK."""
    missing=np.flatnonzero(~np.isin(old.ids,ids))
    if not len(missing):
        return ids,bearings,0
    a,b=images.frame(old.stamp,now),images.frame(now,now)
    K,D=optics(cfg)
    X=old.xyz[missing]
    rays=X.reshape(-1,1,3).astype(float)
    fish=cfg.cam0_distortion_model in ('equidistant','fisheye')
    project=cv2.fisheye.projectPoints if fish else cv2.projectPoints
    start=project(rays,np.zeros(3),np.zeros(3),K,D)[0].astype(np.float32)
    new,status,_=cv2.calcOpticalFlowPyrLK(a,b,start,None)
    if new is None:
        return ids,bearings,0
    back,rev,_=cv2.calcOpticalFlowPyrLK(b,a,new,None)
    if back is None:
        return ids,bearings,0
    px=new.reshape(-1,2)
    good=(status.ravel()!=0)&(rev.ravel()!=0)&(np.linalg.norm((start-back).reshape(-1,2),axis=1)<=1.)
    good&=(px[:,0]>=1)&(px[:,0]<b.shape[1]-1)&(px[:,1]>=1)&(px[:,1]<b.shape[0]-1)
    if not np.any(good):
        return ids,bearings,0
    undistort=cv2.fisheye.undistortPoints if fish else cv2.undistortPoints
    xy=undistort(new[good],K,D).reshape(-1,2)
    accepted=[]
    existing=list(bearings[:,:2])
    for i,point in enumerate(xy):
        if not existing or np.min(np.linalg.norm((np.asarray(existing)-point)*cfg.cam0_intrinsics[:2],axis=1))>1.:
            accepted.append(i)
            existing.append(point)
    append=xy[accepted]
    z=np.c_[append,np.full((len(append),2),np.nan)]
    return np.r_[ids,old.ids[missing[good]][accepted]],np.vstack((bearings,z)),len(accepted)


def skew(x):
    a,b,c=x.T
    zero=np.zeros_like(a)
    return np.stack((zero,-c,b,c,zero,-a,-b,a,zero),axis=1).reshape(-1,3,3)


def projection(params,X,f):
    R=Rotation.from_rotvec(params[:3]).as_matrix()
    q=X@R.T+params[3:]
    z=np.maximum(q[:,2],.05)
    xy=q[:,:2]/z[:,None]
    J=np.zeros((len(q),2,3))
    J[:,0,0],J[:,1,1]=f[0]/z,f[1]/z
    J[:,:,2]=-xy*f/z[:,None]
    return q,xy*f,J,R


def solve(old, ids, z, cfg, settings, *, retained=(), sample_indices=None, initial_body=None):
    _,a,b=np.intersect1d(old.ids,ids,return_indices=True)
    cap=settings['candidate_cap']
    a,b=a[:cap],b[:cap]
    if len(a)<8:
        raise NotReady('fewer than eight 3D-bearing matches')
    X,y=old.xyz[a],z[b,:2]*cfg.cam0_intrinsics[:2]
    f=np.asarray(cfg.cam0_intrinsics[:2])
    mode=settings['refinement']
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.all(f>0):
        raise NotReady('nonfinite bearings, depth or calibration')
    rng=np.random.default_rng(settings['seed'])
    draws=(np.stack([rng.choice(len(a),6,replace=False) for _ in range(settings['samples'])])
           if sample_indices is None else np.asarray(sample_indices,int))
    limit=np.full(len(a),3.)
    if mode=='hysteresis':
        limit[np.isin(old.ids[a],retained)]=3.5
    def inliers(params):
        q,px,_,_=projection(params,X,f)
        return (np.linalg.norm(px-y,axis=1)<=limit)&(q[:,2]>.25)
    best=None
    rank=(-1,-np.inf)
    hypotheses=draws
    if initial_body is not None and mode not in ('refit','native'):
        C=cfg.T_imu_cam0
        camera=np.linalg.inv(C@initial_body@np.linalg.inv(C))
        best=np.r_[Rotation.from_matrix(camera[:3,:3]).as_rotvec(),camera[:3,3]]
        rank=(int(inliers(best).sum()),0)
        hypotheses=[]
    for sample in hypotheses:
        if len(np.unique(sample))<4 or sample.min()<0 or sample.max()>=len(X):
            raise ValueError('Invalid matched RANSAC draw')
        try:
            ok,r,t=cv2.solvePnP(X[sample],y[sample],np.diag([*f,1.]),None,flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            continue
        if not ok or not np.isfinite(r).all() or not np.isfinite(t).all():
            continue
        params=np.r_[r.ravel(),t.ravel()]
        mask=inliers(params)
        n=int(mask.sum())
        residual=projection(params,X[mask],f)[1]-y[mask]
        if mode=='refit':
            # Rank the complete hypothesis family using depth-dependent pixel uncertainty.
            depths=X[mask,2]
            disparity_sd=depths/(np.linalg.norm(cfg.T_cn_cnm1[:3,3])*f[0])
            residual=residual/np.sqrt(2.+disparity_sd[:,None]**2)
        key=(n,-np.linalg.norm(residual)/max(1,n))
        if key>rank:
            rank,best=key,params
    if best is None or rank[0]<max(8, np.ceil(len(X)*.5)):
        raise NotReady('insufficient PnP consensus')
    valid=inliers(best)
    baseline=np.linalg.norm(cfg.T_cn_cnm1[:3,3])
    if baseline<=0 or not np.isfinite(baseline):
        raise NotReady('invalid stereo calibration')
    # Push previous pixel-bearing and stereo-disparity errors into the current image.
    def image_covariance(points,J,R):
        Z=points[:,2]
        from_pixel=J@R[:,:2]*Z[:,None,None]/f[None,None,:]
        covariance=np.eye(2)[None,:,:]+from_pixel@from_pixel.transpose(0,2,1)
        if mode!='bearing_cov':
            ray=points/Z[:,None]
            d=np.einsum('nij,nj->ni',J,ray@R.T)*(np.sqrt(2.)*Z**2/(f[0]*baseline))[:,None]
            covariance+=d[:,:,None]*d[:,None,:]
        return covariance

    def residual(params):
        q,pixel,J,R=projection(params,X[valid],f)
        err=pixel-y[valid]
        if mode!='native':
            C=image_covariance(X[valid],J,R)
            err=np.linalg.solve(np.linalg.cholesky(C),err[:,:,None])[:,:,0]
        return err.ravel()
    params=best
    try:
        fit=least_squares(residual,best,loss='soft_l1',max_nfev=25)
        if fit.success and np.isfinite(fit.x).all():
            params=fit.x
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        pass  # The RANSAC hypothesis still has to pass the same physical and rank tests.
    keep=inliers(params)
    if keep.sum()<max(8,np.ceil(len(X)*.5)):
        params,keep=best,valid
    if np.linalg.svd(y[keep]-y[keep].mean(0),compute_uv=False)[-1]/np.sqrt(keep.sum())<8:
        raise NotReady('weak image distribution')
    q,px,J,R=projection(params,X[keep],f)
    pose_J=np.concatenate((J@(-skew(q)),J),axis=2)
    if mode!='native':
        pose_J=np.linalg.solve(np.linalg.cholesky(image_covariance(X[keep],J,R)),pose_J)
    pose_J=pose_J.reshape(-1,6)
    H=pose_J.T@pose_J
    def weak(a,b):
        info=H[a,a]-H[a,b]@np.linalg.pinv(H[b,b])@H[b,a]
        return float(np.sqrt(max(0,np.linalg.eigvalsh((info+info.T)/2)[0]))/np.sqrt(len(q)))
    rot,trans=slice(0,3),slice(3,6)
    wr,wt=weak(rot,trans),weak(trans,rot)
    if min(wr,wt)<1e-5:
        raise NotReady('unobservable pose direction')
    return body_step(R,params[3:],cfg), dict(inliers=int(keep.sum()),ids=old.ids[a[keep]].tolist(),
        xy=(y[keep]/f).tolist(), weak_rotation=wr,weak_translation=wt,
        median_depth=float(np.median(X[keep,2])),median_parallax=float(np.median(baseline/X[keep,2])),
        rms_px=float(np.sqrt(np.mean((px-y[keep])**2))), candidates=len(X),
        samples=len(hypotheses),anchored_hypothesis=initial_body is not None and not len(hypotheses),
        sample_sha256=hashlib.sha256(draws.tobytes()).hexdigest())
