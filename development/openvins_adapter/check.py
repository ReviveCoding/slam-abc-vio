"""Check a built adapter on calibrated synthetic stereo, including both publication modes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import cv2
import numpy as np
import yaml

from development.integrated_external import convert
from development.launch import read_json, write_once
from development.openvins_adapter.build import file_hash


def rig(config):
    data=yaml.safe_load(config.read_text().replace('%YAML:1.0',''))
    cameras=[]
    for name in ('cam0','cam1'):
        c=data[name]
        fx,fy,cx,cy=c['intrinsics']
        K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
        cameras.append((K,np.array(c['distortion_coeffs']),np.array(c['T_imu_cam'])))
    return cameras


def recording(directory,count,cameras):
    rng=np.random.default_rng(731)
    first=1400000000000000000
    stamps=first+np.arange(count,dtype=np.int64)*50_000_000
    it=np.arange(first-50_000_000,stamps[-1]+1,5_000_000,dtype=np.int64)
    dt=(it-first)*1e-9
    imu=np.zeros((len(it),6))
    imu[:,5]=9.81
    imu[:,4]=np.where(dt>=2.2,9*np.sin(12*(dt-2.2)),0)
    imu_file=directory/'imu.npz'
    np.savez(imu_file,stamps=stamps,imu_ns=it,imu=imu)
    pixels=np.column_stack([rng.integers(40,710,400),rng.integers(40,440,400)])
    K,D,T=cameras[0]
    rays=cv2.undistortPoints(pixels.astype(float)[:,None,:],K,D)[:,0]
    xyz=np.c_[rays,np.ones(len(rays))]*rng.uniform(3,7,(len(rays),1))
    body=xyz@T[:3,:3].T+T[:3,3]
    images=directory/'stereo.zip'
    with zipfile.ZipFile(images,'x') as archive:
        for n,ns in enumerate(stamps):
            offset=cameras[0][2][:3,0]*(.75*max(0,n*.05-2.2)**2)
            for eye,(K,D,T) in enumerate(cameras):
                image=np.zeros((480,752),np.uint8)
                xyz=(body-offset-T[:3,3])@T[:3,:3]
                pix,_=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,D)
                for j,(x,y) in enumerate(np.rint(pix[:,0]).astype(int)):
                    cv2.rectangle(image,(x-3,y-3),(x+3,y+3),120+j%135,-1)
                    cv2.rectangle(image,(x,y),(x+2,y+2),j%50,-1)
                ok,encoded=cv2.imencode('.png',image)
                if not ok:
                    raise RuntimeError('Synthetic PNG encoding failed')
                archive.writestr(f'cam{eye}/{ns}.png',encoded.tobytes())
    return stamps,imu_file,images


def check(output,receipt):
    adapter=output/'prefix_adapter.py'
    config=output/'calibration/estimator_config.yaml'
    cameras=rig(output/'calibration/kalibr_imucam_chain.yaml')
    results=[]
    for name,n,expected in [('short',2,0),('excited',86,1)]:
        with tempfile.TemporaryDirectory() as tmp:
            cwd=Path(tmp)
            clock,imu,images=recording(cwd,n,cameras)
            poses=[]
            for mode in ('seed','trajectory'):
                request=cwd/(mode+'-request.json')
                result=cwd/(mode+'.json')
                write_once(request,dict(protocol=1,clock='camera_ns',online=True,mode=mode,
                    starts_ns=int(clock[0]),ends_ns=int(clock[-1]),images=str(images),imu=str(imu),
                    calibration=str(config),output=result.name,seed=731))
                subprocess.run([str(adapter),str(request)],cwd=cwd,check=True,timeout=120)
                data=read_json(result)
                if (data['frame'],data['mode'],data['protocol'])!=('world_from_sensor',mode,1):
                    raise ValueError('Invalid native output')
                if len(data['rows'])!=expected or any(r['ns']!=int(clock[-1]) for r in data['rows']):
                    raise ValueError('Unexpected endpoint publication')
                arr=convert(data['rows'],clock,{'T_sensor_body':np.eye(4).tolist()})
                if expected:
                    poses.append(arr['state'][-1])
                    if mode=='seed':
                        P=np.asarray(data['error_covariance_21'])
                        if (P.shape!=(21,21) or not np.isfinite(P).all() or not np.allclose(P,P.T)
                                or np.linalg.eigvalsh(P).min() < -1e-10):
                            raise ValueError('Invalid seed covariance')
                results.append(dict(fixture=name,frames=n,mode=mode,publications=len(data['rows'])))
            if expected:
                np.testing.assert_allclose(poses[0],poses[1],rtol=1e-10,atol=1e-10)
    write_once(receipt,dict(executable_sha256=file_hash(adapter),manifest_sha256=file_hash(output/'bridge-manifest.json'),
                            real_flight_runs=0,checks=results))
    print(json.dumps(results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('distribution',type=Path)
    parser.add_argument('receipt',type=Path)
    args=parser.parse_args()
    check(args.distribution.resolve(),args.receipt)
