"""Convert a calibrated TUM VI tar into a sensor-only ZIP, rig, and separate masked body reference."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import tarfile
import tempfile
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import yaml

from development.integrated_external import checked
from development.launch import publish,write_once
from development.openvins_adapter.build import file_hash


def camera_reference(camera_ns,mocap):
    gt=np.array([int(r[0]) for r in mocap],dtype=np.int64)
    value=np.array([r[1:] for r in mocap],dtype=float).reshape(-1,7)
    if np.any(np.diff(gt)<=0) or not np.isfinite(value).all():
        raise ValueError('Invalid calibrated body reference')
    if len(gt) and np.any(np.linalg.norm(value[:,3:],axis=1)<1e-9):
        raise ValueError('Invalid body quaternion')
    t=camera_ns
    pos=np.full((len(t),3),np.nan)
    quat=np.full((len(t),4),np.nan)
    valid=np.zeros(len(t),bool)
    if len(gt)==1:
        valid=t==gt[0]
        pos[valid],quat[valid]=value[0,:3],Rotation.from_quat(value[0,[4,5,6,3]]).as_quat()
    if len(gt)>1:
        hi=np.searchsorted(gt,t).clip(1,len(gt)-1)
        lo=hi-1
        valid=(t>=gt[0])&(t<=gt[-1])&((t==gt[hi])|(t==gt[lo])|(gt[hi]-gt[lo]<=90_000_000))
        frac=((t[valid]-gt[lo[valid]])/(gt[hi[valid]]-gt[lo[valid]]))[:,None]
        pos[valid]=value[lo[valid],:3]*(1-frac)+value[hi[valid],:3]*frac
        if valid.any():
            rot=Rotation.from_quat(value[:,[4,5,6,3]])
            quat[valid]=Slerp((gt-gt[0])*1e-9,rot)((t[valid]-gt[0])*1e-9).as_quat()
    return dict(camera_ns=t,body_position_m=pos,body_q_xyzw=quat,valid=valid)


def prepare(archive,expected_sha,role,output):
    original=checked(dict(path=str(archive),sha256=expected_sha))
    if os.path.lexists(output):
        raise FileExistsError(output)
    stage=Path(tempfile.mkdtemp(prefix='.tumvi-input-',dir=output.parent))
    packed=stage/'sensors.zip'
    reference=stage/'reference.npz'
    with tarfile.open(original) as tar:
        files={m.name:m for m in tar.getmembers() if m.isfile()}
        roots=[p[:-len('dso/camchain.yaml')] for p in files if p.endswith('dso/camchain.yaml')]
        if len(roots)!=1:
            raise ValueError('Expected one calibrated TUM VI recording')
        prefix=roots[0]
        def contents(name):
            return tar.extractfile(files[prefix+name]).read()
        def rows(name):
            return list(csv.reader(r for r in contents('mav0/'+name+'/data.csv').decode().splitlines()
                                   if r.strip() and not r.startswith('#')))
        cameras=[rows('cam0'),rows('cam1')]
        t=np.array([int(s) for s,_ in cameras[0]],dtype=np.int64)
        if not len(t) or np.any(np.diff(t)<=0) or not np.array_equal(t,[int(s) for s,_ in cameras[1]]):
            raise ValueError('Invalid paired stereo clock')
        rig=yaml.safe_load(contents('dso/camchain.yaml'))
        imu=yaml.safe_load(contents('dso/imu_config.yaml'))
        sensor_names=['mav0/cam0/data.csv','mav0/cam1/data.csv','mav0/imu0/data.csv']
        for eye,clock in enumerate(cameras):
            sensor_names.extend('mav0/cam'+str(eye)+'/data/'+name.strip() for _,name in clock)
        if len(set(sensor_names))!=len(sensor_names):
            raise ValueError('Duplicate sensor payload')
        source_hash=hashlib.sha256()
        with zipfile.ZipFile(packed,'x',compression=zipfile.ZIP_STORED) as z:
            for name in sorted(sensor_names):
                if '..' in Path(name).parts or Path(name).is_absolute():
                    raise ValueError('Invalid sensor-member path')
                data=contents(name)
                source_hash.update(name.encode()+b'\x00'+hashlib.sha256(data).digest())
                member=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
                member.external_attr=0o100644<<16
                z.writestr(member,data)
        truth=camera_reference(t,rows('mocap0'))
        with reference.open('xb') as f:
            np.savez_compressed(f,**truth)
    fields={'T_imu_body':np.eye(4).tolist(),'T_cn_cnm1':rig['cam1']['T_cn_cnm1']}
    for eye in ('cam0','cam1'):
        fields['T_imu_'+eye]=rig[eye]['T_cam_imu']
        for key in ('camera_model','distortion_model','distortion_coeffs','intrinsics','resolution'):
            fields[eye+'_'+key]=rig[eye][key]
    for dest,name in [('gyro_noise','gyroscope_noise_density'),('acc_noise','accelerometer_noise_density'),
                      ('gyro_bias_noise','gyroscope_random_walk'),('acc_bias_noise','accelerometer_random_walk')]:
        if type(imu[name]) not in (int,float) or not np.isfinite(imu[name]) or imu[name]<=0:
            raise ValueError('Invalid registered IMU noise density')
        fields[dest]=imu[name]**2
    from development.tumvi_adapter import rig_config
    from types import SimpleNamespace
    rig_config(fields,SimpleNamespace())
    def asset(path):
        return dict(path=str(output/path.name),sha256=file_hash(path))
    write_once(stage/'rig.json',dict(usage=role,original=expected_sha,sensor_archive=asset(packed),reference=asset(reference),
        calibrations=fields,imu_file=imu,entries=len(sensor_names),image_index_and_payload_sha256=source_hash.hexdigest(),
        supported_camera_frames=int(sum(truth['valid'])),missing_camera_frames=int(sum(~truth['valid'])),
        source_format='calibrated TUM VI EuRoC, mocap in IMU frame, wxyz',maximum_interpolation_gap_ns=90_000_000))
    publish(stage,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('sha256')
    parser.add_argument('role',choices=('adapter_development','confirmation'))
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.archive,args.sha256,args.role,args.output.absolute())
