"""Build a G9 sensor-only cache from a checksum-bound TUM VI calibrated sensor archive."""
import argparse
from contextlib import redirect_stdout
import csv
from itertools import chain
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import zipfile

import cv2
import numpy as np

from development.integrated_external import checked
from development.launch import ROOT,publish,read_json,write_once
from development.openvins_adapter.build import file_hash


def camera_matrix(values):
    fx,fy,cx,cy=values
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])


class EquidistantProjection:
    def undistort_points(self,pts_in,intrinsics,distortion_model,distortion_coeffs,
                         rectification_matrix=np.eye(3),new_intrinsics=(1,1,0,0)):
        # OpenCV's fourth Python argument is the destination buffer. Name R and P explicitly.
        if distortion_model!='equidistant':
            raise ValueError('Expected TUM VI equidistant calibration')
        if not len(pts_in):
            return []
        pixels=np.asarray(pts_in,dtype=np.float32).reshape(-1,1,2)
        rays=cv2.fisheye.undistortPoints(pixels,camera_matrix(intrinsics),np.asarray(distortion_coeffs),
                                        R=np.asarray(rectification_matrix),P=camera_matrix(new_intrinsics))
        return rays.reshape(-1,2)

    def distort_points(self,pts_in,intrinsics,distortion_model,distortion_coeffs):
        if distortion_model!='equidistant':
            raise ValueError('Expected TUM VI equidistant calibration')
        if not len(pts_in):
            return []
        rays=np.asarray(pts_in,dtype=np.float32).reshape(-1,1,2)
        return cv2.fisheye.distortPoints(rays,camera_matrix(intrinsics),np.asarray(distortion_coeffs)).reshape(-1,2)


def rig_config(spec,config):
    transforms=[]
    for camera in ('cam0','cam1'):
        if spec[camera+'_distortion_model']!='equidistant' or spec[camera+'_camera_model']!='pinhole':
            raise ValueError('Unexpected TUM VI projection model')
        for key in ('camera_model','distortion_model','distortion_coeffs','intrinsics','resolution'):
            field=camera+'_'+key
            value=spec[field]
            setattr(config,field,np.array(value) if isinstance(value,list) else value)
        transform=np.array(spec['T_imu_'+camera],float)
        np.testing.assert_allclose(transform[3],[0,0,0,1],atol=1e-9)
        np.testing.assert_allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(transform[:3,:3]),1,atol=1e-8)
        setattr(config,'T_imu_'+camera,transform)
        transforms.append(transform)
    config.T_cn_cnm1=transforms[1]@np.linalg.inv(transforms[0])
    np.testing.assert_allclose(config.T_cn_cnm1,spec['T_cn_cnm1'],atol=1e-8,rtol=0)
    np.testing.assert_allclose(spec['T_imu_body'],np.eye(4),atol=1e-9)
    for field in ('acc_noise','gyro_noise','acc_bias_noise','gyro_bias_noise'):
        value=spec[field]
        if not np.isfinite(value) or value<=0:
            raise ValueError('Invalid IMU noise variance')
        setattr(config,field,float(value))
    return config


def csv_rows(archive,path):
    return list(csv.reader(line for line in archive.read(path).decode().splitlines() if line and not line.startswith('#')))


def build(rig,expected_sha,sequence,output):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',sequence):
        raise ValueError('Invalid sequence name')
    registered=checked(dict(path=str(rig),sha256=expected_sha))
    binding=read_json(registered)
    archive=checked(binding['sensor_archive'])
    if os.path.lexists(output):
        raise FileExistsError(output)
    stage=Path(tempfile.mkdtemp(prefix='.tumvi-cache-',dir=output.parent))
    from G9_VIO_E8.data_tools.frontend import Image,Imu,Stereo,patch_texture,serial
    sys.path.insert(0,str(ROOT/'stereo_msckf'))
    try:
        from image import ImageProcessor
        from config import ConfigEuRoC
    finally:
        sys.path.pop(0)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(41)
    np.random.seed(41)
    class Tracker(EquidistantProjection,ImageProcessor):
        def stereo_match(self,cam0_points):
            if not len(cam0_points):
                return [],[]
            return super().stereo_match(cam0_points)
    cfg=rig_config(binding['calibrations'],ConfigEuRoC())
    tracker=Tracker(cfg)
    begin=time.perf_counter()
    ptr=[0]
    ids,measurements,quality=[],[],[]
    with zipfile.ZipFile(archive) as z, open(os.devnull,'w') as quiet:
        cameras=[csv_rows(z,f'mav0/cam{i}/data.csv') for i in (0,1)]
        clock=np.array([int(r[0]) for r in cameras[0]],dtype=np.int64)
        right=np.array([int(r[0]) for r in cameras[1]],dtype=np.int64)
        imu=csv_rows(z,'mav0/imu0/data.csv')
        it=np.array([int(r[0]) for r in imu],dtype=np.int64)
        v=np.array([r[1:] for r in imu],dtype=float)
        if (not len(clock) or not np.array_equal(clock,right) or len(it)<2 or np.any(np.diff(clock)<=0)
                or np.any(np.diff(it)<=0) or v.shape!=(len(it),6) or not np.isfinite(v).all()):
            raise ValueError('Invalid synchronized camera/IMU input')
        pos=0
        with redirect_stdout(quiet):
            for index,t in enumerate(clock):
                while pos<len(it) and it[pos]<=t:
                    tracker.imu_callback(Imu(float(it[pos])*1e-9,v[pos,:3],v[pos,3:]))
                    pos+=1
                images=[]
                for eye in (0,1):
                    name=cameras[eye][index][1].strip()
                    data=z.read(f'mav0/cam{eye}/data/'+name)
                    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
                    if image is None or list(image.shape[::-1])!=list(getattr(cfg,f'cam{eye}_resolution')):
                        raise ValueError('Invalid TUM VI stereo payload')
                    images.append(image)
                sec=float(t)*1e-9
                msg=tracker.stareo_callback(Stereo(sec,Image(sec,images[0]),Image(sec,images[1])))
                table={m.id:m for m in chain.from_iterable(tracker.prev_features)}
                for f in msg.features:
                    m=table[f.id]
                    ids.append(f.id)
                    measurements.append((f.u0,f.v0,f.u1,f.v1))
                    quality.append((patch_texture(images[0],m.cam0_point),patch_texture(images[1],m.cam1_point),m.lifetime))
                ptr.append(len(ids))
    cache=stage/(sequence+'.npz')
    with cache.open('xb') as stream:
        np.savez_compressed(stream,stamps=clock,imu_ns=it,imu=v,ptr=np.array(ptr,dtype=np.int32),
            ids=np.array(ids,dtype=np.int32),z=np.asarray(measurements,dtype=float).reshape(-1,4),
            quality=np.asarray(quality,dtype=np.float32).reshape(-1,3))
    write_once(cache.with_suffix('.json'),dict(sequence=sequence,seed=41,sha256=binding['sensor_archive']['sha256'],
        original_archive_sha256=binding['original'],rig_sha256=expected_sha,track_sha256=file_hash(cache),
        camera_frames=len(clock),imu_rows=len(it),stereo_observations=len(ids),config=serial(cfg),
        front_wall_sec=time.perf_counter()-begin,opencv=cv2.__version__,numpy=np.__version__,
        projection='TUM VI equidistant, explicit OpenCV rectification and projection'))
    publish(stage,output)
    return output/cache.name


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rig',type=Path)
    parser.add_argument('rig_sha256')
    parser.add_argument('sequence')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    print(build(args.rig,args.rig_sha256,args.sequence,args.output.absolute()))
