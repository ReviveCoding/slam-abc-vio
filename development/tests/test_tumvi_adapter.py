"""The TUM VI front end consumes only synthetic sensor pixels, IMU and calibration here."""
from pathlib import Path
import io
import tarfile
import subprocess
import sys
import tempfile
from unittest import TestCase
import zipfile

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from development.integrated_runtime import read_sensors
from development.launch import read_json
from development.openvins_adapter.build import file_hash
from development.prepare_tumvi import camera_reference,prepare
from development.tumvi_adapter import EquidistantProjection,camera_matrix


class TumViInput(TestCase):
    def test_fisheye_rotated_rectification(self):
        params=[191.,192.,255.,256.]
        D=np.array([.003,.0007,-.002,.0002])
        xyz=np.array([[.1,.2,1],[-.4,.1,1],[.6,-.2,1]])
        pixels=cv2.fisheye.projectPoints(xyz[:,None,:],np.zeros(3),np.zeros(3),camera_matrix(params),D)[0]
        R=Rotation.from_rotvec([0,.09,0]).as_matrix()
        out=EquidistantProjection().undistort_points(pixels,params,'equidistant',D,R)
        rectified=xyz@R.T
        np.testing.assert_allclose(out,rectified[:,:2]/rectified[:,2,None],atol=2e-6,rtol=0)
        projected=EquidistantProjection().distort_points(xyz[:,:2],params,'equidistant',D)
        np.testing.assert_allclose(projected,pixels[:,0],atol=2e-5,rtol=0)

    def test_reference_masks_gaps_and_survives_empty_tracks(self):
        t=np.array([0,30,100,200,205],dtype=np.int64)*1_000_000
        rows=[[int(ns),0,0,0,1,0,0,0] for ns in t[[0,1,3]]]
        np.testing.assert_array_equal(camera_reference(t,rows)['valid'],[True,True,False,True,False])
        self.assertFalse(camera_reference(t,[])['valid'].any())
        np.testing.assert_array_equal(camera_reference(t,rows[:1])['valid'],[True,False,False,False,False])

    def test_synthetic_stereo_cache_readable_on_original_clock(self):
        with tempfile.TemporaryDirectory() as td:
            temp=Path(td)
            p=temp/'sensor.zip'
            t=1_400_000_000_000_000_000+np.arange(6)*50_000_000
            K=[70.,70.,64.,64.]
            cam=np.eye(4)
            right=cam.copy()
            right[0,3]=-.1
            rig={'T_imu_body':cam.tolist(),'T_cn_cnm1':right.tolist()}
            for eye,T in enumerate((cam,right)):
                for k,v in dict(camera_model='pinhole',distortion_model='equidistant',resolution=[128,128],
                                intrinsics=K,distortion_coeffs=[.001,0,0,0]).items():
                    rig[f'cam{eye}_'+k]=v
                rig[f'T_imu_cam{eye}']=T.tolist()
            rig.update(acc_noise=.05**2,gyro_noise=.005**2,acc_bias_noise=.01**2,gyro_bias_noise=.001**2)
            rng=np.random.default_rng(731)
            corners=rng.integers(12,116,(120,2))
            base=np.zeros((128,128),np.uint16)
            for i,(x,y) in enumerate(corners):
                cv2.rectangle(base,(x-2,y-2),(x+2,y+2),20000+i*250,-1)
            with zipfile.ZipFile(p,'x') as z:
                for eye in (0,1):
                    z.writestr(f'mav0/cam{eye}/data.csv',''.join(f'{ns},{ns}.png\n' for ns in t))
                    for n,ns in enumerate(t):
                        im=np.zeros_like(base) if n==0 else np.roll(base,-2*eye+n,axis=1)
                        z.writestr(f'mav0/cam{eye}/data/{ns}.png',cv2.imencode('.png',im)[1].tobytes())
                z.writestr('mav0/imu0/data.csv',''.join(f'{ns},0,0,0,0,0,9.81\n' for ns in range(t[0]-5000000,t[-1]+1,5000000)))
            original=temp/'synthetic.tar'
            with tarfile.open(original,'x') as tar, zipfile.ZipFile(p) as pixels:
                def add(name,content):
                    item=tarfile.TarInfo('synthetic/'+name)
                    item.size=len(content)
                    tar.addfile(item,io.BytesIO(content))
                for member in pixels.namelist():
                    add(member,pixels.read(member))
                sensors={}
                for eye in ('cam0','cam1'):
                    sensors[eye]={k:rig[eye+'_'+k] for k in ('camera_model','distortion_model','intrinsics','distortion_coeffs','resolution')}
                    sensors[eye]['T_cam_imu']=rig['T_imu_'+eye]
                sensors['cam1']['T_cn_cnm1']=rig['T_cn_cnm1']
                add('dso/camchain.yaml',yaml.safe_dump(sensors).encode())
                add('dso/imu_config.yaml',yaml.safe_dump(dict(gyroscope_noise_density=.005,accelerometer_noise_density=.05,
                    gyroscope_random_walk=.001,accelerometer_random_walk=.01)).encode())
                add('mav0/mocap0/data.csv',''.join(f'{ns},0,0,0,1,0,0,0\n' for ns in t[:3]).encode())
            prepare(original,file_hash(original),'adapter_development',temp/'prepared')
            spec=temp/'prepared/rig.json'
            meta=read_json(spec)
            self.assertEqual((meta['supported_camera_frames'],meta['missing_camera_frames']),(3,3))
            with zipfile.ZipFile(meta['sensor_archive']['path']) as sensor:
                self.assertFalse(any('mocap' in n for n in sensor.namelist()))
            subprocess.run([sys.executable,'-B','-m','development.tumvi_adapter',str(spec),file_hash(spec),'rig_smoke',str(temp/'cache')],
                           stdout=subprocess.PIPE,check=True)
            cache=temp/'cache/rig_smoke.npz'
            meta=cache.with_suffix('.json')
            case=dict(sequence='rig_smoke',role='confirmation',cache=str(cache),input_sha256=file_hash(cache),
                      sidecar_sha256=file_hash(meta),frontend_seed=41,start=0,duration=None)
            stream,info=read_sensors(case)
            np.testing.assert_array_equal(stream['stamps'],t)
            self.assertEqual(info['config']['cam0_distortion_model'],'equidistant')
            self.assertEqual(stream['ptr'][1],0)
            self.assertGreater(len(stream['ids']),0)
            self.assertEqual(set(stream),{'imu_ns','imu','stamps','ptr','ids','z','quality'})
            with np.load(cache) as data:
                self.assertEqual(set(data.files),set(stream))
