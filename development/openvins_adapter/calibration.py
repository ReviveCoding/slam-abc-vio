"""Bind both OpenVINS inputs to the registered EuRoC physical calibration."""
from pathlib import Path
import argparse, re, hashlib
import numpy as np
import yaml
from development.integrated import FIT,CAL,SELECT
from development.launch import read_json,write_once,ROOT

args=argparse.ArgumentParser(description=__doc__)
args.add_argument('distribution',type=Path)
args.add_argument('open_vins',type=Path)
options=args.parse_args()
p=options.distribution.resolve()
up=options.open_vins.resolve()/'config/euroc_mav'
def digest(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
def contents(q):
    return yaml.safe_load(q.read_text().replace('%YAML:1.0',''))
def create(q,data):
    if q.exists():assert q.read_bytes()==data
    else:
        with q.open('xb') as stream:stream.write(data)
imu=contents(up/'kalibr_imu_chain.yaml')['imu0']
cameras=contents(up/'kalibr_imucam_chain.yaml')
basecfg=(up/'estimator_config.yaml').read_text()
cfg=basecfg
for k,val in dict(init_dyn_use='true',num_opencv_threads='1',calib_cam_extrinsics='false',calib_cam_intrinsics='false',calib_cam_timeoffset='false').items():
    cfg,num=re.subn('^'+k+': [^ #\n]+',k+': '+val,cfg,flags=re.M)
    assert num==1
records={}
for flight in FIT+CAL+SELECT:
    metadata=ROOT/'G9_VIO_E8/development_data'/(flight+'.json')
    d=read_json(metadata)
    sensors={n:yaml.safe_load(d['sensors'][n]) for n in ('cam0','cam1','imu0')}
    body=sensors['imu0']
    np.testing.assert_array_equal(np.array(body['T_BS']['data']).reshape(4,4),np.eye(4))
    for eye in ('cam0','cam1'):
        raw=sensors[eye];official=cameras[eye];T=np.array(raw['T_BS']['data']).reshape(4,4)
        np.testing.assert_allclose(T,official['T_imu_cam'],rtol=0,atol=1e-10)
        np.testing.assert_allclose(T@np.array(d['config']['T_imu_'+eye]),np.eye(4),rtol=0,atol=1e-7)
        for sensor,ov in [('intrinsics','intrinsics'),('distortion_coefficients','distortion_coeffs'),('resolution','resolution')]:
            np.testing.assert_allclose(raw[sensor],official[ov],rtol=0,atol=1e-7)
        assert raw['distortion_model']=='radial-tangential' and official['distortion_model']=='radtan'
    for k in ('gyroscope_noise_density','gyroscope_random_walk','accelerometer_noise_density','accelerometer_random_walk'):
        np.testing.assert_allclose(body[k],imu[k],rtol=0,atol=1e-9)
    assert float(body['rate_hz'])==imu['update_rate']
    records[flight]=dict(sidecar_sha256=digest(metadata),archive_sha256=d['sha256'],T_sensor_body=np.eye(4).tolist())
out=p/'calibration';out.mkdir(exist_ok=True)
create(out/'estimator_config.yaml',cfg.encode())
for key in ('kalibr_imu_chain.yaml','kalibr_imucam_chain.yaml'):create(out/key,(up/key).read_bytes())
receipt=dict(frames='World from IMU body; zero lever arm; fixed stereo intrinsics, IMU alignment and camera time offset; dynamic initializer enabled',
  archived_sensors=records,files={q.name:digest(q) for q in out.glob('*.yaml')})
if (p/'calibration-binding.json').exists():assert read_json(p/'calibration-binding.json')==receipt
else:write_once(p/'calibration-binding.json',receipt)
print('calibration checked',len(records))
