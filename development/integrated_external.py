"""Registered OpenVINS bridge protocol, using exact camera ns and body-frame SI units."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import csv
from decimal import Decimal
import time
import resource
import tempfile
import zipfile
from contextlib import ExitStack

import numpy as np
from scipy.spatial.transform import Rotation

from development.contracts import InputRejected
from development.launch import write_once


def checked(asset):
    p=Path(asset['path'])
    with p.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=asset['sha256']:
            raise InputRejected('Resource checksum mismatch: '+p.name)
    return p.resolve()


def convert(rows,clock,calibration):
    T=np.asarray(calibration['T_sensor_body'],float)
    if T.shape!=(4,4) or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(
        T[:3,:3].T@T[:3,:3],np.eye(3)) or not np.isclose(np.linalg.det(T[:3,:3]),1):
        raise InputRejected('Invalid body extrinsics')
    state=np.full((len(clock),10),np.nan)
    cov=np.full((len(clock),2,3,3),np.nan)
    last=-1
    for row in rows:
        ns=row['ns']
        if type(ns)!=int:
            raise InputRejected('OpenVINS requires integer nanoseconds')
        i=int(np.searchsorted(clock,ns))
        if i<=last or i>=len(clock) or clock[i]!=ns:
            raise InputRejected('OpenVINS must publish on the registered clock')
        last=i
        R=Rotation.from_quat(row['q_xyzw'])
        offset=R.apply(T[:3,3])
        p=np.asarray(row['p_m'])+offset
        w=R.apply(row['omega_sensor_rad_s'])
        v=np.asarray(row['v_world_m_s'])+np.cross(w,offset)
        P=np.asarray(row['cov_world_p_theta_v_omega'],float)
        if P.shape!=(12,12) or not np.isfinite(P).all() or not np.allclose(P,P.T) or np.linalg.eigvalsh(P)[0]<-1e-10:
            raise InputRejected('Invalid joint covariance')
        def skew(v):
            a,b,c=v
            return np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
        J=np.zeros((6,12))
        J[:3,:3]=J[3:,6:9]=np.eye(3)
        J[:3,3:6]=J[3:,9:]=-skew(offset)
        J[3:,3:6]=-skew(w)@skew(offset)
        post=J@P@J.T
        state[i]=np.r_[p,(R*Rotation.from_matrix(T[:3,:3])).as_quat(),v]
        if not np.isfinite(state[i]).all():
            raise InputRejected('Nonfinite exported state')
        cov[i]=post[:3,:3],post[3:,3:]
    return dict(ns=clock,state=state,cov_pv=cov,cov_pv_at_publish=cov.copy(),
                visual_update=np.zeros(len(clock),bool))


def native_rows(path):
    rows=[]
    with path.open() as f:
        for record in csv.DictReader(f):
            stamp=Decimal(record['ns']) if 'ns' in record else Decimal(record['seconds'])*1_000_000_000
            if stamp!=stamp.to_integral_value():
                raise InputRejected('OpenVINS timestamp has fractional nanoseconds')
            def xyz(prefix):
                return [float(record[prefix+d]) for d in 'xyz']
            rows.append(dict(ns=int(stamp),p_m=xyz('p'),q_xyzw=[*xyz('q'),float(record['qw'])],
                v_world_m_s=xyz('v'),omega_sensor_rad_s=xyz('w'),
                cov_world_p_theta_v_omega=json.loads(record['covariance'])))
    return rows


def external(case,stage,s,info,invoke=subprocess.run):
    from development.integrated_engine import numerical
    spec=case['openvins']
    binary=checked(spec['executable'])
    if not os.access(binary,os.X_OK):
        raise InputRejected('Registered OpenVINS program is not executable')
    config=checked(spec['calibration'])
    if spec.get('calibration_sidecar_sha256')!=case['sidecar_sha256']:
        raise InputRejected('External calibration has not been bound to the registered sensor calibration')
    assets=case['resources']
    archive=checked(assets['raw'])
    if assets['raw']['sha256']!=case['archive_sha256']:
        raise InputRejected('OpenVINS raw input differs from G9')
    mode=spec.get('mode','trajectory')
    interface=spec.get('interface','bridge')
    if mode not in ('trajectory','seed') or interface not in ('bridge','native') or (interface=='native' and mode=='seed'):
        raise InputRejected('Unsupported OpenVINS interface or output mode')
    tick=time.perf_counter()
    cpu0=resource.getrusage(resource.RUSAGE_CHILDREN)
    clock=s['stamps']
    rows=[]
    durations=np.full(len(clock),np.nan)
    bytes_read=0
    calls=0
    # Only the published prefix exists in the adapter workspace. A row first
    # returned retrospectively cannot establish an earlier availability time.
    with tempfile.TemporaryDirectory(dir=stage) as tmp, zipfile.ZipFile(archive) as reader, ExitStack() as stack:
        public=Path(tmp)
        indices={}
        for eye in ('cam0','cam1'):
            index=next(n for n in reader.namelist() if n.endswith(eye+'/data.csv'))
            indices[eye]={int(ns):str(Path(index).parent/'data'/name.strip()) for ns,name in
                (line.split(',',1) for line in reader.read(index).decode().splitlines() if line and not line.startswith('#'))}
        dataset=public/'euroc'
        csvs={}
        if interface=='native':
            for name in ('imu0','cam0','cam1'):
                folder=dataset/'mav0'/name
                folder.mkdir(parents=True)
                (folder/'sensor.yaml').write_text(info['sensors'][name])
                csvs[name]=stack.enter_context((folder/'data.csv').open('x'))
                if name=='imu0':
                    csvs[name].write('#timestamp [ns],w_x,w_y,w_z,a_x,a_y,a_z\n')
                else:
                    (folder/'data').mkdir()
                    csvs[name].write('#timestamp [ns],filename\n')
        prev=0
        seen=set()
        for k,stamp in enumerate(clock):
            started=time.perf_counter()
            ns=int(stamp)
            seen.add(ns)
            end=int(np.searchsorted(s['imu_ns'],ns,'right'))
            if interface=='native':
                for t,v in zip(s['imu_ns'][prev:end],s['imu'][prev:end]):
                    csvs['imu0'].write(str(int(t))+','+','.join(map(repr,map(float,v)))+'\n')
            prev=end
            images=public/'stereo.zip'
            with ExitStack() as frame_files:
                z=frame_files.enter_context(zipfile.ZipFile(images,'a')) if interface=='bridge' else None
                for eye,index in indices.items():
                    if ns not in index:
                        continue
                    pixel=reader.read(index[ns])
                    bytes_read+=len(pixel)
                    if interface=='native':
                        (dataset/'mav0'/eye/'data'/f'{ns}.png').write_bytes(pixel)
                        csvs[eye].write(f'{ns},{ns}.png\n')
                    else:
                        z.writestr(f'{eye}/{ns}.png',pixel)
            for file in csvs.values():
                file.flush()
            with tempfile.TemporaryDirectory(dir=public) as scratch:
                cwd=Path(scratch)
                request=cwd/'bridge-request.json'
                imu=cwd/'imu.npz'
                if interface=='bridge':
                    np.savez(imu,imu_ns=s['imu_ns'][:end],imu=s['imu'][:end],stamps=clock[:k+1])
                write_once(request,dict(protocol=1,mode=mode,seed=case['geometry_seed'],calibration=str(config),
                    imu=str(imu),images=str(images),starts_ns=int(clock[0]),ends_ns=ns,clock='camera_ns',
                    output='openvins.json',online=True))
                if interface=='native':
                    fields=dict(dataset=str(dataset),calibration=str(config),output=str(cwd/'native.csv'),
                                seed=str(case['geometry_seed']),request=str(request))
                    invoke([str(binary),*(str(v).format_map(fields) for v in spec['argv'])],
                           cwd=cwd,check=True,timeout=case['timeout_s'])
                    out=dict(protocol=1,mode=mode,frame='world_from_sensor',rows=native_rows(cwd/'native.csv'))
                else:
                    invoke([str(binary),str(request)],cwd=cwd,check=True,timeout=case['timeout_s'])
                    out=json.loads((cwd/'openvins.json').read_text())
                calls+=1
                if out['protocol']!=1 or out['frame']!='world_from_sensor' or out['mode']!=mode:
                    raise InputRejected('Unexpected OpenVINS protocol')
                returned=out['rows']
                stamps=[r['ns'] for r in returned]
                if any(type(t)!=int for t in stamps) or stamps!=sorted(set(stamps)) or not set(stamps)<=seen:
                    raise InputRejected('OpenVINS returned a repeated, future or off-grid timestamp')
                durations[k]=time.perf_counter()-started
                if returned and stamps[-1]==ns:
                    rows.append(returned[-1])
                    if mode=='seed':
                        break
    arr=convert(rows,clock,spec)
    valid=np.flatnonzero(np.isfinite(arr['state']).all(1))
    seed=None
    if len(valid):
        k=int(valid[0])
        seed=dict(stamp=int(s['stamps'][k]),frame=k,kind='external')
    if mode=='seed' and len(valid):
        if len(valid)!=1 or (not np.allclose(spec['T_sensor_body'],np.eye(4)) and
                             out.get('error_covariance_21_frame')!='native_body'):
            raise InputRejected('Seed exchange requires one state and a covariance in native IMU/body coordinates')
        v=arr['state'][k]
        P=np.asarray(out['error_covariance_21'],float)
        if P.shape!=(21,21) or not np.isfinite(P).all() or not np.allclose(P,P.T) or np.linalg.eigvalsh(P).min()<-1e-10:
            raise InputRejected('Invalid native-order seed covariance')
        native=dict(kind='dynamic',rotation=Rotation.from_quat(v[3:7]).as_matrix(),velocity=v[7:],
                    gravity_m_s2=out['gravity_m_s2'],gyro_bias=np.asarray(out['gyro_bias']),
                    acc_bias=np.asarray(out['acc_bias']),native_covariance=P,world_position=v[:3])
        if (not np.isfinite(native['gravity_m_s2']) or native['gravity_m_s2']<=0 or any(
            native[key].shape!=(3,) or not np.isfinite(native[key]).all() for key in ('gyro_bias','acc_bias'))):
            raise InputRejected('Invalid bias or gravity in seed')
        arr,log=numerical(case,s,info,forced_seed=dict(ns=seed['stamp'],seed=native))
    else:
        log=dict(failure=None,initialization=seed,frames=len(s['stamps']),published=len(valid),
                 reset_frames=[],links=[],winner='OpenVINS' if len(valid) else None,cost=out.get('cost'))
    from development.integrated_filter import queue_cost
    if mode=='seed' and len(valid):
        durations=np.nan_to_num(durations)+arr['seconds']
        log['winner']='OpenVINS'
    arr['seconds']=durations
    queue=queue_cost(clock,durations)
    available=np.full(len(clock),-1,dtype=np.int64)
    published=np.isfinite(arr['state']).all(1)
    finish=np.asarray(queue['processing_end_s'],dtype=float)
    available[published]=clock[0]+np.rint(finish[published]*1e9).astype(np.int64)
    arr['available_ns']=available
    queue['first_full_output_available_s']=float(finish[published][0]) if published.any() else None
    log['cost']=dict(log.get('cost') or {},queue=queue,raw_bytes=bytes_read,
                     external_timing='repeated causal prefixes including adapter and process startup',
                     frame_p50_ms=float(1000*np.nanmedian(durations)),frame_p95_ms=float(1000*np.nanquantile(durations,.95)))
    cpu1=resource.getrusage(resource.RUSAGE_CHILDREN)
    log['external_resources']=dict(spec,prefix_calls=calls,elapsed_s=time.perf_counter()-tick,
        child_cpu_s=(cpu1.ru_utime+cpu1.ru_stime)-(cpu0.ru_utime+cpu0.ru_stime),child_peak_rss_kib=cpu1.ru_maxrss)
    log['cost']['external_resources']=log['external_resources']
    return arr,log
