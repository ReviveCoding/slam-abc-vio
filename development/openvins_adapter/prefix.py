#!/usr/bin/env python3
"""Convert the G9 causal-prefix protocol into the native OpenVINS stereo/IMU input."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    request=Path(sys.argv[1])
    job=json.loads(request.read_text())
    if job['protocol']!=1 or job['clock']!='camera_ns' or not job['online']:
        raise ValueError('Invalid causal prefix')
    base=Path(__file__).resolve().parent
    manifest_path=base/'bridge-manifest.json'
    if sha(manifest_path)!='@MANIFEST_SHA256@':
        raise ValueError('External implementation manifest changed')
    manifest=json.loads(manifest_path.read_text())
    for p,digest in manifest['binaries_and_config'].items():
        if sha(base/p)!=digest:
            raise ValueError('External implementation or calibration changed: '+p)
    cfg=Path(job['calibration']).resolve()
    if not cfg.is_relative_to(base) or str(cfg.relative_to(base)) not in manifest['binaries_and_config']:
        raise ValueError('Unregistered calibration')
    first,end=job['starts_ns'],job['ends_ns']
    with zipfile.ZipFile(job['images']) as archive, np.load(job['imu']) as s, tempfile.TemporaryDirectory(dir=request.parent) as tmp:
        w=Path(tmp)
        stamps=s['stamps']; it=s['imu_ns']; iv=s['imu']
        if not len(stamps) or stamps[0]!=first or stamps[-1]!=end or np.any(np.diff(stamps)<=0) or np.any(np.diff(it)<=0) or np.any(it>end):
            raise ValueError('Invalid prefix clock')
        names=set(archive.namelist())
        inputfile=w/'events'
        with inputfile.open('x') as out:
            prev=0
            for t in stamps:
                stop=int(it.searchsorted(t,'right'))
                for n,v in zip(it[prev:stop],iv[prev:stop],strict=True):
                    print('I',int(n),*map(float,v),file=out)
                prev=stop
                keys=[f'cam{j}/{int(t)}.png' for j in (0,1)]
                if all(name in names for name in keys):
                    files=[]
                    for j,name in enumerate(keys):
                        dest=w/f'{int(t)}-{j}.png'
                        dest.write_bytes(archive.read(name))
                        files.append(dest)
                    print('C',int(t),*files,file=out)
        path=request.parent/job['output']
        args=[str(base/'ov_g9_bridge'),str(cfg),str(path),job['mode'],str(job['seed']),str(first),str(end)]
        with inputfile.open() as stream:
            subprocess.run(args,stdin=stream,check=True)
        out=json.loads(path.read_text())
        if len(out['rows'])>1 or any(r['ns']!=end for r in out['rows']):
            raise ValueError('Only the causal endpoint may be published')


if __name__=='__main__':
    main()
