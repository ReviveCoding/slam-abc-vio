"""Build the Machine Hall cache with the E5 OpenCV tracker; references are stored only for scoring."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import hashlib
import itertools
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import zipfile

p=argparse.ArgumentParser()
for arg in ("e5","source","archive","dest"):
    p.add_argument(arg,type=Path)
args=p.parse_args()
sys.path.insert(0,str((args.e5/"lib").resolve()))
import frontend as fe
import replay
import cv2
import numpy as np
import yaml
replay.load_upstream(args.source)
from config import ConfigEuRoC
from image import ImageProcessor
from paired_frontend import stereo_indices
cv2.setNumThreads(1)
cv2.setRNGSeed(41)
np.random.seed(41)
cfg=ConfigEuRoC()
tracker=ImageProcessor(cfg)
original=tracker.stereo_match
def stereo(points):
    return original(points) if len(points) else ([],[])
tracker.stereo_match=stereo
_,audit=stereo_indices(args.archive)
stamps=[]; ptr=[0]; ids=[]; points=[]; quality=[]
arrays={}
with zipfile.ZipFile(args.archive) as src, open(os.devnull,"w") as quiet:
    root=next(n.removesuffix("imu0/data.csv") for n in src.namelist() if n.endswith("mav0/imu0/data.csv"))
    sensors={k:src.read(root+k+"/sensor.yaml").decode() for k in ("cam0","cam1","imu0","leica0","state_groundtruth_estimate0")}
    for key,name in (("imu","imu0"),("gt","state_groundtruth_estimate0"),("leica","leica0")):
        arrays[key+"_ns"],arrays[key]=fe.ns_and_data(src,root+name+"/data.csv")
    for j in range(2):
        sensor=yaml.safe_load(sensors[f"cam{j}"])
        np.testing.assert_allclose(sensor["intrinsics"],getattr(cfg,f"cam{j}_intrinsics"),rtol=1e-5)
        np.testing.assert_allclose(sensor["distortion_coefficients"],getattr(cfg,f"cam{j}_distortion_coeffs"),rtol=1e-5)
    cams=[]
    for j in range(2):
        rows=src.read(root+f"cam{j}/data.csv").decode().splitlines()
        cams.append({int(t):n.strip() for row in rows if row.strip() and not row.startswith("#") for t,n in [row.split(",")]})
    ip=0
    for frame,ns in enumerate(sorted(set(cams[0])&set(cams[1]))):
        while ip<len(arrays["imu_ns"]) and arrays["imu_ns"][ip]<=ns:
            sample=arrays["imu"][ip]
            tracker.imu_callback(fe.Imu(int(arrays["imu_ns"][ip])*1e-9,sample[:3],sample[3:]))
            ip+=1
        imgs=[cv2.imdecode(np.frombuffer(src.read(root+f"cam{j}/data/"+cams[j][ns]),np.uint8),cv2.IMREAD_GRAYSCALE) for j in range(2)]
        if any(im is None for im in imgs):raise ValueError("Unreadable stereo pair")
        t=ns*1e-9
        with redirect_stdout(quiet):
            msg=tracker.stareo_callback(fe.Stereo(t,fe.Image(t,imgs[0]),fe.Image(t,imgs[1])))
        tracked={f.id:f for f in itertools.chain.from_iterable(tracker.prev_features)}
        for f in msg.features:
            obs=tracked[f.id];ids.append(f.id);points.append((f.u0,f.v0,f.u1,f.v1))
            quality.append((fe.patch_texture(imgs[0],obs.cam0_point),fe.patch_texture(imgs[1],obs.cam1_point),obs.lifetime))
        stamps.append(ns);ptr.append(len(ids))
        if frame%750==0: print(args.archive.stem,frame,len(ids),flush=True)
assert len(stamps)==audit["unique_simultaneous_pairs"]
arrays.update(stamps=np.array(stamps,np.int64),ptr=np.array(ptr,np.int32),ids=np.array(ids,np.int32),z=np.asarray(points),quality=np.asarray(quality,np.float32))
args.dest.mkdir(exist_ok=True,parents=True)
cache=args.dest/(args.archive.stem+".npz")
np.savez_compressed(cache,**arrays)
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
meta=dict(sequence=args.archive.stem,sensors=sensors,config=fe.serial(cfg),seed=41,opencv=cv2.__version__,numpy=np.__version__,sha256=digest(args.archive),track_sha256=digest(cache),camera_frames=len(stamps),stereo_observations=len(points),stereo_index_handling=audit)
cache.with_suffix(".json").write_text(json.dumps(meta,indent=2))
print(args.archive.stem,len(stamps),len(ids),"done",flush=True)
