"""One flight per process. Deduplicate exactly identical seeds and filter interventions, preserving each startup log."""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[v]="1"
from pathlib import Path
import argparse, json, time
import numpy as np
from paths import ROOT,e7
from runner import arms,cut,replay_one
from startup import Startup
from motion import MotionStart
from paired_update import BatchObserver

def inspect_seed(s,info,mode):
    cfg=e7.replay.config_from_trace(info["config"])
    alg=Startup(cfg,"stereo_imu") if mode=="E7" else MotionStart(cfg,mode)
    prev=0;start=time.perf_counter()
    for k,t in enumerate(s["stamps"]):
        a,b=s["ptr"][k:k+2];idx=np.searchsorted(s["imu_ns"],t,"right")
        seed=alg.observe(int(t),s["ids"][a:b],s["z"][a:b],s["imu_ns"][prev:idx],s["imu"][prev:idx]);prev=idx
        if seed is not None:break
    else:seed=None
    log=dict(initialization=None if seed is None else dict(stamp=int(t),frame=k,**seed),links=getattr(alg,"links",[]),
             preinit_events=alg.events,seed_probe_s=time.perf_counter()-start)
    if seed is None:return ("unpublished",),log
    fields=("rotation","velocity","acc_bias") if seed["kind"]=="dynamic" else ("accel",)
    return (k,seed["kind"],float(seed["gravity_m_s2"]),*(np.asarray(seed[z]).tobytes() for z in ("gyro_bias",*fields))),log

def main(cache,up,out,start,duration,names,probe):
    stream,info=e7.load_sensors(cache);s=cut(stream,start,duration);out.mkdir(parents=True,exist_ok=True)
    seen={};seed_cache={};scales=e7.read_json(ROOT/"scales.json")
    for name in names:
        arm=arms()[name];mode=arm["init"]
        if mode=="A":sig=("A",);pre={}
        else:
            if mode not in seed_cache:seed_cache[mode]=inspect_seed(s,info,mode)
            sig,pre=seed_cache[mode]
        key=(sig,arm["weight"],arm["gate"],arm["gravity"],arm["schedule"])
        if key in seen:
            e7.write_json(out/(name+".alias.json"),dict(arm=name,target=seen[key],reason="Exact seed inputs, time, gravity, gate, measurement noise and subsequent stream identical.",**pre))
            print(info["sequence"],start,name,"same state as",seen[key],flush=True)
            continue
        seen[key]=name
        dest=out/name;dest.mkdir(exist_ok=True)
        if (dest/"run.json").exists() and (dest/"trajectory.npz").exists():continue
        observer=BatchObserver(scales) if name=="candidate" and probe else None
        arr,log=replay_one(s,info,up,arm,capture=observer)
        log.update(arm_name=name,offset_s=start,duration_s=duration)
        np.savez_compressed(dest/"trajectory.npz",**arr)
        e7.write_json(dest/"run.json",log)
        if observer:e7.write_json(dest/"frozen_updates.json",observer.rows)
        print(info["sequence"],start,name,log["published"],log["failure"],round(log["wall_s"],2),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("up",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--start",type=float,default=0);p.add_argument("--duration",type=float);p.add_argument("--probe",action="store_true")
    p.add_argument("--arms",nargs="+",required=True,choices=arms())
    a=p.parse_args();main(a.cache,a.up,a.out,a.start,a.duration,a.arms,a.probe)
