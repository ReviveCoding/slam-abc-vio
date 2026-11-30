"""Sensor-only replay, with separate relative pose, relative orientation and gravity-aligned output."""
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
import argparse, json, time, traceback
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from paths import ROOT, e7
from weights import profile_rows
from event_replay import feature_msg, output_row, add_imu
from policies import MotionEvidence, estimator_type
from method import visual_extension
from startup import Startup
import replay
from scipy.spatial.transform import Rotation

def cut(data, start_s, end_s):
    t=data["stamps"]
    i=int(np.searchsorted(t,t[0]+round(start_s*1e9))) if start_s else 0
    j=len(t) if end_s is None else int(np.searchsorted(t,t[i]+round(end_s*1e9)+500_000,"right"))
    if i>=j:raise ValueError("Empty restart")
    ptr=data["ptr"][i:j+1];lo,hi=ptr[[0,-1]]
    a=0 if i==0 else int(np.searchsorted(data["imu_ns"],t[i]))
    b=int(np.searchsorted(data["imu_ns"],t[j-1],"right"))
    return dict(stamps=t[i:j],imu_ns=data["imu_ns"][a:b],imu=data["imu"][a:b],
                ptr=ptr-lo,**{k:data[k][lo:hi] for k in ("ids","z","quality")})

def replay_one(s, info, upstream, arm, frozen_frames=(), capture=None):
    cfg=replay.config_from_trace(info["config"]); cfg.observation_noise=float(cfg.observation_noise)
    mod=replay.load_upstream(upstream)
    proto=e7.read_json(e7.BASE/"e6_protocol.json"); rule=e7.read_json(e7.BASE/"stationary_protocol.json")
    scales=e7.read_json(ROOT/"scales.json"); counters=Counter()
    def profile(k):return None if k=="native" else (k,scales)
    replay.sigma_rows=profile_rows
    orig=replay.instrument(mod,profile(arm["weight"]),profile(arm["gate"]),None,capture,40,counters)
    baseline=estimator_type(visual_extension("full",proto["vision"]["rank_tolerance"],[])(orig),mod,proto)
    from stationary_replay import zero_velocity_observation
    class Core(baseline):
        def prune_cam_state_buffer(self):
            super().prune_cam_state_buffer()
            if arm["schedule"]=="fixed" and self.frame in frozen_frames:
                zero_velocity_observation(self,mod.MSCKF,proto["detector"]["velocity_sd_m_s"])
                if self.decision is not None:self.decision["applied"]=True
                self.forced.append(self.frame)
        def initialize_gravity_and_bias(self):
            super().initialize_gravity_and_bias()
            if arm["gravity"]=="fixed":
                mod.IMUState.gravity=np.array([0.,0.,-np.linalg.norm(cfg.gravity)])
    core=Core(cfg); core.forced=[]; core.start("A",set(frozen_frames))
    schedule=arm["schedule"]
    if schedule in ("off","fixed"):
        core.schedule="fixed"
        core.fixed=set()
    mod.IMUState.next_id=0
    mode=arm["init"]
    if mode=="A": init=None
    elif mode=="E7": init=Startup(cfg,"stereo_imu")
    else:
        from motion import MotionStart
        init=MotionStart(cfg,mode)
    t=s["stamps"]; x=np.full((len(t),10),np.nan); seconds=np.full(len(t),np.nan)
    pc=np.full((len(t),2,3,3),np.nan); visual=np.full(len(t),False); costs_start=time.perf_counter()
    detector=seed_log=failure=None; ip=0; applied=[]; attempted=[]; stationary=[]
    with open(os.devnull,"w") as quiet, redirect_stdout(quiet):
        for frame,stamp in enumerate(t):
            tick=time.perf_counter()
            try:
                prev=ip;lo,hi=s["ptr"][frame:frame+2];ids=s["ids"][lo:hi];z=s["z"][lo:hi]
                if init is not None and not core.is_gravity_set:
                    ip=int(np.searchsorted(s["imu_ns"],stamp,"right"))
                    seed=init.observe(int(stamp),ids,z,s["imu_ns"][prev:ip],s["imu"][prev:ip])
                    if seed is None:continue
                    e7.set_seed(core,mod,seed)
                    seed_log=dict(frame=frame,stamp=int(stamp),**seed)
                else:
                    ip=add_imu(core,s,prev,stamp,replay)
                    if core.is_gravity_set and seed_log is None:
                        seed_log=dict(frame=frame,stamp=int(stamp),kind="A",gravity_m_s2=float(np.linalg.norm(mod.IMUState.gravity)))
                d=None
                if core.is_gravity_set:
                    if detector is None:
                        detector=MotionEvidence(rule,cfg,core.state_server.imu_state.gyro_bias,np.linalg.norm(mod.IMUState.gravity))
                    d=detector.observe(frame,int(stamp),ids,z,s["imu"][prev:ip],proto["detector"])
                core.frame,core.decision=frame,d
                core.qualities[frame]={int(k):v for k,v in zip(ids,s["quality"][lo:hi])}
                pose=core.feature_callback(feature_msg(s,frame,replay))
                for old in set(core.qualities).difference(core.frame_by_clone.values()):del core.qualities[old]
                if pose is not None:
                    x[frame]=output_row(pose); p=core.state_server.state_cov
                    pc[frame]=(p[12:15,12:15],p[6:9,6:9])
                    visual[frame]=core.last_real_visual==frame
                if d is not None and d["accepted"]:attempted.append(frame)
                if d is not None and d.get("applied"):applied.append(frame)
            except Exception as exc:
                failure=dict(frame=frame,type=type(exc).__name__,detail=str(exc),trace=traceback.format_exc())
                break
            finally:
                seconds[frame]=time.perf_counter()-tick
    end=time.perf_counter()
    valid=np.isfinite(seconds)
    log=dict(sequence=info["sequence"],input_sha256=info["track_sha256"],arm=arm,frames=len(t),published=int(np.isfinite(x).all(axis=1).sum()),
             initialization=seed_log,reset_frames=[r["frame"] for r in core.reset_log],zupt_frames=core.forced if schedule=="fixed" else applied,eligible_zupt_frames=attempted,
             requested_fixed_schedule=list(frozen_frames) if schedule=="fixed" else [],failure=failure,
             wall_s=end-costs_start,p50_ms=float(np.median(seconds[valid])*1e3),p95_ms=float(np.quantile(seconds[valid],.95)*1e3),
             visual_counts=dict(counters),preinit_events=init.events if init else [],links=getattr(init,"links",[]))
    return dict(ns=t,state=x,cov_pv=pc,seconds=seconds,visual_update=visual),log

def arms():
    d={}; base=dict(init="A",gravity="measured",schedule="auto",weight="native",gate="native")
    for g in ("measured","fixed"):
        for sched in ("auto","off","fixed"):d[g+"_"+sched]=dict(base,gravity=g,schedule=sched)
    for mode in ("E7","joint_no_rank","reduced_ba_zero","pnp_direct","hybrid_joint","conditional_3d","candidate"):
        d[mode]=dict(base,init=mode,gravity="fixed")
    for w,g in (("global","native"),("quality","native"),("native","quality"),("quality","quality"),("global","global")):
        d[w+"_"+g]=dict(d["candidate"],weight=w,gate=g)
    return d
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("cache",type=Path);parser.add_argument("upstream",type=Path)
    parser.add_argument("out",type=Path);parser.add_argument("arm",choices=arms())
    parser.add_argument("--schedule-from",type=Path);parser.add_argument("--start",type=float,default=0);parser.add_argument("--duration",type=float)
    parser.add_argument("--packets",action="store_true");a=parser.parse_args()
    from zipfile import ZipFile, ZIP_DEFLATED
    s,info=e7.load_sensors(a.cache);s=cut(s,a.start,a.duration)
    fixed=e7.read_json(a.schedule_from)["zupt_frames"] if a.schedule_from else []
    a.out.mkdir(parents=True,exist_ok=True)
    if a.arm.endswith("_fixed") and a.schedule_from is None:raise ValueError("Missing baseline schedule")
    pack=ZipFile(a.out/"packets.zip","w",ZIP_DEFLATED,compresslevel=1) if a.packets else None
    try:arr,log=replay_one(s,info,a.upstream,arms()[a.arm],fixed,capture=pack)
    finally:
        if pack:pack.close()
    log.update(arm_name=a.arm,offset_s=a.start,duration_s=a.duration)
    np.savez_compressed(a.out/"trajectory.npz",**arr);e7.write_json(a.out/"run.json",log)
    print(info["sequence"],a.arm,len(arr["ns"]),log["published"],log["failure"],round(log["wall_s"],2),flush=True)
