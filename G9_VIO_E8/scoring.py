"""Ground truth is used only after trajectories have been produced. All times are camera-clock times."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import yaml
from paths import ROOT,e7
from evaluate import reference
from score_startup import VICON_SHIFT_MS

def rms(a):return float(np.sqrt(np.mean(np.square(a)))) if len(a) else None

def refs(c,t):
    if c.stem.startswith("MH"):return reference(c,t,"fused")
    p,r,m=reference(c,t+VICON_SHIFT_MS[c.stem]*1_000_000)
    return p,r,m&reference(c,t)[2]&reference(c,t,"fused")[2]

def pairs(t,m,h):
    end=np.arange(len(t));want=t-int(h*1e9);j=np.searchsorted(t,want).clip(0,len(t)-1)
    i=(j-1).clip(0,len(t)-1);j=np.where(abs(t[i]-want)<=abs(t[j]-want),i,j)
    bad=np.r_[0,np.cumsum(~(m[1:]&m[:-1]&(np.diff(t)<90000000)))]
    use=m&(j<end)&(abs(t[j]-want)<=10000000)&(bad[j]==bad[end])
    return j[use],end[use]

def rel(t,x,p,r,m,h):
    i,j=pairs(t,m&np.isfinite(x).all(1),h)
    if not len(i):return j,np.zeros(0),np.zeros(0)
    a=Rotation.from_quat(x[i,3:7]);b=Rotation.from_quat(x[j,3:7])
    pp=np.linalg.norm(a.inv().apply(x[j,:3]-x[i,:3])-r[i].inv().apply(p[j]-p[i]),axis=1)
    ang=np.rad2deg(((r[i].inv()*r[j]).inv()*(a.inv()*b)).magnitude())
    return j,pp,ang

def anchored(t,x,p,r,ok,h):
    ix=int(np.argmin(abs(t-t[0]-round(h*1e9))))
    good=np.isfinite(x).all(1);idx=np.flatnonzero(ok & (np.arange(len(t))>=ix))
    if not len(idx) or not ok[ix] or abs(t[ix]-t[0]-int(h*1e9))>26000000 or not good[ix]:
        return dict(available=False,reason="fixed anchor unavailable")
    if not good[idx].all():return dict(available=False,reason="incomplete reference support",missing=int((~good[idx]).sum()))
    align=r[ix]*Rotation.from_quat(x[ix,3:7]).inv()
    e=np.linalg.norm(align.apply(x[idx,:3]-x[ix,:3])-p[idx]+p[ix],axis=1)
    a=np.rad2deg((r[idx].inv()*align*Rotation.from_quat(x[idx,3:7])).magnitude())
    return dict(available=True,n=len(idx),position_m=rms(e),attitude_deg=rms(a),last_position_m=float(e[-1]))

def clock(c):
    with np.load(c) as d:
        ln,lp,tn=d["leica_ns"],d["leica"],d["gt_ns"]
    meta=e7.read_json(c.with_suffix(".json"));L=np.asarray(yaml.safe_load(meta["sensors"]["leica0"])["T_BS"]["data"]).reshape(4,4)[:3,3]
    gt,r,_=reference(c,tn,"fused");prism=gt+r.apply(L)
    t=(tn-tn[0])*1e-9;l=(ln-tn[0])*1e-9
    lo=max(.5,l[0]);hi=min(t[-1]-.5,l[-1]);mid=(lo+hi)/2
    train=(l>=lo)&(l<mid);test=(l>=mid)&(l<=hi)
    grid=[]
    for shift in range(-500,501,5):
        q=np.column_stack([np.interp(l+.001*shift,t,col) for col in prism.T])
        err=np.linalg.norm(q-lp,axis=1)
        grid.append((rms(err[train]),abs(shift),shift,rms(err[test])))
    w=min(grid);z=grid[100];valid=w[1]<500 and w[3]<.1 and w[3]<=z[3]
    return (ln+w[2]*1000000,lp,L),dict(shift_ms=w[2],valid=bool(valid),train_rmse_m=w[0],test_rmse_m=w[3],zero_test_rmse_m=z[3],train_n=int(train.sum()),test_n=int(test.sum()))

def leica(t,x,p,r,ok,raw):
    ln,lp,L=raw
    k=int(np.argmin(abs(t-t[0]-10_000_000_000)));m=np.isfinite(x).all(1)
    if not ok[k] or not m[k] or abs(t[k]-t[0]-10_000_000_000)>26000000:return None
    idx=np.searchsorted(t,ln).clip(1,len(t)-1);v=(ln>=t[k])&(ln<=t[-1])&m[idx]&m[idx-1]&(t[idx]-t[idx-1]<90000000)
    if not v.any():return None
    i=idx[v];s=(ln[v]-t[i-1])/(t[i]-t[i-1]);pest=(1-s[:,None])*x[i-1,:3]+s[:,None]*x[i,:3]
    ra=Rotation.from_quat(x[i-1,3:7]);rb=Rotation.from_quat(x[i,3:7])
    rot=ra*Rotation.from_rotvec(s[:,None]*(ra.inv()*rb).as_rotvec())
    A=r[k]*Rotation.from_quat(x[k,3:7]).inv()
    est=p[k]+A.apply(pest-x[k,:3]+rot.apply(L))
    return dict(n=int(v.sum()),position_rmse_m=rms(np.linalg.norm(est-lp[v],axis=1)))

def stats(t,x,p,r,ok,common=None):
    pub=np.isfinite(x).all(1);mask=ok if common is None else ok&common
    dt=np.r_[np.diff(t)*1e-9,0.];dt[dt>.09]=0.
    out={};first=np.flatnonzero(pub)
    if common is None:
        out.update(frames=len(t),span_s=(t[-1]-t[0])*1e-9,first_publish_s=(t[first[0]]-t[0])*1e-9 if len(first) else None,
                   no_output_s=float(dt[~pub].sum()),published=int(pub.sum()),fixed_anchors={str(h):anchored(t,x,p,r,ok,h) for h in (3,5,10)})
    for h in (1,5,10,20):
        idx,d,a=rel(t,x,p,r,mask,h)
        out[str(h)]=dict(n=len(idx),position_m=rms(d),rotation_deg=rms(a),p90_position_m=float(np.quantile(d,.9)) if len(d) else None)
        if h==1 and common is None:
            good=np.zeros(len(t),bool);good[idx]=(d<=1.)&(a<=15.)
            bad=np.zeros(len(t),bool);bad[idx]=~good[idx]
            since=None;first_good=None
            for j in range(len(t)):
                if not good[j]:since=None;continue
                if since is None or j==0 or t[j]-t[j-1]>=90000000:since=t[j]
                if t[j]-since>=995000000:first_good=(t[j]-t[0])*1e-9;break
            unknown=pub&~(good|bad)
            out.update(first_sustained_quality_s=first_good,bad_published_s=float(dt[bad].sum()),good_published_s=float(dt[good].sum()),
                       published_unscored_s=float(dt[unknown].sum()),ref_supported_s=float(dt[ok].sum()),
                       unavailable_or_bad_s=float(dt[~pub|bad].sum()))
    return out

def resolve(folder,mode):
    alias=None;seen=set()
    while (folder/(mode+".alias.json")).is_file():
        if mode in seen:raise ValueError("Alias cycle")
        seen.add(mode);v=e7.read_json(folder/(mode+".alias.json"))
        if alias is None:alias=v
        mode=v["target"]
    return folder/mode,alias

def link_metrics(rows,t,x,p,r,ok):
    count={};results={};subset={}
    for row in rows:
        typ=row.get("method",row["kind"]);count[typ]=count.get(typ,0)+1
        if row["kind"]=="unavailable":continue
        i,j=np.searchsorted(t,(row["start"],row["end"]))
        if not ok[i] or not ok[j]:continue
        d=None
        if "p" in row:d=np.linalg.norm(np.asarray(row["p"])-r[i].inv().apply(p[j]-p[i]))
        a=np.rad2deg(((r[i].inv()*r[j]).inv()*Rotation.from_quat(row["q"])).magnitude())
        results.setdefault(typ,[]).append((d,a))
    for typ,vals in results.items():
        ds=[i for i,a in vals if i is not None];ang=[a for i,a in vals]
        subset[typ]=dict(n=len(vals),position_rmse_m=rms(ds),angle_rmse_deg=rms(ang))
    return dict(attempts=len(rows),counts=count,scored=subset)

def score_flight(cache,folder,save):
    names=sorted({p.name for p in folder.iterdir() if p.is_dir() and (p/"run.json").is_file()} |
                 {p.name.removesuffix(".alias.json") for p in folder.glob("*.alias.json")})
    states={};logs={};aliases={}
    for name in names:
        sub,alias=resolve(folder,name)
        with np.load(sub/"trajectory.npz") as d:
            t=d["ns"];states[name]=d["state"]
            if name!=names[0] and not np.array_equal(t,t0):raise ValueError("Arm horizon mismatch")
            t0=t
        log=e7.read_json(sub/"run.json")
        logs[name]=dict(log,**{k:v for k,v in (alias or {}).items() if k in ("initialization","links","preinit_events")})
        aliases[name]=None if alias is None else sub.name
    p,r,m=refs(cache,t)
    # Offline characterization of the true initial interval with explicit fused-reference coverage.
    with np.load(cache) as d:
        a=(d["gt_ns"]>=t[0])&(d["gt_ns"]<=t[0]+1_000_000_000)
        vel=np.linalg.norm(d["gt"][a,7:10],axis=1);gt_times=d["gt_ns"][a]
    span=float((gt_times[-1]-gt_times[0])*1e-9) if len(gt_times) else 0.
    sclass=("unknown" if span<.8 else "stationary" if np.quantile(vel,.9)<=.10 else "moving")
    if cache.stem.startswith("MH"):raw,clk=clock(cache)
    else:raw=clk=None
    result=dict(flight=cache.stem,cache_sha256=e7.sha(cache),clock=clk,initial_motion=dict(label=sclass,fused_velocity_n=len(vel),coverage_s=span,p90_speed_m_s=float(np.quantile(vel,.9)) if len(vel) else None),arms={},pairs={})
    measure_cache={}
    for name,x in states.items():
        log=logs[name];key=aliases[name] or name
        if key not in measure_cache:
            u=stats(t,x,p,r,m);u["leica_10s"]=leica(t,x,p,r,m,raw) if raw is not None and clk["valid"] else None
            measure_cache[key]=u
        u=dict(measure_cache[key]);init=log.get("initialization") or {};links=log.get("links",[])
        u.update(init_kind=init.get("kind"),gate_counts=log.get("visual_counts"),zupt=log.get("zupt_frames"),resets=len(log.get("reset_frames",[])),failure=log.get("failure"),state_reused_from=aliases[name],
                 backend_s=log.get("wall_s"),backend_p95_ms=log.get("p95_ms"),links=link_metrics(links,t,x,p,r,m))
        if u["first_publish_s"] is not None:
            # RPE following first publication, on fixed 5s/20s elapsed horizons, no global alignment.
            i0=int(np.flatnonzero(np.isfinite(x).all(1))[0])
            follow={}
            for h in (5,20):
                j=int(np.argmin(abs(t-t[i0]-h*1e9)))
                if abs(t[j]-t[i0]-h*1e9)>10000000 or not(m[i0:j+1].all() and np.isfinite(x[i0:j+1]).all()):follow[str(h)]=None;continue
                a1=Rotation.from_quat(x[i0,3:7]);a2=Rotation.from_quat(x[j,3:7])
                follow[str(h)]=dict(position_m=float(np.linalg.norm(a1.inv().apply(x[j,:3]-x[i0,:3])-r[i0].inv().apply(p[j]-p[i0]))),
                             rotation_deg=float(np.rad2deg(((r[i0].inv()*r[j]).inv()*(a1.inv()*a2)).magnitude())))
            u["after_publish"]=follow
        result["arms"][name]=u
    for pivot in ("E7","candidate","measured_auto"):
        if pivot not in states:continue
        result["pairs"][pivot]={}
        memo={}
        for name,x in states.items():
            k=aliases[name] or name
            if k not in memo:
                common=np.isfinite(x).all(1)&np.isfinite(states[pivot]).all(1)
                memo[k]={"baseline":stats(t,states[pivot],p,r,m,common),"other":stats(t,x,p,r,m,common)}
            result["pairs"][pivot][name]=memo[k]
    e7.write_json(save,result)
