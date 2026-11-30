"""Numerical entry point. Its inputs are sensor arrays, calibration, and frozen policies."""
from contextlib import ExitStack
from pathlib import Path
import resource
import time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from development.integrated_filter import interventions, queue_cost
from development.worker import filter_runtime

SENSORS=('stamps','imu_ns','imu','ptr','ids','z','quality')


def segment(s,first,last=None):
    last=len(s['stamps']) if last is None else last
    p=s['ptr'][first:last+1]
    a,b=p[[0,-1]]
    stamps=s['stamps'][first:last]
    l=np.searchsorted(s['imu_ns'],stamps[0]) if first else 0
    r=np.searchsorted(s['imu_ns'],stamps[-1],'right')
    return dict(stamps=stamps,ptr=p-a,imu_ns=s['imu_ns'][l:r],imu=s['imu'][l:r],
                **{k:s[k][a:b] for k in ('ids','z','quality')})


def injection_interval(t,registration):
    start,length=registration['start_s'],registration['length_s']
    if not np.isfinite([start,length]).all() or start<0 or length<=0:
        raise ValueError('Invalid diagnostic time interval')
    begin=int(t[0])+round(start*1e9)
    return begin,begin+round(length*1e9)


def camera_grid(t,registration):
    if not registration or registration['kind']!='camera_gap':
        return t
    begin,end=injection_interval(t,registration)
    selected=t[(t<begin)|(t>=end)]
    if not len(selected):
        raise ValueError('Diagnostic removed the entire camera clock')
    return selected


def perturb(s,registration):
    if not registration:
        return s
    t=s['stamps']
    begin,end=injection_interval(t,registration)
    mask=(t>=begin)&(t<end)
    kind=registration['kind']
    if kind=='imu_clock':
        ns=s['imu_ns'].copy()
        ns[(ns>=begin)&(ns<end)]+=int(registration['offset_ns'])
        if np.any(np.diff(ns)<=0):
            raise ValueError('Injected offset makes IMU acquisition times nonmonotonic')
        return dict(s,imu_ns=ns)
    if kind not in ('track_loss','stereo_loss','camera_gap'):
        raise ValueError('Unknown diagnostic perturbation')
    if kind=='camera_gap':
        selected=np.flatnonzero(~mask)
        if not len(selected):
            raise ValueError('Diagnostic removed the entire camera clock')
    else:
        selected=np.arange(len(t))
    z=s['z'].copy()
    if kind=='stereo_loss':
        z[np.repeat(mask,np.diff(s['ptr'])),2:]=np.nan
    chunks=[np.arange(*s['ptr'][i:i+2]) if not (kind=='track_loss' and mask[i]) else np.array([],int)
            for i in selected]
    idx=np.concatenate(chunks)
    return dict(s,stamps=t[selected],ptr=np.r_[0,np.cumsum(list(map(len,chunks)))],
                ids=s['ids'][idx],z=z[idx],quality=s['quality'][idx])


class UnalignedRecovery(ValueError):
    pass


def recovery_interval(s,begin,end):
    from startup import interval
    last=int(np.searchsorted(s['imu_ns'],end,'right'))
    stamps,values=s['imu_ns'][:last],s['imu'][:last]
    if len(stamps) and 0<end-stamps[-1]<=5_000_000:
        stamps=np.r_[stamps,end]
        values=np.vstack((values,values[-1]))
    return interval(stamps,values,begin,end)


def align_recovery(x,arrays,s,old,now,prior_seed):
    """Transport a local recovery to the preceding published world via intervening IMU."""
    from motion import propagate
    row=x[old]
    begin,end=s['stamps'][[old,now]]
    seed=dict(rotation=Rotation.from_quat(row[3:7]).as_matrix(),velocity=row[7:],
              gyro_bias=np.asarray(prior_seed.get('gyro_bias',np.zeros(3))),
              acc_bias=np.asarray(prior_seed.get('acc_bias',np.zeros(3))),gravity_m_s2=prior_seed.get('gravity_m_s2',9.81))
    rot,delta,_=propagate(seed,recovery_interval(s,begin,end))
    valid=np.isfinite(arrays['state']).all(1)
    track=arrays['state'][valid].copy()
    r=Rotation.from_matrix(rot)*Rotation.from_quat(track[0,3:7]).inv()
    track[:,:3]=r.apply(track[:,:3]-track[0,:3])+row[:3]+delta
    track[:,3:7]=(r*Rotation.from_quat(track[:,3:7])).as_quat()
    track[:,7:]=r.apply(track[:,7:])
    arrays['state'][valid]=track
    A=r.as_matrix()
    for name in ('cov_pv','cov_pv_at_publish'):
        arrays[name][valid]=A@arrays[name][valid]@A.T


def numerical(case,sensors,info,*,images=None,fixed=(),forced_seed=None,overrides=None):
    import runner
    from development.integrated_recovery import initializer
    from development.integrated_filter import noise_observer
    if set(sensors)!=set(SENSORS):
        raise ValueError('Estimator accepts only the seven sensor stream fields')
    cfg=case['settings']
    s=perturb(sensors,case.get('injection'))
    source=Path(case['upstream'])
    arm=dict(runner.arms()['E7'],gravity=cfg['gravity'],weight=cfg['weight'],gate=cfg['gate'],
             schedule=cfg['zupt'] if cfg['zupt'] in ('fixed','off') else 'auto')
    if cfg['init']=='imu200':
        arm['init']='A'
    capture=noise_observer(runner.e7.read_json(runner.ROOT/'scales.json')) if case['study']=='F-noise' else None
    if forced_seed is not None:
        arm['init']='E7'
    offset=0
    totals=None
    logs=[]
    flight_budget=None
    transitions=[]
    cost_cpu=time.process_time()
    begin=time.perf_counter()
    trigger_cost=0.
    while offset<len(s['stamps']):
        local=segment(s,offset)
        alg=None
        recovery_trace=None
        events=dict(forks=[],zupt_decisions=[],recovering_epoch=bool(offset))
        def make(config,_):
            nonlocal alg,recovery_trace,flight_budget
            if forced_seed is not None:
                class Forced:
                    events=[]
                    def observe(self,ns,*args):
                        return forced_seed['seed'] if ns==forced_seed['ns'] else None
                alg=Forced()
            else:
                normal_first=cfg['mode']=='automatic' and offset==0
                local_settings=dict(cfg,mode='normal') if normal_first else cfg
                alg=initializer(config,dict(case,settings=local_settings),images,overrides)
                if local_settings['mode']=='normal' or local_settings['init']=='E7':
                    e7_observe=alg.observe
                    def stereo_only(ns,ids,z,*imu):
                        valid=np.isfinite(z).all(1)
                        return e7_observe(ns,ids[valid],z[valid],*imu)
                    alg.observe=stereo_only
                if cfg['mode']=='automatic' and offset:
                    original=alg.observe
                    expired=False
                    def bounded(ns,*args):
                        nonlocal expired
                        if not expired and ns-local['stamps'][0]>5_000_000_000:
                            expired=True
                            transitions.append(dict(ns=int(ns),event='expired'))
                            alg.recovery=None
                        seed=original(ns,*args)
                        if seed is not None:
                            from startup import NotReady
                            prior=logs[-1]['last_published_inertial']['ns']
                            try:
                                recovery_interval(s,prior,ns)
                            except NotReady as exc:
                                raise UnalignedRecovery(str(exc)) from exc
                        return seed
                    alg.observe=bounded
            recovery_trace=getattr(alg,'recovery',None)
            if recovery_trace is not None:
                if hasattr(recovery_trace,'budget'):
                    if flight_budget is None:
                        flight_budget=recovery_trace.budget
                    else:
                        recovery_trace.budget=flight_budget
                recovery_observe=recovery_trace.observe
                def timed_recovery(*args):
                    tick=time.process_time()
                    try:
                        return recovery_observe(*args)
                    finally:
                        events['recovery_cpu_s']=events.get('recovery_cpu_s',0.)+time.process_time()-tick
                recovery_trace.observe=timed_recovery
            return alg
        with filter_runtime(runner,source,case['filter_variant']) as audit:
            with ExitStack() as stack:
                stack.enter_context(interventions(runner,cfg,events,local))
                stack.enter_context(patch.object(runner,'Startup',make))
                original_feature=runner.feature_msg
                def complete_stereo(stream,k,replay):
                    msg=original_feature(stream,k,replay)
                    lo,hi=stream['ptr'][k:k+2]
                    good=np.isfinite(stream['z'][lo:hi]).all(1)
                    return msg if good.all() else msg._replace(features=[f for f,keep in zip(msg.features,good) if keep])
                stack.enter_context(patch.object(runner,'feature_msg',complete_stereo))
                if capture is not None:
                    instrument=runner.replay.instrument
                    def capture_all(mod,weight,gate,writer,archive,stride,counters):
                        return instrument(mod,weight,gate,writer,archive,1,counters)
                    stack.enter_context(patch.object(runner.replay,'instrument',capture_all))
                if forced_seed is not None and 'native_covariance' in forced_seed['seed']:
                    apply_native=runner.e7.set_seed
                    def exchange(core,mod,seed):
                        apply_native(core,mod,seed)
                        imu=core.state_server.imu_state
                        imu.position=imu.position_null=np.array(seed['world_position'],copy=True)
                        core.state_server.state_cov[:21,:21]=seed['native_covariance']
                    stack.enter_context(patch.object(runner.e7,'set_seed',exchange))
                arrays,log=runner.replay_one(local,info,source,arm,fixed,capture=capture)
            audit.finish(arrays,log)
            if cfg['zupt']=='fork':
                # Only the branch actually published at this epoch contributes its pre-reset covariance.
                post=arrays['cov_pv'].copy()
                resets=events.get('resets',[])
                for reset in resets:
                    k=reset['frame']
                    if np.isfinite(arrays['state'][k]).all():
                        P=np.asarray(reset['marginal_before'])
                        post[k]=P[12:15,12:15],P[6:9,6:9]
                arrays['cov_pv_at_publish']=post
                log['reset_frames']=[r['frame'] for r in resets]
                log['gate_policy']['scope']='all attempted branch updates'
        arrays['seconds'][0]+=trigger_cost
        loss=events.pop('loss',None)
        stop=log['failure']['frame'] if loss else len(local['stamps'])
        if totals is None:
            totals={k:np.zeros((len(s['stamps']),*v.shape[1:]),dtype=v.dtype) for k,v in arrays.items()}
            for k,v in totals.items():
                if v.dtype.kind=='f':
                    v.fill(np.nan)
            totals['ns'][:]=s['stamps']
        valid=np.flatnonzero(np.isfinite(arrays['state'][:stop]).all(1))
        if offset and len(valid):
            prior=np.flatnonzero(np.isfinite(totals['state'][:offset]).all(1))
            if len(prior):
                from startup import NotReady
                try:
                    align_recovery(totals['state'],arrays,s,prior[-1],offset+valid[0],logs[-1]['last_published_inertial'])
                except NotReady as exc:
                    # Preserve the previous world and evidence preceding an unsupported handoff.
                    log['failure']=dict(frame=int(valid[0]),type='UnalignedRecovery',detail=str(exc))
                    stop=int(valid[0])+1
                    arrays['state'][stop-1:]=np.nan
                    for field in ('cov_pv','cov_pv_at_publish'):
                        arrays[field][stop-1:]=np.nan
                    valid=valid[:0]
                    loss=None
            if len(valid) and stop>valid[0]:
                transitions.append(dict(ns=int(local['stamps'][valid[0]]),event='recovered'))
        for k in arrays:
            if k!='ns':
                totals[k][offset:offset+stop]=arrays[k][:stop]
        recovery=recovery_trace
        if recovery is not None:
            log['links']=recovery.links
        events.setdefault('recovery_cpu_s',0.)
        detail=dict(events,offset=offset,winner=getattr(alg,'winner',None) or (
            ('E7' if cfg['mode']=='normal' else cfg['init']) if log['initialization'] else None),
            proposals=getattr(recovery,'proposals',[]), recovery_events=getattr(recovery,'events',[]),**log)
        logs.append(detail)
        if not loss:
            if offset and not len(valid):
                if log['failure']:
                    transitions.append(dict(ns=int(local['stamps'][log['failure']['frame']]),event='recovery_failed'))
                elif not any(v['event']=='expired' and v['ns']>=local['stamps'][0] for v in transitions):
                    transitions.append(dict(ns=int(local['stamps'][-1]),event='record_ended'))
            break
        trigger_cost=float(arrays['seconds'][stop])
        transitions.append(loss)
        # Process the trigger as the first observation of the new epoch.
        offset+=max(1,stop)
    t=totals['ns']
    first=logs[0].copy()
    for k in ('links','preinit_events','recovery_events','proposals','forks','resets','vision','map_status','zupt_decisions','callback_clock','detection'):
        first[k]=[v for log in logs for v in log.get(k,[])]
    for k in ('reset_frames','zupt_frames','eligible_zupt_frames'):
        first[k]=[i+log['offset'] for log in logs for i in log[k]]
    sec=totals['seconds']
    finite=sec[np.isfinite(sec)]
    queue=queue_cost(t,sec)
    available=np.full(len(t),-1,dtype=np.int64)
    measured=np.isfinite(sec)
    ends=np.asarray(queue['processing_end_s'],dtype=float)
    available[measured]=t[0]+np.rint(ends[measured]*1e9).astype(np.int64)
    published=np.isfinite(totals['state']).all(1)
    totals['available_ns']=np.where(published,available,-1)
    queue['first_full_output_available_s']=float((available[published][0]-t[0])*1e-9) if published.any() else None
    queue['clock_model']='one worker, sensor arrivals, measured per-frame processing durations'
    failure=logs[-1]['failure']
    if failure and failure['type']=='TrackingLoss':
        failure=None
    if failure:
        failure=dict(failure,frame=logs[-1]['offset']+failure['frame'])
    calls=flight_budget.calls if flight_budget else 0
    if case.get('followup'):
        calls+=sum(int('followup_call' in e)-int(bool(e.get('reserved_ordinary_call')))
                   for e in first['recovery_events'])
    first.update(transitions=transitions,frames=len(t),published=int(np.isfinite(totals['state']).all(1).sum()),
        failure=failure,
        visual_ns=t[totals['visual_update']].tolist(),episodes=[dict(offset=l['offset'],winner=l['winner'],
        initialization=l['initialization'],failure=l['failure']) for l in logs],
        cost=dict(queue=queue,wall_s=time.perf_counter()-begin,cpu_s=time.process_time()-cost_cpu,
            expansion_calls=calls,
            expansion_cpu_ms=flight_budget.spent_ms if flight_budget else 0.,
            recovery_cpu_s=sum(v.get('recovery_cpu_s') or 0 for v in logs),
            filter_callback_s=sum((e['finish_ns']-e['start_ns'])*1e-9 for e in first['callback_clock']),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            frame_p50_ms=float(1000*np.median(finite)) if len(finite) else None,
            frame_p95_ms=float(1000*np.quantile(finite,.95)) if len(finite) else None,
            raw_bytes=getattr(images,'bytes',0),decode_s=getattr(images,'decode_s',0.),
            frontend_tracking_s=None,frontend_source='cached tracks',shared_trajectory=False))
    if capture:
        first['paired_updates']=capture.rows
    return totals,first
