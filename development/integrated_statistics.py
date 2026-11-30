"""Offline metrics. All masks are defined on the original camera clock."""
from collections import Counter, defaultdict
import math

import numpy as np
from scipy.stats import norm

HORIZONS = (1, 5, 10, 20)

def pairs(t,mask,h):
    from scoring import pairs as frozen
    if not np.any(np.diff(t)==90_000_000):
        return frozen(t,mask,h)
    target=t-int(h*1e9)
    right=np.searchsorted(t,target).clip(0,len(t)-1)
    left=np.maximum(0,right-1)
    start=np.where(abs(t[left]-target)<=abs(t[right]-target),left,right)
    ends=np.arange(len(t))
    breaks=np.r_[0,np.cumsum(~(mask[1:]&mask[:-1])|(np.diff(t)>90_000_000))]
    valid=mask&(start<ends)&(abs(t[start]-target)<=10_000_000)&(breaks[start]==breaks[ends])
    return start[valid],ends[valid]


def rel(t,x,p,r,ok,h):
    from scipy.spatial.transform import Rotation
    i,j=pairs(t,ok&np.isfinite(x).all(1),h)
    if not len(i):
        return j,np.array([]),np.array([])
    a,b=Rotation.from_quat(x[i,3:7]),Rotation.from_quat(x[j,3:7])
    delta=a.inv().apply(x[j,:3]-x[i,:3])-r[i].inv().apply(p[j]-p[i])
    return j,np.linalg.norm(delta,axis=1),np.rad2deg(((r[i].inv()*r[j]).inv()*(a.inv()*b)).magnitude())


def stats(t,x,p,r,ok,common=None):
    from scoring import stats as frozen
    m=frozen(t,x,p,r,ok,common)
    if not np.any(np.diff(t)==90_000_000):
        return m
    mask=ok if common is None else ok&common
    for h in HORIZONS:
        ix,d,a=rel(t,x,p,r,mask,h)
        m[str(h)]=dict(n=len(ix),position_m=float(np.sqrt(np.mean(d*d))) if len(ix) else None,
            rotation_deg=float(np.sqrt(np.mean(a*a))) if len(ix) else None,
            p90_position_m=float(np.quantile(d,.9)) if len(ix) else None)
        if h==1 and common is None:
            good=np.zeros(len(t),bool)
            bad=good.copy()
            good[ix]=(d<=1)&(a<=15)
            bad[ix]=~good[ix]
            dt=np.r_[np.diff(t)*1e-9,0.]
            dt[np.r_[np.diff(t)>90_000_000,False]]=0
            published=np.isfinite(x).all(1)
            since=None
            stable=None
            for k in np.flatnonzero(good):
                if k==0 or not good[k-1] or t[k]-t[k-1]>90_000_000 or since is None:
                    since=t[k]
                if t[k]-since>=995_000_000:
                    stable=(t[k]-t[0])*1e-9
                    break
            m.update(first_sustained_quality_s=stable,no_output_s=float(dt[~published].sum()),ref_supported_s=float(dt[ok].sum()),
                published_unscored_s=float(dt[published&~(good|bad)].sum()),good_published_s=float(dt[good].sum()),
                bad_published_s=float(dt[bad].sum()),unavailable_or_bad_s=float(dt[~published|bad].sum()))
    return m


def leica_at(t,x,p,r,ok,prism,target_ns):
    """Compare the prism in the body frame aligned at the requested ten-second anchor."""
    from scipy.spatial.transform import Rotation
    from scoring import leica
    if target_ns==int(t[0])+10_000_000_000 and not np.any(np.diff(t)==90_000_000):
        return leica(t,x,p,r,ok,prism)
    k=int(np.argmin(abs(t-target_ns)))
    pub=np.isfinite(x).all(1)
    if len(t)<2 or abs(t[k]-target_ns)>26_000_000 or not (ok[k] and pub[k]):
        return None
    ns,positions,lever=prism
    right=np.searchsorted(t,ns).clip(1,len(t)-1)
    dt=t[right]-t[right-1]
    keep=(ns>=t[k])&(ns<=t[-1])&pub[right]&pub[right-1]&(dt<=90_000_000)
    if not keep.any():
        return None
    j=right[keep]
    fraction=((ns[keep]-t[j-1])/dt[keep])[:,None]
    position=x[j-1,:3]+fraction*(x[j,:3]-x[j-1,:3])
    prev,curr=Rotation.from_quat(x[j-1,3:7]),Rotation.from_quat(x[j,3:7])
    rotation=prev*Rotation.from_rotvec(fraction*(prev.inv()*curr).as_rotvec())
    align=r[k]*Rotation.from_quat(x[k,3:7]).inv()
    estimate=p[k]+align.apply(position-x[k,:3]+rotation.apply(lever))
    return dict(n=len(j),position_rmse_m=float(np.sqrt(np.mean(np.sum((estimate-positions[keep])**2,axis=1)))))


def measure(t, x, reference, log, *, horizon=40, prism=None, horizon_complete=None, request_clock=None,
            recording_clock=None):
    from scoring import anchored
    t = np.asarray(t, dtype=np.int64)
    p, rot, ok = reference
    ok = np.asarray(ok, bool)
    if not len(t) or x.shape != (len(t),10) or not np.all(np.diff(t)>0):
        raise ValueError('Invalid camera grid or state layout')
    start,end=map(int,request_clock if request_clock is not None else t[[0,-1]])
    supported_end=min(end,recording_clock[1]) if recording_clock is not None else end
    if start>t[0] or supported_end<t[-1]:
        raise ValueError('Trajectory exceeds registered evaluation window')
    leading=int(t[0])-start
    trailing=supported_end-int(t[-1])
    m = stats(t,x,p,rot,ok)
    if leading:
        for field in ('first_publish_s','first_sustained_quality_s'):
            if m[field] is not None:
                m[field]+=leading*1e-9
        for h in (3,5,10):
            target=start+h*1_000_000_000
            k=int(np.argmin(abs(t-target)))
            m['fixed_anchors'][str(h)]=(anchored(t[k:],x[k:],p[k:],rot[k:],ok[k:],0)
                if abs(t[k]-target)<=26_000_000 else dict(available=False,reason='fixed anchor unavailable'))
    m.update(request_clock_ns=[start,end],observed_clock_ns=[int(t[0]),int(t[-1])],
             span_s=(supported_end-start)*1e-9,leading_camera_gap_s=leading*1e-9,
             trailing_camera_gap_s=trailing*1e-9,recording_shortfall_s=(end-supported_end)*1e-9,
             unsupported_clock_ns=[supported_end,end] if supported_end<end else None)
    dt = np.r_[np.diff(t)*1e-9,0.]
    gaps = np.r_[np.diff(t)>90_000_000,False]
    m['camera_gap_s'] = float(dt[gaps].sum())+(leading+trailing)*1e-9
    dt[gaps] = 0.
    m['continuous_s'] = float(dt.sum())
    m['B'], m['U'] = m['unavailable_or_bad_s'], m['published_unscored_s']
    m['B_plus_U'] = m['B']+m['U']
    if not math.isclose(m['continuous_s'], sum(m[k] for k in (
            'no_output_s','bad_published_s','good_published_s','U')), abs_tol=1e-8):
        raise ArithmeticError('Service time accounting mismatch')
    attained = m['first_sustained_quality_s']
    m['unreached'] = attained is None
    m['capped_wait_s'] = horizon if attained is None else min(horizon,attained)
    pub = np.isfinite(x).all(1)
    idx,d,a = rel(t,x,p,rot,ok,1)
    good = (d<=1.) & (a<=15.)
    m['frame_quality_precision'] = dict(correct=int(good.sum()), assessable=len(idx),
        unassessable=int(pub.sum()-len(idx)), value=float(good.mean()) if len(idx) else None)
    release=np.flatnonzero(pub & ~np.r_[False,pub[:-1]])
    stable=assessable=0
    for k in release:
        end=np.searchsorted(t,t[k]+2_000_000_000,'right')
        if t[end-1]-t[k]<1_990_000_000 or not ok[k:end].all() or np.any(np.diff(t[k:end])>.09e9):
            continue
        assessable+=1
        after=(idx>=k)&(idx<end)&(t[idx]-t[k]>=990_000_000)
        points=idx[after]
        reset=any(k<=frame<end for frame in log.get('reset_frames',()))
        stable+=int(not reset and len(points)>1 and np.all(np.diff(points)==1) and
            t[points[-1]]-t[points[0]]>=995_000_000 and good[after].all())
    m['publication_precision']=dict(correct=stable,assessable=assessable,unassessable=len(release)-assessable,
        releases=len(release),value=stable/assessable if assessable else None)
    tolerance_ns=500_000 if recording_clock is None else 0
    complete=(supported_end-start+tolerance_ns>=round(horizon*1e9)) if horizon_complete is None else horizon_complete
    m['window_status']='complete_recording' if complete else 'incomplete_recording'
    reasons=[]
    if log.get('failure'):
        reasons.append('processing failure')
    if np.isinf(x).any() or np.any(np.isfinite(x).any(1)&~pub):
        reasons.append('nonfinite state')
    if not pub.any() and complete and horizon>=40:
        reasons.append('no full state over supported 40 s')
    m['hard_failure_reasons']=reasons
    m['hard_failure']=bool(reasons)
    m['tracking_failure'] = bool(len(idx) and not good.any())
    m['reference_horizons'] = {str(h):len(pairs(t,ok,h)[0]) for h in HORIZONS}
    m['leica10'] = leica_at(t,x,p,rot,ok,prism,start+10_000_000_000) if prism is not None else None
    def elapsed(stamp):
        return (int(stamp)-start)*1e-9
    def first(values):
        return elapsed(min(values)) if values else None
    links = log.get('links', [])
    m['events_s'] = {kind:first([v['end'] for v in links if v['kind']==kind])
                     for kind in ('relative_rotation','relative_pose')}
    m['events_s'].update(first_ekf_visual=first(log.get('visual_ns',[])),
        first_reset=first([t[k] for k in log.get('reset_frames',[])]),
        first_loss=first([v['ns'] for v in log.get('transitions',[]) if v['event']=='loss']),
        first_recovery=first([v['ns'] for v in log.get('transitions',[]) if v['event']=='recovered']))
    m['resets'] = len(log.get('reset_frames',[]))
    return m


def paired(t, a, b, reference):
    p, rot, ok = reference
    valid = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    dt = np.r_[np.diff(t)*1e-9,0.]
    dt[np.r_[np.diff(t)>90_000_000,False]] = 0.
    answer = {}
    for name,x in [('baseline',a),('candidate',b)]:
        scores = stats(t,x,p,rot,ok,valid)
        for h in HORIZONS:
            indices,_,_ = rel(t,x,p,rot,ok&valid,h)
            scores[str(h)]['support_s'] = float(dt[indices].sum())
        answer[name] = scores
    answer['lost_baseline_frames'] = int((ok & np.isfinite(a).all(1) & ~np.isfinite(b).all(1)).sum())
    return answer


def accuracy(a,b,common,required):
    failed, missing = [], []
    def compare(key, x,y, angle):
        if any(not entry or entry.get('available') is False or entry.get('n',1)==0 or
               any(entry.get(k) is None or not np.isfinite(entry[k]) for k in ('position_m',angle))
               for entry in (x,y)):
            missing.append(key)
        elif (y['position_m']>1.10*x['position_m']+.01 or y[angle]>1.10*x[angle]+.25):
            failed.append(key)
    for h in required:
        key=str(h)
        compare('rpe'+key,common['baseline'].get(key),common['candidate'].get(key),'rotation_deg')
    for key,x in a['fixed_anchors'].items():
        if x['available']:
            compare('anchor'+key,x,b['fixed_anchors'].get(key),'attitude_deg')
    if a['leica10'] is not None:
        if b['leica10'] is None:
            missing.append('leica10')
        elif b['leica10']['position_rmse_m']>1.1*a['leica10']['position_rmse_m']+.01:
            failed.append('leica10')
    return failed,missing


def contrast(a,b,common,required=None):
    required = [h for h in HORIZONS if a['reference_horizons'][str(h)]] if required is None else required
    failed,missing = accuracy(a,b,common,required)
    if not required:
        missing.append('reference-supported RPE')
    ta,tb = a['first_sustained_quality_s'], b['first_sustained_quality_s']
    delay = (tb-ta) if ta is not None and tb is not None else None
    r0 = common['baseline']['1']['position_m']
    r1 = common['candidate']['1']['position_m']
    return dict(delta_B=b['B']-a['B'],delta_BU=b['B_plus_U']-a['B_plus_U'],
                service_delta=b['good_published_s']-a['good_published_s'],
                precisions=[a['publication_precision']['value'],b['publication_precision']['value']],
                capped_wait_delta=b['capped_wait_s']-a['capped_wait_s'],
                delay=delay, reach_transition=[ta is not None,tb is not None],
                lost_reach=ta is not None and tb is None, both_unreached=ta is None and tb is None,
                hard=b['hard_failure'], failed_accuracy=failed, missing_accuracy=missing,
                lost_baseline_frames=common['lost_baseline_frames'],
                historical_gain=bool((delay is not None and delay<=-.5) or (
                    r0 is not None and r0>0 and r1 is not None and r1<=.90*r0)))


def flight_evidence(rows):
    """Average service deltas within flight and retain every event-level veto."""
    groups=defaultdict(list)
    for row in rows:
        groups[row['flight']].append(row)
    evidence=[]
    for flight,events in groups.items():
        scenes={r.get('scene',flight) for r in events}
        if len(scenes)!=1:
            raise ValueError('Flight assigned to multiple scenes')
        missing=set()
        failed=set()
        delays=[]
        for r in events:
            for field,errors in [('failed_accuracy',failed),('missing_accuracy',missing)]:
                if isinstance(r.get(field),(list,tuple)):
                    errors.update(r[field])
                else:
                    missing.add(field)
            missing.update(k for k in ('hard','lost_reach') if r.get(k) is None)
            if 'delay' not in r or (r['delay'] is None and r.get('reach_transition')==[True,True]):
                missing.add('delay')
            elif r['delay'] is not None:
                if np.isfinite(r['delay']):
                    delays.append(r['delay'])
                else:
                    missing.add('delay')
        bu=[r.get('delta_BU') for r in events]
        if any(v is None or not np.isfinite(v) for v in bu):
            missing.add('delta_BU')
            mean_bu=None
        else:
            mean_bu=float(np.mean(bu))
        evidence.append(dict(flight=flight,scene=scenes.pop(),delta_B=float(np.mean([r['delta_B'] for r in events])),
            delta_BU=mean_bu,lost_reach=any(r.get('lost_reach') for r in events),
            delay=max(delays,default=None),
            hard=any(r.get('hard') for r in events),
            failed_accuracy=sorted(failed),missing_accuracy=sorted(missing)))
    return evidence


def flight_summary(rows, requested, *, new=False, historical=False, min_flights=8,
                   seed=731, registration_n=None):
    evidence=flight_evidence(rows)
    deltas={r['flight']:r['delta_B'] for r in evidence}
    values = np.array(list(deltas.values()))
    n = len(values)
    mean = float(values.mean()) if n else None
    upper = None
    interval95=None
    if n>=min_flights and n>=2:
        if np.all(values==values[0]):
            sample=values[:1]
        else:
            rng=np.random.default_rng(seed)
            # Bound memory when the prospective SD implies a large registered flight count.
            batch=max(1,1_000_000//n)
            sample=np.concatenate([rng.choice(values,size=(min(batch,10000-i),n)).mean(axis=1)
                                   for i in range(0,10000,batch)])
        upper = float(np.quantile(sample,.95))
        interval95=np.quantile(sample,[.025,.975]).tolist()
    limits={r['flight']:dict(delta_BU=r['delta_BU'],loss=r['lost_reach'],
        delayed=r['delay'] is not None and r['delay']>.5+1e-9) for r in evidence}
    reasons = []
    if len(rows)!=requested or not n:
        reasons.append('incomplete requested comparisons')
    if any(r['hard'] or r['failed_accuracy'] for r in evidence):
        reasons.append('hard failure or accuracy limit')
    if any(r['missing_accuracy'] for r in evidence):
        reasons.append('required accuracy unavailable')
    if any(deltas[f]>.10+1e-9 or v['loss'] or v['delayed'] or
           (not historical and v['delta_BU'] is not None and v['delta_BU']>.10+1e-9) for f,v in limits.items()):
        reasons.append('flight service guardrail')
    if historical:
        if set(deltas)!={'MH_02_easy','MH_05_difficult'} or not any(r['historical_gain'] for r in rows):
            reasons.append('historical two-flight improvement rule')
    elif new:
        if not registration_n or n<registration_n or upper is None:
            reasons.append('insufficient preregistered independent flights')
        if mean is None or mean>-.5 or upper is None or upper>=0:
            reasons.append('new mean or one-sided bound')
    return dict(independent_flights=n, requested_comparisons=requested, assessed=len(rows),
        flight_deltas=deltas, mean=mean, median=float(np.median(values)) if n else None,
        worst_flight=max(deltas,key=deltas.get) if n else None,
        counts=dict(improved=int(sum(values<0)),equal=int(sum(values==0)),worse=int(sum(values>0))),
        one_sided_upper95=upper,two_sided_interval95=interval95,
        between_flight_sd=float(np.std(values,ddof=1)) if n>1 else None,
        reach_transitions=dict(Counter(str(r.get('reach_transition')) for r in rows)),
        flight_evidence=evidence,hard_failure_cases=sum(bool(r.get('hard')) for r in rows),
        leave_one_out={f:(sum(values)-v)/(n-1) for f,v in deltas.items()} if n>1 else {},
        limits=limits, reasons=reasons, decision=('hold' if reasons else 'eligible') if new or historical else 'development',
        planning_n=math.ceil((2.49*np.std(values,ddof=1)/.50)**2) if n>1 else None)


def holm(pvalues):
    ordered=sorted(pvalues,key=pvalues.get)
    adjusted={}
    highest=0.
    for i,key in enumerate(ordered):
        highest=max(highest,min(1.,(len(ordered)-i)*pvalues[key]))
        adjusted[key]=highest
    return adjusted


def sampled_rate(outcomes, inclusion):
    x,p=np.asarray(outcomes,float),np.asarray(inclusion,float)
    if len(p)!=len(x) or np.any((p<=0)|(p>1)):
        raise ValueError('Invalid inclusion probabilities')
    return float(np.average(x,weights=1/p)) if len(x) else None


def sample_power(scene_groups, n, missing_probability, seed=731, trials=1000):
    """Draw scenes, then whole flights within each scene, for n prospective flight slots."""
    rng=np.random.default_rng(seed)
    if n<2 or not scene_groups or any(not len(g) for g in scene_groups) or not 0<=missing_probability<=1 or trials<1:
        raise ValueError('Invalid cluster design')
    groups=[]
    full=False
    for scene,rows in enumerate(scene_groups):
        events=[]
        for i,r in enumerate(rows):
            row=r if isinstance(r,dict) else dict(delta_B=r)
            full|=any(k in row for k in ('delta_BU','hard','missing_accuracy','failed_accuracy','lost_reach','delay'))
            events.append(dict(row,flight=row.get('flight',i),scene=scene))
        groups.append(flight_evidence(events))
    joint=marginal=0
    for _ in range(trials):
        draw=[]
        while len(draw)<n:
            group=groups[rng.integers(len(groups))]
            for j in rng.integers(len(group),size=min(n-len(draw),len(group))):
                row=dict(group[j],flight=len(draw))
                if rng.random()<missing_probability:
                    row['missing_accuracy']=[*row['missing_accuracy'],'prospective reference unavailable']
                draw.append(row)
        observed=[r['delta_B'] for r in draw if 'prospective reference unavailable' not in r['missing_accuracy']]
        if len(observed)==n:
            marginal+=np.mean(observed)+norm.ppf(.95)*np.std(observed,ddof=1)/math.sqrt(n)<0
        if full:
            decision=flight_summary(draw,n,new=True,registration_n=n,seed=seed)
            joint+=decision['decision']=='eligible'
    return dict(seed=seed,trials=trials,planned_flights=n,missing_probability=missing_probability,
        delta_B_power=float(marginal/trials),joint_passes=joint if full else None,
        joint_probability=joint/trials if full else None,
        joint_status='estimated' if full else 'unavailable: delta_B only')


def prism_clock(ns,p,r,valid,ln,lp,lever):
    """Estimate timing on reference instruments alone; require independent late agreement."""
    lever=np.asarray(lever,float)
    if lever.shape!=(3,) or len(ln)<4 or len(ns)<4 or not np.all(np.diff(ln)>0):
        return None,dict(valid=False,reason='insufficient Leica support')
    predicted=p+r.apply(np.broadcast_to(lever,p.shape))
    midpoint=(ln[0]+int(ln[-1]))//2
    candidates=[]
    for shift in range(-500,501,5):
        t=ln+shift*1_000_000
        j=np.searchsorted(ns,t).clip(1,len(ns)-1)
        ok=(t>=ns[0])&(t<=ns[-1])&valid[j]&valid[j-1]&(ns[j]-ns[j-1]<=90_000_000)
        alpha=(t-ns[j-1])/(ns[j]-ns[j-1])
        q=predicted[j-1]+alpha[:,None]*(predicted[j]-predicted[j-1])
        err=np.linalg.norm(q-lp,axis=1)
        first,last=ok&(ln<midpoint),ok&(ln>=midpoint)
        if first.sum()>=2 and last.sum()>=2:
            candidates.append((float(np.sqrt(np.mean(err[first]**2))),abs(shift),shift,
                float(np.sqrt(np.mean(err[last]**2))),int(first.sum()),int(last.sum())))
    nominal=next((c for c in candidates if c[2]==0),None)
    if not candidates or nominal is None:
        return None,dict(valid=False,reason='unavailable independent clock halves')
    train,_,shift,test,n1,n2=min(candidates)
    valid=bool(abs(shift)<500 and test<.1 and test<=nominal[3])
    return ((ln+shift*1_000_000,lp,lever) if valid else None,
            dict(valid=valid,shift_ms=shift,train_rmse_m=train,test_rmse_m=test,train_n=n1,test_n=n2))
