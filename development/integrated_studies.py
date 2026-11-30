"""Post-estimation analyses. Candidate labels and search scores never enter initializer inputs."""
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize

from development.integrated import FIT,CAL,SELECT
from development.integrated_policy import HEADS,SIMPLE_READINESS
from development.integrated_recovery import FEATURES,probability,readiness_value
from development.integrated_statistics import measure


def reassignment(events,seed=731):
    """Randomize a fixed count of expansion calls within failure reason and depth-count stratum."""
    rng=np.random.default_rng(seed)
    groups=defaultdict(list)
    for e in events:
        groups[(e['flight'],e['reason'],int(e['depth_count'])//8)].append(e)
    result=defaultdict(list)
    for group in groups.values():
        count=sum(int(e['action']) for e in group)
        for idx in rng.permutation(len(group))[:count]:
            e=group[idx]
            result[e['flight']].append(e['pair_ns'])
    return dict(result)


def shadow_grid(case,s,info,images=None):
    from development.integrated_recovery import ResearchRecovery
    from development.worker import filter_runtime
    import runner
    from pathlib import Path
    config=runner.replay.config_from_trace(info['config'])
    with filter_runtime(runner,Path(case['upstream']),case['filter_variant']):
        shadow=ResearchRecovery(config,case['settings'],images,case.get('model'),case.get('reassignment',()))
        last=0
        for k,ns in enumerate(s['stamps']):
            end=np.searchsorted(s['imu_ns'],ns,'right')
            a,b=s['ptr'][k:k+2]
            shadow.observe(int(ns),s['ids'][a:b],s['z'][a:b],s['imu_ns'][last:end],s['imu'][last:end])
            last=end
    return shadow


def labels(case,s,info,reference,*,with_residuals=False):
    from development.integrated_engine import numerical,segment
    from development.integrated_statistics import rel
    shadow=shadow_grid(case,s,info)
    rows=[]
    for c in shadow.proposals:
        f=c['features']
        stratum='difficult' if f['overlap']>.6 or f['flow']<1 or f['residual']>.025 else 'routine'
        inclusion=case.get('sampling',{}).get(stratum,1.)
        rng=np.random.default_rng(np.random.SeedSequence([case['geometry_seed'],int(c['ns']),int(c['kind']=='fit')]))
        record=dict(flight=case['sequence'],ns=c['ns'],kind=c['kind'],features=f,stratum=stratum,
                    inclusion=inclusion,window_start=case['start'])
        if rng.random()>=inclusion:
            rows.append(dict(record,rotation=None,translation=None,sampled=False))
            continue
        k=int(np.searchsorted(s['stamps'],c['ns']))
        end=np.searchsorted(s['stamps'],c['ns']+2_000_000_000,'right')
        local=segment(s,k,end)
        t=local['stamps']
        seed=dict(c['seed'],kind='dynamic')
        arr,log=numerical(case,local,info,forced_seed=dict(ns=c['ns'],seed=seed))
        try:
            ref=reference(t)
        except (OSError,ValueError,IndexError,KeyError):
            ref=None
        supported=(ref is not None and t[-1]-t[0]>=1_990_000_000 and ref[2].all()
                   and np.all(np.diff(t)<=90_000_000))
        d,a=None,None
        if supported:
            idx,dist,angle=rel(t,arr['state'],*ref,1)
            consecutive=len(idx)>1 and np.all(np.diff(idx)==1) and t[idx[-1]]-t[idx[0]]>=995_000_000
            valid=consecutive and not log['reset_frames'] and not log['failure']
            a=bool(valid and (angle<=15).all())
            d=bool(a and (dist<=1).all())
        rows.append(dict(record,rotation=a,translation=d,sampled=True,failure=log['failure'],resets=log['reset_frames']))
    if not rows:
        rows.append(dict(flight=case['sequence'],kind='empty_window',window_start=case['start'],
                         rotation=None,translation=None,sampled=False,inclusion=1.))
    residuals=[dict(flight=case['sequence'],start=e['pair_ns'][0],end=e['pair_ns'][1],
                    residual=e['residual_rotvec']) for e in shadow.events if 'residual_rotvec' in e]
    return (rows,residuals) if with_residuals else rows


def weights(rows):
    # Give each flight equal mass after correcting its within-flight sampling.
    probability=np.array([r.get('inclusion',1.) for r in rows],dtype=float)
    if not len(rows) or not np.isfinite(probability).all() or np.any((probability<=0)|(probability>1)):
        raise ValueError('Invalid sample or inclusion probability')
    inverse=1/probability
    totals=defaultdict(float)
    for r,value in zip(rows,inverse):
        totals[r['flight']]+=value
    return np.array([v/totals[r['flight']]/len(totals) for r,v in zip(rows,inverse)])


def train_head(rows,head):
    x=np.array([[r['features'][k] for k in FEATURES] for r in rows])
    y=np.array([r[head] for r in rows],float)
    w=weights(rows)
    avg=np.average(x,weights=w,axis=0)
    scale=np.maximum(np.sqrt(np.average((x-avg)**2,weights=w,axis=0)),1e-5)
    x=np.c_[np.ones(len(x)),(x-avg)/scale]
    def loss(p):
        v=x@p
        return np.sum(w*(np.logaddexp(0,v)-y*v))+.02*(p[1:]@p[1:])
    fit=minimize(loss,np.zeros(x.shape[1]),method='BFGS')
    if not np.isfinite(fit.x).all() or not fit.success:
        raise ValueError('Readiness fit failed')
    return dict(mean=avg.tolist(),scale=scale.tolist(),coef=fit.x[1:].tolist(),intercept=float(fit.x[0]))


def classify(rows,model,head):
    v=np.array([probability(r['features'],model,head) for r in rows])
    y=np.array([r[head] for r in rows],int)
    w=weights(rows)
    order=np.argsort(v,kind='stable')
    _,starts=np.unique(v[order],return_index=True)
    pos=np.add.reduceat((w*y)[order],starts)
    neg=np.add.reduceat((w*(1-y))[order],starts)
    auc=float(pos@(np.cumsum(neg)-.5*neg)/(pos.sum()*neg.sum())) if pos.sum() and neg.sum() else None
    bins=[]
    for i in range(5):
        mask=np.minimum(4,(v*5).astype(int))==i
        bins.append(dict(n=int(mask.sum()),frequency=float(np.average(y[mask],weights=w[mask])) if mask.any() else None))
    return dict(brier=float(w@((v-y)**2)),auc=auc,bins=bins),v,y,w


def release_curves(rows,model):
    windows=defaultdict(list)
    for r in rows:
        windows[(r['flight'],r.get('window_start',0))].append(r)
    thresholds_by_policy=dict(elapsed=[1.,2.,3.],chain=[5,7,9],geometry=[0,1,2,3],
                              fit_rms=[-.12,-.04,-.01],probability=[.25,.5,.75,1.])
    curve=[]
    for policy,thresholds in thresholds_by_policy.items():
        def value(f):
            if policy=='probability':
                return min(probability(f,model,h)/max(1e-9,model[h]['threshold']) for h in HEADS)
            return readiness_value(policy,f)
        for threshold in thresholds:
            flight=defaultdict(list)
            for (seq,_),items in windows.items():
                valid=sorted((r for r in items if r['kind']=='validated'),key=lambda r:r['ns'])
                released=next((r for r in valid if value(r['features'])>=threshold and (policy!='probability' or
                    (r['features']['flow']>1 and r['features']['parallax']>.005 and r['features']['cells']>=3))),None)
                flight[seq].append((40. if released is None else released['features']['elapsed'],
                                    None if released is None else released['translation'],
                                    1. if released is None else released.get('inclusion',1.)))
            fractions=[]
            for events in flight.values():
                assessable=[(v,1/p) for _,v,p in events if v is not None]
                if assessable:
                    outcomes,weight=zip(*assessable)
                    fractions.append(1-np.average(outcomes,weights=weight))
            curve.append(dict(policy=policy,threshold=threshold,flights=len(flight),
                delay_s=float(np.mean([np.mean([sec for sec,_,_ in events]) for events in flight.values()])),
                assessable_flights=len(fractions),false_publication_rate=float(np.mean(fractions)) if fractions else None,
                windows=len(windows),assessable=sum(v is not None for events in flight.values() for _,v,_ in events)))
    return curve


def fit_calibrate(rows,events=()):
    unknown={r['flight'] for r in rows}-set(FIT+CAL+SELECT)
    if unknown or {e['flight'] for e in events}-set(FIT+CAL+SELECT):
        raise ValueError('Nondevelopment labels or residuals')
    keys=[(r['flight'],r.get('window_start'),r.get('ns'),r['kind']) for r in rows]
    if len(set(keys))!=len(keys):
        raise ValueError('Duplicate counterfactual label')
    result={'heads':{},'outer_folds':{},'model':{},'selection':{},'status':'insufficient'}
    from development.integrated_statistics import sampled_rate
    result['label_population']={}
    for flight in sorted({r['flight'] for r in rows}):
        flight_rows=[r for r in rows if r['flight']==flight]
        scored=[r for r in flight_rows if r['translation'] is not None]
        result['label_population'][flight]=dict(eligible=len(flight_rows),assessed=len(scored),
            weighted_success=sampled_rate([r['translation'] for r in scored],[r.get('inclusion',1.) for r in scored]))
    assessed=[r for r in rows if all(r[h] in (True,False) for h in HEADS)]
    fit=[r for r in assessed if r['flight'] in FIT]
    cal=[r for r in assessed if r['flight'] in CAL]
    select=[r for r in assessed if r['flight'] in SELECT]
    def sufficient(rs):
        return len({r['flight'] for r in rs})>=2 and all(len({r[h] for r in rs})==2 for h in HEADS)
    if not sufficient(fit) or not sufficient(cal) or not select:
        return result
    def calibrate(train,valid):
        model={h:train_head(train,h) for h in HEADS}
        for h in HEADS:
            _,raw,y,w=classify(valid,model,h)
            odds=np.log(np.clip(raw,1e-9,1-1e-9)/np.clip(1-raw,1e-9,1))
            def calibration(params):
                v=params[0]*odds+params[1]
                return w@(np.logaddexp(0,v)-y*v)+.02*((params[0]-1)**2+params[1]**2)
            fit=minimize(calibration,[1.,0.],bounds=[(.05,10.),(-8.,8.)])
            if not fit.success:
                raise ValueError('Flight-weighted probability calibration failed')
            model[h].update(calibration_slope=float(fit.x[0]),calibration_offset=float(fit.x[1]))
            _,v,y,w=classify(valid,model,h)
            # Earliest admissible threshold under a predeclared five-percent false publication rate.
            eligible=[u for u in np.unique(v) if np.sum(w[(v>=u)&(y==0)])/np.sum(w[v>=u])<=.05]
            model[h]['threshold']=float(min(eligible)) if eligible else 1.01
        return model
    model=calibrate(fit,cal)
    # Use calibration flights only. An unsupported operating point remains a hold.
    curves=release_curves([r for r in rows if r['flight'] in CAL],model)
    result['calibration_operating_points']=curves
    thresholds={}
    for policy in SIMPLE_READINESS:
        eligible=[c for c in curves if c['policy']==policy and c['assessable_flights']==len(CAL)
                  and c['false_publication_rate']<=.05]
        choice=min(eligible,key=lambda c:(c['delay_s'],c['false_publication_rate'],c['threshold']),default=None)
        thresholds[policy]=choice['threshold'] if choice else None
    model['readiness_thresholds']=thresholds
    for h in HEADS:
        result['heads'][h]=classify(select,model,h)[0]
    for f in sorted({r['flight'] for r in fit+cal+select}):
        train=[r for r in fit if r['flight']!=f]
        validation=[r for r in cal if r['flight']!=f]
        held=[r for r in fit+cal+select if r['flight']==f]
        if sufficient(train) and sufficient(validation):
            fold=calibrate(train,validation)
            result['outer_folds'][f]={h:classify(held,fold,h)[0] for h in HEADS}
        else:
            result['outer_folds'][f]=dict(status='insufficient',reason='remaining fit/calibration flights or classes')
    transitions=[]
    correlations=[]
    held_means=[]
    for f in FIT+CAL:
        ev=sorted([e for e in events if e['flight']==f],key=lambda e:e['end'])
        samples=[(a['residual'],b['residual']) for a,b in zip(ev,ev[1:]) if a['end']==b['start']]
        if not samples:
            continue
        a,b=map(np.asarray,zip(*samples))
        if f in FIT:
            transitions.extend(samples)
        else:
            correlations.append(np.mean(a*b,axis=0))
            held_means.append(b.mean(axis=0))
    if transitions:
        a,b=map(np.asarray,zip(*transitions))
        mean=a.mean(axis=0)
        scale=np.maximum(a.std(axis=0),1e-5)
        X=np.c_[np.ones(len(a)),(a-mean)/scale]
        model['residual_mean']=mean.tolist()
        model['residual_scale']=scale.tolist()
        model['residual_coef']=np.linalg.solve(X.T@X+.01*np.eye(4),X.T@((b-mean)/scale)).tolist()
        train_sign=np.sign(b.mean(axis=0))
        validated=(np.all(np.sign(held_means)==train_sign,axis=0)&np.all(np.array(correlations)>0,axis=0)
                   if len(correlations)>=2 else np.zeros(3,bool))
        model['validated_axes']=validated.tolist()
        model['sign_validated']=bool(validated.any())
    result.update(model=model,status='development_only')
    result['operating_points']=release_curves([r for r in rows if r['flight'] in SELECT],model)
    for f in SELECT:
        rs=[r for r in rows if r['flight']==f and r['kind']=='validated']
        accepts=[r for r in rs if all(probability(r['features'],model,h)>=model[h]['threshold']
                                     for h in HEADS)]
        result['selection'][f]=dict(eligible=len(rs),published=len(accepts),wrong=sum(r['translation'] is False for r in accepts),
            unassessable=sum(r['translation'] is None for r in accepts),
            first_wait_s=min((r['features']['elapsed'] for r in accepts),default=None))
    return result


def best_path(case,s,info,images,reference,max_paths,window_s):
    from development.integrated_engine import numerical
    if type(max_paths)!=int or max_paths<1 or not np.isfinite(window_s) or window_s<=0:
        raise ValueError('Invalid retrospective search budget')
    pending=[{}]
    visited=0
    best=None
    best_actions=None
    assessable=False
    trustworthy=True
    timing=dict(request_clock=info.get('request_clock_ns'),recording_clock=info.get('recording_clock_ns'),
                horizon_complete=info.get('horizon_complete'))
    while pending and visited<max_paths:
        choices=pending.pop()
        arr,log=numerical(case,s,info,images=images,overrides=choices)
        visited+=1
        # Enumerate only distinct available policies on the identical observed endpoints.
        branches=[]
        for event in log.get('recovery_events',[]):
            if 'pair_ns' not in event:
                continue
            pair=tuple(event['pair_ns'])
            if pair in choices or pair[1]-s['stamps'][0]>window_s*1e9:
                continue
            if event.get('cached_success') or event.get('features'):
                branches=['selected','hold']
                if event.get('distinct_cached'):
                    branches.append('cached')
                pending.extend(dict(choices)|{pair:b} for b in reversed(branches))
                break
        if log['failure'] is None:
            try:
                ref=reference(arr['ns'])
            except (OSError,ValueError,IndexError,KeyError):
                trustworthy=False
                continue
            metrics=measure(arr['ns'],arr['state'],ref,log,**timing)
            assessable=assessable or bool(metrics['reference_horizons']['1'] and metrics['ref_supported_s']>=2.)
            trustworthy=trustworthy and bool(ref[2].all())
            score=metrics['first_sustained_quality_s']
            if score is not None and (best is None or score<best):
                best=score
                best_actions=[[a,b,c] for (a,b),c in choices.items()]
        else:
            trustworthy=False
    baseline_case=dict(case,arm='E7',settings=dict(case['settings'],init='E7',expand=False,refinement='native'))
    baseline,baseline_log=numerical(baseline_case,s,info,images=None,overrides={})
    baseline_s=None
    if baseline_log['failure'] is None:
        try:
            ref=reference(baseline['ns'])
        except (OSError,ValueError,IndexError,KeyError):
            ref=None
        if ref is not None:
            baseline_s=measure(baseline['ns'],baseline['state'],ref,baseline_log,**timing)['first_sustained_quality_s']
    return dict(visited=visited,complete=not pending,reference_assessable=assessable and trustworthy,
                baseline_stable_at_s=baseline_s,baseline_failure=baseline_log['failure'],
                stable_gain_s=baseline_s-best if best is not None and baseline_s is not None else None,
                remaining_frontier=len(pending),window_s=window_s,
                stable_at_s=best,actions=best_actions,classification='registered upper bound'
                if not pending and assessable and trustworthy else 'best observed')
