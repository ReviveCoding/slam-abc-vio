"""Offline joins use exact request and observation times; nulls keep their denominators."""
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation


def sensor_strata(s,cfg,mode):
    end=int(s['stamps'][0])+1_000_000_000
    count=np.searchsorted(s['stamps'],end,'right')
    stop=s['ptr'][count]
    z=s['z'][:stop]
    imu=s['imu'][(s['imu_ns']>=s['stamps'][0])&(s['imu_ns']<=end)]
    both=np.isfinite(z).all(1)
    depth_proxy=np.abs(z[both,0]-z[both,2])
    _,lengths=np.unique(s['ids'][:stop],return_counts=True)
    tags=[mode]
    if len(imu) and np.quantile(np.linalg.norm(imu[:,:3],axis=1),.9)>.5:
        tags.append('fast_rotation')
    if len(z) and not both.all():
        tags.append('partial_stereo')
    if len(depth_proxy) and np.median(depth_proxy)<.01:
        tags.append('low_parallax')
    if len(lengths) and np.median(lengths)<4:
        tags.append('short_tracks')
    if np.any(np.diff(s['stamps'])>90_000_000):
        tags.append('camera_gap')
    return tags


def link_table(log,t,ref):
    pos,rot,support=ref
    index={int(ns):i for i,ns in enumerate(t)}
    details={tuple(e['pair_ns']):e for e in log.get('recovery_events',[]) if 'pair_ns' in e}
    proposals=[(e.get('fit_start'),e.get('fit_end')) for e in log.get('recovery_events',[])
               if e.get('fit_start') is not None and e.get('fit_end') is not None]
    rows=[]
    for l in log.get('links',[]):
        start,end=l['start'],l['end']
        i,j=index[start],index[end]
        event=details.get((start,end),{})
        dp=da=None
        if support[i:j+1].all() and np.all(np.diff(t[i:j+1])<=90_000_000):
            if 'q' in l:
                da=float(np.rad2deg(((rot[i].inv()*rot[j]).inv()*Rotation.from_quat(l['q'])).magnitude()))
            if 'p' in l:
                dp=float(np.linalg.norm(l['p']-rot[i].inv().apply(pos[j]-pos[i])))
        rows.append(dict(pair_ns=[start,end],kind=l['kind'],method=l.get('method'),position_m=dp,rotation_deg=da,
            included=any(a<=start and end<=b for a,b in proposals),added=event.get('added',0),
            action=event.get('action',False),reason=event.get('reason',l.get('metric_reason','normal')),
            depth_count=event.get('depth_count',0),features=event.get('features'),residual=event.get('residual_rotvec'),
            overlap=event.get('overlap'),new_area=event.get('new_area'),partition_shift=event.get('partition_shift'),
            candidates=event.get('geometry',{}).get('candidates'),samples=event.get('geometry',{}).get('sample_sha256'),
            work_ms=event.get('allocation_ms')))
    return rows


def chain_errors(links,t,ref):
    """Compose contiguous body-frame links. Keep identical absolute endpoints for pairing."""
    p,rot,ok=ref
    index={int(ns):i for i,ns in enumerate(t)}
    chain=[]
    rows=[]
    for link in links:
        a,b=link['start'],link['end']
        if link['kind']!='relative_pose' or (chain and chain[-1][0]!=a):
            chain.clear()
        if link['kind']!='relative_pose':
            continue
        if not chain:
            chain.append((a,np.zeros(3),Rotation.identity()))
        _,prev,R=chain[-1]
        pos=prev+R.apply(link['p'])
        orient=R*Rotation.from_quat(link['q'])
        chain.append((b,pos,orient))
        chain=[item for item in chain if b-item[0]<=10_010_000_000]
        for h in (5,10):
            first,origin,r0=min(chain,key=lambda item:abs(b-item[0]-h*1_000_000_000))
            if abs(b-first-h*1_000_000_000)>10_000_000:
                continue
            i,j=index[first],index[b]
            dp=da=None
            if ok[i:j+1].all() and np.all(np.diff(t[i:j+1])<=90_000_000):
                dp=float(np.linalg.norm(r0.inv().apply(pos-origin)-rot[i].inv().apply(p[j]-p[i])))
                err=(rot[i].inv()*rot[j]).inv()*r0.inv()*orient
                da=float(np.rad2deg(err.magnitude()))
            rows.append(dict(pair_ns=[first,b],horizon_s=h,position_m=dp,rotation_deg=da))
    return rows


def component_comparison(rows):
    baseline=rows[0]
    tables={}
    for r in rows:
        if 'link_rows' not in r:
            continue
        tables[r['request']['condition']]={tuple(v['pair_ns']):v for v in r['link_rows']}
    base=tables.get(baseline['request']['condition'],{})
    diffs={}
    for label,table in tables.items():
        matched=base.keys()&table.keys()
        added=[k for k in matched if table[k]['kind']=='relative_pose' and base[k]['kind']!='relative_pose']
        lost=[k for k in matched if table[k]['kind']!='relative_pose' and base[k]['kind']=='relative_pose']
        both=[k for k in matched if base[k]['kind']==table[k]['kind']=='relative_pose' and
              base[k]['position_m'] is not None and table[k]['position_m'] is not None]
        diffs[label]=dict(matched_pairs=len(matched),unmatched_pairs=len(base.keys()^table.keys()),
            added=len(added),lost=len(lost),actually_incorporated=sum(table[k]['included'] for k in added),
            added_errors=[table[k] for k in sorted(added)],large_regressions=sum(
                table[k]['position_m']>1.1*base[k]['position_m']+.01 or
                table[k]['rotation_deg']>1.1*base[k]['rotation_deg']+.25 for k in both),
            comparable_links=len(both))
    metrics={r['request']['condition']:r['metrics'] for r in rows if 'metrics' in r}
    labels=['expand0-native','expand0-depth_cov','expand1-native','expand1-depth_cov']
    interaction={}
    if set(labels)<=metrics.keys():
        for key in ('B','U','B_plus_U','first_publish_s','first_sustained_quality_s'):
            a,b,c,d=[metrics[k][key] for k in labels]
            interaction[key]=(d-c)-(b-a) if None not in (a,b,c,d) else None
    budgets={}
    for name,table in tables.items():
        budgets[name]=dict(attempts=sum(bool(e['action']) for e in table.values()),
            cpu_ms=max((e.get('work_ms') or 0 for e in table.values()),default=0))
    controls={}
    for a,b in [('matched-cached','matched-expanded'),('equal-cpu','equal-cpu-uniform'),
                ('matched-expanded','reassigned')]:
        if a not in tables or b not in tables:
            continue
        left,right=tables[a],tables[b]
        matched=[k for k in left.keys()&right.keys() if left[k]['samples'] and right[k]['samples']]
        controls[a+' vs '+b]=dict(assessable_draws=len(matched),equal_count_and_draws=sum(
            left[k]['candidates']==right[k]['candidates'] and left[k]['samples']==right[k]['samples'] for k in matched),
            delta_calls=budgets[b]['attempts']-budgets[a]['attempts'],delta_cpu_ms=budgets[b]['cpu_ms']-budgets[a]['cpu_ms'])
    accum={}
    def supported(row,h):
        return {tuple(v['pair_ns']):v for v in row.get('chain_errors',[]) if v['horizon_s']==h and v['position_m'] is not None}
    for row in rows:
        result={}
        for h in (5,10):
            left,right=supported(baseline,h),supported(row,h)
            common=sorted(left.keys()&right.keys())
            result[str(h)]=dict(n=len(common),baseline_only=len(left.keys()-right.keys()),
                candidate_only=len(right.keys()-left.keys()))
            for key in ('position_m','rotation_deg'):
                result[str(h)][key+'_rmse']=[float(np.sqrt(np.mean([m[k][key]**2 for k in common])))
                                            if common else None for m in (left,right)]
        accum[row['request']['condition']]=result
    by_name={row['request']['condition']:row for row in rows}
    for name,v in controls.items():
        a,b=name.split(' vs ')
        v['operational_compute']=matched_work(by_name[a],by_name[b])
    return dict(exact_pair_comparisons=diffs,interaction=interaction,budgets=budgets,controls=controls,
                common_chain_errors=accum)


def matched_overlap(rows):
    grouped=defaultdict(lambda:[[],[]])
    for r in rows:
        f=r.get('features')
        if f is None or r['position_m'] is None or r.get('overlap') is None:
            continue
        key=(int(r.get('candidates') or r['depth_count']),int(f['parallax']/.005),f['cells'])
        grouped[key][int(r['overlap']>=.5)].append(r)
    pairs=[]
    for low,high in grouped.values():
        for a,b in zip(low,high):
            pairs.append(dict(low=a['pair_ns'],high=b['pair_ns'],delta_position_m=b['position_m']-a['position_m'],
                              delta_rotation_deg=b['rotation_deg']-a['rotation_deg']))
    return pairs


def spread_coverage(proposals,t,ref):
    from motion import propagate
    p,r,ok=ref
    rows=[]
    for proposal in proposals:
        if not proposal.get('spread'):
            continue
        seed=dict(proposal['seed'])
        for k in ('rotation','velocity','acc_bias','gyro_bias'):
            seed[k]=np.asarray(seed[k])
        seed_rotation=Rotation.from_matrix(seed['rotation'])
        i=int(np.searchsorted(t,proposal['ns']))
        for h,(dp,da) in zip((.5,1.),proposal['spread']):
            want=t[i]+round(h*1e9)
            j=int(np.argmin(abs(t-want)))
            row=dict(ns=int(t[i]),horizon_s=h,position_bound=dp,rotation_bound=da,inside=None)
            if abs(t[j]-want)<=10_000_000 and ok[i:j+1].all() and np.all(np.diff(t[i:j+1])<=90_000_000):
                R,q,_=propagate(seed,(np.full(10,h/10),np.tile(proposal['held_imu'],(10,1))))
                d=float(np.linalg.norm(seed_rotation.inv().apply(q)-r[i].inv().apply(p[j]-p[i])))
                a=float(np.rad2deg(((r[i].inv()*r[j]).inv()*seed_rotation.inv()*Rotation.from_matrix(R)).magnitude()))
                row.update(position_error=d,rotation_error=a,inside=d<=dp and a<=da)
            rows.append(row)
    return rows


def automatic_events(log,t,x,ref,baseline=None):
    from development.integrated_statistics import rel
    # Reference-supported bad intervals for retrospective detection accounting.
    from itertools import groupby
    state=x if baseline is None else baseline
    idx,dist,angle=rel(t,state,*ref,1)
    bad=idx[(dist>1)|(angle>15)]
    unavailable=np.flatnonzero(~np.isfinite(state).all(1)&ref[2])
    first=np.flatnonzero(np.isfinite(state).all(1))
    if len(first):
        bad=np.union1d(bad,unavailable[unavailable>first[0]])
    intervals=[]
    for _,group in groupby(enumerate(bad),lambda item:item[1]-item[0]):
        segment=[k for _,k in group]
        blocks=np.split(segment,np.flatnonzero(np.diff(t[segment])>90_000_000)+1)
        intervals.extend((int(t[b[0]]),int(t[b[-1]])) for b in blocks if len(b))
    loss=[v['ns'] for v in log.get('transitions',[]) if v['event']=='loss']
    supported=set(t[idx].tolist())|set(t[unavailable].tolist())
    return dict(offline_reference_events=intervals,detected=loss,supported_epochs=len(supported),
        missed=sum(not any(a<=ns<=b for ns in loss) for a,b in intervals),
        false_triggers=sum(ns in supported and not any(a<=ns<=b for a,b in intervals) for ns in loss),
        unassessable=sum(ns not in supported for ns in loss))


def backend_outcomes(log,t,x,ref,published_cov):
    p,R,ok=ref
    from development.integrated_statistics import pairs
    valid=ok&np.isfinite(x).all(1)
    i,j=pairs(t,valid,1)
    local=[]
    for a,b in zip(i,j):
        rp=Rotation.from_quat(x[a,3:7])
        target=R[a].inv().apply(p[b]-p[a])
        e=rp.inv().apply(x[b,:3]-x[a,:3])-target
        dr=(R[a].inv()*R[b]).inv()*(rp.inv()*Rotation.from_quat(x[b,3:7]))
        local.append(dict(ns=int(t[b]),relative_position_m=float(np.linalg.norm(e)),
            yaw_deg=float(dr.as_euler('zyx',degrees=True)[0]),position_trace_m2=float(np.trace(published_cov[b,0]))
            if np.isfinite(published_cov[b,0]).all() else None))
    events=[]
    for e in log.get('zupt_decisions',[]):
        k=int(np.searchsorted(t,e['ns']))
        i0=int(np.searchsorted(t,t[k]-250_000_000))
        pattern=None
        if k<=i0 or not ok[i0:k+1].all() or np.max(np.diff(t[i0:k+1]))>90_000_000:
            speed=None
        else:
            dp=np.diff(p[i0:k+1],axis=0)
            v=dp/(np.diff(t[i0:k+1])*1e-9)[:,None]
            speed=float(np.max(np.linalg.norm(v,axis=1)))
            distance=float(np.linalg.norm(dp,axis=1).sum())
            if speed>.03 and distance>0:
                if np.linalg.norm(dp.sum(axis=0))<.35*distance:
                    pattern='return'
                elif np.linalg.norm(v.std(axis=0))<=.1*speed:
                    pattern='constant'
        label='unknown' if speed is None else 'stationary' if speed<=.03 else 'slow' if speed<=.30 else 'moving'
        applied=e.get('applied',False)
        events.append(dict(ns=e['ns'],motion=label,pattern=pattern,applied=applied,speed=speed,
            eligible=e.get('accepted',False),false_application=label in ('slow','moving') and applied,
            missed_stationary=label=='stationary' and not applied))
    reentry=[]
    for k in log.get('reset_frames',[]):
        later=next((ns for ns in log.get('visual_ns',[]) if ns>t[k]),None)
        reentry.append(None if later is None else (later-t[k])*1e-9)
    return dict(adjacent=local,zupt=events,vision_interventions=log.get('vision',[]),map_reentry_s=reentry,
        resets=log.get('resets',[]),forks=log.get('forks',[]),gate=log.get('gate_policy'),paired_updates=log.get('paired_updates'))


def matched_work(base,candidate):
    a,b=base.get('cost') or {},candidate.get('cost') or {}
    tolerance=candidate['request'].get('budget_tolerance_ms',0.)
    if any(k not in cost for cost in (a,b) for k in ('expansion_calls','expansion_cpu_ms')):
        return dict(matched=None,cpu_tolerance_ms=tolerance)
    dc=b['expansion_calls']-a['expansion_calls']
    dt=b['expansion_cpu_ms']-a['expansion_cpu_ms']
    return dict(matched=bool(b['expansion_calls']>0 and dc==0 and abs(dt)<=tolerance),delta_calls=dc,
                delta_cpu_ms=dt,cpu_tolerance_ms=tolerance)


def backend_contrast(study,a,b):
    if study=='F-gravity':
        return ((a['gravity']=='measured' and b['gravity']=='fixed' and a['zupt']==b['zupt']) or
                (a['gravity']==b['gravity'] and a['zupt']=='native' and b['zupt']!='native'))
    if a['zupt']!=b['zupt']:
        return False
    if study=='F-vision':
        return a['visual']=='full' or (a['visual'] in ('matched','half') and b['visual']=='direction')
    if study=='F-reset':
        return a['reset']=='original' or (a['reset']=='preserve_clear' and b['reset']=='preserve_map')
    factors=(a['weight'],a['gate']),(b['weight'],b['gate'])
    return factors[0]==('native','native') or factors in (
        (('quality','native'),('quality','quality')), (('native','quality'),('quality','quality')),
        (('global','native'),('quality','native')), (('global','global'),('quality','quality')))


def selection_anchor(c):
    study,name=c['study'],c['condition']
    if study=='B':
        return 'E7'
    if study=='C':
        return 'expand0-native'
    if study=='D':
        if name.startswith('residual-'):
            return 'residual-zero'
        if name.startswith('flow-'):
            return 'flow-raw'
        return 'shadow'
    if study=='E' and name in ('automatic-targeted','automatic-every','automatic-none','automatic-uniform'):
        return 'E7-normal'
    if c['settings']['zupt']=='fixed':
        return None   # schedule recorded from a completed baseline
    return {'F-reset':'original-native','F-vision':'full-native','F-noise':'native-native-native',
            'F-gravity':'fixed-native' if c['settings']['gravity']=='fixed' else None}.get(study)


def select_candidate(scorecards):
    from development.integrated import SELECT,fingerprint
    from development.integrated_policy import model_for,InputRejected,BACKEND_SETTINGS,initialization_settings
    candidates=defaultdict(dict)
    for card in scorecards:
        files=card.get('provenance',{}).get('source_sha256')
        source=fingerprint(files) if files else None
        for row in card['cases']:
            c=row['request']
            if c['sequence'] not in SELECT or c['split']!='selection' or c['role']!='development':
                continue
            anchor=selection_anchor(c)
            if not anchor or c['condition'] in (anchor,'E7','matched-native','matched-fixed','half-fixed','half-native') or c['settings']['allocation']=='reassigned' or (
                    c['study'] in ('C','D') and c['condition']=='depth_consensus'):
                continue
            config=fingerprint({k:c.get(k) for k in ('settings','model','model_file','allocation_file',
                                                       'geometry_seed','frontend_seed','start','duration','budget_tolerance_ms')})
            key=(c['study'],c['condition'],c['filter_variant'],source,config)
            # A second result for one event cannot supply independent evidence.
            trials=candidates[key]
            if c['sequence'] in trials:
                raise ValueError('Duplicate policy-selection flight and configuration')
            trials[c['sequence']]=row
    ranked=[]
    for (study,name,backend,source,config),trials in candidates.items():
        rows=list(trials.values())
        deltas=[]
        reasons=[]
        binding=None
        if set(trials)!=set(SELECT) or not source:
            reasons.append('missing selected flight or source fingerprint')
        for r in rows:
            c=r['request']
            try:
                _,binding=model_for(c)
                if binding!=r.get('calibrated_policy'):
                    reasons.append('scored calibration differs from registered policy')
            except InputRejected as why:
                reasons.append(str(why))
            pairs=r.get('comparisons',{})
            anchor=selection_anchor(c)
            names=[anchor]
            if study in ('C','D'):
                names.extend(('depth_consensus','E7'))
            for base in names:
                match=pairs.get(base+' -> '+name)
                if not match or r.get('status')!='complete' or r.get('score_status')!='scored':
                    reasons.append('unavailable comparison')
                    continue
                d=match['contrast']
                if (d['hard'] or d['failed_accuracy'] or d['missing_accuracy'] or d['lost_reach'] or
                    d['delta_BU']>.1 or d['delta_B']>.1 or (d['delay'] or 0)>.5):
                    reasons.append('service or accuracy guardrail')
                if study.startswith('F-') and not match['initial_filter_equal']:
                    reasons.append('different initial filter')
                if base==names[-1]:
                    deltas.append(d['delta_B'])
                if study=='D' and base==anchor:
                    a,b=d['precisions']
                    wait=d['capped_wait_delta']
                    if a is None or b is None or not (b>=a and wait<0 or b>a and wait<=0):
                        reasons.append('release precision or delay')
            if study=='E' and name=='automatic-targeted':
                for label in ('automatic-uniform','automatic-reassigned'):
                    control=pairs.get(label+' -> '+name,{})
                    if (not control.get('compute',{}).get('matched') or
                        control.get('contrast',{}).get('delta_B',0.)>=0):
                        reasons.append('equal-work allocation benefit unconfirmed')
            if study=='E':
                events=r.get('automatic',{})
                if (c['duration'] is not None or not events.get('supported_epochs') or
                    events.get('false_triggers') or events.get('unassessable')):
                    reasons.append('unassessed or false automatic triggers')
        value=float(np.mean(deltas)) if len(deltas)==len(SELECT) else None
        ranked.append(dict(study=study,condition=name,backend=backend,source_sha256=source,configuration=config,
            flights=len(trials),mean_delta_B=value,reasons=sorted(set(reasons)),
            eligible=not reasons and value is not None and value<0,settings=rows[0]['request']['settings'],
            calibrated_policy=binding,model_file=rows[0]['request'].get('model_file')))
    ranked.sort(key=lambda r:(r['mean_delta_B'] is None,r['mean_delta_B'],r['condition']))
    cohorts={(r['backend'],r['source_sha256']) for r in ranked}
    if len(cohorts)>1:
        raise ValueError('Select one backend and source version at a time')
    def first(studies):
        return next((r for r in ranked if r['eligible'] and r['study'] in studies),{})
    init=first(('B','C','D'))
    auto=first(('E',))
    filt=first(('F-reset','F-vision','F-noise','F-gravity'))
    return dict(comparisons=ranked,selected_initialization=initialization_settings(init.get('settings',{})) or None,
        selected_calibration=init.get('calibrated_policy'),model_file=init.get('model_file'),
        selected_automatic=auto.get('settings'),
        selected_backend={k:v for k,v in filt.get('settings',{}).items() if k in BACKEND_SETTINGS} or None,
        role='development')
