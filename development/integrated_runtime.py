"""Explicit execution only. Each real case runs in a fresh process."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import subprocess
import time

from development.contracts import InputRejected,check_variance,registered_input
from development.integrated import HISTORY, fingerprint, worker
from development.launch import ROOT,collect_provenance,read_json,run_batch,summarize,write_once


def bootstrap():
    p=str(ROOT/'G9_VIO_E8')
    if p not in sys.path:
        sys.path.insert(0,p)
    import freeze
    freeze.verify()
    import runner
    import cv2
    cv2.setNumThreads(1)
    return runner


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):
    import numpy as np
    def native(v):
        if isinstance(v,np.ndarray):
            return v.tolist()
        if isinstance(v,np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    write_once(path,json.loads(json.dumps(value,default=native,allow_nan=False)))


def pilot_audit():
    folder=ROOT/HISTORY
    request,score,verify=(read_json(folder/(name+'.json')) for name in ('requested','scores','verification'))
    ids=[c['id'] for c in request['cases']]
    from development.restart_pilot import seed_key
    if Counter(ids)!=Counter(r['id'] for r in score['cases']) or Counter(ids)!=Counter(r['id'] for r in verify['cases']):
        raise ValueError('Missing or duplicated historical case')
    if not all(r['seed_exact'] and r['decisions_exact'] for r in verify['cases']):
        raise ValueError('Individual historical replay mismatch')
    by_id={r['id']:r for r in request['cases']}
    owners=set()
    for row in score['cases']:
        if row['score_status']!='scored' or row['request']!=by_id[row['id']]:
            raise ValueError('Historical scores disagree with request')
        m=row['metrics']
        service=sum(m[k] for k in ('no_output_s','bad_published_s','good_published_s','published_unscored_s'))
        if abs(service+m['camera_gap_s']-m['span_s'])>1e-6:
            raise ValueError('Historical service clock mismatch')
        owners.add(row['trajectory_owner'])
        for h in ('1','5','10','20'):
            if row['paired']['E7'][h]['n']!=row['paired']['condition'][h]['n']:
                raise ValueError('Historical paired denominator mismatch')
        owner=read_json(folder/'cases'/row['trajectory_owner']/'run.json')
        log=read_json(folder/'cases'/row['id']/'run.json')
        if row['trajectory_owner'] not in by_id or any(by_id[row['trajectory_owner']][k]!=row['request'][k]
                for k in ('sequence','cache','upstream','filter_variant','restart','start','duration')):
            raise ValueError('Historical source request mismatch')
        if (owner['failure'] or log['failure'] or any(owner['arm'][k]!=v for k,v in log['arm'].items() if k!='init')
                or owner['input_sha256']!=log['input_sha256'] or owner['initialization'] is None or
                seed_key(owner['initialization'])!=seed_key(log['initialization'])):
            raise ValueError('Historical reuse provenance mismatch')
    flights=sorted({c['sequence'] for c in request['cases']})
    if (len(flights)!=3 or len(set(ids))!=15 or len(owners)!=5 or set(ids)!={r['id'] for r in verify['cases']}
            or not verify['all_final_seeds_and_decisions_exact'] or not all(verify['independent_full_replay']['exact'].values())):
        raise ValueError('Unexpected historical denominator or seed comparison')
    return dict(requested=len(ids),flights=flights,unique_trajectories=len(owners),owners=sorted(owners),
                source_sha256={p.name:digest(p) for p in (folder/'requested.json',folder/'scores.json',folder/'verification.json')},
                historical=True,e8_whole_flight_rule=read_json(ROOT/'G9_VIO_E8/decision.json')['decision'])


class EmptyEvaluationWindow(InputRejected):
    def __init__(self,start,end,origin,last):
        super().__init__('No camera observations in the requested evaluation window')
        supported=max(start,min(last,end))
        self.window=dict(request_clock_ns=[start,end],recording_clock_ns=[origin,last],observed_clock_ns=None,
            horizon_complete=last>=end,unsupported_clock_ns=[supported,end] if supported<end else None,
            window_status='complete_recording' if end<=last else 'incomplete_recording',
            recording_shortfall_s=(end-supported)*1e-9,camera_gap_s=(supported-start)*1e-9,
            no_output_s=0.,bad_published_s=0.,good_published_s=0.,U=0.,B=0.,B_plus_U=0.)


def read_sensors(case):
    import numpy as np
    from development.integrated_engine import segment
    runner=bootstrap()
    path=Path(case['cache'])
    if digest(path.with_suffix('.json'))!=case['sidecar_sha256']:
        raise InputRejected('Sidecar checksum changed')
    info=(registered_input(path) if case['role']=='development' else read_json(path.with_suffix('.json')))
    if info['sequence']!=case['sequence'] or info['track_sha256']!=case['input_sha256'] or info['seed']!=case['frontend_seed']:
        raise InputRejected('Unregistered sequence, seed or input')
    try:
        data,verified=runner.e7.load_sensors(path)
    except (ValueError,KeyError,OSError) as why:
        raise InputRejected('Invalid sensor cache: '+str(why)) from why
    if info!=verified:
        raise InputRejected('Metadata changed during sensor verification')
    check_variance(info['config']['observation_noise'])
    t=data['stamps']
    if t.dtype.kind not in 'iu' or data['imu_ns'].dtype.kind not in 'iu':
        raise InputRejected('Camera and IMU clocks must be integer nanoseconds')
    origin,last=map(int,t[[0,-1]])
    start=origin+round(case['start']*1e9)
    end=max(start,last) if case['duration'] is None else start+round(case['duration']*1e9)
    first,stop=np.searchsorted(t,start),np.searchsorted(t,end,'right')
    if first>=stop:
        raise EmptyEvaluationWindow(start,end,origin,last)
    sensors=segment(data,first,stop)
    return sensors,dict(info,request_clock_ns=[start,end],recording_clock_ns=[origin,last],
                        horizon_complete=end<=last)


def reference_for(case,t):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scoring import reference,clock,VICON_SHIFT_MS
    cache=Path(case['cache'])
    name=case['sequence']
    if case['role']=='confirmation':
        from development.integrated_external import checked
        path=checked(case['registration']['reference'])
        with np.load(path,allow_pickle=False) as data:
            ns=data['camera_ns']
            if ns.ndim!=1 or ns.dtype.kind not in 'iu' or np.any(np.diff(ns)<=0):
                raise InputRejected('Invalid registered reference clock')
            if not len(ns):
                return (np.zeros((len(t),3)),Rotation.identity(len(t)),np.zeros(len(t),bool)),None,dict(unavailable=True)
            def load_member(key, shape):
                array = data[key]
                if array.shape != shape:
                    raise InputRejected('Invalid registered reference layout')
                return array
            p = load_member('body_position_m', (len(ns), 3))
            q = load_member('body_q_xyzw', (len(ns), 4))
            valid = load_member('valid', (len(ns),)).astype(bool)
            i=np.searchsorted(ns,t).clip(0,len(ns)-1)
            valid &= np.isfinite(q).all(1)&(np.linalg.norm(q,axis=1)>1e-9)&np.isfinite(p).all(1)
            q[~valid]=[0,0,0,1]
            ref=(p[i],Rotation.from_quat(q[i]),valid[i]&(ns[i]==t))
        prism=None
        clock_info=dict(source='preregistered exact camera clock')
        if case['registration'].get('leica'):
            from development.integrated_statistics import prism_clock
            with np.load(checked(case['registration']['leica']),allow_pickle=False) as data:
                prism,clock_info=prism_clock(ns,p,Rotation.from_quat(q),valid,data['ns'],data['position_m'],data['lever_body_m'])
        return ref,prism,clock_info
    if name.startswith('MH'):
        ref=reference(cache,t,'fused')
        try:
            prism,clk=clock(cache)
        except (ValueError,IndexError,KeyError,TypeError) as why:
            prism,clk=None,dict(valid=False,reason=str(why))
        return ref,prism if clk['valid'] else None,clk
    p,r,ok=reference(cache,t+VICON_SHIFT_MS[name]*1_000_000)
    return (p,r,ok&reference(cache,t)[2]&reference(cache,t,'fused')[2]),None,dict(vicon_shift_ms=VICON_SHIFT_MS[name])


def resources_for(case):
    from development.integrated_external import checked
    from development.integrated_geometry import RawLeft
    from development.integrated_policy import model_for
    cfg=case['settings']
    if case['arm']=='openvins':
        spec=case.get('openvins',{})
        assets=[spec.get('executable'),spec.get('calibration'),case['resources'].get('raw')]
        if (any(not item or not Path(item['path']).is_file() for item in assets) or
                spec.get('calibration_sidecar_sha256')!=case['sidecar_sha256']):
            raise InputRejected('Missing registered OpenVINS binary, raw input or calibration binding')
    model,binding=model_for(case)
    if binding:
        case['calibrated_policy']=binding
    if cfg['mode']=='normal' or cfg['init']!='research':
        return None
    if model is not None:
        case['model']=model
    if 'allocation_file' in case:
        case['reassignment']=read_json(checked(case['allocation_file']))['reassignment'].get(case['sequence'],[])
    if cfg['allocation']=='reassigned' and 'reassignment' not in case:
        raise InputRejected('Missing registered action permutation')
    if not cfg['expand'] or cfg['allocation']=='none':
        return None
    asset=case['resources'].get('raw')
    if not asset or asset['sha256']!=case['archive_sha256']:
        raise InputRejected('Missing registered raw stereo archive')
    return RawLeft(checked(asset))


def schedule_for(stage,case,grid):
    import numpy as np
    if case['settings']['zupt']!='fixed':
        return [],None
    output=stage.parent.parent
    rows=summarize(output)['cases']
    def matches(row):
        c=row['request']
        if (row['status']!='complete' or c['sequence']!=case['sequence'] or c['start']!=case['start']
            or c['duration']!=case['duration'] or c['input_sha256']!=case['input_sha256']
            or c['settings']['init']!=case['settings']['init'] or c['filter_variant']!=case['filter_variant']):
            return False
        return all(c['settings'][k]==v for k,v in dict(zupt='native',weight='native',gate='native',visual='full',
            reset='original',gravity='measured' if case['study']=='F-gravity' else case['settings']['gravity']).items())
    provider=next((r for r in rows if matches(r)),None)
    if provider is None:
        raise InputRejected('Baseline A schedule missing')
    folder=output/'cases'/provider['id']
    with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
        if not np.array_equal(data['ns'],grid):
            raise InputRejected('Fixed schedule clock mismatch')
    log=read_json(folder/'run.json')
    frames=log['zupt_frames']
    if frames!=sorted(set(frames)) or any(type(i)!=int or i<0 or i>=len(grid) for i in frames):
        raise InputRejected('Invalid fixed schedule')
    initial=log.get('initial_filter')
    return frames,dict(id=provider['id'],sha256=digest(folder/'run.json'),initial_sha256=fingerprint(initial))


def run_case(stage,loader=read_sensors,reference=reference_for):
    import numpy as np
    from development.integrated_engine import camera_grid,numerical
    from development.integrated_external import external
    case=read_json(stage/'request.json')
    images=None
    phase='input'
    try:
        bootstrap()
        tick=time.perf_counter()
        images=resources_for(case)
        sensors,info=loader(case)
        fixed,source=schedule_for(stage,case,sensors['stamps'])
        preparation_s=time.perf_counter()-tick
        save(stage/'input.json',dict(case_id=case['id'],sequence=case['sequence'],cache=case['cache'],
            input_sha256=case['input_sha256'],sidecar_sha256=case['sidecar_sha256'],arm=case['settings'],
            setting_sha256=fingerprint(case['settings']),backend=case['filter_variant'],frontend_seed=info['seed'],
            geometry_seed=case['geometry_seed'],schedule_source=source,source=case['upstream'],
            calibrated_policy=case.get('calibrated_policy'),
            horizon_complete=info.get('horizon_complete',case['duration'] is None or
                int(sensors['stamps'][-1]-sensors['stamps'][0])+500_000>=round(case['duration']*1e9)),
            request_clock_ns=info.get('request_clock_ns',sensors['stamps'][[0,-1]]),
            observed_clock_ns=sensors['stamps'][[0,-1]],recording_clock_ns=info.get('recording_clock_ns'),
            effective_grid_sha256=hashlib.sha256(camera_grid(sensors['stamps'],case.get('injection')).tobytes()).hexdigest(),
            camera_grid_sha256=hashlib.sha256(sensors['stamps'].tobytes()).hexdigest()))
        phase='estimation'
        # Reference resources, request end coverage and offline scoring roles stay outside the estimator.
        online_info={k:info[k] for k in ('config','seed','sequence','track_sha256','sensors') if k in info}
        online_case={k:case[k] for k in ('settings','upstream','filter_variant','study','geometry_seed','model',
            'reassignment','injection','openvins','followup','archive_sha256','sidecar_sha256','timeout_s') if k in case}
        if case['arm']=='openvins':
            if 'openvins' not in case:
                raise InputRejected('No registered OpenVINS executable/bridge')
            online_case['resources']={'raw':case['resources']['raw']}
            arr,log=external(online_case,stage,sensors,online_info)
        else:
            arr,log=numerical(online_case,sensors,online_info,fixed=fixed,images=images)
        if source and source['initial_sha256']!=fingerprint(log.get('initial_filter')):
            raise InputRejected('Fixed-schedule comparison started from a different filter state')
        log.update(id=case['id'],sequence=case['sequence'],arm_name=case['arm'],settings=case['settings'],
                   filter_variant=case['filter_variant'],input_sha256=case['input_sha256'],
                   offset_s=case['start'],duration_s=case['duration'])
        phase='publication'
        from development.integrated_diagnostics import sensor_strata
        log['sensor_strata']=sensor_strata(sensors,info['config'],case['settings']['mode'])
        log['input_preparation_s']=preparation_s
        with (stage/'trajectory.npz').open('xb') as f:
            np.savez_compressed(f,**arr)
        save(stage/'run.json',log)
        if case['study'] in ('C','C-controls') and case['settings']['init']=='research':
            from development.integrated_studies import shadow_grid
            shadow=shadow_grid(case,sensors,info,images)
            save(stage/'time-pairs.json',dict(links=shadow.links,recovery_events=shadow.events,
                                             operational_cost=False))
        if not log['failure'] and case['study'] in ('labels','upper'):
            from development.integrated_studies import labels,best_path
            get_ref=lambda t:reference(case,t)[0]
            if case['study']=='labels':
                targets,residuals=labels(case,sensors,info,get_ref,with_residuals=True)
                save(stage/'labels.json',targets)
                save(stage/'residuals.json',residuals)
            else:
                save(stage/'upper.json',best_path(case,sensors,info,images,get_ref,
                    case.get('max_paths',128),case.get('window_s',4.1)))
        return int(bool(log['failure']))
    except EmptyEvaluationWindow as exc:
        write_once(stage/'rejection.json',dict(reason=str(exc),evaluation_window=exc.window))
        return 2
    except (InputRejected,FileNotFoundError) as exc:
        write_once(stage/'rejection.json',dict(reason=str(exc)))
        return 2
    except Exception as exc:
        write_once(stage/'failure.json',dict(phase=phase,type=type(exc).__name__,detail=str(exc)))
        return 1
    finally:
        if images is not None:
            images.close()


def score(output,reference=reference_for):
    bootstrap()
    import numpy as np
    from scipy.spatial.transform import Rotation
    from development.integrated_statistics import measure,paired,contrast,flight_summary
    from scoring import link_metrics
    from development.integrated_diagnostics import link_table,chain_errors,component_comparison,matched_overlap,backend_outcomes,automatic_events,spread_coverage
    ledger=summarize(output)
    ledger['provenance']=read_json(output/'requested.json').get('provenance',{})
    cache={}
    groups=defaultdict(list)
    for row in ledger['cases']:
        c=row['request']
        groups[(c['sequence'],c['start'],c['duration'],c.get('window_id',0))].append(row)
        row['score_status']='unscored'
        row['historical_quality_training']=bool(c.get('historical_quality_fit') and
            (c['settings']['weight']!='native' or c['settings']['gate']!='native'))
        if not row.get('published'):
            continue
        folder=output/'cases'/row['id']
        accounting=row.copy()
        try:
            log=read_json(folder/'run.json')
            inp=read_json(folder/'input.json')
            if read_json(folder/'request.json')!=c or log['id']!=c['id'] or log['input_sha256']!=c['input_sha256'] or inp['setting_sha256']!=fingerprint(c['settings']):
                raise ValueError('Run/config fingerprint mismatch')
            with np.load(folder/'trajectory.npz',allow_pickle=False) as data:
                t,x=data['ns'],data['state']
                cov=data['cov_pv_at_publish']
            grid_hash=inp.get('effective_grid_sha256',inp['camera_grid_sha256'])
            if hashlib.sha256(t.tobytes()).hexdigest()!=grid_hash:
                raise ValueError('Camera clock fingerprint mismatch')
            key=(c['sequence'],c['input_sha256'],fingerprint(c.get('registration',{})),t.tobytes())
            if key not in cache:
                try:
                    cache[key]=reference(c,t)
                except InputRejected:
                    raise
                except (OSError,ValueError,KeyError,IndexError,TypeError) as why:
                    cache[key]=((np.zeros((len(t),3)),Rotation.identity(len(t)),np.zeros(len(t),bool)),
                                None,dict(unavailable=True,reason=str(why)))
            ref,prism,clock=cache[key]
            bounds=inp.get('request_clock_ns',[int(t[0]),int(t[-1])])
            m=measure(t,x,ref,log,horizon=c['duration'] or (bounds[1]-bounds[0])*1e-9,prism=prism,
                      horizon_complete=inp.get('horizon_complete'),request_clock=bounds,
                      recording_clock=inp.get('recording_clock_ns'))
            row.update(score_status='scored',calibrated_policy=inp.get('calibrated_policy'),
                horizon_complete=inp.get('horizon_complete'),metrics=m,clock=clock,links=link_metrics(log['links'],t,x,*ref),
                winner=log.get('winner'),cost=log.get('cost'),published_count=log['published'],
                failure={k:v for k,v in (log.get('failure') or {}).items() if k!='trace'} or None,
                funnel=dict(pnp_attempts=sum(bool(v.get('pnp_attempt')) for v in log.get('recovery_events',[])),
                    proposals=sum(v.get('choice')=='await_fresh_metric_interval' for v in log.get('recovery_events',[])),
                    validation_rejects=sum('validation_rejected' in v or v.get('validation_displacement_m',0)>.075
                        or v.get('validation_rotation_deg',0)>2 for v in log.get('recovery_events',[])),
                    sustained=int(not m['unreached'])))
            row['_data']=(t,x,ref)
            row['initial_filter_sha256']=fingerprint(log['initial_filter']) if log.get('initial_filter') else None
            mask=(t-bounds[0]<=1_000_000_000)&ref[2]
            supported=np.flatnonzero(mask)
            motion='unassessable_motion'
            if len(supported)>1 and t[supported[-1]]-t[supported[0]]>=.8e9 and np.max(np.diff(t[supported]))<=90_000_000:
                speed=np.linalg.norm(np.diff(ref[0][supported],axis=0),axis=1)/(np.diff(t[supported])*1e-9)
                motion='stationary' if np.quantile(speed,.9)<=.1 else 'moving'
            row['strata']=log.get('sensor_strata',[])+[motion]
            row['link_rows']=link_table(log,t,ref)
            if c['study'] in ('C','C-controls') and c['settings']['init']=='research':
                timed=read_json(folder/'time-pairs.json')
                operational={tuple(r['pair_ns']) for r in row['link_rows'] if r['included']}
                row['link_rows']=link_table(timed,t,ref)
                row['chain_errors']=chain_errors(timed['links'],t,ref)
                for item in row['link_rows']:
                    item['included']=tuple(item['pair_ns']) in operational
            row['matched_overlap']=matched_overlap(row['link_rows'])
            row['empirical_spread_coverage']=spread_coverage(log.get('proposals',[]),t,ref)
            length=longest=0
            prev=None
            for link in log['links']:
                length=(length+1 if link['start']==prev else 1) if link['kind']=='relative_pose' else 0
                longest=max(length,longest)
                prev=link['end']
            row['funnel'].update(metric_links=sum(l['kind']=='relative_pose' for l in log['links']),
                metric_chain=longest,pnp_links=sum(l.get('method')=='pnp' for l in log['links']),
                stereo_failures=dict(Counter(e['stereo_failure'] for e in log.get('recovery_events',[]) if 'stereo_failure' in e)),
                e7_preemption=int(log.get('winner')=='E7'),published=int(bool(log['published'])))
            if c['study'].startswith('F-'):
                row['backend_outcomes']=backend_outcomes(log,t,x,ref,cov)
            if c['study'].startswith('E') or c.get('event_mode')=='automatic':
                row['_automatic']=log
            if c['study']=='upper':
                row['upper']=read_json(folder/'upper.json')
        except (OSError,ValueError,KeyError,TypeError,IndexError,ArithmeticError) as exc:
            row.clear()
            row.update(accounting,score_status='invalid',score_error=str(exc))
    comparisons=defaultdict(list)
    requested=Counter()
    statuses=defaultdict(Counter)
    ledger['components']=[]
    for (flight,_,_,_),rows in groups.items():
        if rows[0]['request']['study'].startswith('C'):
            ledger['components'].append(dict(flight=flight,**component_comparison(rows)))
        for row in rows:
            if '_automatic' in row and '_data' in row:
                t,x,ref=row['_data']
                baseline=rows[0].get('_data')
                log=row.pop('_automatic')
                if baseline is not None and rows[0]['status']=='complete' and np.array_equal(t,baseline[0]):
                    row['automatic']=automatic_events(log,t,x,ref,baseline[1])
        controls=[rows[0]]
        if rows[0]['request']['study']=='G':
            controls=rows[:2]
        study=rows[0]['request']['study']
        if study in ('C','D'):
            labels={'C':{'E7','depth_consensus','expand0-native'},'D':{'E7','depth_consensus','shadow','residual-zero','flow-raw'}}[study]
            controls=[r for r in rows if r['request']['condition'] in labels]
        elif study in ('E','E-injection'):
            controls=[r for r in rows if r['request']['condition'] in ('E7-normal','automatic-uniform','automatic-reassigned')]
        elif study=='F-cross':
            controls=rows[:3]
        elif study in ('F-vision','F-reset','F-noise','F-gravity'):
            controls=rows
        for base in controls:
            for r in rows:
                if r is base:
                    continue
                if study in ('F-vision','F-reset','F-noise','F-gravity'):
                    from development.integrated_diagnostics import backend_contrast
                    if not backend_contrast(study,base['request']['settings'],r['request']['settings']):
                        continue
                name=base['request']['condition']+' -> '+r['request']['condition']
                if 'event_mode' in base['request']:
                    name=base['request']['event_mode']+' '+name
                if base.get('historical_quality_training') or r.get('historical_quality_training'):
                    continue
                requested[name]+=1
                statuses[name][base['status']+' -> '+r['status']]+=1
                if '_data' not in r or '_data' not in base:
                    continue
                t,x,ref=base['_data']
                if not np.array_equal(t,r['_data'][0]):
                    continue
                if any(base['request'].get(k)!=r['request'].get(k) for k in
                        ('filter_variant','input_sha256','sidecar_sha256','frontend_seed','geometry_seed','registration')):
                    continue
                pair=paired(t,x,r['_data'][1],ref)
                d=contrast(base['metrics'],r['metrics'],pair)
                if not all(v.get('horizon_complete') for v in (base,r)):
                    d['missing_accuracy'].append('requested horizon unsupported')
                if base['status'] not in ('complete','deferred'):
                    d['missing_accuracy'].append('incomplete baseline')
                if r['status']=='failed':
                    d['hard']=True
                r.setdefault('comparisons',{})[name]=dict(common=pair,contrast=d)
                if study in ('E','E-injection'):
                    from development.integrated_diagnostics import matched_work
                    r['comparisons'][name]['compute']=matched_work(base,r)
                r['comparisons'][name]['state_arrays_equal']=bool(all(v['status']=='complete' and v.get('horizon_complete') for v in (base,r)) and
                    np.isfinite(x).all(1).any() and np.array_equal(x,r['_data'][1],equal_nan=True))
                r['comparisons'][name]['initial_filter_equal']=bool(base['initial_filter_sha256'] and
                    r['initial_filter_sha256']==base['initial_filter_sha256'])
                comparisons[name].append(dict(d,flight=flight,scene=r['request'].get('registration',{}).get('scene',flight.split('_')[0]),
                    strata=r['strata']))
        if study=='F-cross' and len(rows)==4 and all(r.get('score_status')=='scored' and r['status']=='complete' and r.get('horizon_complete') for r in rows):
            values=[r['metrics']['B'] for r in rows]
            ledger['components'].append(dict(flight=flight,backend_by_initialization_delta_B=
                (values[3]-values[2])-(values[1]-values[0])))
    for r in ledger['cases']:
        r.pop('_data',None)
    ledger['flight_comparisons']={n:flight_summary(comparisons[n],v,new=n=='restart E7 -> selected',
        registration_n=ledger['cases'][0]['request'].get('registration',{}).get('planned_flights')) for n,v in requested.items()}
    for name,summary in ledger['flight_comparisons'].items():
        summary['requested_status_pairs']=dict(statuses[name])
        summary['unassessed']=requested[name]-summary['assessed']
    ledger['score_counts']=dict(Counter(r['score_status'] for r in ledger['cases']))
    for name,group in comparisons.items():
        summary=ledger['flight_comparisons'][name]
        def grouped(key):
            buckets=defaultdict(lambda:defaultdict(list))
            for r in group:
                for v in (r[key] if key=='strata' else [r[key]]):
                    buckets[v][r['flight']].append(r['delta_B'])
            return {k:dict(flights=len(g),mean_delta_B=float(np.mean([np.mean(x) for x in g.values()])))
                    for k,g in buckets.items()}
        summary.update(scenes=grouped('scene'),strata=grouped('strata'))
        if name.startswith('normal E7 ->'):
            matched=[r['comparisons'][name] for r in ledger['cases'] if name in r.get('comparisons',{})]
            summary['decision']='exact parity' if len(matched)==requested[name] and all(
                item['state_arrays_equal'] for item in matched) else 'hold'
        if name.startswith('automatic E7 ->'):
            # This is a full-flight safety comparison, not the moving-restart efficacy claim.
            applicable=[r for r in ledger['cases'] if name in r.get('comparisons',{})]
            if len(applicable)!=requested[name] or any('automatic' not in r or r['request']['duration'] is not None
                    or not r['automatic']['supported_epochs'] or r['automatic']['unassessable'] for r in applicable):
                summary['decision']='hold'
            else:
                false=sum(r['automatic']['false_triggers'] for r in applicable)
                summary.update(false_triggers=false,decision='hold' if false or summary['reasons'] else 'eligible for automatic review')
    return ledger


def opportunity_key(c):
    return tuple(c.get(k) for k in ('sequence','role','event_mode','start','duration','window_id','input_sha256',
        'archive_sha256','sidecar_sha256','filter_variant','frontend_seed','geometry_seed'))


def registered_opportunities(asset,source):
    from development.integrated_external import checked
    oracle={}
    if asset:
        card=read_json(checked(asset))
        if card.get('provenance',{}).get('source_sha256')!=source:
            raise InputRejected('Upper-bound scores have different source provenance')
        for r in card['cases']:
            c=r['request']
            if c['study']=='upper' and r['status']=='complete' and r['score_status']=='scored' and 'upper' in r:
                key=opportunity_key(c)
                if key in oracle:
                    raise InputRejected('Duplicate retrospective opportunity')
                oracle[key]=r['upper']
    return oracle


def execute(manifest,output,resources,*,case_worker=worker,reference=reference_for):
    if manifest.get('unavailable'):
        raise InputRejected('; '.join(manifest['unavailable']))
    output=Path(output).absolute()
    if os.path.lexists(output):
        raise FileExistsError(output)
    provenance=collect_provenance()
    cpuinfo=Path('/proc/cpuinfo')
    cpu=next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
              if line.startswith('model name')),platform.machine()) if cpuinfo.exists() else platform.machine()
    provenance.update(threads=1,gpu=False,processor=platform.processor(),plan_sha256=fingerprint(manifest),
        cpu_model=cpu,upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'stereo_msckf',text=True).strip(),
        resource_sha256=fingerprint(resources),available_audit_fixes='G9-F01..F10',backend=manifest['backend'])
    if manifest.get('operation'):
        output.mkdir()
        write_once(output/'requested.json',dict(manifest,provenance=provenance))
        if manifest['study']=='A':
            write_once(output/'history.json',pilot_audit())
        elif manifest['study']=='fit':
            bootstrap()
            from development.integrated_studies import fit_calibrate
            from development.integrated_external import checked
            rows=[]
            events=[]
            for asset in resources['label_files']:
                rows.extend(read_json(checked(asset)))
            for asset in resources.get('residual_files',[]):
                events.extend(read_json(checked(asset)))
            from development.integrated import FIT,CAL,SELECT
            result=fit_calibrate(rows,events)
            result.update(splits=dict(fit=list(FIT),calibration=list(CAL),selection=list(SELECT)),
                sources=resources['label_files'],residual_sources=resources.get('residual_files',[]))
            save(output/'fit.json',result)
        else:
            bootstrap()
            from development.integrated_external import checked
            from development.integrated_studies import reassignment
            from development.integrated_diagnostics import select_candidate
            cards=[read_json(checked(x)) for x in resources['scorecards']]
            if manifest['study']=='select':
                save(output/'selection.json',select_candidate(cards))
            else:
                opportunities=[]
                for card in cards:
                    for row in card['cases']:
                        if row['request']['condition']==resources['donor_condition'] and row['request']['role']=='development':
                            opportunities.extend(dict(v,flight=row['request']['sequence']) for v in row.get('link_rows',[])
                                if v['reason'] in ('too few shared stereo landmarks','insufficient stereo reprojection consensus'))
                save(output/'allocation.json',dict(reassignment=reassignment(opportunities)))
        return 0
    oracle=registered_opportunities(resources.get('oracle_scores'),provenance['source_sha256'])
    sealed='confirmation_marker' in manifest
    reserve=None
    if sealed:
        reg=resources['confirmation']
        if reg['plan_sha256']!=fingerprint(manifest) or reg['source_sha256']!=provenance['source_sha256']:
            raise InputRejected('Confirmation plan or source differs from seal')
        marker=Path(reg['once_marker'])
        if not marker.is_absolute() or not marker.parent.is_dir() or os.path.lexists(marker):
            raise InputRejected('Confirmation needs an unused absolute marker in an existing directory')
        def reserve():
            from development.integrated_policy import model_for
            for case in manifest['cases']:
                try:
                    model_for(case)
                except InputRejected as why:
                    write_once(output/'hold.json',dict(case_id=case['id'],decision='hold',reason=str(why),
                        requested=len(manifest['cases']),dispatched=0))
                    raise
            write_once(marker,dict(output=str(output),plan_sha256=reg['plan_sha256']))
    code=run_batch(manifest,output,worker=case_worker,provenance=provenance,
        allowed_roles=('confirmation',) if sealed else ('development',),before_dispatch=reserve)
    results=score(output,reference)
    from development.integrated_external import checked
    from development.integrated_statistics import holm,sample_power
    import numpy as np
    for row in results['cases']:
        c=row['request']
        evidence=oracle.get(opportunity_key(c))
        possible=(True if evidence and evidence['stable_at_s'] is not None else
                  False if evidence and evidence['complete'] and evidence.get('reference_assessable') else None)
        row['recovery_opportunity']=possible
    recall={}
    for condition in sorted({r['request']['condition'] for r in results['cases']}):
        group=[r for r in results['cases'] if r['request']['condition']==condition]
        known=[r for r in group if r['recovery_opportunity']]
        hit=sum('metrics' in r and not r['metrics']['unreached'] for r in known)
        recall[condition]=dict(requested=len(group),opportunities=len(known),stable=hit,
            undecided=sum(r['recovery_opportunity'] is None for r in group),recall=hit/len(known) if known else None)
    results['registered_candidate_recall']=recall
    family=resources.get('superiority_family',[])
    pvalues={}
    for name in family:
        summary=results['flight_comparisons'].get(name)
        if not summary or summary['unassessed'] or summary['reasons']:
            continue
        if sealed and summary['independent_flights']<max(8,manifest['cases'][0]['registration']['planned_flights']):
            continue
        deltas=list(summary['flight_deltas'].values())
        if not deltas:
            continue
        rng=np.random.default_rng(731)
        sample=rng.choice([-1.,1.],size=(9999,len(deltas)))@np.array(deltas)/len(deltas)
        pvalues[name]=float((1+np.sum(sample<=np.mean(deltas)))/10000)
    results['holm']=holm(pvalues) if len(pvalues)==len(family) else dict(incomplete=True)
    if family:
        for name in family:
            summary=results['flight_comparisons'].get(name)
            if summary is not None:
                adjusted=results['holm'].get(name)
                summary['superiority_after_holm']='supported' if adjusted is not None and adjusted<.05 else 'hold'
    for summary in results['flight_comparisons'].values():
        n=summary['planning_n']
        if n is not None and manifest['study']!='G' and 'planning_missing_probability' in resources:
            scenes=defaultdict(list)
            if 'flight_evidence' in summary:
                for record in summary['flight_evidence']:
                    scenes[record['scene']].append(record)
            else:
                for flight,delta in summary['flight_deltas'].items():
                    scenes[flight.split('_')[0]].append(delta)
            if summary['unassessed']:
                power=dict(joint_probability=None,joint_status='unavailable: incomplete development comparisons')
            else:
                power=sample_power(list(scenes.values()),max(n,8),resources['planning_missing_probability'])
            summary.update(prospective_power=power,prospective_joint_probability=power['joint_probability'])
    save(output/'scores.json',results)
    return int(bool(code) or 'invalid' in results['score_counts'])


if __name__=='__main__':
    sys.exit(run_case(Path(sys.argv[1]).absolute()))
