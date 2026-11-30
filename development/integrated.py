"""Metadata-only by default. Numerical imports are confined to explicit execution."""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys

from development.launch import ROOT, read_json, write_once

FIT = ('V1_01_easy', 'V1_03_difficult', 'V2_03_difficult', 'MH_01_easy')
CAL = ('V1_02_medium', 'MH_03_medium')
SELECT = ('V2_01_easy', 'V2_02_medium', 'MH_04_difficult')
PRIMARY = ('MH_01_easy', 'MH_03_medium', 'MH_04_difficult', 'V1_01_easy',
           'V1_02_medium', 'V2_01_easy', 'V2_02_medium')
HISTORICAL = ('MH_02_easy', 'MH_05_difficult')
STUDIES = ('A', 'B', 'diagnostics', 'C', 'C-controls', 'C-followup', 'upper', 'D', 'labels',
           'fit', 'allocate', 'select', 'E', 'E-injection', 'F-reset', 'F-gravity', 'F-vision', 'F-noise', 'F-cross', 'G', 'OpenVINS')
DEFAULT = dict(init='E7', mode='restart', visual='full', reset='original', gravity='fixed',
               zupt='native', weight='native', gate='native', expand=False, refinement='native',
               validation='time', readiness='shadow', gyro='off', residual='zero',
               allocation='every', samples=96, candidate_cap=128, max_calls=64,
               cpu_budget_ms=None, seed=731, coordinate_frame='body')
HISTORY = 'runs/restart-pilot-20261127-a'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def roles(sequence):
    for name, group in [('fit', FIT), ('calibration', CAL), ('selection', SELECT)]:
        if sequence in group:
            return name
    raise ValueError('Unregistered development flight')

def validate_settings(cfg):
    unknown=set(cfg)-set(DEFAULT)-{'allocation_calls','flow','matched_count','refine_expanded'}
    if unknown:
        raise ValueError('Unknown settings: '+', '.join(sorted(unknown)))
    domains=dict(init=('E7','depth','candidate','depth_consensus','depth_consensus_gyro','research','imu200','openvins'),
        mode=('normal','automatic','restart'),visual=('full','partial','half','direction','matched'),
        reset=('original','preserve_clear','preserve_map'),gravity=('fixed','measured'),
        zupt=('native','fixed','off','persistence','variance','combined','fork'),
        weight=('native','quality','global'),gate=('native','quality','global'),
        refinement=('native','refit','depth_cov','bearing_cov','hysteresis'),
        validation=('time','extra','separated','random'),readiness=('shadow','elapsed','fit_rms','chain','geometry','probability'),
        residual=('zero','hold','ridge','bias'),gyro=('off','fixed','adaptive'),
        allocation=('every','none','uniform','targeted','reassigned'),flow=('raw','derotated'))
    for field,values in domains.items():
        if field in cfg and cfg[field] not in values:
            raise ValueError('Unknown setting '+field)
    for field,minimum in [('samples',1),('candidate_cap',8),('max_calls',0),('allocation_calls',0)]:
        if field in cfg and (type(cfg[field])!=int or cfg[field]<minimum):
            raise ValueError('Invalid integer budget '+field)
    for field in ('expand','matched_count','refine_expanded'):
        if field in cfg and type(cfg[field])!=bool:
            raise ValueError('Invalid switch '+field)
    budget=cfg['cpu_budget_ms']
    if budget is not None and (not isinstance(budget,(float,int)) or not math.isfinite(budget) or budget<=0):
        raise ValueError('Invalid CPU budget')


def conditions(study, resources):
    control = dict(init='depth_consensus')
    extended = dict(init='research')
    if study == 'B':
        return [('E7', {}), ('depth_consensus', control)]
    if study == 'diagnostics':
        return [(n, dict(init=n)) for n in ('E7', 'candidate', 'depth', 'depth_consensus_gyro')]
    if study == 'C':
        return [(f'expand{int(e)}-{w}', dict(extended, expand=e, refinement=w))
                for e, w in itertools.product((False, True), ('native', 'depth_cov'))]+[('E7',{}), ('depth_consensus',control)]
    if study == 'C-followup':
        return [(name,dict(extended,expand=True,refinement='depth_cov')) for name in
                ('as_registered','target_failed_interval','reassigned_eligible')]
    if study == 'C-controls':
        return [(n, dict(extended, expand=True, **opts)) for n, opts in (
            ('matched-expanded', dict(candidate_cap=24,matched_count=True)),
            ('bearing-only', dict(refinement='bearing_cov')), ('fixed-hypothesis', dict(refinement='depth_cov',refine_expanded=True)),
            ('refit', dict(refinement='refit',refine_expanded=True)), ('hysteresis', dict(refinement='hysteresis',refine_expanded=True)),
            ('reassigned', dict(allocation='reassigned')), ('equal-cpu', dict(cpu_budget_ms=100)))] + [
                ('matched-cached', dict(extended, candidate_cap=24,matched_count=True)),
                ('equal-cpu-uniform', dict(extended, expand=True, allocation='uniform', cpu_budget_ms=100))]
    if study in ('D', 'labels', 'upper'):
        if study == 'upper':
            return [('oracle', dict(extended, expand=True, refinement='depth_cov',refine_expanded=True))]
        if study == 'labels':
            return [('shadow', extended)]
        return [('shadow', extended)] + [
            (key+'-'+str(v), dict(extended, **{key:v})) for key, values in (
                ('readiness', ('elapsed','chain','fit_rms','geometry','probability')),
                ('validation', ('random','separated','extra')), ('gyro', ('fixed','adaptive')),
                ) for v in values] + [
                    ('residual-'+v,dict(extended,residual=v,validation='extra')) for v in ('zero','hold','ridge','bias')] + [
                    ('flow-'+v,dict(extended,flow=v,readiness='geometry')) for v in ('raw','derotated')] + [
                    ('combined', dict(extended, readiness='probability', validation='extra', residual='ridge')), ('E7',{}), ('depth_consensus',control)]
    if study in ('E','E-injection'):
        return [('E7-normal', dict(mode='normal'))] + [
            ('automatic-'+v, dict(extended, mode='automatic', allocation=v, expand=True))
            for v in ('none','every','uniform','targeted','reassigned')]
    if study == 'F-reset':
        return [(v+'-'+z,dict(reset=v,zupt=z)) for z in ('native','fixed')
                for v in ('original','preserve_clear','preserve_map')]
    if study == 'F-gravity':
        return [(g+'-'+z, dict(gravity=g, zupt=z, mode='normal', init='imu200'))
                for g, z in itertools.product(('measured','fixed'),
                    ('native','off','fixed','persistence','variance','combined','fork'))]
    if study == 'F-vision':
        return [(v+'-'+z,dict(visual=v, zupt=z)) for z in ('native','fixed')
                for v in ('full','partial','half','direction','matched')]
    if study == 'F-noise':
        return [(w+'-'+g+'-'+z, dict(weight=w,gate=g,zupt=z))
                for z in ('native','fixed') for w,g in
                (('native','native'),('quality','native'),('native','quality'),
                 ('quality','quality'),('global','native'),('global','global'))]
    if study in ('F-cross','G'):
        chosen = resources.get('selected_initialization')
        backend = resources.get('selected_backend')
        if not chosen or (study == 'F-cross' and not backend):
            return []
        init_keys = set(DEFAULT) - {'reset','visual','weight','gate','zupt','gravity','mode','coordinate_frame','seed'}
        init_keys.update(('flow','matched_count','refine_expanded','allocation_calls'))
        if not set(chosen) <= init_keys or set(backend or {}) - {'reset','visual','weight','gate','zupt','gravity'}:
            raise ValueError('Invalid selected factor')
        if study == 'G':
            return [('E7',{}),('depth_consensus',control),('selected',chosen)]
        return [(i+'-'+b, dict(a, **v)) for i,a in [('E7',{}),('selected',chosen)]
                for b,v in [('A',{}),('selected',backend)]]
    if study == 'OpenVINS':
        return [('E7', {}), ('openvins',dict(init='openvins'))]
    return []


def plan(study='B', backend='frozen', resources=None):
    resources = resources or {}
    selection_issue=None
    if study in ('F-cross','G') and 'selection_file' in resources:
        from development.integrated_policy import registered_json,InputRejected
        try:
            card=registered_json(resources['selection_file'])
            resources={**{k:card[k] for k in ('selected_initialization','selected_backend','selected_automatic',
                                               'model_file') if card.get(k)},**resources}
        except InputRejected as exc:
            selection_issue=str(exc)
    inventory = read_json(ROOT/'development/inventory.json')['datasets']
    entries = {e['sequence']:e for e in inventory}
    registration = resources.get('new_flights', {})
    if set(registration) & set(entries):
        raise ValueError('Previously observed flights cannot be registered as new')
    if registration:
        cache_hashes={e['recorded_cache_sha256'] for e in inventory}
        archive_hashes={e['recorded_archive_sha256'] for e in inventory}
        sizes={entry['planned_flights'] for entry in registration.values()}
        if len(sizes)!=1 or any(type(n)!=int or n<max(1,len(registration)) for n in sizes):
            raise ValueError('Entries must share a valid preregistered flight count')
        for name,entry in registration.items():
            for field in ('recorded_cache_sha256','recorded_archive_sha256','metadata_sha256'):
                if not re.fullmatch('[a-f0-9]{64}',entry[field]):
                    raise ValueError('Invalid registered fingerprint')
            if (not re.fullmatch('[A-Za-z0-9_-]+',name) or entry['recorded_cache_sha256'] in cache_hashes or
                entry['recorded_archive_sha256'] in archive_hashes or not entry.get('reference') or not entry.get('scene') or
                not entry.get('windows') or not entry.get('planned_flights')):
                raise ValueError('Duplicate or incomplete independent flight registration')
            cache_hashes.add(entry['recorded_cache_sha256'])
            archive_hashes.add(entry['recorded_archive_sha256'])
            seen=set()
            for w in entry['windows']:
                mode,start,duration=w['mode'],w['start'],w['duration']
                key=(mode,start,duration)
                moving=(mode=='restart' and type(start) in (int,float) and math.isfinite(start)
                        and start>=0 and duration==40)
                whole=(mode in ('normal','automatic') and start==0 and duration is None)
                if key in seen or not (moving or whole):
                    raise ValueError('Duplicate or invalid prospective event')
                seen.add(key)
    result = dict(version='1.0', study=study, backend=backend, cases=[], unavailable=[],
                  historical=dict(flights=list(HISTORICAL), pilot_cases=15, pilot_trajectories=5,
                                  directory=HISTORY), operation_default='E7')
    if selection_issue:
        result['unavailable'].append(selection_issue)
    if study in ('A','fit','allocate','select'):
        result['operation'] = {'A':'audit_saved_pilot','fit':'fit_calibrate','allocate':'reassign_actions',
                               'select':'development_selection'}[study]
        result['denominator']=0
        return result
    flights = PRIMARY if study == 'B' else FIT+CAL+SELECT
    focus=resources.get('followup')
    if study=='C-followup':
        if not focus:
            result['unavailable'].append('missing registered development checkpoint')
            flights=()
        else:
            flight=focus['flight']
            if flight not in flights or registration or backend!='frozen':
                raise ValueError('Checkpoint intervention requires a frozen development window')
            from development.followup_contract import validate
            validate(focus)
            flights=(flight,)
    label_starts=resources.get('label_window_starts')
    if label_starts is not None:
        if study!='labels' or not isinstance(label_starts,dict) or set(label_starts)!=set(FIT+CAL+SELECT):
            raise ValueError('Label window registration requires the nine development flights')
        for starts in label_starts.values():
            if (not isinstance(starts,list) or not starts or any(type(t)!=int or t<0 for t in starts)
                    or starts!=sorted(set(starts))):
                raise ValueError('Label window starts must be unique increasing nonnegative seconds')
    if study == 'G' or (study in ('OpenVINS','upper') and registration):
        flights = tuple(registration)
        result['superiority_family']=[] if study=='upper' else resources.get('superiority_family',[])
        result['oracle_scores']=resources.get('oracle_scores')
        result['confirmation_marker']=resources.get('confirmation',{}).get('once_marker')
        if flights and len(flights)!=registration[flights[0]]['planned_flights']:
            result['unavailable'].append('preregistered independent flight set incomplete')
        if not flights:
            result['unavailable'].append('no preregistered new flight')
    options = conditions(study, resources)
    if 'development_conditions' in resources:
        chosen=resources['development_conditions']
        if (registration or study not in ('D','E','E-injection') or not isinstance(chosen,list)
                or not chosen or not all(isinstance(k,str) for k in chosen) or len(set(chosen))!=len(chosen)
                or not set(chosen)<={k for k,_ in options}):
            raise ValueError('Invalid unsealed development condition subset')
        options=[option for option in options if option[0] in chosen]
    if study in ('F-reset','F-vision','F-noise','F-gravity'):
        # A's native pass supplies the frame schedule for every fixed-schedule arm.
        options=options[:1]+sorted(options[1:],key=lambda option:option[1]['zupt']!='fixed')
    if not options:
        result['unavailable'].append('selected factors have not been registered')
    for seq in flights:
        new = seq in registration
        entry = registration[seq] if new else entries[seq]
        if not new and entry['role'] != 'development':
            raise ValueError('Historical flight is isolated')
        windows = entry['windows'] if new else [None]
        if label_starts is not None:
            windows=[dict(mode='restart',start=t,duration=40) for t in label_starts[seq]]
        if study=='C-followup':
            windows=[dict(mode='restart',start=focus['start_s'],duration=40)]
        for idx, window in enumerate(windows):
            if new and study=='upper' and window['mode']!='restart':
                continue
            for label, changes in options:
                cfg = dict(DEFAULT, **changes)
                if study in ('F-reset','F-vision','F-noise'):
                    cfg['mode']='normal'
                if study in ('C-controls','E','E-injection') and seq in resources.get('call_budget',{}):
                    cfg['allocation_calls']=int(resources['call_budget'][seq])
                    if cfg['allocation_calls']<0:
                        raise ValueError('Negative registered allocation budget')
                if study in ('E','E-injection'):
                    cfg['cpu_budget_ms']=resources.get('cpu_budget_ms',100.)
                if window:
                    cfg['mode'] = window['mode']
                    if window['mode']=='automatic' and label=='selected':
                        if not resources.get('selected_automatic'):
                            result['unavailable']=['automatic policy has not been selected']
                        else:
                            cfg=dict(DEFAULT,**resources['selected_automatic'])
                            cfg['mode']='automatic'
                    if window['mode']=='automatic' and label in ('E7','depth_consensus','openvins'):
                        cfg['mode']='normal'
                validate_settings(cfg)
                start = window['start'] if window else (0 if cfg['mode'] != 'restart' else 20)
                duration = window['duration'] if window else (None if study.startswith(('E','F-')) else 40)
                case = dict(id=f'{study}-{seq}-{idx}-{label}', sequence=seq, condition=label,
                            role='confirmation' if new else 'development', study=study,
                            split='new' if new else roles(seq), historical_quality_fit=seq=='V1_01_easy',
                            filter_variant=backend, arm=cfg['init'], settings=cfg, start=start,
                            duration=duration, cache=str((ROOT/entry['local_cache_candidate']).resolve()),
                            sidecar_sha256=entry['metadata_sha256'], input_sha256=entry['recorded_cache_sha256'],
                            archive_sha256=entry.get('recorded_archive_sha256'),
                            upstream=str(ROOT/'stereo_msckf'), resources=resources.get('assets',{}).get(seq,{}),
                            frontend_seed=41, geometry_seed=731, timeout_s=resources.get('timeout_s',1800))
                for key in ('model','model_file','allocation_file','openvins','max_paths','window_s'):
                    if key in resources:
                        case[key] = resources[key]
                if study in ('F-cross','G') and label.startswith('selected') and 'selection_file' in resources:
                    case['selection_file']=resources['selection_file']
                if study in ('E','E-injection','C-controls'):
                    tolerance=resources.get('budget_tolerance_ms',0.)
                    if type(tolerance) not in (float,int) or not math.isfinite(tolerance) or tolerance<0:
                        raise ValueError('Invalid registered CPU matching tolerance')
                    case['budget_tolerance_ms']=tolerance
                if 'openvins' in case['resources']:
                    case['openvins']=case['resources']['openvins']
                if study=='C-followup':
                    case['followup']=dict(focus,allocation=label)
                if study=='E-injection':
                    if not resources.get('injection'):
                        result['unavailable']=['no preregistered diagnostic perturbation']
                    else:
                        case['injection']=resources['injection']
                if 'reassignment' in resources:
                    case['reassignment']=resources['reassignment'].get(seq,[])
                if study=='labels' and 'sampling' in resources:
                    sampling=resources['sampling']
                    if set(sampling)!={'routine','difficult'} or any(not 0<v<=1 for v in sampling.values()):
                        raise ValueError('Both strata need positive registered inclusion probabilities')
                    case['sampling']=sampling
                if new:
                    case['registration'] = entry
                    case['event_mode']=window['mode']
                    case['window_id']=idx
                result['cases'].append(case)
    if registration and study=='upper' and not result['cases']:
        result['unavailable'].append('no registered moving-restart window')
    ids = [r['id'] for r in result['cases']]
    if len(set(ids)) != len(ids) or (study=='B' and len(ids)!=14):
        raise ValueError('Invalid plan denominator')
    if 'superiority_family' in result:
        names=set()
        for c in result['cases']:
            for base in ('E7','depth_consensus') if study=='G' else ('E7',):
                if c['condition']!=base:
                    names.add(c['event_mode']+' '+base+' -> '+c['condition'])
        family=result['superiority_family']
        if not isinstance(family,list) or len(set(family))!=len(family) or not set(family)<=names:
            raise ValueError('Unknown or repeated preregistered superiority contrast')
    result['denominator'] = len(ids)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('plan','run'), default='plan')
    p.add_argument('--study', choices=STUDIES, default='B')
    p.add_argument('--backend', choices=('frozen','audit'), default='frozen')
    p.add_argument('--resources', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--registration-sha256',help='Expected byte digest of the supplied resource file')
    p.add_argument('--plan-sha256',help='Expected canonical digest of the full plan')
    p.add_argument('--resume-development',action='store_true',help='Use a restartable, unsealed development output')
    p.add_argument('--case-id',help='Run one registered C follow-up case in an independent attempt directory')
    return p


def worker(case, stage):
    cmd = [sys.executable, '-B', '-m', 'development.integrated_runtime', str(stage)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    with (stage/'worker.stdout').open('x') as out, (stage/'worker.stderr').open('x') as err:
        return subprocess.run(cmd,cwd=ROOT,env=env,stdout=out,stderr=err,timeout=case['timeout_s']).returncode


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    raw=args.resources.read_bytes() if args.resources else None
    if args.registration_sha256 and (raw is None or hashlib.sha256(raw).hexdigest()!=args.registration_sha256):
        p.error('Registered resource file digest mismatch')
    resources=json.loads(raw) if raw is not None else {}
    manifest = plan(args.study,args.backend,resources)
    if args.plan_sha256 and fingerprint(manifest)!=args.plan_sha256:
        p.error('Registered plan digest mismatch')
    if args.case_id:
        subset=[c for c in manifest['cases'] if c['id']==args.case_id]
        if args.study!='C-followup' or len(subset)!=1:
            p.error('A single-case attempt requires a registered C follow-up ID')
        manifest=dict(manifest,cases=subset,denominator=1,parent_plan_sha256=fingerprint(manifest))
    if args.mode == 'plan':
        if args.output:
            write_once(args.output, manifest)
        else:
            print(json.dumps(manifest,indent=2,ensure_ascii=False))
        return 0
    if not args.output or manifest['unavailable']:
        p.error('Execution requires a new output path and registered inputs: '+str(manifest['unavailable']))
    if args.resume_development:
        from development.managed_study import run
        return run(manifest,args.output,resources)
    from development.integrated_runtime import execute
    return execute(manifest, args.output, resources)


if __name__ == '__main__':
    sys.exit(main())
