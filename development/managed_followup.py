"""Run and reconcile the three registered C checkpoint arms inside a managed CPU job."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from development.integrated import fingerprint
from development.launch import ROOT,collect_provenance,read_json,write_once


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def ensure(path,value):
    if path.exists():
        if read_json(path)!=value:
            raise ValueError('Prior record differs: '+str(path))
    else:
        write_once(path,value)


def cli(mode,resource,path,case=None):
    argv=[sys.executable,'-B','-m','development.integrated','--mode',mode,'--study','C-followup',
          '--backend','frozen','--resources',str(resource),'--output',str(path)]
    if case:
        argv.extend(('--case-id',case))
    return subprocess.run(argv,cwd=ROOT).returncode


def request_receipt(folder,case,registration):
    r=read_json(folder/'requested.json')
    prov=r['provenance']
    if r['cases']!=[case] or any(prov[k]!=registration[k] for k in ('head','source_sha256','resource_sha256')):
        raise ValueError('Attempt source or request mismatch')
    card=read_json(folder/'scores.json')
    if card['denominator']!=1 or len(card['cases'])!=1 or card['provenance']!=prov:
        raise ValueError('Scorecard provenance or denominator mismatch')
    row=card['cases'][0]
    if row['request']!=case or row['id']!=case['id']:
        raise ValueError('Wrong scored request')
    statusfile=folder/'status'/(case['id']+'.json')
    status=read_json(statusfile)
    if status['id']!=case['id'] or row['status']!=status['status']:
        raise ValueError('Case status mismatch')
    files=[folder/'requested.json',statusfile,folder/'scores.json']
    q=folder/'cases'/case['id']
    if status.get('published'):
        files.extend(p for p in q.iterdir() if p.is_file())
    else:
        files.extend(p for p in (folder/'.staging').glob('*/*') if p.is_file())
    item=dict(id=case['id'],request_sha256=fingerprint(case),source_sha256=prov['source_sha256'],
              head=prov['head'],input_sha256=case['input_sha256'],settings_sha256=fingerprint(case['settings']),
              checkpoint=case['followup']['checkpoint_sha256'],requested_window=[case['start'],case['duration']],
              dependencies=[case['followup']['source_run_sha256']],folder=str(folder),
              status=row['status'],score_status=row['score_status'],published=status.get('published',False),
              files={str(p.relative_to(folder)):sha(p) for p in files})
    return item


def inspect_case(receipt,spec):
    q=Path(receipt['folder']);r=read_json(q/'scores.json')['cases'][0]
    result=dict(id=r['id'],arm=r['request']['condition'],status=r['status'],score=r['score_status'])
    if r['score_status']!='scored':
        return result
    log=read_json(q/'cases'/r['id']/'run.json')
    events=log['recovery_events']
    calls=[e['followup_call'] for e in events if 'followup_call' in e]
    if len(calls)>spec['additional_call_allowance']:
        raise ValueError('Transfer exceeded reservation')
    inits=log.get('initialization') or {}
    winner=log.get('winner')
    accepted=next((e for e in events if e['stamp']==inits.get('stamp') and e.get('choice')=='confirmed'),{})
    fit_end=accepted.get('fit_end')
    fit=next((e for e in events if e['stamp']==fit_end and 'fit_start' in e),{})
    restored=any(e.get('restored_checkpoint_sha256')==spec['checkpoint_sha256'] for e in events)
    linked=next((l for l in log['links'] if [l['start'],l['end']]==spec['broken_pair_ns']),{})
    fresh=bool(accepted and accepted['validation_from']>fit_end and accepted['stamp']>accepted['validation_from'])
    focal_applied=any(call['applied'] and call['pair_ns']==spec['broken_pair_ns'] for call in calls)
    attributable=bool(fresh and focal_applied and winner=='confirmed_pnp' and fit and
                      fit['fit_start']<=spec['broken_pair_ns'][0] and spec['broken_pair_ns'][1]<=accepted['validation_from'])
    result.update(restored=restored,winner=winner,E7_preempted=winner=='E7',init_ns=inits.get('stamp'),
        target_kind=linked.get('kind'),target_inliers=linked.get('inliers'),calls=calls,
        restored_source_fit_end=spec['broken_pair_ns'][0],accepted_fit_start=fit.get('fit_start'),
        accepted_fit_end=fit_end,validation_from_ns=accepted.get('validation_from'),fresh_validation=fresh,
        focal_link_in_accepted_chain=attributable,metrics=r['metrics'],cost=r['cost'])
    return result


def compare_trajectories(receipts,results,controls):
    import numpy as np
    from development.integrated_runtime import bootstrap,reference_for
    from development.integrated_statistics import paired,contrast
    bootstrap()
    comparisons={}
    for ctl in controls:
        directory=Path(ctl['batch'])
        card=directory/'scores.json'
        trajectory=directory/'cases'/ctl['id']/'trajectory.npz'
        if sha(card)!=ctl['score_sha256'] or sha(trajectory)!=ctl['trajectory_sha256']:
            raise ValueError('Archived comparison changed')
        base=next(r for r in read_json(card)['cases'] if r['id']==ctl['id'])
        with np.load(trajectory) as data:
            t,x=data['ns'],data['state']
        reference=reference_for(base['request'],t)[0]
        comparison={}
        for receipt,result in zip(receipts,results,strict=True):
            q=Path(receipt['folder'])/'cases'/receipt['id']
            case=read_json(q/'request.json')
            for key in ('sequence','start','duration','filter_variant','input_sha256','sidecar_sha256','geometry_seed','frontend_seed'):
                if base['request'][key]!=case[key]:
                    raise ValueError('Unpaired archived resource: '+key)
            with np.load(q/'trajectory.npz') as data:
                if not np.array_equal(t,data['ns']):
                    raise ValueError('Archived control clock differs')
                common=paired(t,x,data['state'],reference)
            comparison[result['arm']]=dict(common=common,contrast=contrast(base['metrics'],result['metrics'],common))
        comparisons[ctl['id']]=comparison
    return comparisons


def run(resource,expected_hash,destination):
    if sha(resource)!=expected_hash:
        raise ValueError('Managed run resource SHA mismatch')
    cfg=read_json(resource)
    spec=cfg['followup']
    if sha(Path(cfg['source_run']))!=spec['source_run_sha256']:
        raise ValueError('Archived C run changed')
    planfile=destination/'plan.json'
    if not planfile.exists() and cli('plan',resource,planfile):
        raise RuntimeError('C plan failed')
    from development.integrated import plan
    manifest=plan('C-followup','frozen',cfg)
    ensure(planfile,manifest)
    prov=collect_provenance()
    binding=dict(head=prov['head'],source_sha256=prov['source_sha256'],resource_sha256=fingerprint(cfg),
                 resource_file_sha256=expected_hash,plan_sha256=fingerprint(manifest))
    ensure(destination/'registration.json',binding)
    results=[]
    receipts=[]
    for case in manifest['cases']:
        lane=destination/case['id']
        lane.mkdir(exist_ok=True)
        receipt=None
        for n in range(1,4):
            folder=lane/f'attempt-{n:03d}'
            rec=lane/f'outcome-{n:03d}.json'
            if (folder/'scores.json').is_file():
                receipt=request_receipt(folder,case,binding)
            elif folder.exists():
                ensure(lane/f'interrupted-{n:03d}.json',dict(id=case['id'],folder=str(folder),status='incomplete'))
                # If the worker finished before the scorer was interrupted, recover its score only.
                if (folder/'status'/(case['id']+'.json')).is_file():
                    from development.integrated_runtime import score,save
                    save(folder/'scores.json',score(folder))
                    receipt=request_receipt(folder,case,binding)
                else:
                    continue
            else:
                if n>1:
                    time.sleep(60)
                cli('run',resource,folder,case['id'])
                if not (folder/'scores.json').is_file():
                    raise RuntimeError('Worker or scorer interrupted; retain attempt and resume')
                receipt=request_receipt(folder,case,binding)
            ensure(rec,receipt)
            transient=receipt['status'] in ('timed_out','aborted','incomplete') or (
                receipt['status']=='failed' and not receipt['published'])
            if not transient:
                break
        if receipt is None:
            raise RuntimeError('No terminal receipt for '+case['id'])
        receipts.append(receipt)
        results.append(inspect_case(receipt,spec))
    if not results or any(r.get('score')!='scored' for r in results):
        raise RuntimeError('Recoverable scoring or input error; inspect case receipts')
    if not all(r.get('restored') for r in results):
        raise RuntimeError('Checkpoint reconstruction unverified')
    calls=[r['calls'][0] for r in results if len(r['calls'])==1]
    matched=(len(calls)==len(results) and all(c['candidates']==spec['candidate_cap'] and
             c['samples']==spec['samples'] and c['cpu_ms']<=spec['cpu_cap_ms'] for c in calls)
             and max(c['cpu_ms'] for c in calls)-min(c['cpu_ms'] for c in calls)<=spec['cpu_match_tolerance_ms'])
    target=next(r for r in results if r['arm']=='target_failed_interval')
    ensure(destination/'complete.json',dict(registration=binding,requested=len(results),cases=results,
           comparisons=compare_trajectories(receipts,results,cfg['archived_controls']),
           matched_work=matched,transfer_supported=bool(matched and target['focal_link_in_accepted_chain']
           and not any(r['focal_link_in_accepted_chain'] for r in results if r is not target))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('resources',type=Path)
    p.add_argument('resources_sha256')
    p.add_argument('output',type=Path)
    a=p.parse_args()
    output=a.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    with (output/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.resources.resolve(),a.resources_sha256,output)


if __name__=='__main__':
    main()
