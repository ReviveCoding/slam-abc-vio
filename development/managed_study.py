"""Resume a registered development comparison by reusing verified per-request worker artifacts."""
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import time

from development.integrated import fingerprint,worker
from development.launch import collect_provenance,read_json,write_once


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_files(directory,expected):
    for name,value in expected.items():
        if Path(name).name!=name or digest(directory/name)!=value:
            raise ValueError('Stored worker evidence changed: '+name)


def verify_resources(case):
    from development.integrated_external import checked
    cfg=case['settings']
    assets=[]
    if cfg['init']=='research' and cfg['mode']!='normal':
        assets.extend([case.get('model_file'),case.get('selection_file')])
        if cfg['allocation']=='reassigned':
            assets.append(case.get('allocation_file'))
    if cfg['init']=='openvins':
        spec=case.get('openvins',{})
        assets.extend([spec.get('executable'),spec.get('calibration')])
    for asset in assets:
        if asset:
            checked(asset)


class AttemptWorker:
    def __init__(self,root,binding,invoke=worker):
        self.root=root
        self.binding=binding
        self.invoke=invoke

    def __call__(self,case,stage):
        slot=self.root/'requests'/case['id']
        slot.mkdir(parents=True,exist_ok=True)
        identity=dict(case=case['id'],request_sha256=fingerprint(case),binding=self.binding)
        completed=slot/'worker.json'
        if completed.exists():
            receipt=read_json(completed)
            if receipt['identity']!=identity:
                raise ValueError('Attempt identity mismatch')
            if not receipt['rejected']:
                verify_resources(case)
            prior=Path(receipt['stage'])
            verify_files(prior,receipt['files'])
            for name in receipt['files']:
                if name!='request.json':
                    os.link(prior/name,stage/name)
            return receipt['exit_code']
        # run_batch writes the exact new request before invoking this worker.
        if read_json(stage/'request.json')!=case:
            raise ValueError('Worker received a different request')
        n=len(list(slot.glob('attempt-*.json')))+1
        if n>3:
            raise RuntimeError('Three local worker attempts exhausted')
        write_once(slot/f'attempt-{n:03d}.json',dict(identity=identity,stage=str(stage),started_ns=time.time_ns()))
        try:
            rc=self.invoke(case,stage)
        except subprocess.TimeoutExpired:
            write_once(slot/f'end-{n:03d}.json',dict(status='timed_out',ended_ns=time.time_ns()))
            raise
        published=(stage/'run.json').is_file() and (stage/'trajectory.npz').is_file()
        rejected=False
        if rc==2 and (stage/'rejection.json').is_file():
            rejection=read_json(stage/'rejection.json')
            reason=rejection['reason']
            # A missing or corrupt registered asset may be restored on the next attempt.
            rejected=('evaluation_window' in rejection or reason.startswith(('Insufficient calibration evidence',
                'Invalid calibrated readiness model','Invalid calibrated residual model',
                'Model development split or calibration status is invalid')) or
                reason=='Missing registered development model file' and not case.get('model_file'))
        full=published and rc>=0 and not (stage/'failure.json').exists()
        files={p.name:digest(p) for p in sorted(stage.iterdir()) if p.is_file() and p.name!='complete.json'}
        inp=read_json(stage/'input.json') if (stage/'input.json').is_file() else {}
        dependencies={k:case[k] for k in ('allocation_file','model_file','selection_file') if k in case}
        if inp.get('schedule_source'):
            dependencies['fixed_schedule']=inp['schedule_source']
        record=dict(identity=identity,dependencies=dependencies,attempt=n,exit_code=rc,stage=str(stage),files=files,
                    published_evidence=full,rejected=rejected,ended_ns=time.time_ns())
        write_once(slot/f'end-{n:03d}.json',record)
        if full or rejected:
            write_once(completed,record)
        return rc


def run_locked(manifest,destination,resources,execute,invoke):
    if manifest['study'] in ('G','C-followup') or not manifest['cases'] or any(
            c['role']!='development' for c in manifest['cases']):
        raise ValueError('Development batching requires an unsealed case study')
    source=collect_provenance()
    upstream={str(c['upstream']) for c in manifest['cases']}
    if len(upstream)!=1:
        raise ValueError('Development cases must share a registered upstream checkout')
    upstream_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=upstream.pop(),text=True).strip()
    registration=dict(upstream_head=upstream_head,study=manifest['study'],plan_sha256=fingerprint(manifest),resources_sha256=fingerprint(resources),
                      head=source['head'],source_sha256=source['source_sha256'],environment=source['environment'],
                      requests=[dict(id=c['id'],flight=c['sequence'],input=c['input_sha256'],sidecar=c['sidecar_sha256'],
                          raw=c['archive_sha256'],settings_sha256=fingerprint(c['settings']),start=c['start'],
                          duration=c['duration'],request_sha256=fingerprint(c)) for c in manifest['cases']])
    reg=destination/'registration.json'
    if reg.exists():
        if read_json(reg)!=registration:
            raise ValueError('Previous batch uses different code, input, environment or research settings')
    else:
        if any(p.name!='coordinator.lock' for p in destination.iterdir()):
            raise ValueError('Existing output has no matching managed registration')
        write_once(reg,registration)
    binding=fingerprint(registration)
    def verify_card(path):
        card=read_json(path)
        if (card['provenance']['plan_sha256']!=registration['plan_sha256'] or
            card['provenance']['source_sha256']!=registration['source_sha256'] or
            card['provenance']['resource_sha256']!=registration['resources_sha256'] or
            card['provenance']['upstream_commit']!=registration['upstream_head'] or
            card['provenance']['head']!=registration['head'] or card['denominator']!=len(manifest['cases']) or
            [r['request'] for r in card['cases']]!=manifest['cases']):
            raise ValueError('Scorecard provenance or denominator mismatch')
        return card
    marker=destination/'complete.json'
    if marker.exists():
        final=read_json(marker)
        if final['registration_sha256']!=binding or digest(Path(final['scores']))!=final['scores_sha256']:
            raise ValueError('Prior completion marker or scorecard changed')
        verify_card(Path(final['scores']))
        for c in manifest['cases']:
            p=destination/'requests'/c['id']/'worker.json'
            if digest(p)!=final['cases'][c['id']]['worker_receipt_sha256']:
                raise ValueError('Worker receipt changed')
            rec=read_json(p)
            if not rec['rejected']:
                verify_resources(c)
            verify_files(Path(rec['stage']),rec['files'])
        return 0
    reusable=AttemptWorker(destination,binding,invoke)
    batches=destination/'batches'
    batches.mkdir(exist_ok=True)
    # A host interruption can leave a full phase scorecard before publication of the final marker.
    index=1
    while True:
        batch=batches/f'attempt-{index:03d}'
        path=batch/'scores.json'
        if (batch/'rescore-needed.json').exists() or (batch.exists() and not path.exists()):
            index+=1
            continue
        if not path.exists():
            if index>1:
                time.sleep(60)
            execute(manifest,batch,resources,case_worker=reusable)
        card=verify_card(path)
        evidence={}
        pending=[]
        for row in card['cases']:
            case_id=row['id']
            packet=destination/'requests'/case_id/'worker.json'
            if not packet.is_file():
                pending.append(case_id)
                continue
            rec=read_json(packet)
            verify_files(Path(rec['stage']),rec['files'])
            if row['score_status']=='invalid' or (row.get('published') and row['score_status']!='scored'):
                write_once(batch/'rescore-needed.json',dict(id=case_id,reason=row.get('score_error'),scores=digest(path)))
                raise RuntimeError('Scoring needs recovery; preserved worker evidence for '+case_id)
            if row['status'] in ('incomplete','aborted','timed_out') or (not row.get('published') and not rec['rejected']):
                raise RuntimeError('Worker reuse or batch publication failed for '+case_id)
            evidence[case_id]=dict(attempt=rec['attempt'],worker_receipt_sha256=digest(packet),status=row['status'],
                                   exit_code=row.get('exit_code'),score_status=row['score_status'])
        if not pending:
            write_once(marker,dict(registration_sha256=binding,scores=str(path),scores_sha256=digest(path),
                requested=len(evidence),counts=card['counts'],scores_by_status=card['score_counts'],cases=evidence))
            return 0
        if any(len(list((destination/'requests'/k).glob('attempt-*.json')))>=3 for k in pending):
            raise RuntimeError('Recoverable worker failures remain after three recorded attempts')
        index+=1


def run(manifest,output,resources,*,invoke=worker):
    from development.integrated_runtime import execute
    dest=Path(output).absolute()
    if dest.is_symlink():
        raise ValueError('Managed destination must be a real directory')
    dest.mkdir(exist_ok=True)
    with (dest/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_locked(manifest,dest,resources,execute,invoke)
