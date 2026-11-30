from datetime import datetime, timezone
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parent
def hashes():
    files=[ROOT/n for n in ('paths.py','runner.py','motion.py','experiment.py','paired_update.py','weights.py','batch.py','scoring.py','scales.json','models.json','decision.json','freeze.py')]
    files+=sorted(p for p in (ROOT/'e7').rglob('*') if p.is_file() and p.suffix in ('.py','.json'))
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
def verify():
    frozen=json.loads((ROOT/'freeze.json').read_text())
    if frozen['sha256']!=hashes():raise ValueError('Frozen file mismatch')
    return frozen
if __name__=='__main__':
    with (ROOT/'freeze.json').open('x') as f:json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),sha256=hashes()),f,indent=2)
    verify()
