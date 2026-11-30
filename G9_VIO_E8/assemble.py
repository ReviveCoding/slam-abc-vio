from pathlib import Path
import sys, base64, hashlib, zipfile
root=Path(sys.argv[1]); name=sys.argv[2]; n=int(sys.argv[3]); h=sys.argv[4]
parts=root/('transfer_'+name); path=parts/'archive.zip'
with path.open('wb') as out:
    for i in range(n):
        out.write(base64.b64decode((parts/(str(i).zfill(4)+'.b64')).read_bytes()))
assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==h
with zipfile.ZipFile(path) as z:
    assert not any(Path(s).is_absolute() or '..' in Path(s).parts for s in z.namelist())
    for member in z.infolist():
        target=root/member.filename
        if target.exists() and not member.is_dir():
            if target.read_bytes()!=z.read(member): raise RuntimeError('Destination differs: '+str(target))
        else: z.extract(member,root)
    print('Verified and installed',len(z.namelist()),h,flush=True)
for i in range(n): (parts/(str(i).zfill(4)+'.b64')).unlink()
path.unlink(); parts.rmdir()
