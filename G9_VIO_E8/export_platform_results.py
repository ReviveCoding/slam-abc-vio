from pathlib import Path
import time,zipfile,io,base64,hashlib
root=Path(__file__).resolve().parent
names=[d+'/'+f+'.json' for d in ('windows_checks','windows_same_inputs') for f in ('MH_02_easy','MH_05_difficult')]+['windows_checks/component_checks.json']
for _ in range(500):
    if all((root/n).is_file() for n in names):break
    time.sleep(5)
else:raise TimeoutError(names)
buff=io.BytesIO()
with zipfile.ZipFile(buff,'w',zipfile.ZIP_DEFLATED) as z:
    for n in names:z.write(root/n,n)
b=buff.getvalue();(root/'platform_receipt.b64').write_text(base64.b64encode(b).decode('ascii'),encoding='ascii')
print(len(b),hashlib.sha256(b).hexdigest(),flush=True)
