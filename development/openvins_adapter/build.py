"""Build a content-bound EuRoC bridge against a locally built ROS-free OpenVINS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from development.launch import ROOT,write_once

UPSTREAM='69488123ed9362dd44b6f28e7f4680abbff1442b'
HERE=Path(__file__).resolve().parent

def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--open-vins',type=Path,required=True)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--prefix',type=Path,default=Path('/usr'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    src=args.open_vins.resolve()
    upstream=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
    if upstream!=UPSTREAM or subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=src):
        raise ValueError('OpenVINS source differs from the registered revision')
    output=args.output.resolve()
    output.mkdir()
    (output/'lib').mkdir()
    lib=output/'lib/libov_msckf_lib.so'
    shutil.copyfile(args.library,lib)
    prefix=args.prefix.resolve()
    triplet=subprocess.check_output(['c++','-print-multiarch'],text=True).strip()
    native=prefix/'lib'/triplet
    linker_paths=[output/'lib',native,native/'blas',native/'lapack',prefix/'lib']
    includes=[src/c/'src' for c in ('ov_msckf','ov_core','ov_init')]
    includes.extend(prefix/'include'/s for s in ('','opencv4','eigen3'))
    binary=output/'ov_g9_bridge'
    compile_argv=['c++','-std=c++14','-O0','-g0','-DROS_AVAILABLE=0','-DENABLE_ARUCO_TAGS=0',
        *['-I'+str(p) for p in includes],str(HERE/'bridge.cpp'),*['-L'+str(p) for p in linker_paths],
        '-Wl,--disable-new-dtags','-Wl,-rpath,'+os.pathsep.join(map(str,linker_paths)),
        '-Wl,-rpath-link,'+str(native),'-lov_msckf_lib','-lopencv_imgcodecs','-lopencv_calib3d',
        '-lopencv_imgproc','-lopencv_core','-lboost_filesystem','-lboost_system','-o',str(binary)]
    subprocess.run(compile_argv,check=True)
    dependencies=subprocess.check_output(['ldd',binary],text=True)
    if 'not found' in dependencies:
        raise ValueError('Missing runtime dependency in ldd output')
    subprocess.run([sys.executable,'-B','-m','development.openvins_adapter.calibration',str(output),str(src)],cwd=ROOT,check=True)
    physical=[binary,lib,*sorted((output/'calibration').glob('*.yaml'))]
    manifest=output/'bridge-manifest.json'
    write_once(manifest,dict(open_vins_head=upstream,binaries_and_config={
        str(p.relative_to(output)):file_hash(p) for p in physical}))
    template=(HERE/'prefix.py').read_text().splitlines(keepends=True)
    template[0]='#!'+sys.executable+'\n'
    adapter=output/'prefix_adapter.py'
    adapter.write_text(''.join(template).replace('@MANIFEST_SHA256@',file_hash(manifest)))
    adapter.chmod(0o755)
    write_once(output/'build.json',dict(compiler=compile_argv,ldd=dependencies.splitlines(),manifest=file_hash(manifest),
        registered_executable=dict(path=str(adapter),sha256=file_hash(adapter)),
        sources={p.name:file_hash(p) for p in (HERE/'bridge.cpp',HERE/'prefix.py',HERE/'calibration.py',HERE/'build.py')}))
    print(json.dumps(dict(executable=str(adapter),sha256=file_hash(adapter))))

if __name__=='__main__':
    main()
