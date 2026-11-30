"""Run full development trajectories; reuse controls only when the interventions are identical."""
import argparse, json, shutil, subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from paths import ROOT,e7

def alias(out,key,target,why):
    out.mkdir(parents=True,exist_ok=True)
    e7.write_json(out/(key+".alias.json"),dict(arm=key,target=target,reason=why))

def run(f,e5,e6,up,out):
    cache=(e6/"new_data" if f.startswith("MH") else e5/"data")/(f+".npz")
    folder=out/f;folder.mkdir(parents=True,exist_ok=True)
    native=(e6/("supplement" if f=="MH_04_difficult" else "results")/f/"A")
    n=e7.read_json(native/"run.json");info=e7.read_json(cache.with_suffix(".json"))
    if n["track_sha256"]!=info["track_sha256"] or n["failure"]:raise ValueError("Baseline provenance")
    dest=folder/"measured_auto";dest.mkdir(exist_ok=True)
    shutil.copyfile(native/"trajectory.npz",dest/"trajectory.npz")
    e7.write_json(dest/"run.json",dict(n,source="E6 archived unchanged A",arm_name="measured_auto",
                                      input_sha256=n["track_sha256"],wall_s=n["wall_sec"],p95_ms=n["frame_p95_ms"]))
    def evaluate(name):
        if not (folder/name/"run.json").is_file():
            subprocess.run([sys.executable,str(ROOT/"runner.py"),str(cache),str(up),str(folder/name),name,"--schedule-from",str(dest/"run.json")],check=True)
        return e7.read_json(folder/name/"run.json")
    alias(folder,"measured_fixed","measured_auto","Baseline's own exogenous schedule, identical updates by induction.")
    if not n["zupt_frames"]:alias(folder,"measured_off","measured_auto","Native applied no zero-velocity updates.")
    else:evaluate("measured_off")
    fixed=evaluate("fixed_auto")
    if not fixed["zupt_frames"]:alias(folder,"fixed_off","fixed_auto","Fixed gravity auto applied no zero-velocity updates.")
    else:evaluate("fixed_off")
    if n["zupt_frames"]==fixed["zupt_frames"]:alias(folder,"fixed_fixed","fixed_auto","Native and fixed-gravity auto applied exactly the same frame list.")
    elif not n["zupt_frames"]:alias(folder,"fixed_fixed","fixed_off","The frozen A schedule is empty.")
    else:evaluate("fixed_fixed")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("e5","e6","up","out"):p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    flights=sorted([x.stem for d in (a.e5/"data",a.e6/"new_data") for x in d.glob("*.npz")])
    with ThreadPoolExecutor(a.workers) as pool:
        jobs=[pool.submit(run,f,a.e5,a.e6,a.up,a.out) for f in flights]
        for j in jobs:j.result()
