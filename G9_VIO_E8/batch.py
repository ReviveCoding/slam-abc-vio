from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse, subprocess, sys
ROOT=Path(__file__).resolve().parent
DEV=("MH_01_easy","MH_03_medium","MH_04_difficult","V1_01_easy","V1_02_medium","V1_03_difficult","V2_01_easy","V2_02_medium","V2_03_difficult")
BLIND=("MH_02_easy","MH_05_difficult")
INIT=["candidate","E7","joint_no_rank","reduced_ba_zero","pnp_direct","hybrid_joint","conditional_3d"]
NOISE=["global_native","quality_native","native_quality","quality_quality","global_global"]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["dev","restart","blind"]);p.add_argument("up",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--data",nargs="+",type=Path,required=True);p.add_argument("--workers",type=int,default=3);p.add_argument("--flights",nargs="+");a=p.parse_args()
    flights=a.flights or (BLIND if a.stage=="blind" else DEV)
    if a.stage=="blind":
        import freeze
        freeze.verify()
    def run(f):
        c=next((d/(f+".npz") for d in a.data if (d/(f+".json")).is_file()))
        args=[sys.executable,"-u",str(ROOT/"experiment.py"),str(c),str(a.up),str(a.out/f)]
        if a.stage=="restart":args+=["--start","20","--duration","40","--arms",*INIT]
        elif a.stage=="dev":args+=["--probe","--arms",*INIT,*NOISE]
        else:args+=["--probe","--arms","measured_auto",*INIT,*NOISE]
        subprocess.run(args,check=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for job in as_completed([pool.submit(run,f) for f in flights]):job.result()
