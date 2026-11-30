"""Run the two primary complete trajectories on the Windows CPU and report local timing and frame counts."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):os.environ[v]="1"
import argparse, time, platform
from pathlib import Path
import numpy as np, scipy, cv2
from paths import ROOT,e7
from freeze import verify
from runner import arms,replay_one
from scoring import refs,stats
def main():
    verify()
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("upstream",type=Path);p.add_argument("out",type=Path);p.add_argument("flights",nargs="+")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    for f in a.flights:
        c=a.data/(f+".npz")
        # Run once the raw-image acquisition process has closed and checksummed the cache.
        for _ in range(360):
            if c.with_suffix(".json").exists():break
            time.sleep(5)
        else:raise FileNotFoundError(c)
        s,meta=e7.load_sensors(c)
        out={}
        for name in ("candidate","E7"):
            arr,log=replay_one(s,meta,a.upstream,arms()[name])
            t=arr["ns"];p,r,ok=refs(c,t)
            out[name]=dict(frames=len(t),published=log["published"],wall_s=log["wall_s"],p50_ms=log["p50_ms"],p95_ms=log["p95_ms"],failure=log["failure"],
                           metrics=stats(t,arr["state"],p,r,ok))
            print(f,name,len(t),log["published"],round(log["wall_s"],2),flush=True)
        e7.write_json(a.out/(f+".json"),dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,archive_sha256=meta["sha256"],cache_sha256=meta["track_sha256"],f=f,arms=out))
if __name__=="__main__":main()
