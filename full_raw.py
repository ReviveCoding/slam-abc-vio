"""Measure end-to-end replay from the raw stereo/IMU ZIP in one isolated process."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import cv2
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

from frontend import Image, Imu, Stereo, ns_and_data, patch_texture
from replay import instrument, load_upstream
from covariance import HI, LO


def read_frames(archive, base, side):
    path = base + side + "/data.csv"
    with archive.open(path) as f:
        return [(int(row[0]), row[1]) for row in csv.reader(line.decode() for line in f)
                if row and not row[0].startswith("#")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=["native", "global", "learned"], default="native")
    parser.add_argument("--models", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    started = time.perf_counter()
    module = load_upstream(args.upstream)
    from config import ConfigEuRoC
    from image import ImageProcessor
    cfg = ConfigEuRoC()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(41)
    np.random.seed(41)
    tracker = ImageProcessor(cfg)
    module.IMUState.next_id = 0
    if args.model == "native":
        core = module.MSCKF(cfg)
    else:
        beta = np.asarray(json.loads(args.models.read_text())["models"][args.model])
        if args.model == "global":
            cfg.observation_noise = float(np.clip(np.exp(beta[0]), LO, HI)**2)
            core = module.MSCKF(cfg)
        else:
            core = instrument(module, beta, beta, None, None, 13, Counter())(cfg)
            core.frame_by_clone = {}
            core.qualities = {}
    process = psutil.Process()
    peak = process.memory_info().rss
    timings, trajectory, reset_frames = [], [], []
    stamps = []
    hard = None
    archive = args.archive
    with zipfile.ZipFile(archive) as z, open(os.devnull, "w") as null:
        base = next(n[:-len("imu0/data.csv")] for n in z.namelist() if n.endswith("mav0/imu0/data.csv"))
        imu_ns, imu = ns_and_data(z, base + "imu0/data.csv")
        left, right = (read_frames(z, base, side) for side in ("cam0", "cam1"))
        if len(left) != len(right):
            raise ValueError("Unequal stereo lengths")
        stamps = np.array([t for t, _ in left], dtype=np.int64)
        ip = 0
        for frame, ((ns, lfile), (nr, rfile)) in enumerate(zip(left, right)):
            try:
                if ns != nr:
                    raise ValueError("Left/right timestamp mismatch")
                tick = time.perf_counter()
                with redirect_stdout(null):
                    while ip < len(imu_ns) and imu_ns[ip] <= ns:
                        m = Imu(int(imu_ns[ip])*1e-9, imu[ip,:3], imu[ip,3:])
                        core.imu_callback(m)
                        tracker.imu_callback(m)
                        ip += 1
                    stereo = []
                    for k, filename in enumerate((lfile, rfile)):
                        raw = z.read(base + f"cam{k}/data/" + filename)
                        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            raise ValueError("Bad PNG")
                        stereo.append(img)
                    sec = ns*1e-9
                    msg = tracker.stareo_callback(Stereo(sec, Image(sec,stereo[0]), Image(sec,stereo[1])))
                    if args.model == "learned":
                        core.frame = frame
                        core.qualities[frame] = {
                            f.id: np.array([patch_texture(stereo[0],f.cam0_point),patch_texture(stereo[1],f.cam1_point),
                                            f.lifetime],dtype=np.float32)
                            for features in tracker.prev_features for f in features}
                    result = core.feature_callback(msg)
                if result is None:
                    trajectory.append(np.full(10, np.nan))
                else:
                    row = np.r_[result.pose.t, Rotation.from_matrix(result.pose.R).as_quat(), result.velocity]
                    if not np.all(np.isfinite(row)):
                        raise FloatingPointError("Nonfinite estimate")
                    trajectory.append(row)
                    if not core.state_server.cam_states:
                        reset_frames.append(frame)
                if args.model == "learned":
                    for i in set(core.qualities).difference(core.frame_by_clone.values()):
                        del core.qualities[i]
                peak = max(peak, process.memory_info().rss)
                timings.append(time.perf_counter()-tick)
                if (frame+1)%600 == 0:
                    print("raw",args.model,frame+1,flush=True)
            except Exception as ex:
                import traceback
                hard = dict(frame=frame,error=repr(ex),trace=traceback.format_exc())
                break
    elapsed = time.perf_counter()-started
    trajectory.extend([np.full(10,np.nan) for _ in range(len(stamps)-len(trajectory))])
    x=np.asarray(trajectory)
    np.savez_compressed(args.out/"trajectory.npz",ns=stamps,state=x,seconds=timings,resets=np.array(reset_frames,dtype=int))
    mi=process.memory_info()
    max_rss=(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss*1024
             if sys.platform.startswith('linux') else getattr(mi,'peak_wset',peak))
    meta=dict(sequence=archive.stem,engine="raw zip stereo+IMU",weight=args.model,gate=args.model,frames=len(stamps),
              published=int(np.isfinite(x[:,0]).sum()),wall_sec=elapsed,process_peak_rss_bytes=int(max_rss),
              sampled_rss_bytes=int(peak),frame_p50_ms=float(np.median(timings)*1000) if timings else None,
              frame_p95_ms=float(np.quantile(timings,.95)*1000) if timings else None,input_imu_used=ip,
              reset_frames=reset_frames,failure=hard,opencv=cv2.__version__,numpy=np.__version__,python=sys.version)
    (args.out/"run.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)
    if hard: raise SystemExit(1)


if __name__ == "__main__":
    main()
