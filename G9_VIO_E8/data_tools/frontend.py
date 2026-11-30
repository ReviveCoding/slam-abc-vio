"""Extract deterministic, time-ordered measurements with the unmodified upstream image processor."""
import argparse
from collections import namedtuple
from contextlib import redirect_stdout
import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import sys
import time
import zipfile

import cv2
import numpy as np
import psutil

Imu = namedtuple("Imu", "timestamp angular_velocity linear_acceleration")
Image = namedtuple("Image", "timestamp image")
Stereo = namedtuple("Stereo", "timestamp cam0_msg cam1_msg")


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dict__"):
        return {k: serial(v) for k, v in vars(value).items()}
    return value


def ns_and_data(z, path):
    with z.open(path) as f:
        lines = [line.decode().strip().split(",") for line in f if not line.startswith(b"#") and line.strip()]
    return np.array([int(v[0]) for v in lines], dtype="int64"), np.array([list(map(float, v[1:])) for v in lines])


def patch_texture(img, point):
    x, y = np.rint(point).astype(int)
    patch = img[max(0, y-3):y+4, max(0, x-3):x+4]
    return float(patch.std()) if patch.size else 0.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("upstream", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from image import ImageProcessor
    from config import ConfigEuRoC
    cv2.setNumThreads(1)
    cv2.setRNGSeed(41)
    rng_seed = 41
    np.random.seed(rng_seed)
    cfg = ConfigEuRoC()
    tracker = ImageProcessor(cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    process = psutil.Process()
    arrays = {}
    stamps = []
    ptr = [0]
    ids = []
    obs = []
    meta = []
    front_counts = []
    with zipfile.ZipFile(args.archive) as z:
        base = next(n[:-len("imu0/data.csv")] for n in z.namelist() if n.endswith("mav0/imu0/data.csv"))
        it, iv = ns_and_data(z, base+"imu0/data.csv")
        gt, gv = ns_and_data(z, base+"state_groundtruth_estimate0/data.csv")
        vt, vv = ns_and_data(z, base+"vicon0/data.csv")
        arrays.update(imu_ns=it, imu=iv, gt_ns=gt, gt=gv, vicon_ns=vt, vicon=vv)
        sensors = {s: z.read(base+s+"/sensor.yaml").decode()
                   for s in ("cam0", "cam1", "imu0", "vicon0", "state_groundtruth_estimate0")}
        cam = []
        for side in ["cam0", "cam1"]:
            with z.open(base+side+"/data.csv") as f:
                cam.append([(int(t), n.decode().strip()) for line in f if line.strip() and not line.startswith(b"#")
                            for t, n in [line.split(b",")]])
        assert len(cam[0]) == len(cam[1])
        ip = 0
        rss = process.memory_info().rss
        with open(os.devnull, "w") as quiet:
            for frame, ((s0, f0), (s1, f1)) in enumerate(zip(*cam)):
                if s0 != s1:
                    raise ValueError("Timestamp mismatch")
                while ip < len(it) and it[ip] <= s0:
                    tracker.imu_callback(Imu(int(it[ip])*1e-9, iv[ip, :3], iv[ip, 3:]))
                    ip += 1
                imgs = [cv2.imdecode(np.frombuffer(z.read(base+f"cam{k}/data/"+n), np.uint8), cv2.IMREAD_GRAYSCALE)
                        for k, n in enumerate((f0, f1))]
                if any(i is None for i in imgs):
                    raise ValueError("Invalid stereo PNG")
                sec = s0*1e-9
                with redirect_stdout(quiet):
                    fm = tracker.stareo_callback(Stereo(sec, Image(sec, imgs[0]), Image(sec, imgs[1])))
                points = {m.id: m for m in chain.from_iterable(tracker.prev_features)}
                for f in fm.features:
                    m = points[f.id]
                    ids.append(f.id)
                    obs.append((f.u0, f.v0, f.u1, f.v1))
                    meta.append((patch_texture(imgs[0], m.cam0_point),
                                patch_texture(imgs[1], m.cam1_point), m.lifetime))
                ptr.append(len(ids))
                stamps.append(s0)
                front_counts.append([tracker.num_features.get(k, 0) for k in (
                    "before_tracking", "after_tracking", "after_matching", "after_ransac")])
                rss = max(rss, process.memory_info().rss)
                if frame % 500 == 0:
                    print("frame", frame, len(ids), flush=True)
    elapsed = time.perf_counter()-start
    arrays.update(stamps=np.array(stamps, dtype="int64"), ptr=np.array(ptr, dtype="int32"), ids=np.array(ids, dtype="int32"),
                  z=np.asarray(obs), quality=np.array(meta, dtype="float32"), front_counts=np.array(front_counts, dtype="int32"))
    outfile = args.out/(args.archive.stem+".npz")
    np.savez_compressed(outfile, **arrays)
    info = dict(sequence=args.archive.stem, sha256=hashlib.file_digest(args.archive.open("rb"), "sha256").hexdigest(),
                track_sha256=hashlib.file_digest(outfile.open("rb"), "sha256").hexdigest(), camera_frames=len(stamps),
                stereo_observations=len(ids), imu_rows=len(it), gt_rows=len(gt), vicon_rows=len(vt),
                sensors=sensors, config=serial(cfg), front_wall_sec=elapsed, front_max_sampled_rss_bytes=rss,
                opencv=cv2.__version__, numpy=np.__version__, python=sys.version, os=sys.platform, seed=rng_seed)
    outfile.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("done", outfile, elapsed, len(ids), flush=True)


if __name__ == "__main__":
    main()
