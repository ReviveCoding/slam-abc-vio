"""Acquire the two untouched public sensor archives. Produce caches without evaluating a trajectory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, subprocess, sys, time, zipfile
import fetch_medium as source

HERE = Path(__file__).resolve().parent
FLIGHTS = ("MH_02_easy", "MH_05_difficult")
SIZE = 12683729426

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("upstream", type=Path)
    args = p.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    data = source.get(source.MIRROR + "/machine_hall.zip", SIZE, SIZE - 192000, SIZE - 1)
    with zipfile.ZipFile(source.Tail(data, SIZE - 192000)) as archive:
        for name in FLIGHTS:
            entry = archive.getinfo(f"machine_hall/{name}/{name}.zip")
            source.ARCHIVES[name] = ("machine_hall", SIZE, entry.CRC)
            print(name, entry.file_size, f"{entry.CRC:08x}", flush=True)
    def prepare(name):
        out = args.dest / (name + ".zip")
        if not out.exists():
            source.fetch(out)
        if not (args.dest / (name + ".json")).is_file():
            with (args.dest / (name + ".frontend.log")).open("w") as log:
                subprocess.run([sys.executable, "-u", str(HERE / "prepare_mh.py"), str(HERE.parent), str(args.upstream), str(out), str(args.dest)], stdout=log, stderr=subprocess.STDOUT, check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(prepare, FLIGHTS))

if __name__ == "__main__":
    main()
