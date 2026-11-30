"""Run the original frontend with an exact simultaneous-stereo view of the camera indices."""

import argparse
import io
import itertools
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace


def stereo_indices(archive):
    original = {}
    by_side = {}
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        root = next(
            name.removesuffix("cam0/data.csv")
            for name in names
            if name.endswith("mav0/cam0/data.csv")
        )
        for side in ("cam0", "cam1"):
            name = root + side + "/data.csv"
            rows = z.read(name).splitlines(keepends=True)
            original[name] = rows
            ts = []
            for line in rows:
                if not line.strip() or line.startswith(b"#"):
                    continue
                stamp, image = line.strip().split(b",", 1)
                ts.append(int(stamp))
                if root + side + "/data/" + image.decode() not in names:
                    raise FileNotFoundError(image)
            if any(a >= b for a, b in itertools.pairwise(ts)):
                raise ValueError("Nonmonotonic or duplicate image timestamps")
            by_side[name] = ts
    left, right = by_side
    common = set(by_side[left]).intersection(by_side[right])
    overrides = {}
    details = {}
    for path, times in by_side.items():
        only = [t for t in times if t not in common]
        if only:
            overrides[path] = b"".join(
                line
                for line in original[path]
                if (
                    not line.strip()
                    or line.startswith(b"#")
                    or int(line.split(b",", 1)[0]) in common
                )
            )
        details[path] = {"raw": len(times), "unpaired": only, "start": times[0], "end": times[-1]}
    return overrides, {
        "camera_indices": details,
        "unique_simultaneous_pairs": len(common),
        "first_common": min(common),
        "last_common": max(common),
        "image_payloads_checked": True,
        "image_bytes_changed": 0,
        "approximate_time_matches": 0,
    }


def main(base, source, archive, out):
    overrides, audit = stereo_indices(archive)

    class ExactStereo(zipfile.ZipFile):
        def open(self, name, mode="r", pwd=None, *, force_zip64=False):
            key = name.filename if isinstance(name, zipfile.ZipInfo) else name
            if mode == "r" and key in overrides:
                return io.BytesIO(overrides[key])
            return super().open(name, mode, pwd, force_zip64=force_zip64)

    sys.path.insert(0, str(base.resolve()))
    import frontend

    frontend.zipfile = SimpleNamespace(ZipFile=ExactStereo)
    sys.argv = ["frontend.py", str(source), str(archive), str(out)]
    frontend.main()
    metadata = out / (archive.stem + ".json")
    m = json.loads(metadata.read_text())
    assert m["camera_frames"] == audit["unique_simultaneous_pairs"]
    m["stereo_index_handling"] = audit
    metadata.write_text(json.dumps(m, indent=2) + "\n")
    print("shared stereo timestamps", m["camera_frames"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.base, a.source, a.archive, a.out)
