"""Run the two existing diagnostic flight prefixes and verify the installed implementation."""
import argparse
from datetime import datetime
from pathlib import Path
import platform
import shutil
import tempfile
import unittest

from run_startup import MODES, ROOT, read_json, run, write_json
from score_startup import score
from verify_run import verify
import test_startup
import numpy as np
import scipy


def pilot(v2, mh, upstream, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_startup)
    tested = unittest.TextTestRunner(verbosity=1).run(suite)
    if not tested.wasSuccessful():
        raise RuntimeError("Startup contract tests failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    summary = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                   scipy=scipy.__version__, contract_tests=tested.testsRun, frames_per_flight=241, flights={})
    try:
        for expected, cache in (("V2_01_easy", v2), ("MH_01_easy", mh)):
            name = read_json(cache.with_suffix(".json"))["sequence"]
            if name != expected:
                raise ValueError(f"Expected {expected} but received {name}")
            target = tmp / name
            run(cache, upstream, target, MODES, 241)
            result = score(cache, target)
            verified = verify(cache, target, upstream)
            write_json(target / "scores.json", result)
            write_json(target / "verification.json", verified)
            summary["flights"][name] = dict(verification=verified, scores=result)
        write_json(tmp / "pilot.json", summary)
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print("Verified", output / "pilot.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=ROOT.parent / "stereo_msckf")
    p.add_argument("--v2", type=Path, default=ROOT.parent / "cache" / "V2_01_easy.npz")
    p.add_argument("--mh", type=Path, default=ROOT / "fixtures" / "MH_01_easy_prefix.npz")
    p.add_argument("--out", type=Path, default=ROOT / "results" / datetime.now().strftime("pilot_%Y%m%d_%H%M%S_%f"))
    a = p.parse_args()
    pilot(a.v2, a.mh, a.upstream, a.out)
