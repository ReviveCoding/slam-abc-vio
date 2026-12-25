"""Evaluate the frozen E8 stereo uncertainty control on precomputed quality features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

E8 = Path(__file__).resolve().parent / "G9_VIO_E8"
sys.path.insert(0, str(E8))
from weights import profile_rows


def load(folder):
    expected = json.loads((E8 / "freeze.json").read_bytes())["sha256"]
    result = {}
    for name in ("models.json", "scales.json"):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"Unexpected digest for {name}. Use files with LF line endings.")
        result[name] = json.loads(data)
    scales = result["scales.json"]
    if scales["beta"] != result["models.json"]["models"]["learned"]:
        raise ValueError("Mismatched coefficient vectors")
    return scales


def predict(q, scales):
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Expected rows of left texture, right texture and track age")
    if (q[:, :2] < 0).any() or (q[:, 2] <= 0).any():
        raise ValueError("Negative texture or nonpositive age")
    return profile_rows(q, ("quality", scales)).reshape(-1, 4)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=E8)
    cli.add_argument("--csv", type=Path, help="Three columns without a header")
    args = cli.parse_args()
    scales = load(args.weights)
    if args.csv:
        q = np.loadtxt(args.csv, delimiter=",", ndmin=2)
    else:
        q = np.array([[20., 20., 4.], [4., 40., 8.], [0., 128., 40.]])
    sigma = predict(q, scales)
    if not args.csv:
        ref = []
        for left, right, age in q:
            pair = []
            for value in (left, right):
                texture = np.clip(np.log((value + 4) / 24), -2, 2)
                track = np.clip(np.log(min(age, 32) / 4), -2, 2)
                b, t, a = scales["beta"]
                raw = np.clip(np.exp(b + t * texture + a * track), .0004, .07)
                adjusted = np.exp(scales["intercept"]) * raw ** scales["slope"]
                pair.extend([np.clip(adjusted, *scales["sigma_limits"])] * 2)
            ref.append(pair)
        np.testing.assert_allclose(sigma, ref, rtol=1e-12, atol=0)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["left_u", "left_v", "right_u", "right_v"])
    writer.writerows(sigma)


if __name__ == "__main__":
    main()
