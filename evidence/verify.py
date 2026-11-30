"""Check the published flight tables and frozen source identities."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(name):
    with (HERE / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify_files():
    registered = {}
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ")
        registered[name] = value
    found = {p.name: digest(p) for p in HERE.glob("*.csv")}
    check(len(found) == 9 and found == registered, "Result table inventory or byte content differs")
    e8 = ROOT / "G9_VIO_E8"
    frozen = json.loads((e8 / "freeze.json").read_text())["sha256"]
    for name, value in frozen.items():
        check(digest(e8 / name) == value, f"Frozen source differs: {name}")
    e7 = ROOT / "G9_VIO_E7"
    offline = {"fixtures/MH_01_easy_A_expected.npz", "fixtures/MH_01_easy_prefix.npz",
               "fixtures/V2_01_easy_A_expected.npz"}
    for name, value in json.loads((e7 / "manifest.json").read_text()).items():
        if name not in offline or (e7 / name).exists():
            check(digest(e7 / name) == value, f"Startup manifest mismatch: {name}")


def verify_restart():
    pairs = rows("restart-seven-flights")
    check(len(pairs) == len({r["flight"] for r in pairs}) == 7, "Wrong paired denominator")
    for row in pairs:
        for arm in ("E7", "DC"):
            check(row[arm + "_status"] == "complete" and row[arm + "_score_status"] == "scored",
                  f"Incomplete first-window result on {row['flight']}")
            check(row[arm + "_winner"] == "E7" and int(row[arm + "_pnp_attempts"]) == 0,
                  f"Unexpected pre-initialization PnP activity on {row['flight']}")
        check(row["same_initial_filter"] == row["same_state_array"] == "True", "State mismatch")
        check(float(row["delta_B"]) == float(row["delta_BU"]) == 0, "Service difference")
    for column, expected in (("E7_B", 2.321), ("E7_U", 1.0), ("E7_B_plus_U", 3.321)):
        check(round(fmean(float(r[column]) for r in pairs), 3) == expected, column)


def verify_geometry():
    survey = rows("survey-by-flight")
    check(len(survey) == len({r["flight"] for r in survey}) == 9, "Survey flight denominator")
    for key, expected in (("windows", 20), ("eligible_windows", 5), ("operational_reasons", 102),
                          ("operational_attempts", 93), ("operational_pnp", 52), ("pnp_seed", 4)):
        check(sum(int(r[key]) for r in survey) == expected, key)
    windows = rows("window-outcomes")
    check(len(windows) == len({r["case_id"] for r in windows}) == 72, "Window ledger denominator")
    arms = {"E7", "depth_consensus", "expand0-native", "expand0-depth_cov", "expand1-native", "expand1-depth_cov"}
    window_keys = {(r["flight"], "20") for r in survey}
    window_keys.update((flight, "60") for flight in ("V1_03_difficult", "V2_02_medium", "V2_03_difficult"))
    observed = {(r["flight"], r["offset_s"], r["arm"]) for r in windows}
    check(observed == {(flight, offset, arm) for flight, offset in window_keys for arm in arms},
          "Condition or window differs from the registered comparison")
    pairs = {r["flight"]: r for r in rows("restart-seven-flights")}
    for row in windows:
        key = row["flight"], row["offset_s"], row["arm"]
        expected = "deferred" if key == ("V2_03_difficult", "60", "E7") else "complete"
        check(row["status"] == expected and row["score"] == "scored", f"Unexpected status on {key}")
        reused = key[0] in pairs and key[1] == "20" and key[2] in ("E7", "depth_consensus")
        check(row["reused_B14"] == str(reused), f"Unexpected source on {key}")
        if reused:
            prefix = "E7" if key[2] == "E7" else "DC"
            for column, original in (("B", "B"), ("U", "U"), ("BU", "B_plus_U")):
                check(float(row[column]) == float(pairs[key[0]][f"{prefix}_{original}"]),
                      f"Reused service time differs on {key} for {column}")
    isolation = rows("expansion-isolation")
    fields = ("same_published_state", "same_published_covariance", "same_initial_filter")
    check(len(isolation) == 24 and all(r[k] == "True" for r in isolation for k in fields), "Expansion isolation")
    matched = [r for r in rows("pair-comparisons")
               if r["comparison"] == "expand0-native" and r["arm"] == "expand1-depth_cov"]
    check(len(matched) == 12, "Factorial windows")
    for key, expected in (("matched", 1900), ("base_pose", 1665), ("retained", 1665), ("lost", 0),
                          ("added", 18), ("added_scored", 16), ("added_operational", 6),
                          ("added_operational_proposal_fit", 1), ("added_accepted_support", 0)):
        check(sum(int(r[key]) for r in matched) == expected, key)
    rms, = [r for r in rows("paired-trajectory")
            if (r["flight"], r["offset_s"], r["control"], r["arm"], r["horizon_s"]) ==
            ("V2_03_difficult", "60", "depth_consensus", "expand1-depth_cov", "10")]
    check(int(rms["n"]) == 50, "Shared RPE pairs")
    for k, v in (("baseline_m", 55.45), ("candidate_m", 108.27),
                 ("baseline_deg", 27.19), ("candidate_deg", 44.92)):
        check(math.isclose(float(rms[k]), v, abs_tol=0.005), k)


if __name__ == "__main__":
    verify_files()
    verify_restart()
    verify_geometry()
    print("Frozen sources and nine result tables verified, including 14 paired runs and 72 scored window rows.")
